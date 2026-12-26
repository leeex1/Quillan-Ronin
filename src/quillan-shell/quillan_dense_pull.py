#!/usr/bin/env python3
"""Phase 3 canonical dense-pull losses + LoRA-rank repartitioning.

JD binding (2026-12-16): dense-pull all 34 experts every token; no token
skipping / sparse routing; scale-in param-neutral; identity-init /
output-preserving rank splits; trained weights preserved.

Paper sources (map v2, entries/02-moe-routing.md):
- ST-MoE [146] z-loss Eq.5-6 p.8: Lz = mean(logsumexp(logits)^2), c_z=0.001,
  fp32 router math. Applied to PersonaPullGate pull logits (the actual
  distribution), counted once (Phase 1 removed alias double-count).
- Switch [101] Eq.9-11 / Shazeer balance: La = alpha * N * sum_i f_i P_i.
  Dense-pull adaptation: every expert computes every token, so dispatch
  fraction f_i is not sparse argmax fraction; soft f_i := mean pull Pbar_i
  gives L = N * sum_i Pbar_i^2 (min 1.0 at uniform). Declared adaptation,
  not claimed identical to sparse Switch.
- Prior-anchored balance: KL(Pbar || prior_normalized). Persona prior is
  canon (non-uniform); balancing to uniform would fight it. Min 0 at prior.
  This replaces legacy KL(shadow_router || pull.detach()) which anchored a
  shadow router to the gate and balanced nothing.
- MoDSE [101] Eq.7-8 pair neutrality: r1 + r2 = 2*rbar over 17 pairs,
  sum rank (hence LoRA params) identical. Top-2 selection rejected.
- MoDSE Eq.2-5 noisy gating form: H = logits + eps * RMSNorm(Softplus(x Wn)),
  eps ~ N(0,1), training only, annealed to 0; eval identity. Wn reuses the
  existing shadow-router weight (no new params).
- Master Eq.7 additive prior: pull = softmax(gate(x)/tau + b_prior) with
  b_prior := log(prior_normalized). This is EXACTLY the legacy multiplicative
  form softmax(logits)*prior/renorm (identity at insertion, proof in tests).

Rank repartition honesty: exact output preservation holds iff new rank >=
effective rank of scaling*A@B (includes zero-init B=0 and rank-deficient
factors). Deficit truncation is Eckart-Young optimal rank-r' approximation
with measured Frobenius error returned -- never claimed exact. Trained
checkpoint migration must measure that error on real weights (F:, unseen).
"""
import math
import torch
import torch.nn.functional as F

NUM_EXPERTS = 34
C_Z = 0.001  # ST-MoE [146] sweep value, matches aux_z_weight default


# ---------------------------------------------------------------- losses
def _pbar(pull: torch.Tensor) -> torch.Tensor:
    """Mean pull over ALL token positions: pull [..., E] -> [E].
    (mean(dim=0) alone was wrong for [B, T, E] pulls.)"""
    if pull.dim() < 2:
        raise ValueError(f"pull must be [..., E], got {tuple(pull.shape)}")
    return pull.float().reshape(-1, pull.shape[-1]).mean(dim=0)


def z_loss(pull_logits: torch.Tensor) -> torch.Tensor:
    """[146] ST-MoE Eq.5-6: mean over tokens of logsumexp(logits)^2, fp32.
    Grad wrt logits = 2*lse*softmax/N_tokens (nonzero unless lse == 0)."""
    if pull_logits.dim() < 2:
        raise ValueError(f"pull_logits must be [..., E], got {tuple(pull_logits.shape)}")
    return torch.logsumexp(pull_logits.float(), dim=-1).pow(2).mean()


def switch_balance_loss(pull: torch.Tensor) -> torch.Tensor:
    """[149] Dense-pull Switch form: N * sum_i Pbar_i^2. Min 1.0 at uniform
    (constant offset 1; gradient identical to the centered form)."""
    pbar = _pbar(pull)
    return pull.shape[-1] * (pbar * pbar).sum()


def cv2_balance_loss(pull: torch.Tensor, coeff: float = 0.1) -> torch.Tensor:
    """[103] Shazeer sparsely-gated MoE importance loss, dense form:
    coeff * CV^2(importance), importance_e = sum_tokens pull_e,
    CV^2 = Var_pop(importance) / mean(importance)^2. Min 0 at uniform.
    Honest algebra: in dense form CV^2 == switch_balance_loss - 1 exactly
    (both are N*sum(Pbar^2) up to affine constants), so 103 vs 149 is a
    coefficient/offset choice, never a stacking opportunity."""
    if coeff < 0:
        raise ValueError("coeff must be >= 0")
    importance = pull.float().reshape(-1, pull.shape[-1]).sum(dim=0)
    return coeff * importance.var(unbiased=False) / importance.mean().pow(2).clamp_min(1e-12)


def prior_balance_loss(pull: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
    """KL(Pbar || prior_norm). Min 0 when mean pull equals canon prior."""
    pbar = _pbar(pull).clamp_min(1e-12)
    q = (prior.float() / prior.float().sum()).clamp_min(1e-12).to(pull.device)
    return (pbar * (pbar.log() - q.log())).sum()


BALANCE_MODES = ("switch", "cv2", "prior_kl", "none")


def select_balance_loss(pull: torch.Tensor, prior: torch.Tensor = None,
                        mode: str = "switch",
                        cv2_coeff: float = 0.1) -> torch.Tensor:
    """Exclusive balance owner: exactly ONE of [149] switch / [103] cv2 /
    canon prior_kl / none. Config-selectable; both 149+103 is impossible
    through this API (single mode string, unknown mode fails loud)."""
    if mode == "switch":
        return switch_balance_loss(pull)
    if mode == "cv2":
        return cv2_balance_loss(pull, coeff=cv2_coeff)
    if mode == "prior_kl":
        if prior is None:
            raise ValueError("balance_mode='prior_kl' requires prior")
        return prior_balance_loss(pull, prior)
    if mode == "none":
        return pull.float().sum() * 0.0  # exact zero, graph-connected
    raise ValueError(f"balance_mode must be one of {BALANCE_MODES}, got {mode!r}")


def pull_entropy(pull: torch.Tensor) -> torch.Tensor:
    p = pull.float().clamp_min(1e-12)
    return -(p * p.log()).sum(dim=-1).mean()


def expert_utilization(pull: torch.Tensor) -> dict:
    """Collapse diagnostics on mean pull (logged, gate-checked)."""
    pbar = _pbar(pull)
    return {
        "pbar_min": float(pbar.min()), "pbar_max": float(pbar.max()),
        "entropy": float(pull_entropy(pull)),
        "max_entropy": math.log(pull.shape[-1]),
        "effective_experts": float(torch.exp(-(pbar.clamp_min(1e-12)
                                               * pbar.clamp_min(1e-12).log()).sum())),
    }


def dense_pull_losses(pull_logits, pull, prior, balance_mode: str = "switch",
                      cv2_coeff: float = 0.1):
    """Direct aux terms from the pull distribution only. No shadow router.

    Single-count contract: exactly ONE balance term is returned, under
    "balance", selected by balance_mode ([149] switch default, [103] cv2
    exclusive alternative, prior_kl canon, none). The old dict returned
    prior-KL + switch side by side and oni summed both -- that stacking
    is now impossible from this API. [146] z_loss and entropy are the
    only other terms; entropy here must not be re-added as a separate
    bonus on top of CCRL's -beta*H without a declared joint target."""
    return {
        "z_loss": z_loss(pull_logits),
        "balance": select_balance_loss(pull, prior, mode=balance_mode,
                                       cv2_coeff=cv2_coeff),
        "entropy": pull_entropy(pull),
    }


# ------------------------------------------------------- grad-ratio proof
def _grad_norm(loss: torch.Tensor, params) -> float:
    grads = torch.autograd.grad(loss, list(params), retain_graph=True,
                                allow_unused=True)
    return math.sqrt(sum(float(g.detach().float().pow(2).sum())
                         for g in grads if g is not None))


def grad_ratio_report(aux_loss: torch.Tensor, ce_loss: torch.Tensor,
                      params, weight: float = 1.0) -> dict:
    """GR = ||grad(weight*aux)|| / ||grad(CE)|| over params (plan aux rule:
    sweep w to GR 0.003-0.03 on real Mini, reject GR > 0.1)."""
    params = [p for p in params if p.requires_grad]
    if not params:
        raise ValueError("no requires_grad params for grad-ratio")
    aux_norm = _grad_norm(aux_loss, params)
    ce_norm = _grad_norm(ce_loss, params)
    if ce_norm == 0.0:
        raise ValueError("CE grad norm is 0; grad-ratio undefined (inert CE?)")
    return {"grad_ratio": abs(weight) * aux_norm / ce_norm,
            "aux_grad_norm": aux_norm, "ce_grad_norm": ce_norm,
            "weight": float(weight)}


def grad_ratio(aux_loss: torch.Tensor, ce_loss: torch.Tensor, params,
               weight: float = 1.0) -> float:
    return grad_ratio_report(aux_loss, ce_loss, params, weight)["grad_ratio"]


def suggest_aux_weight(aux_loss: torch.Tensor, ce_loss: torch.Tensor,
                       params, target_gr: float = 0.01) -> float:
    """Weight w with GR(w) == target_gr (GR is linear in w). Fails loud
    on an inert aux term instead of returning inf."""
    if target_gr <= 0:
        raise ValueError("target_gr must be > 0")
    gr1 = grad_ratio(aux_loss, ce_loss, params, weight=1.0)
    if gr1 == 0.0:
        raise ValueError("aux grad norm is 0 at w=1; term is inert, no weight fixes it")
    return target_gr / gr1


def weighted_total(ce_loss: torch.Tensor, aux_loss: torch.Tensor,
                   weight: float) -> torch.Tensor:
    """CE + weight*aux with EXACT identity at weight == 0: returns the CE
    tensor itself (value and gradient bit-identical, aux graph untouched,
    so a NaN/inf aux cannot contaminate the w=0 parity path)."""
    if not math.isfinite(weight):
        raise ValueError("weight must be finite")
    if weight == 0.0:
        return ce_loss
    return ce_loss + weight * aux_loss


# ---------------------------------------------------------------- gating
def additive_prior_logits(gate_logits: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
    """Master Eq.7: logits + b_prior, b_prior = log(prior_norm). Identity vs
    legacy softmax(logits)*prior/renorm (exact, see tests)."""
    q = prior.float() / prior.float().sum()
    return gate_logits.float() + q.log().to(gate_logits.device)


def modse_noise(x: torch.Tensor, w_noise_weight: torch.Tensor,
                scale: float, generator=None) -> torch.Tensor:
    """MoDSE Eq.2-5 form: eps * RMSNorm(Softplus(x @ Wn^T)) * scale.
    Training-only caller responsibility; scale anneals to 0."""
    if scale == 0.0:
        return torch.zeros(x.shape[0], w_noise_weight.shape[0],
                           device=x.device, dtype=torch.float32)
    s = F.softplus(F.linear(x.float(), w_noise_weight.float()))
    s = s / s.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    eps = torch.randn(s.shape, device=x.device, dtype=torch.float32,
                      generator=generator)
    return eps * s * float(scale)


# ---------------------------------------------------------------- ranks
_PAIR_PATTERNS = {4: [(7, 1), (6, 2), (5, 3), (4, 4)]}


def pair_rank_schedule(n_experts: int = NUM_EXPERTS, mean_rank: int = 4):
    """17 complementary pairs r1+r2=2*mean_rank (MoDSE Eq.7-8 neutrality).
    Sum rank == n_experts*mean_rank exactly => LoRA param count identical."""
    if n_experts % 2:
        raise ValueError("pair schedule needs even expert count")
    if mean_rank in _PAIR_PATTERNS:
        pats = _PAIR_PATTERNS[mean_rank]
    else:  # generic diverse pairs around mean, min rank 1
        pats = [(mean_rank + d, mean_rank - d)
                for d in range(min(mean_rank - 1, 3), -1, -1)]
    ranks = []
    i = 0
    while len(ranks) < n_experts:
        a, b = pats[i % len(pats)]
        ranks += [a, b]
        i += 1
    ranks = ranks[:n_experts]
    assert sum(ranks) == n_experts * mean_rank, (ranks, sum(ranks))
    assert all(r >= 1 for r in ranks)
    return ranks


def repartition_factors(A: torch.Tensor, B: torch.Tensor, new_rank: int,
                        old_scaling: float, new_scaling: float):
    """Re-express delta M = old_scaling * A@B as new_scaling * A'@B'.

    Returns (A', B', report). Exact (error ~0) iff new_rank >= effective
    rank of M; otherwise Eckart-Young truncation with measured error.
    A: [H, r], B: [r, H] (CouncilExpert layout)."""
    M = (old_scaling * (A.float() @ B.float()))
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    eff = int((S > 1e-6 * (S[0] if S.numel() and S[0] > 0 else 1.0)).sum())
    k = min(new_rank, S.numel())
    root = S[:k].sqrt()
    A_new = torch.zeros(A.shape[0], new_rank, dtype=torch.float32)
    B_new = torch.zeros(new_rank, B.shape[1], dtype=torch.float32)
    if k:
        A_new[:, :k] = U[:, :k] * root.unsqueeze(0)
        B_new[:k, :] = root.unsqueeze(1) * Vh[:k, :]
    # fold scaling change: new_scaling * A'@B' == approx M
    A_new = A_new / math.sqrt(new_scaling)
    B_new = B_new / math.sqrt(new_scaling)
    err = float((new_scaling * (A_new @ B_new) - M).norm())
    report = {"old_rank": A.shape[1], "new_rank": new_rank,
              "effective_rank": eff, "frobenius_error": err,
              "exact": err <= 1e-6 * max(1.0, float(M.norm())), "m_norm": float(M.norm())}
    return A_new.to(A.dtype), B_new.to(B.dtype), report


def council_lora_params(hidden_dim: int, ranks) -> int:
    """LoRA factor params for a rank list: sum_e 2*H*r_e."""
    return sum(2 * hidden_dim * r for r in ranks)
