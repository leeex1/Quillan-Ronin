#!/usr/bin/env python3
"""P1 direct RL/loss modules (ALL-PAPERS-INTEGRATION-MAP rows 49, 71, 74,
77, 75, 3, 22). Build-tree only; nothing here is wired into oni.py/runner.

Dense-pull binding throughout: all 34 council experts contribute every
token (softmax pull alpha_e > 0 for every e), no top-k, no token skipping,
no critic/value head, no persona embedding/gate.

Row map and declared conventions (adaptations are named, not hidden):

[49] CCRL full form.  Value potential (to MAXIMIZE)
         V_Omega = -lambda_vir * E_alpha[C_VIR]
                   -lambda_ice * E_alpha[E_ICE]
                   + beta * H(alpha),      alpha = softmax(pull_logits)
     over the 34 dense pulls.  The minimization loss is exactly -V_Omega,
     i.e. costs - beta*H(alpha): the +beta*H term lives in the objective so
     gradient descent on the loss *raises* pull entropy (a +beta*H loss
     would collapse the pulls and fight the H >= 0.8*ln34 gate).  C_VIR /
     E_ICE are real caller-supplied nonnegative costs (per-token expected
     costs, or per-expert costs via ccrl_loss_from_expert_costs); no
     agreement-multiply, no value-head-only form.  Entropy is computed from
     log_softmax with no epsilon inside the log, so dH/dz is the analytic
     -alpha * (log alpha + H) (verified in tests, rel. err < 1e-10 in f64).

[71] DAPO (arXiv:2503.14476): per-token ratio r = exp(logp - old_logp),
     asymmetric clip [1-eps_low, 1+eps_high] (defaults 0.2 / 0.28),
     token-mean aggregation (sum over valid tokens / total valid tokens,
     NOT sequence-mean).  No KL term.  Dynamic-sampling group filter
     helper included (drop all-correct / all-wrong groups).

[74] GRPO (DeepSeekMath, arXiv:2402.03300): group-relative advantages
     A_i = (r_i - mean_group) / (std_group + eps) with population std
     (ddof=0, declared); zero-variance groups give A=0, never NaN.
     KL penalty uses Schulman's k3 estimator
         k3 = exp(ref_logp - logp) - (ref_logp - logp) - 1 >= 0,
     unbiased for KL(pi || pi_ref) under samples from pi.  Loss aggregates
     sequence-mean then group-mean (the GRPO form DAPO replaces).

[77] DGPO (arXiv:2605.03327, formula re-verified against paper text
     2026-12-18: Eq.2 Hellinger, Eq.3/§3.3 s = d * H_tilde^kappa with
     H_tilde normalized entropy, Eq.6 unit-mean softmax weights, Eq.7
     symmetric-clip sequence-mean objective): critic-free token credit.
         d_{i,t} = H^2(pi_theta, pi_ref)
                 = 1 - sum_a sqrt(pi_theta(a) * pi_ref(a))   in [0, 1]
         s_{i,t} = d_{i,t} * H_norm(pi_theta)^kappa,
                   H_norm = H(pi_theta) / log|V| in [0, 1]
                   (kappa=0 => s=d, deviation-only ablation)
         w_{i,t} = T_i * softmax_t(s_{i,t} / tau)   (unit-mean over t)
         A_{i,t} = A_i * w_{i,t}
     Credit is conserved: mean_t A_{i,t} = A_i and sum_t A_{i,t} = A_i*T_i,
     exactly the GRPO broadcast total, redistributed.  d/s/w are detached
     coefficients (advantage reallocation, not a differentiable penalty);
     no critic, no KL penalty term.  dgpo_loss is the paper Eq.7 form;
     dgpo_dapo_loss is the plan's production composition (77 credit over
     the 71 DAPO token-mean asymmetric-clip objective, one term).

[75] DeepSeekMoE (arXiv:2401.06066) dense form: fine-grained segmentation
     (each expert FFN split into `segments` narrower SwiGLU sub-experts
     whose outputs sum) + one shared always-on expert, inside dense pull
     (every routed expert weighted by alpha_e > 0; shared coefficient 1,
     never gated).  Parameter-exact vs the 34-expert baseline: the shared
     expert's intermediate width is carved out of the same total width
     budget (sum of routed widths + shared width = 34 * F), so total
     params == 3 * 34 * H * F exactly (gate/up/down, no biases, no router
     params -- pull logits are supplied by the existing council gate).
     Routed widths are as equal as possible (differ by <= 1) when the
     budget does not divide evenly; that is the declared adaptation that
     keeps exact equality for arbitrary F.

[3]  Proxy-KD (arXiv:2401.07013): sample-weighted KL in the paper's
     direction KL(pi_proxy || pi_student) (forward KL, proxy is the
     target distribution, detached), weight
         w(x,y) = sigmoid((log pi_proxy(y|x) - mu) / gamma)
     from proxy log-likelihood statistics, loss = NLL + alpha * E[w * KL].
     No temperature, no invented T^2 factor; alpha is caller-declared.

[22] Synthetic Persona Pretraining reflection helper: pure loss-masking.
     Assistant tokens are masked out of the labels (ignore_index), the
     reflection/non-assistant tokens carry the loss.  No embedding, no
     gate, no parameters at all.

All coefficient inputs (old/ref logp, advantages, rewards, proxy logits,
DGPO credit) are detached inside; gradients flow only through the live
policy/student/pull tensors.  Compute dtype is promoted to at least fp32
and float64 inputs stay float64 (analytic-gradient checks).
"""
import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from quillan_dense_pull import (grad_ratio, grad_ratio_report,
                                suggest_aux_weight, weighted_total)

NUM_EXPERTS = 34

__all__ = [
    "NUM_EXPERTS",
    # grad-ratio / identity / single-count proof helpers
    "grad_ratio", "grad_ratio_report", "suggest_aux_weight", "weighted_total",
    "audit_aux_single_count", "validate_rl_objective_weights",
    # 49 CCRL
    "pull_entropy_from_logits", "expected_expert_cost",
    "ccrl_components", "ccrl_loss", "ccrl_loss_from_expert_costs",
    "ccrl_value_omega", "ccrl_outlier_components", "ccrl_outlier_loss",
    "update_ccrl_baseline_ema", "CCRLCalibrator",
    # 71 DAPO / 74 GRPO shared
    "policy_ratio", "clipped_surrogate",
    "dapo_loss", "dapo_dynamic_sampling_mask", "dapo_filter_groups",
    "group_advantages", "kl_k3_estimator", "grpo_loss",
    # 77 DGPO
    "hellinger2", "dgpo_token_credit", "dgpo_loss", "dgpo_dapo_loss",
    # 75 DeepSeekMoE dense
    "DenseDeepSeekMoE", "deepseek_moe_widths",
    # 3 Proxy-KD
    "proxy_kd_weights", "proxy_kd_components", "proxy_kd_loss",
    # 22 persona reflection mask
    "assistant_token_mask", "reflection_loss_labels", "masked_token_nll",
]


# ------------------------------------------------------------------ utils
def _f(x: torch.Tensor) -> torch.Tensor:
    """Promote to at least fp32; keep fp64 for analytic checks."""
    if x.dtype == torch.float64:
        return x
    return x.float()


def _check_mask(mask: Optional[torch.Tensor], shape) -> torch.Tensor:
    if mask is None:
        return torch.ones(shape, dtype=torch.float32)
    m = mask.float()
    if m.shape != torch.Size(shape):
        raise ValueError(f"mask shape {tuple(m.shape)} != {tuple(shape)}")
    if float(m.detach().sum()) <= 0:
        raise ValueError("mask has no valid tokens")
    return m


def _broadcast_advantages(advantages: torch.Tensor,
                          logp: torch.Tensor) -> torch.Tensor:
    """Advantages [B] -> [B, T]; [B, T] passes through; scalar broadcasts.
    Advantages are coefficients: always detached."""
    adv = _f(advantages).detach()
    if adv.dim() == 0:
        return adv.expand_as(logp)
    if adv.shape == logp.shape:
        return adv
    if adv.dim() == logp.dim() - 1 and adv.shape == logp.shape[:-1]:
        return adv.unsqueeze(-1).expand_as(logp)
    raise ValueError(
        f"advantages shape {tuple(adv.shape)} cannot broadcast to "
        f"logp shape {tuple(logp.shape)} (want [B] or [B, T])")


def _seq_mean(per_token: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """GRPO/DGPO aggregation: token-mean per sequence, mean over sequences
    that have at least one valid token."""
    counts = mask.sum(dim=-1)
    valid = counts > 0
    if not bool(valid.any()):
        raise ValueError("no sequence has a valid token")
    seq = (per_token * mask).sum(dim=-1) / counts.clamp_min(1.0)
    return seq[valid].mean()


# ------------------------------------------- single-count / exclusivity
_ALIAS_GROUPS = [
    {"z_loss", "st_moe_z_loss"},                       # [146] counted once
    {"ccrl_value", "ccrl_loss"},                       # [49] counted once
    {"load_balance", "switch_balance", "cv2_balance", "balance"},
    {"grpo_loss", "dapo_loss"},                        # [74] never summed with [71]
    {"grpo_loss", "dgpo_loss"},                        # [77] replaces, not stacks
]


def audit_aux_single_count(aux) -> None:
    """Fail loud if an aux dict carries two names for one mechanism
    (the CCRL/z-loss double-count bug class). Call in total_aux_loss
    before weighting. [71]+[77] composition is dgpo_dapo_loss, a single
    term -- dapo_loss + dgpo_loss as separate terms is also rejected."""
    keys = set(aux)
    for group in _ALIAS_GROUPS:
        present = keys & group
        if len(present) > 1:
            raise ValueError(
                f"aux double-count: {sorted(present)} are one mechanism; "
                f"keep exactly one")
    if {"dapo_loss", "dgpo_loss"} <= keys:
        raise ValueError("dapo_loss + dgpo_loss stacked; use the single "
                         "dgpo_dapo_loss composition term")


def validate_rl_objective_weights(grpo_weight: float = 0.0,
                                  dapo_weight: float = 0.0,
                                  dgpo_weight: float = 0.0) -> str:
    """Exclusive RL objective owner (plan §B): [74] GRPO base/fallback XOR
    [71] DAPO XOR [77] DGPO (paper form) -- production 71+77 is the
    single dgpo_dapo_loss term, selected as dgpo_weight with the DAPO
    objective inside it, never two weighted terms. Returns owner name."""
    active = [name for name, w in (("grpo", grpo_weight), ("dapo", dapo_weight),
                                   ("dgpo", dgpo_weight)) if w != 0.0]
    if len(active) > 1:
        raise ValueError(f"RL objectives stacked {active}; pick exactly one "
                         f"(71+77 production = dgpo_dapo_loss single term)")
    return active[0] if active else "none"


# ------------------------------------------------------------- [49] CCRL
def pull_entropy_from_logits(pull_logits: torch.Tensor) -> torch.Tensor:
    """Mean per-token H(alpha), alpha = softmax(pull_logits) over last dim.
    No epsilon inside the log: gradient is exactly
    dH/dz_j = -alpha_j * (log alpha_j + H)."""
    log_alpha = F.log_softmax(_f(pull_logits), dim=-1)
    alpha = log_alpha.exp()
    return -(alpha * log_alpha).sum(dim=-1).mean()


def expected_expert_cost(pull_logits: torch.Tensor,
                         per_expert_cost: torch.Tensor) -> torch.Tensor:
    """E_alpha[cost] = sum_e alpha_e * cost_e, mean over tokens.
    per_expert_cost: [..., E] broadcastable to pull_logits shape.
    Differentiable wrt pull_logits (alpha moves off expensive experts)."""
    alpha = F.softmax(_f(pull_logits), dim=-1)
    cost = _f(per_expert_cost).to(alpha.device)
    return (alpha * cost).sum(dim=-1).mean()


def _validate_cost(name: str, cost: torch.Tensor) -> torch.Tensor:
    c = _f(cost)
    if not bool(torch.isfinite(c.detach()).all()):
        raise ValueError(f"{name} contains non-finite values")
    if float(c.detach().min()) < 0.0:
        raise ValueError(f"{name} must be a nonnegative cost, "
                         f"got min {float(c.detach().min())}")
    return c


def ccrl_components(pull_logits: torch.Tensor,
                    c_vir: torch.Tensor,
                    e_ice: torch.Tensor,
                    beta: float = 0.01,
                    lambda_vir: float = 1.0,
                    lambda_ice: float = 1.0,
                    num_experts: int = NUM_EXPERTS) -> Dict[str, torch.Tensor]:
    """CCRL terms. c_vir / e_ice: per-token expected costs broadcastable to
    pull_logits.shape[:-1] (use ccrl_loss_from_expert_costs for per-expert
    costs). Returns scalar tensors: loss (= -V_Omega), value_omega,
    entropy, c_vir, e_ice, beta_entropy.

    Declared limitation: per-token costs are constants wrt pull_logits,
    so the pull gradient here is entropy-only (-beta*dH/dz); the cost
    gradient wrt pulls exists only in ccrl_loss_from_expert_costs
    (E_alpha[cost]). Prefer the per-expert form wherever costs exist."""
    if pull_logits.dim() < 1 or pull_logits.shape[-1] != num_experts:
        raise ValueError(
            f"pull_logits last dim must be {num_experts} dense pulls, "
            f"got shape {tuple(pull_logits.shape)}")
    if beta < 0 or lambda_vir < 0 or lambda_ice < 0:
        raise ValueError("beta/lambda_vir/lambda_ice must be >= 0")
    token_shape = pull_logits.shape[:-1]
    vir = _validate_cost("c_vir", c_vir)
    ice = _validate_cost("e_ice", e_ice)
    try:
        vir = torch.broadcast_to(vir, token_shape)
        ice = torch.broadcast_to(ice, token_shape)
    except RuntimeError as exc:
        raise ValueError(
            f"c_vir/e_ice must broadcast to token shape {tuple(token_shape)}"
        ) from exc
    vir_mean = vir.mean()
    ice_mean = ice.mean()
    entropy = pull_entropy_from_logits(pull_logits)
    value_omega = (-lambda_vir * vir_mean - lambda_ice * ice_mean
                   + beta * entropy)
    return {
        "loss": -value_omega,
        "value_omega": value_omega,
        "entropy": entropy,
        "c_vir": vir_mean,
        "e_ice": ice_mean,
        "beta_entropy": beta * entropy,
    }


def ccrl_loss(pull_logits: torch.Tensor, c_vir: torch.Tensor,
              e_ice: torch.Tensor, **kwargs) -> torch.Tensor:
    """Minimization form: lambda_vir*C_VIR + lambda_ice*E_ICE - beta*H."""
    return ccrl_components(pull_logits, c_vir, e_ice, **kwargs)["loss"]


def ccrl_value_omega(pull_logits: torch.Tensor, c_vir: torch.Tensor,
                     e_ice: torch.Tensor, **kwargs) -> torch.Tensor:
    """Maximization form V_Omega = -costs + beta*H(alpha)."""
    return ccrl_components(pull_logits, c_vir, e_ice, **kwargs)["value_omega"]


def ccrl_loss_from_expert_costs(pull_logits: torch.Tensor,
                                vir_expert_costs: torch.Tensor,
                                ice_expert_costs: torch.Tensor,
                                beta: float = 0.01,
                                lambda_vir: float = 1.0,
                                lambda_ice: float = 1.0,
                                num_experts: int = NUM_EXPERTS,
                                center_costs: bool = False
                                ) -> torch.Tensor:
    """CCRL with per-expert costs [..., 34]: costs enter as E_alpha[cost],
    so the pull gradient itself trades VIR/E_ICE cost against entropy.

    center_costs (2026-12-18 A/B diagnosis): subtract the per-token mean
    cost across experts before E_alpha. Measured per-expert costs are
    near-identical across experts (VIR mean 0.645, spread std 0.0003),
    so the uncentered term is a near-constant offset whose gradient
    pushes every expert state uniformly through the E_ICE heads instead
    of trading pull share between experts. Centering keeps only the
    relative-cost signal; pull gradient is unchanged in form
    (alpha*(cost-E_alpha[cost])) and the loss value drops the offset."""
    if pull_logits.shape[-1] != num_experts:
        raise ValueError(f"pull_logits last dim must be {num_experts}")
    for name, c in (("vir_expert_costs", vir_expert_costs),
                    ("ice_expert_costs", ice_expert_costs)):
        _validate_cost(name, c)
        if c.shape[-1] != num_experts:
            raise ValueError(f"{name} last dim must be {num_experts}, "
                             f"got {tuple(c.shape)}")
    if center_costs:
        vir_expert_costs = vir_expert_costs - vir_expert_costs.mean(
            dim=-1, keepdim=True)
        ice_expert_costs = ice_expert_costs - ice_expert_costs.mean(
            dim=-1, keepdim=True)
    vir = expected_expert_cost(pull_logits, vir_expert_costs)
    ice = expected_expert_cost(pull_logits, ice_expert_costs)
    entropy = pull_entropy_from_logits(pull_logits)
    return lambda_vir * vir + lambda_ice * ice - beta * entropy


def ccrl_outlier_components(pull_logits: torch.Tensor,
                            expert_rewards: torch.Tensor,
                            expert_baselines: torch.Tensor = None,
                            duplicate_scores: torch.Tensor = None,
                            beta: float = 0.0,
                            duplicate_lambda: float = 0.5,
                            negative_tax: float = 2.5,
                            old_pull_logits: torch.Tensor = None,
                            clip_eps: float = 0.2,
                            valid_mask: torch.Tensor = None,
                            num_experts: int = NUM_EXPERTS,
                            batch_id=None,
                            old_pull_batch_id=None
                            ) -> Dict[str, torch.Tensor]:
    """CCRL outlier term (JD Dec 25 2026): Council-Calibrated RL.

    Rewards the deep/non-generic right answer, taxes duplicate-generic.
    expert_rewards [..., E]: per-expert marginal contribution (detached
    by caller; reward is a coefficient, not a differentiable path, so
    gradient routes to pull_logits/routing only -- never distorts
    expert states, the Dec 18 failure). expert_baselines [E]: each
    expert's calibrated usual reward (EMA); advantage A = reward -
    baseline, so an expert is judged against itself, not the council
    mean alone. duplicate_scores [..., E] in [0,1]: generic-duplicate
    degree, taxed via +duplicate_lambda * E_alpha[duplicate].

    Asymmetric negative tax (JD Dec 25 2026): calibrated advantage
    below zero (expert worse than its own usual -- the wrong/negative
    answer) is multiplied by negative_tax (declared default 2.5x)
    BEFORE centering: A_asym = A if A >= 0 else negative_tax * A.
    Wrong experts are therefore pushed out of the pull ~2.5x harder
    than an equally-sized unique-correct advantage pulls an expert
    in, forcing the council to prove a negative answer is wrong
    rather than merely preferring the deep one. negative_tax=1.0 is
    the symmetric A/B arm.

    GRPO framework (JD Dec 25 2026: CCRL uses GRPO group-relative):
    the GROUP is the 34-expert council. Advantage is group-relative
    standardized over the council, A = (A_asym - mean_group) /
    std_group (GRPO form, no critic; per-expert EMA baseline is the
    calibration before grouping). Policy is the pull distribution;
    surrogate is GRPO clipped ratio vs old pull policy, dense form
    (all 34 experts are the group, dense-pull canon):
      loss_grpo = -sum_e alpha_old_e * min(ratio_e*A_e,
                                           clip(ratio_e,1+-eps)*A_e)
    old_pull_logits None -> old = current detached (ratio 1,
    on-policy first step, declared). Old-pull snapshot semantics:
    the snapshot must belong to THIS batch (same tokens, earlier
    optimizer epoch). Passing the previous batch's pull silently
    ratios two different token sets -- pass batch_id +
    old_pull_batch_id and a mismatch fails loud; CCRLCalibrator
    enforces per-batch identity automatically.
    loss = loss_grpo + duplicate_lambda*E_alpha[dup] - beta*H(alpha)
    Descent on loss raises pull on experts whose calibrated advantage
    beats the pull-weighted mean and lowers pull on duplicate-generic
    experts. beta>0 is entropy injection (edge-case exploration);
    caller passes beta=0 when entropy already counted elsewhere.

    Magnitude: advantages are group-standardized, so loss_grpo is
    reward-scale invariant and O(1) (|loss_grpo| <= max|A| ~ sqrt(E)
    worst case, ~1 typical); duplicate term in [0, duplicate_lambda].
    At the declared lambda=1.0 / duplicate_lambda=0.5 /
    negative_tax=2.5 the total stays O(1) before any outer aux
    weight -- telemetry exposes loss_grpo / duplicate_term /
    entropy_term separately so the effective weight is auditable.
    expert_baselines must be the EMA BEFORE this batch is folded in
    (advantage vs prior usual); CCRLCalibrator guarantees the order.
    """
    if old_pull_logits is not None and batch_id is not None \
            and old_pull_batch_id is not None \
            and batch_id != old_pull_batch_id:
        raise ValueError(
            f"old_pull snapshot belongs to batch {old_pull_batch_id!r}, "
            f"current batch is {batch_id!r}: stale previous-batch pull "
            "must not ratio against this batch")
    if pull_logits.shape[-1] != num_experts:
        raise ValueError(f"pull_logits last dim must be {num_experts}")
    if expert_rewards.shape != pull_logits.shape:
        raise ValueError("expert_rewards must match pull_logits shape "
                         f"{tuple(pull_logits.shape)}, got "
                         f"{tuple(expert_rewards.shape)}")
    if beta < 0 or duplicate_lambda < 0:
        raise ValueError("beta/duplicate_lambda must be >= 0")
    if negative_tax < 1.0:
        raise ValueError("negative_tax must be >= 1.0 (1.0 = symmetric)")
    alpha = F.softmax(_f(pull_logits), dim=-1)
    raw_reward = _f(expert_rewards).detach().to(alpha.device)
    reward = raw_reward
    baseline_mean = torch.zeros((), device=alpha.device)
    if expert_baselines is not None:
        base = _f(expert_baselines).detach().to(alpha.device)
        if base.shape != (num_experts,):
            raise ValueError(f"expert_baselines must be [{num_experts}]")
        baseline_mean = base.mean()
        reward = reward - base
    # Asymmetric tax on the negative side only, applied to the
    # calibrated advantage before centering (centering after keeps
    # the routing gradient zero-sum across the council).
    adv_raw = torch.where(reward >= 0, reward, negative_tax * reward)
    # GRPO group-relative: standardize over the council group.
    # Zero/near-zero variance group -> advantage exactly 0 (never
    # amplify numerical noise to unit spread; same convention as
    # group_advantages).
    adv_std = adv_raw.std(dim=-1, keepdim=True)  # sample std, as before
    adv = torch.where(
        adv_std > 1e-8,
        (adv_raw - adv_raw.mean(dim=-1, keepdim=True))
        / adv_std.clamp_min(1e-8),
        torch.zeros_like(adv_raw))
    if duplicate_scores is None:
        dup = torch.zeros_like(alpha)
    else:
        if duplicate_scores.shape != pull_logits.shape:
            raise ValueError("duplicate_scores must match pull_logits shape")
        dup = _f(duplicate_scores).detach().to(alpha.device).clamp(0.0, 1.0)
    if old_pull_logits is None:
        alpha_old = alpha.detach()
        old_pull_source = 0.0  # 0 = self (first pass on this batch)
    else:
        if old_pull_logits.shape != pull_logits.shape:
            raise ValueError("old_pull_logits must match pull_logits shape")
        alpha_old = F.softmax(_f(old_pull_logits).detach(), dim=-1)
        old_pull_source = 1.0  # 1 = same-batch snapshot
    ratio = alpha / alpha_old.clamp_min(1e-12)
    surr = torch.minimum(
        ratio * adv,
        ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv)
    grpo_per_token = -(alpha_old * surr).sum(dim=-1)
    dup_per_token = duplicate_lambda * (alpha * dup).sum(dim=-1)
    per_token = grpo_per_token + dup_per_token
    clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean()
    if valid_mask is not None:
        mask = valid_mask.to(alpha.device).reshape(per_token.shape).float()
        denom = mask.sum().clamp(min=1.0)
        loss = (per_token * mask).sum() / denom
        loss_grpo = (grpo_per_token * mask).sum() / denom
        duplicate_term = (dup_per_token * mask).sum() / denom
        mean_adv = (adv * mask.unsqueeze(-1)).sum() / (denom * num_experts)
        mean_dup = ((alpha * dup).sum(dim=-1) * mask).sum() / denom
        mean_raw_reward = (raw_reward * mask.unsqueeze(-1)).sum() \
            / (denom * num_experts)
        mean_calibrated = (reward * mask.unsqueeze(-1)).sum() \
            / (denom * num_experts)
    else:
        loss = per_token.mean()
        loss_grpo = grpo_per_token.mean()
        duplicate_term = dup_per_token.mean()
        mean_adv = adv.mean()
        mean_dup = (alpha * dup).sum(dim=-1).mean()
        mean_raw_reward = raw_reward.mean()
        mean_calibrated = reward.mean()
    entropy = pull_entropy_from_logits(pull_logits)
    entropy_term = -beta * entropy
    loss = loss + entropy_term
    return {"loss": loss, "entropy": entropy, "mean_advantage": mean_adv,
            "expected_duplicate": mean_dup,
            "negative_tax": torch.tensor(float(negative_tax)),
            "mean_negative_advantage": torch.clamp(reward, max=0.0).mean(),
            "advantage_spread": adv.std(dim=-1).mean(),
            "grpo_ratio_mean": ratio.detach().mean(),
            "grpo_clip_frac": clip_frac.detach(),
            # component telemetry: loss == loss_grpo + duplicate_term
            # + entropy_term exactly; audit effective weight from these
            "loss_grpo": loss_grpo,
            "duplicate_term": duplicate_term,
            "entropy_term": entropy_term,
            "duplicate_lambda": torch.tensor(float(duplicate_lambda)),
            "mean_raw_reward": mean_raw_reward.detach(),
            "mean_calibrated_advantage": mean_calibrated.detach(),
            "baseline_mean": baseline_mean.detach(),
            "old_pull_source": torch.tensor(old_pull_source)}


def ccrl_outlier_loss(pull_logits: torch.Tensor,
                      expert_rewards: torch.Tensor, **kwargs) -> torch.Tensor:
    return ccrl_outlier_components(pull_logits, expert_rewards,
                                   **kwargs)["loss"]


def update_ccrl_baseline_ema(baseline: torch.Tensor, steps: int,
                             mean_rewards: torch.Tensor,
                             momentum: float = 0.99
                             ) -> Tuple[torch.Tensor, int]:
    """Pure EMA step for per-expert baselines. Call ONLY after the
    current batch's advantage has been computed against the prior
    baseline. First update initializes to the batch mean (that is
    correct post-advantage; initializing before advantage would zero
    the first batch's calibrated signal)."""
    if not 0.0 <= momentum < 1.0:
        raise ValueError("momentum must be in [0, 1)")
    r = _f(mean_rewards).detach()
    if r.shape != baseline.shape:
        raise ValueError(f"mean_rewards shape {tuple(r.shape)} != "
                         f"baseline shape {tuple(baseline.shape)}")
    if steps == 0:
        return r.clone(), 1
    return momentum * _f(baseline).detach() + (1.0 - momentum) * r, \
        steps + 1


class CCRLCalibrator(nn.Module):
    """Stateful CCRL outlier driver enforcing the two orderings the
    raw function cannot:

    1. EMA-after-advantage: components() computes advantage against
       the baseline snapshot from BEFORE this batch, then (training
       only) folds this batch's mean reward into the EMA. The old
       wiring updated the EMA first, so advantage was measured
       against a baseline already containing the current batch
       (first step: baseline == current mean, signal ~zero).
    2. Per-batch old-pull identity: the GRPO old-policy snapshot is
       keyed by batch_id. Same batch_id (later epoch on same tokens)
       reuses the snapshot so ratio moves with the policy; a new
       batch_id resets old = current (ratio 1, declared first pass).
       A previous batch's pull is never silently ratioed against a
       different token set. Same batch_id with a different shape is
       an identity collision and fails loud.

    batch_id: any hashable caller identity for the token batch
    (step+microbatch index, token hash, ...). Required -- identity
    must be explicit, not inferred from shape.
    Buffers: expert_baseline [E], expert_baseline_steps [] (checkpoint
    compatible names with CCRLFramework). Old-pull snapshot is
    transient state, deliberately not a buffer."""

    def __init__(self, num_experts: int = NUM_EXPERTS,
                 momentum: float = 0.99):
        super().__init__()
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        self.num_experts = num_experts
        self.momentum = float(momentum)
        self.register_buffer("expert_baseline", torch.zeros(num_experts))
        self.register_buffer("expert_baseline_steps",
                             torch.zeros((), dtype=torch.long))
        self._old_pull_logits: Optional[torch.Tensor] = None
        self._old_pull_batch_id = None

    def reset_old_pull(self) -> None:
        self._old_pull_logits = None
        self._old_pull_batch_id = None

    def components(self, pull_logits: torch.Tensor,
                   expert_rewards: torch.Tensor, *,
                   batch_id,
                   duplicate_scores: torch.Tensor = None,
                   valid_mask: torch.Tensor = None,
                   update_baseline: Optional[bool] = None,
                   **kwargs) -> Dict[str, torch.Tensor]:
        """ccrl_outlier_components with correct EMA/old-pull ordering.
        update_baseline defaults to self.training. Extra kwargs pass
        through (beta, duplicate_lambda, negative_tax, clip_eps)."""
        if batch_id is None:
            raise ValueError("batch_id is required (per-batch old-pull "
                             "identity must be explicit)")
        same_batch = (self._old_pull_logits is not None
                      and self._old_pull_batch_id == batch_id)
        if same_batch and \
                self._old_pull_logits.shape != pull_logits.shape:
            raise ValueError(
                f"batch_id {batch_id!r} reused with different pull "
                f"shape {tuple(pull_logits.shape)} vs snapshot "
                f"{tuple(self._old_pull_logits.shape)}")
        old_pull = self._old_pull_logits if same_batch else None
        # Advantage vs baseline BEFORE this batch (snapshot clone so
        # the post-step EMA update cannot leak into this loss).
        baseline_before = self.expert_baseline.detach().clone()
        steps_before = int(self.expert_baseline_steps)
        out = ccrl_outlier_components(
            pull_logits, expert_rewards,
            expert_baselines=baseline_before,
            duplicate_scores=duplicate_scores,
            old_pull_logits=old_pull,
            valid_mask=valid_mask,
            num_experts=self.num_experts,
            batch_id=batch_id,
            old_pull_batch_id=batch_id if same_batch else None,
            **kwargs)
        if not same_batch:
            # first pass on this batch: snapshot current pull as the
            # old policy for later epochs on the SAME tokens
            self._old_pull_logits = pull_logits.detach().clone()
            self._old_pull_batch_id = batch_id
        do_update = self.training if update_baseline is None \
            else bool(update_baseline)
        if do_update:
            with torch.no_grad():
                if valid_mask is not None:
                    mask = valid_mask.reshape(
                        expert_rewards.shape[:-1]).float()
                    denom = mask.sum().clamp(min=1.0)
                    mean_r = (_f(expert_rewards).detach()
                              * mask.unsqueeze(-1)).sum(
                                  dim=tuple(range(
                                      expert_rewards.dim() - 1))) / denom
                else:
                    mean_r = _f(expert_rewards).detach().reshape(
                        -1, self.num_experts).mean(dim=0)
                new_base, new_steps = update_ccrl_baseline_ema(
                    self.expert_baseline, steps_before,
                    mean_r.to(self.expert_baseline.device),
                    momentum=self.momentum)
                self.expert_baseline.copy_(new_base)
                self.expert_baseline_steps.fill_(new_steps)
        out["baseline_steps_before"] = torch.tensor(float(steps_before))
        out["baseline_updated"] = torch.tensor(1.0 if do_update else 0.0)
        out["baseline_mean_after"] = \
            self.expert_baseline.detach().mean().clone()
        return out

    def loss(self, pull_logits: torch.Tensor,
             expert_rewards: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.components(pull_logits, expert_rewards,
                               **kwargs)["loss"]


# ------------------------------------------- [71] DAPO / [74] GRPO core
def policy_ratio(logp: torch.Tensor, old_logp: torch.Tensor) -> torch.Tensor:
    """Per-token ratio exp(logp - old_logp); old policy is a detached
    snapshot. Ratio is 1 only if the policy truly has not moved."""
    return torch.exp(_f(logp) - _f(old_logp).detach())


def clipped_surrogate(logp: torch.Tensor, old_logp: torch.Tensor,
                      advantages: torch.Tensor,
                      eps_low: float, eps_high: float) -> torch.Tensor:
    """Per-token min(r*A, clip(r, 1-eps_low, 1+eps_high)*A), shape = logp."""
    if not (0.0 <= eps_low < 1.0) or eps_high < 0.0:
        raise ValueError(f"need 0<=eps_low<1 and eps_high>=0, "
                         f"got {eps_low}/{eps_high}")
    ratio = policy_ratio(logp, old_logp)
    adv = _broadcast_advantages(advantages, ratio)
    clipped = ratio.clamp(1.0 - eps_low, 1.0 + eps_high)
    return torch.minimum(ratio * adv, clipped * adv)


def dapo_loss(logp: torch.Tensor, old_logp: torch.Tensor,
              advantages: torch.Tensor,
              mask: Optional[torch.Tensor] = None,
              eps_low: float = 0.2, eps_high: float = 0.28) -> torch.Tensor:
    """DAPO loss: asymmetric per-token clip, token-mean over ALL valid
    tokens in the batch (long responses contribute proportionally more).
    logp/old_logp [B, T], advantages [B] or [B, T]. No KL term."""
    if logp.dim() != 2:
        raise ValueError(f"logp must be [B, T], got {tuple(logp.shape)}")
    m = _check_mask(mask, logp.shape).to(logp.device)
    surr = clipped_surrogate(logp, old_logp, advantages, eps_low, eps_high)
    return -(surr * m).sum() / m.sum()


def dapo_dynamic_sampling_mask(group_rewards: torch.Tensor) -> torch.Tensor:
    """Dynamic sampling filter: keep groups [G, n] that are neither
    all-correct nor all-wrong (zero reward variance => no signal).
    Returns bool [G]."""
    r = _f(group_rewards)
    if r.dim() != 2:
        raise ValueError(f"group_rewards must be [G, n], got {tuple(r.shape)}")
    return r.std(dim=-1, unbiased=False) > 0


def dapo_filter_groups(group_rewards: torch.Tensor):
    """Dynamic sampling applied: returns (kept_rewards [G', n], keep_mask).
    All-correct/all-wrong groups (zero variance, advantage identically 0)
    are dropped, not averaged in. Fails loud if every group is dropped
    (an all-inert RL batch must never silently train)."""
    keep = dapo_dynamic_sampling_mask(group_rewards)
    if not bool(keep.any()):
        raise ValueError("dynamic sampling dropped every group "
                         "(all zero-variance); no RL signal in batch")
    return _f(group_rewards)[keep], keep


def group_advantages(rewards: torch.Tensor,
                     group_ids: Optional[torch.Tensor] = None,
                     eps: float = 1e-8,
                     normalize_std: bool = True) -> torch.Tensor:
    """GRPO group-relative advantages.

    rewards [G, n] (groups x samples) or flat [N] with group_ids [N].
    A = (r - group_mean) / (group_population_std + eps); zero-variance
    groups yield exactly 0. Detached coefficient output."""
    r = _f(rewards).detach()
    if group_ids is None:
        if r.dim() != 2:
            raise ValueError("rewards must be [G, n] or flat with group_ids")
        mean = r.mean(dim=-1, keepdim=True)
        if not normalize_std:
            return r - mean
        std = r.std(dim=-1, unbiased=False, keepdim=True)
        return torch.where(std > 0, (r - mean) / (std + eps),
                           torch.zeros_like(r))
    if r.dim() != 1 or group_ids.shape != r.shape:
        raise ValueError("flat rewards [N] need group_ids [N]")
    out = torch.zeros_like(r)
    for g in torch.unique(group_ids):
        idx = group_ids == g
        rg = r[idx]
        if not normalize_std:
            out[idx] = rg - rg.mean()
        else:
            std = rg.std(unbiased=False)
            out[idx] = ((rg - rg.mean()) / (std + eps)
                        if float(std) > 0 else torch.zeros_like(rg))
    return out


def kl_k3_estimator(logp: torch.Tensor,
                    ref_logp: torch.Tensor) -> torch.Tensor:
    """Schulman k3 estimator of KL(pi || pi_ref) from samples of pi:
    k3 = r - log r - 1 with r = pi_ref/pi = exp(ref_logp - logp).
    Per-sample >= 0, expectation exactly KL(pi || pi_ref) (unbiased),
    zero iff logp == ref_logp. Gradient flows through logp; ref detached."""
    log_r = _f(ref_logp).detach() - _f(logp)
    return torch.exp(log_r) - log_r - 1.0


def grpo_loss(logp: torch.Tensor, old_logp: torch.Tensor,
              advantages: torch.Tensor,
              ref_logp: Optional[torch.Tensor] = None,
              beta_kl: float = 0.0,
              clip_eps: float = 0.2,
              mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """GRPO loss: symmetric-clip surrogate + beta_kl * k3 KL estimate,
    sequence-mean then group-mean aggregation. beta_kl > 0 requires
    ref_logp (a real reference snapshot, not logp.detach())."""
    if logp.dim() != 2:
        raise ValueError(f"logp must be [B, T], got {tuple(logp.shape)}")
    if beta_kl < 0:
        raise ValueError("beta_kl must be >= 0")
    if beta_kl > 0 and ref_logp is None:
        raise ValueError("beta_kl > 0 requires ref_logp")
    m = _check_mask(mask, logp.shape).to(logp.device)
    surr = clipped_surrogate(logp, old_logp, advantages, clip_eps, clip_eps)
    per_token = -surr
    if beta_kl > 0:
        per_token = per_token + beta_kl * kl_k3_estimator(logp, ref_logp)
    return _seq_mean(per_token, m)


# ------------------------------------------------------------- [77] DGPO
def hellinger2(policy_logits: torch.Tensor,
               ref_logits: torch.Tensor) -> torch.Tensor:
    """Squared Hellinger distance d = 1 - sum_a sqrt(p_a q_a) in [0, 1],
    over the last (vocab) dim. Computed in log space for stability."""
    log_p = F.log_softmax(_f(policy_logits), dim=-1)
    log_q = F.log_softmax(_f(ref_logits).detach(), dim=-1)
    bc = torch.exp(0.5 * (log_p + log_q)).sum(dim=-1)  # Bhattacharyya coeff
    return (1.0 - bc).clamp(0.0, 1.0)


def dgpo_token_credit(policy_logits: torch.Tensor,
                      ref_logits: torch.Tensor,
                      advantages: torch.Tensor,
                      mask: Optional[torch.Tensor] = None,
                      kappa: float = 1.0,
                      tau: float = 1.0) -> Dict[str, torch.Tensor]:
    """Critic-free token credit. policy/ref logits [B, T, V], advantages
    [B]. Returns detached dict: token_advantages [B, T], d [B, T] in
    [0, 1], s, w (unit-mean over valid t per sequence), entropy_norm.
    Conservation: sum_t token_advantages[i] == advantages[i] * T_i."""
    if policy_logits.dim() != 3 or policy_logits.shape != ref_logits.shape:
        raise ValueError("policy_logits/ref_logits must both be [B, T, V]")
    if kappa < 0 or tau <= 0:
        raise ValueError("need kappa >= 0 and tau > 0")
    B, T, V = policy_logits.shape
    m = _check_mask(mask, (B, T)).to(policy_logits.device)
    adv = _f(advantages).detach().reshape(-1)
    if adv.shape != (B,):
        raise ValueError(f"advantages must be [B]={B}, got {tuple(adv.shape)}")
    with torch.no_grad():
        d = hellinger2(policy_logits, ref_logits)
        log_p = F.log_softmax(_f(policy_logits), dim=-1)
        entropy = -(log_p.exp() * log_p).sum(dim=-1)
        entropy_norm = (entropy / math.log(V)).clamp(0.0, 1.0) if V > 1 \
            else torch.zeros_like(entropy)
        s = d * entropy_norm.pow(kappa)
        # masked softmax over t; invalid tokens get w=0 exactly
        s_masked = s / tau + (1.0 - m) * (-1e30)
        share = F.softmax(s_masked, dim=-1) * m
        share = share / share.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        lengths = m.sum(dim=-1, keepdim=True)
        w = share * lengths
        token_advantages = adv.unsqueeze(-1) * w
    return {"token_advantages": token_advantages, "d": d * m, "s": s * m,
            "w": w, "entropy_norm": entropy_norm * m}


def dgpo_loss(logp: torch.Tensor, old_logp: torch.Tensor,
              policy_logits: torch.Tensor, ref_logits: torch.Tensor,
              advantages: torch.Tensor,
              mask: Optional[torch.Tensor] = None,
              kappa: float = 1.0, tau: float = 1.0,
              clip_eps: float = 0.2) -> torch.Tensor:
    """DGPO clipped surrogate on redistributed token advantages.
    No critic, no KL penalty (deviation enters via credit only).
    Sequence-mean/group-mean aggregation, as in the paper objective."""
    credit = dgpo_token_credit(policy_logits, ref_logits, advantages,
                               mask=mask, kappa=kappa, tau=tau)
    if logp.shape != credit["token_advantages"].shape:
        raise ValueError("logp must be [B, T] matching policy_logits [B, T, V]")
    m = _check_mask(mask, logp.shape).to(logp.device)
    surr = clipped_surrogate(logp, old_logp, credit["token_advantages"],
                             clip_eps, clip_eps)
    return _seq_mean(-surr, m)


def dgpo_dapo_loss(logp: torch.Tensor, old_logp: torch.Tensor,
                   policy_logits: torch.Tensor, ref_logits: torch.Tensor,
                   advantages: torch.Tensor,
                   mask: Optional[torch.Tensor] = None,
                   kappa: float = 1.0, tau: float = 1.0,
                   eps_low: float = 0.2, eps_high: float = 0.28
                   ) -> torch.Tensor:
    """Plan production composition: [77] DGPO conserved token credit over
    the [71] DAPO objective (asymmetric clip, token-mean). ONE term --
    never add dapo_loss + dgpo_loss separately. Uniform credit
    (policy == ref, or tau -> inf) reduces exactly to dapo_loss."""
    credit = dgpo_token_credit(policy_logits, ref_logits, advantages,
                               mask=mask, kappa=kappa, tau=tau)
    if logp.shape != credit["token_advantages"].shape:
        raise ValueError("logp must be [B, T] matching policy_logits [B, T, V]")
    return dapo_loss(logp, old_logp, credit["token_advantages"],
                     mask=mask, eps_low=eps_low, eps_high=eps_high)


# -------------------------------------------------- [75] DeepSeekMoE dense
def _split_width(width: int, parts: int):
    """Split width into `parts` positive widths differing by <= 1."""
    if width < parts:
        raise ValueError(f"width {width} too small for {parts} segments")
    base, rem = divmod(width, parts)
    return [base + 1] * rem + [base] * (parts - rem)


def deepseek_moe_widths(intermediate_dim: int,
                        num_experts: int = NUM_EXPERTS,
                        shared_intermediate_dim: Optional[int] = None):
    """(routed_widths [E], shared_width) with sum(routed) + shared ==
    num_experts * intermediate_dim exactly. Shared width defaults to one
    full expert width F, carved from the routed budget."""
    F_dim = int(intermediate_dim)
    shared = F_dim if shared_intermediate_dim is None \
        else int(shared_intermediate_dim)
    routed_total = num_experts * F_dim - shared
    if shared < 1 or routed_total < num_experts:
        raise ValueError(
            f"shared width {shared} leaves routed budget {routed_total} "
            f"for {num_experts} experts (budget {num_experts * F_dim})")
    base, rem = divmod(routed_total, num_experts)
    routed = [base + 1] * rem + [base] * (num_experts - rem)
    return routed, shared


class _SegmentedSwiGLU(nn.Module):
    """One expert FFN of intermediate `width`, split into `segments`
    narrower SwiGLU sub-experts; output = sum over segments. Segment
    weights concatenated along the intermediate dim are exactly a full
    width-`width` SwiGLU (segmentation is a repartition, not extra params).
    No biases (biases would break exact param equality under splitting)."""

    def __init__(self, hidden_dim: int, width: int, segments: int):
        super().__init__()
        self.width = width
        self.segment_widths = _split_width(width, segments)
        self.gate = nn.ModuleList(
            nn.Linear(hidden_dim, w, bias=False)
            for w in self.segment_widths)
        self.up = nn.ModuleList(
            nn.Linear(hidden_dim, w, bias=False)
            for w in self.segment_widths)
        self.down = nn.ModuleList(
            nn.Linear(w, hidden_dim, bias=False)
            for w in self.segment_widths)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = None
        for g, u, d in zip(self.gate, self.up, self.down):
            seg = d(F.silu(g(x)) * u(x))
            out = seg if out is None else out + seg
        return out


class DenseDeepSeekMoE(nn.Module):
    """DeepSeekMoE dense-pull form: fine-grained segmented routed experts
    (all num_experts, every token, alpha_e = softmax(pull_logits)_e > 0)
    + one shared always-on segmented expert (coefficient 1, ungated).

    Params exactly equal the num_experts-expert SwiGLU baseline
    3 * E * H * F: shared width is carved from the routed width budget
    (see deepseek_moe_widths). Pull logits come from the existing council
    gate -- this module adds no router parameters.
    """

    def __init__(self, hidden_dim: int, intermediate_dim: int,
                 num_experts: int = NUM_EXPERTS, segments: int = 2,
                 shared_intermediate_dim: Optional[int] = None):
        super().__init__()
        if segments < 1:
            raise ValueError("segments must be >= 1")
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.num_experts = num_experts
        self.segments = segments
        routed_widths, shared_width = deepseek_moe_widths(
            intermediate_dim, num_experts, shared_intermediate_dim)
        self.routed_widths = routed_widths
        self.shared_width = shared_width
        self.routed = nn.ModuleList(
            _SegmentedSwiGLU(hidden_dim, w, segments) for w in routed_widths)
        self.shared = _SegmentedSwiGLU(hidden_dim, shared_width, segments)

    def baseline_parameter_count(self) -> int:
        """Params of E unsegmented SwiGLU experts, width F, no biases."""
        return 3 * self.num_experts * self.hidden_dim * self.intermediate_dim

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def shared_output(self, x: torch.Tensor) -> torch.Tensor:
        """Always-on shared expert output (coefficient exactly 1)."""
        return self.shared(x)

    def routed_output(self, x: torch.Tensor,
                      pull_logits: torch.Tensor) -> torch.Tensor:
        """Dense pull: sum_e alpha_e * expert_e(x), alpha = softmax over
        all E experts -- every expert contributes, none is skipped."""
        if pull_logits.shape != x.shape[:-1] + (self.num_experts,):
            raise ValueError(
                f"pull_logits shape {tuple(pull_logits.shape)} != "
                f"{tuple(x.shape[:-1] + (self.num_experts,))}")
        alpha = F.softmax(_f(pull_logits), dim=-1).to(x.dtype)
        stacked = torch.stack([expert(x) for expert in self.routed], dim=-2)
        return (alpha.unsqueeze(-1) * stacked).sum(dim=-2)

    def forward(self, x: torch.Tensor,
                pull_logits: torch.Tensor) -> torch.Tensor:
        return self.shared_output(x) + self.routed_output(x, pull_logits)


# ---------------------------------------------------------- [3] Proxy-KD
def proxy_kd_weights(proxy_loglik: torch.Tensor,
                     mu: Optional[float] = None,
                     gamma: Optional[float] = None) -> torch.Tensor:
    """w(x,y) = sigmoid((log pi_proxy(y|x) - mu) / gamma), detached.
    mu/gamma default to the batch mean / population std of proxy_loglik
    (dataset statistics in the paper; pass them explicitly for that).
    Degenerate gamma (single sample / zero variance) gives w = 0.5."""
    ll = _f(proxy_loglik).detach().reshape(-1)
    mu_t = ll.mean() if mu is None else torch.as_tensor(
        float(mu), dtype=ll.dtype, device=ll.device)
    if gamma is None:
        gamma_t = ll.std(unbiased=False) if ll.numel() > 1 \
            else torch.zeros((), dtype=ll.dtype, device=ll.device)
    else:
        gamma_t = torch.as_tensor(float(gamma), dtype=ll.dtype,
                                  device=ll.device)
    if float(gamma_t) <= 0:
        return torch.full_like(ll, 0.5)
    return torch.sigmoid((ll - mu_t) / gamma_t)


def proxy_kd_components(student_logits: torch.Tensor,
                        proxy_logits: torch.Tensor,
                        proxy_loglik: torch.Tensor,
                        alpha: float = 1.0,
                        targets: Optional[torch.Tensor] = None,
                        mask: Optional[torch.Tensor] = None,
                        mu: Optional[float] = None,
                        gamma: Optional[float] = None
                        ) -> Dict[str, torch.Tensor]:
    """Proxy-KD student objective components.

    student/proxy logits [B, T, V] or [B, V]; proxy_loglik [B] is
    log pi_proxy(y|x) for the teacher output y. KL direction is
    KL(pi_proxy || pi_student); proxy is detached (frozen target).
    Per-sample KL = mean over valid tokens; weighted KL = mean over
    samples of w_i * KL_i (paper Eq. 10 expectation, not sum-w norm).
    loss = NLL(targets) + alpha * weighted_KL; NLL term is 0 without
    targets. No temperature / T^2 anywhere."""
    if student_logits.shape != proxy_logits.shape or \
            student_logits.dim() not in (2, 3):
        raise ValueError("student/proxy logits must match, [B, V] or [B, T, V]")
    if alpha < 0:
        raise ValueError("alpha must be >= 0")
    B = student_logits.shape[0]
    log_p_proxy = F.log_softmax(_f(proxy_logits).detach(), dim=-1)
    p_proxy = log_p_proxy.exp()
    log_p_student = F.log_softmax(_f(student_logits), dim=-1)
    kl_token = (p_proxy * (log_p_proxy - log_p_student)).sum(dim=-1)
    if student_logits.dim() == 3:
        m = _check_mask(mask, kl_token.shape).to(kl_token.device)
        kl_sample = (kl_token * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)
    else:
        if mask is not None:
            raise ValueError("mask only applies to [B, T, V] logits")
        m = None
        kl_sample = kl_token
    weights = proxy_kd_weights(proxy_loglik, mu=mu, gamma=gamma)
    if weights.shape != (B,):
        raise ValueError(f"proxy_loglik must be [B]={B}")
    weighted_kl = (weights.to(kl_sample.device) * kl_sample).mean()
    nll = torch.zeros((), dtype=kl_sample.dtype, device=kl_sample.device)
    if targets is not None:
        if student_logits.dim() == 3:
            if targets.shape != kl_token.shape:
                raise ValueError("targets must be [B, T] for [B, T, V] logits")
            nll_token = F.cross_entropy(
                _f(student_logits).reshape(-1, student_logits.shape[-1]),
                targets.reshape(-1), reduction="none").reshape(kl_token.shape)
            nll = (nll_token * m).sum() / m.sum()
        else:
            if targets.shape != (B,):
                raise ValueError("targets must be [B] for [B, V] logits")
            nll = F.cross_entropy(_f(student_logits), targets)
    # alpha == 0 is EXACT hard-NLL/CE identity (no 0*KL graph, so a
    # degenerate KL cannot contaminate value or gradient).
    loss = nll if alpha == 0.0 else nll + alpha * weighted_kl
    return {"loss": loss, "nll": nll,
            "weighted_kl": weighted_kl, "kl_per_sample": kl_sample,
            "weights": weights}


def proxy_kd_loss(student_logits: torch.Tensor,
                  proxy_logits: torch.Tensor,
                  proxy_loglik: torch.Tensor, **kwargs) -> torch.Tensor:
    return proxy_kd_components(student_logits, proxy_logits,
                               proxy_loglik, **kwargs)["loss"]


# --------------------------------------------- [22] persona reflection
def assistant_token_mask(role_ids: torch.Tensor,
                         assistant_role_id: int) -> torch.Tensor:
    """Bool mask, True exactly at assistant-role tokens."""
    return role_ids == assistant_role_id


def reflection_loss_labels(
        input_ids: torch.Tensor,
        assistant_mask: Optional[torch.Tensor] = None,
        *,
        assistant_spans: Optional[Sequence[Sequence[Tuple[int, int]]]] = None,
        role_ids: Optional[torch.Tensor] = None,
        assistant_role_id: Optional[int] = None,
        attention_mask: Optional[torch.Tensor] = None,
        ignore_index: int = -100) -> torch.Tensor:
    """Labels for reflection training: assistant tokens (and padding) are
    set to ignore_index so they carry no loss; reflection / non-assistant
    tokens keep their token id. Pure masking -- no embedding, no gate,
    no parameters. Assistant tokens may be specified by boolean mask,
    per-row (start, end) spans (end-exclusive), and/or role ids; sources
    union. At least one source is required (fail loud, never guess)."""
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids must be [B, T], got {tuple(input_ids.shape)}")
    B, T = input_ids.shape
    mask = torch.zeros(B, T, dtype=torch.bool, device=input_ids.device)
    sources = 0
    if assistant_mask is not None:
        if assistant_mask.shape != input_ids.shape:
            raise ValueError("assistant_mask shape must match input_ids")
        mask |= assistant_mask.bool().to(input_ids.device)
        sources += 1
    if assistant_spans is not None:
        if len(assistant_spans) != B:
            raise ValueError("assistant_spans must have one entry per row")
        for b, spans in enumerate(assistant_spans):
            for start, end in spans:
                if not (0 <= start < end <= T):
                    raise ValueError(
                        f"span ({start}, {end}) out of bounds for T={T}")
                mask[b, start:end] = True
        sources += 1
    if role_ids is not None:
        if assistant_role_id is None:
            raise ValueError("role_ids requires assistant_role_id")
        if role_ids.shape != input_ids.shape:
            raise ValueError("role_ids shape must match input_ids")
        mask |= assistant_token_mask(role_ids, assistant_role_id) \
            .to(input_ids.device)
        sources += 1
    if sources == 0:
        raise ValueError("specify assistant tokens via assistant_mask, "
                         "assistant_spans, or role_ids+assistant_role_id")
    if attention_mask is not None:
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask shape must match input_ids")
        mask |= attention_mask.to(input_ids.device) == 0
    labels = input_ids.clone()
    labels[mask] = ignore_index
    return labels


def masked_token_nll(logits: torch.Tensor, labels: torch.Tensor,
                     ignore_index: int = -100,
                     shift: bool = True) -> torch.Tensor:
    """Mean NLL over non-ignored label positions. With shift=True (causal
    LM convention) logits[:, :-1] predict labels[:, 1:]; masked assistant
    labels therefore produce exactly zero gradient at their logit rows.
    Raises if every position is ignored (an inert loss must fail loud)."""
    if logits.dim() != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("logits [B, T, V] and labels [B, T] required")
    if shift:
        logits = logits[:, :-1]
        labels = labels[:, 1:]
    if int((labels != ignore_index).sum()) == 0:
        raise ValueError("all labels are ignore_index: loss would be inert")
    return F.cross_entropy(
        _f(logits).reshape(-1, logits.shape[-1]), labels.reshape(-1),
        ignore_index=ignore_index)
