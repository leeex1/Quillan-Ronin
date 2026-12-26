"""Phase 5 canonical EGGROLL / ES + AWD + WSP-first scope (JD 2026-12-16).

Papers (map v2 entries/05-evolution-swarms.md):
- [14] EGGROLL arXiv:2511.16652: E=(1/sqrt(r)) A B^T, batched shared-base
  forward u(M+sigma E)^T = uM^T + (sigma/sqrt(r))(uB)A^T.
- [82] ES at Scale arXiv:2509.24372: N=30, sigma=0.001, alpha=5e-4,
  z-normalised rewards, update theta += (alpha/N) sum z_n eps_n
  (1/sigma digested into alpha), NO rank shaping, NO mirrored sampling.
- [83] ES forgetting arXiv:2601.20861: diagnostic only -- drift norm,
  sparsity, prior-probe + target reported together at equal budget.
- [84] AWD arXiv:2605.30148: anchored weight decay toward theta0;
  l1 proximal lambda=0.01 (small diffs -> exactly 0), l2 lambda=10.0.

JD binding: dense-pull all 34 every token (each population member is a
full-arch perturbation, never a Council subset), no token skipping,
scale-in (perturbation factors transient, deployed params unchanged),
WSP-first NOT WSP-only (gradient lane declared + JD-approved per run),
swarm canon 35 swarms x 272M 1-bit agents = 9.52B DECLARED VIRTUAL
budget; sampled population is what is evaluated and reported as such.

Legacy sigma=0.02 (20x paper, destructive on ternary latent) is gated
out: validate_sigma raises above MAX_SIGMA. No fake metrics anywhere:
every number returned is computed from the tensors passed in.
"""
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

__all__ = [
    "PAPER_SIGMA", "PAPER_ALPHA", "PAPER_POPULATION", "MAX_SIGMA",
    "AWD_L1_LAMBDA", "AWD_L2_LAMBDA", "SWARM_COUNT",
    "AGENTS_PER_SWARM", "VIRTUAL_AGENT_BUDGET",
    "validate_sigma", "validate_alpha", "critical_sigma",
    "zscore_rewards", "group_relative_fitness",
    "seeded_factors", "eggroll_batched_forward", "eggroll_update",
    "antithetic_coefficients", "plain_es_update",
    "awd_l1_proximal", "awd_l2_decay", "awd_apply", "awd_penalty",
    "drift_metrics", "ternary_entropy", "population_entropy",
    "entropy_collapse_check", "random_walk_displacement",
    "monotonic_accept", "EggrollStep", "eggroll_step",
    "TrainingScope", "validate_training_scope", "swarm_declaration",
    "dfa_credit", "dfa_alignment",
]

# Paper hyperparameters [82] p.5 / [84] p.7-8. Priors, re-tune on Mini.
PAPER_SIGMA = 0.001
PAPER_ALPHA = 5e-4
PAPER_POPULATION = 30
MAX_SIGMA = 0.005          # gate: legacy 0.02 raises, never silently runs
AWD_L1_LAMBDA = 0.01
AWD_L2_LAMBDA = 10.0
SWARM_COUNT = 35           # C0 Quillan + C1-C34, each with a swarm
AGENTS_PER_SWARM = 272_000_000
VIRTUAL_AGENT_BUDGET = SWARM_COUNT * AGENTS_PER_SWARM  # 9.52B declared


def validate_sigma(sigma: float) -> float:
    if not (0.0 < float(sigma) <= MAX_SIGMA):
        raise ValueError(
            f"sigma={sigma} outside paper regime (0, {MAX_SIGMA}]; "
            f"[82] sigma=0.001, legacy 0.02 is 20x and destructive on "
            f"ternary latent -- refusing (Phase 5 gate)")
    return float(sigma)


def validate_alpha(alpha: float) -> float:
    if not (0.0 < float(alpha) <= 0.005):
        raise ValueError(
            f"alpha={alpha} outside digested-ES regime (0, 0.005]; "
            f"[82] alpha=5e-4 (1/sigma already digested in)")
    return float(alpha)


def critical_sigma(base_sigma: float, param_dim: int,
                   alpha_exp: float = 0.25) -> float:
    """[14] sigma_d = o(d^-1/2) regime; declared decay exponent.
    alpha_exp=0.25 is a declared choice inside the o(d^-1/2) bound,
    not a paper constant."""
    validate_sigma(base_sigma)
    return float(base_sigma * max(1, int(param_dim)) ** (-alpha_exp))


# --- fitness shaping: correctly signed, no rank shaping in [82] lane ---

def zscore_rewards(rewards: torch.Tensor) -> torch.Tensor:
    """[82]/[84] z-normalise (population std). Constant rewards -> zeros
    (no signal, no update -- honest, not invented shaping)."""
    r = rewards.detach().float().flatten()
    if r.numel() <= 1:
        return torch.zeros_like(r)
    std = r.std(unbiased=False)
    if float(std) < 1e-12:
        return torch.zeros_like(r)
    return (r - r.mean()) / std


def group_relative_fitness(rewards: torch.Tensor,
                           group_ids: Sequence[int],
                           normalize_std: bool = True) -> torch.Tensor:
    """GRPO/DAPO-style group-relative fitness as EGGROLL shaping:
    coefficient = reward - group mean (optionally / group std).
    Higher reward -> positive coefficient (correct sign; legacy DGPO
    pack inverted its paper). Singleton group -> 0."""
    r = rewards.detach().float().flatten()
    g = torch.as_tensor(list(group_ids), dtype=torch.long)
    if g.numel() != r.numel():
        raise ValueError("group_ids length != rewards length")
    out = torch.zeros_like(r)
    for gid in torch.unique(g).tolist():
        mask = g == gid
        if int(mask.sum()) <= 1:
            continue
        vals = r[mask]
        coeff = vals - vals.mean()
        if normalize_std:
            std = vals.std(unbiased=False)
            coeff = coeff / std if float(std) > 1e-12 else torch.zeros_like(coeff)
        out[mask] = coeff
    return out


# --- EGGROLL low-rank perturbations [14] ---

def seeded_factors(out_features: int, in_features: int, rank: int,
                   seeds: Sequence[int],
                   dtype: torch.dtype = torch.float32
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Seed-regenerated A [N,out,r], B [N,in,r] ~ N(0,I). Never stored
    as mn; same seeds reproduce bit-exactly (perturb/restore)."""
    a_list, b_list = [], []
    for s in seeds:
        gen = torch.Generator().manual_seed(int(s) & 0x7FFFFFFF)
        a_list.append(torch.randn(out_features, rank, generator=gen, dtype=dtype))
        b_list.append(torch.randn(in_features, rank, generator=gen, dtype=dtype))
    return torch.stack(a_list), torch.stack(b_list)


def eggroll_batched_forward(u: torch.Tensor, M: torch.Tensor,
                            A: torch.Tensor, B: torch.Tensor,
                            sigma: float = PAPER_SIGMA,
                            signs: Optional[torch.Tensor] = None,
                            chunk: Optional[int] = None) -> torch.Tensor:
    """True batched population forward [14]: base GEMM once, per-member
    (sigma/sqrt(r))(uB)A^T folded into population dim.
    u [batch,in] (or [batch,seq,in] flattened by caller), M [out,in],
    A [N,out,r], B [N,in,r] -> [N,batch,out]. signs [N] in {+1,-1}
    for antithetic pairs. sigma=0 is allowed here ONLY as identity
    check (returns base repeated exactly)."""
    if sigma != 0.0:
        validate_sigma(sigma)
    if u.dim() != 2:
        raise ValueError("u must be [batch, in_features]; flatten seq first")
    n, _, r = A.shape
    base = u @ M.T                                   # [batch,out]
    if sigma == 0.0:
        return base.unsqueeze(0).expand(n, -1, -1).contiguous()
    sgn = torch.ones(n) if signs is None else signs.float().flatten()
    if sgn.numel() != n or not torch.all((sgn == 1) | (sgn == -1)):
        raise ValueError("signs must be [N] of +1/-1")
    scale = sigma / math.sqrt(r)
    outs = []
    step = chunk or n
    for i in range(0, n, step):
        a, b, s = A[i:i + step], B[i:i + step], sgn[i:i + step]
        ub = torch.einsum("bi,nir->nbr", u, b)       # [n,batch,r]
        delta = torch.einsum("nbr,nor->nbo", ub, a)  # [n,batch,out]
        outs.append(base.unsqueeze(0) + (scale * s).view(-1, 1, 1) * delta)
    return torch.cat(outs, dim=0)


def eggroll_update(M: torch.Tensor, A: torch.Tensor, B: torch.Tensor,
                   coefficients: torch.Tensor,
                   alpha: float = PAPER_ALPHA) -> torch.Tensor:
    """theta += (alpha/N) sum_i c_i E_i, E_i=(1/sqrt(r))A_i B_i^T,
    unmaterialised per-member. alpha is digested ([82]: 1/sigma in
    alpha) -- legacy divided by sigma again with lr=0.01."""
    validate_alpha(alpha)
    n, _, r = A.shape
    c = coefficients.detach().float().flatten()
    if c.numel() != n:
        raise ValueError("coefficients length != population")
    a_flat = A.permute(0, 2, 1).reshape(n * r, A.size(1))
    b_flat = B.permute(0, 2, 1).reshape(n * r, B.size(1))
    f_rep = c.repeat_interleave(r).unsqueeze(-1)
    delta = (a_flat.T @ (f_rep * b_flat)) / math.sqrt(r)
    return M + (alpha / n) * delta


def antithetic_coefficients(rewards_pos: torch.Tensor,
                            rewards_neg: torch.Tensor) -> torch.Tensor:
    """Antithetic pairs, correctly signed: z over all 2P members, then
    c_i = (z+_i - z-_i)/2 so eggroll_update over P factors equals
    (alpha/2P) sum_members z_m s_m E_i. Better + side -> positive c."""
    rp = rewards_pos.detach().float().flatten()
    rn = rewards_neg.detach().float().flatten()
    if rp.shape != rn.shape:
        raise ValueError("antithetic reward shapes differ")
    z = zscore_rewards(torch.cat([rp, rn]))
    p = rp.numel()
    return (z[:p] - z[p:]) / 2.0


def plain_es_update(theta: torch.Tensor, eps: torch.Tensor,
                    rewards: torch.Tensor,
                    alpha: float = PAPER_ALPHA) -> torch.Tensor:
    """[82] Algorithm 2 exactly: theta += (alpha/N) sum z_n eps_n.
    eps [N, *theta.shape] seed-regenerated by caller; no rank shaping,
    no antithetic (paper removed both)."""
    validate_alpha(alpha)
    z = zscore_rewards(rewards)
    if eps.shape[0] != z.numel() or eps.shape[1:] != theta.shape:
        raise ValueError("eps must be [N, *theta.shape]")
    delta = torch.tensordot(z, eps.float(), dims=1) / z.numel()
    return theta + alpha * delta


# --- Anchored Weight Decay [84] ---

def awd_l1_proximal(theta: torch.Tensor, theta0: torch.Tensor,
                    alpha: float = PAPER_ALPHA,
                    lam: float = AWD_L1_LAMBDA) -> torch.Tensor:
    """l1 AWD proximal: diff shrunk by alpha*lam toward 0; |diff| <=
    alpha*lam -> exactly theta0 (ternary-friendly: fewer flips)."""
    diff = theta - theta0
    shrunk = torch.sign(diff) * torch.clamp(diff.abs() - alpha * lam, min=0.0)
    return theta0 + shrunk


def awd_l2_decay(theta: torch.Tensor, theta0: torch.Tensor,
                 alpha: float = PAPER_ALPHA,
                 lam: float = AWD_L2_LAMBDA) -> torch.Tensor:
    """l2 AWD: theta -= alpha*lam*(theta-theta0)."""
    return theta - alpha * lam * (theta - theta0)


def awd_apply(theta: torch.Tensor, theta0: torch.Tensor,
              alpha: float = PAPER_ALPHA, lam: Optional[float] = None,
              norm: str = "l1") -> torch.Tensor:
    if norm == "l1":
        return awd_l1_proximal(theta, theta0, alpha,
                               AWD_L1_LAMBDA if lam is None else lam)
    if norm == "l2":
        return awd_l2_decay(theta, theta0, alpha,
                            AWD_L2_LAMBDA if lam is None else lam)
    raise ValueError(f"unknown AWD norm {norm!r} (l1|l2)")


def awd_penalty(theta: torch.Tensor, theta0: torch.Tensor,
                lam: Optional[float] = None, norm: str = "l1") -> float:
    """Real penalty value lambda * sum l(theta-theta0) [84] Eq.3."""
    diff = (theta - theta0).float()
    if norm == "l1":
        return float((AWD_L1_LAMBDA if lam is None else lam) * diff.abs().sum())
    if norm == "l2":
        return float((AWD_L2_LAMBDA if lam is None else lam)
                     * 0.5 * diff.pow(2).sum())
    raise ValueError(f"unknown AWD norm {norm!r} (l1|l2)")


# --- drift / entropy telemetry [83][84], all computed, none invented ---

def drift_metrics(theta: torch.Tensor, theta0: torch.Tensor,
                  sparsity_threshold: float = 1e-4) -> Dict[str, float]:
    diff = (theta - theta0).float()
    return {
        "drift_frobenius": float(diff.norm()),
        "drift_rms": float(diff.pow(2).mean().sqrt()),
        "drift_max_abs": float(diff.abs().max()) if diff.numel() else 0.0,
        "sparsity_frac": float((diff.abs() <= sparsity_threshold).float().mean()),
        "changed_frac": float((diff != 0).float().mean()),
    }


def ternary_entropy(states: torch.Tensor) -> Dict[str, float]:
    """Entropy (bits) of ternary state distribution {-1,0,+1};
    max log2(3)=1.585. Collapse = one state dominating."""
    s = states.detach().flatten()
    fracs = {v: float((s == v).float().mean()) if s.numel() else 0.0
             for v in (-1, 0, 1)}
    ent = -sum(f * math.log2(f) for f in fracs.values() if f > 0)
    return {"entropy_bits": ent, "max_entropy_bits": math.log2(3),
            "frac_neg": fracs[-1], "frac_zero": fracs[0],
            "frac_pos": fracs[1]}


def population_entropy(rewards: torch.Tensor, bins: int = 10) -> float:
    """Shannon entropy (bits) of fitness histogram; 0 = all members
    identical fitness (no selection signal)."""
    r = rewards.detach().float().flatten()
    if r.numel() <= 1 or float(r.max() - r.min()) < 1e-12:
        return 0.0
    hist = torch.histc(r, bins=bins, min=float(r.min()), max=float(r.max()))
    p = hist / hist.sum()
    return float(-(p[p > 0] * torch.log2(p[p > 0])).sum())


def entropy_collapse_check(states: torch.Tensor,
                           floor_bits: float = 0.5) -> Dict[str, object]:
    m = ternary_entropy(states)
    return {**m, "floor_bits": floor_bits,
            "collapsed": bool(m["entropy_bits"] < floor_bits)}


def random_walk_displacement(alpha: float, iterations: int, dim: int,
                             population: int) -> float:
    """[84] Eq.2 expected squared displacement ~ alpha^2 * T * d / N."""
    return float(alpha ** 2 * iterations * dim / max(1, population))


# --- monotonic accept / cohort keep-kill (WSP + swarm canon) ---

def monotonic_accept(current_fitness: float, candidate_fitness: float,
                     drift_frobenius: float = 0.0,
                     max_drift: Optional[float] = None,
                     tol: float = 0.0) -> Dict[str, object]:
    """Accept only if fitness does not regress (beyond tol) and drift
    within declared bound. Parent keeps/kills cohort change."""
    gain = candidate_fitness - current_fitness
    ok = gain >= -tol and (max_drift is None or drift_frobenius <= max_drift)
    return {"accept": bool(ok), "gain": float(gain),
            "drift_frobenius": float(drift_frobenius),
            "reason": "gain+drift within bounds" if ok else
                      ("fitness regressed" if gain < -tol else "drift bound")}


@dataclass
class EggrollStep:
    theta: torch.Tensor
    accepted: bool
    metrics: Dict[str, object] = field(default_factory=dict)


def eggroll_step(M: torch.Tensor, theta0: torch.Tensor,
                 fitness_fn: Callable[[torch.Tensor], float],
                 seeds: Sequence[int], rank: int = 4,
                 sigma: float = PAPER_SIGMA, alpha: float = PAPER_ALPHA,
                 awd_norm: str = "l1", awd_lambda: Optional[float] = None,
                 antithetic: bool = True,
                 max_drift: Optional[float] = None) -> EggrollStep:
    """One generation on one matrix: seed factors -> evaluate full
    perturbed matrices -> shaped update -> AWD toward theta0 ->
    monotonic accept (rollback exact on reject). fitness_fn receives
    the whole perturbed matrix (full-arch eval in real use; tiny in
    tests, labeled). Sampled population reported, never virtual."""
    validate_sigma(sigma); validate_alpha(alpha)
    out_f, in_f = M.shape
    A, B = seeded_factors(out_f, in_f, rank, seeds, dtype=M.dtype)
    base_fit = float(fitness_fn(M))
    rewards_pos, rewards_neg = [], []
    for i in range(len(seeds)):
        e = (A[i] @ B[i].T) / math.sqrt(rank)
        rewards_pos.append(float(fitness_fn(M + sigma * e)))
        if antithetic:
            rewards_neg.append(float(fitness_fn(M - sigma * e)))
    if antithetic:
        coeff = antithetic_coefficients(torch.tensor(rewards_pos),
                                        torch.tensor(rewards_neg))
        sampled = 2 * len(seeds)
    else:
        coeff = zscore_rewards(torch.tensor(rewards_pos))
        sampled = len(seeds)
    candidate = eggroll_update(M, A, B, coeff, alpha=alpha)
    candidate = awd_apply(candidate, theta0, alpha=alpha,
                          lam=awd_lambda, norm=awd_norm)
    cand_fit = float(fitness_fn(candidate))
    drift = drift_metrics(candidate, theta0)
    verdict = monotonic_accept(base_fit, cand_fit,
                               drift["drift_frobenius"], max_drift)
    metrics = {
        "base_fitness": base_fit, "candidate_fitness": cand_fit,
        "sampled_population": sampled, "pairs": len(seeds),
        "sigma": sigma, "alpha": alpha, "rank": rank,
        "awd_norm": awd_norm,
        "fitness_entropy_bits": population_entropy(
            torch.tensor(rewards_pos + rewards_neg)),
        **drift, **verdict,
    }
    return EggrollStep(theta=candidate if verdict["accept"] else M.clone(),
                       accepted=bool(verdict["accept"]), metrics=metrics)


# --- WSP-first scope: declared lanes, gradient gate ---

@dataclass
class TrainingScope:
    """WSP-first, not WSP-only. WSP/EGGROLL compile structure and
    optimise without backprop; WSP papers show data-fitting failure,
    so the gradient lane exists but is scoped + JD-approved per run,
    never a silent default flip."""
    wsp_compile: bool = True
    eggroll_es: bool = True
    gradient_lane: bool = False        # off unless JD approves this run
    gradient_scope: str = ""           # e.g. "lora_rank_adapters"
    gradient_max_epochs: float = 0.0   # JD constraint ~1-2 max
    jd_approved_gradient: bool = False
    full_arch_every_step: bool = True  # dense-pull, no bypass


def validate_training_scope(scope: TrainingScope) -> Dict[str, object]:
    if not scope.full_arch_every_step:
        raise ValueError("full_arch_every_step=False banned: dense-pull "
                         "all 34 every step (JD binding)")
    if scope.gradient_lane:
        if not scope.jd_approved_gradient:
            raise ValueError("gradient lane requires per-run JD approval "
                             "(WSP-first scope gate)")
        if not scope.gradient_scope:
            raise ValueError("gradient lane requires declared scope")
        if not (0 < scope.gradient_max_epochs <= 2):
            raise ValueError("gradient epochs must be in (0, 2] per JD "
                             "constraint")
    return {"wsp_first": bool(scope.wsp_compile or scope.eggroll_es),
            "wsp_only": bool(not scope.gradient_lane),
            "gradient_lane": scope.gradient_lane,
            "gradient_scope": scope.gradient_scope,
            "gradient_max_epochs": scope.gradient_max_epochs}


def swarm_declaration(sampled_population: int) -> Dict[str, object]:
    """Canon numbers, never conflated: virtual budget declared,
    sampled population is what was actually evaluated."""
    return {"swarms": SWARM_COUNT, "agents_per_swarm": AGENTS_PER_SWARM,
            "virtual_agent_budget": VIRTUAL_AGENT_BUDGET,
            "sampled_population": int(sampled_population),
            "note": "272M x 35 = 9.52B declared virtual; sampled is real"}


# --- DFA local credit (PocketNN) or no claim: real job, diagnostic ---

def dfa_credit(output_error: torch.Tensor, seed: int,
               hidden_dim: int) -> torch.Tensor:
    """Seeded regenerable feedback B (never stored dense): credit =
    error @ B, B ~ N(0, 1/sqrt(hidden)) from seed. Adapter-local
    auxiliary signal only, alongside WSP/EGGROLL -- not a BP claim."""
    gen = torch.Generator().manual_seed(int(seed) & 0x7FFFFFFF)
    b = torch.randn(output_error.shape[-1], hidden_dim, generator=gen)
    b = b / math.sqrt(hidden_dim)
    return output_error.float() @ b


def dfa_alignment(credit: torch.Tensor, true_grad: torch.Tensor) -> float:
    """Cosine alignment diagnostic vs true gradient; reported, never
    assumed. Near 0 = DFA not carrying signal for this layer."""
    c, g = credit.float().flatten(), true_grad.float().flatten()
    denom = float(c.norm() * g.norm())
    return float((c @ g) / denom) if denom > 0 else 0.0
