#!/usr/bin/env python3
"""Knowledge Foundation lane 3 (files 70-137 of 137): direct implementations.

JD directive: implement techniques/formulas DIRECT, no packs/sidecars,
dense-pull all-34 binding, flag-gated identity-at-init, tests failing if
inert. Build tree only; nothing wired into oni/runner; no training/publish.

Sources (file numbers = alphabetical path order in
02 - Knowledge Foundation; see map-fragments/knowledge-lane3.md):
 71 Stakes.spec.py            stake decay + affinity pull modulation
 73 TheRoninFlowState.md      sub-agent contract / heartbeat checker
 77 dataset creation SOTA     shingle Jaccard + MinHash near-dup filter
 91 11-Drift Paper            Behavior Loop Tracker (EWMA pull drift)
 95 Anthropic/User Cognition  exact Bayes user-state posterior
 96 Emergent Goal Formation   competence-progress intrinsic reward
 98 Novelty Explorer          kNN novelty + IMGEP goal selection
100 deep research functions   iterative-search coverage stopping rule
101 Emotional Intelligence    valence-arousal quadrant + regulation EMA
102 Creativity                divergent-thinking metrics
103 Explainability            Integrated Gradients (completeness-checked)
108 Recursive Introspection   self-model error / level contradiction
110 Convergence Reasoning     council agreement + CUSUM breakthrough
117 8-Formulas.md             C13 TOKEN_LATENCY, C14 LRPP, C16 DNNL,
                              C17 JHFR, C18 LMCB, C19 JSSC, C20 QPS
                              (registry: these were unwired / REF-only)
121 E_ICE.md                  I_S, Gamma_max, E_Omega, Monte Carlo CI
122/123 FORMULA_PROOFS/REGISTRY  63-entry registry verifier (35+23+5)
127 Must know formulas        BLEU, ROUGE-N, VAE/ELBO, diffusion forward,
                              Q-learning update, Xavier bound (E-family gaps)

Honesty notes:
- LRPP's R_nemesis is undefined in canon (registry C14); here it is
  DEFINED as tanh(h) recoil braking and declared as such, not canon.
- JHFR I(Z;Y) is a variational lower bound H(Y)-CE, declared.
- JSSC W2 is exact 1-D empirical / Gaussian closed form; the LM6
  Riemannian metric tensor in canon is not defined, so Euclidean is used
  and declared. No consciousness/qualia claim is made anywhere.
- Every model-touching component is flag-gated, identity-at-init
  (coeff 0 / enabled=False), and dense-pull: all 34 experts keep
  pull > 0, no top-k, no token/expert skipping.
- RECONCILED 2026-12-16: TOKEN_LATENCY/DNNL/JHFR/LMCB/JSSC/QPS, the
  LRPP-boost variant and E_ICE were duplicated in quillan_core_lane1
  (and E_ICE in quillan_knowledge_lane2).  The ONE canonical
  implementation now lives in quillan_canon_formulas (see its docstring
  for the semantic differences found and what was kept); this module
  re-exports or wraps it under the historical lane3 names/signatures.
  The LRPP ODE class and the flag-gated aux modules remain here and
  call the canonical formulas through the shims.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import quillan_canon_formulas as _canon
except ImportError:  # package-relative import
    from . import quillan_canon_formulas as _canon

NUM_EXPERTS = 34


@dataclass
class KnowledgeLane3Config:
    use_lrpp: bool = False
    use_jhfr: bool = False
    use_lmcb: bool = False
    use_jssc: bool = False
    use_novelty_pull: bool = False
    use_drift_anchor: bool = False
    use_stakes_pull: bool = False
    use_introspection_aux: bool = False

    def declaration(self) -> Dict[str, bool]:
        return dict(vars(self))


def _check_pull(pull: torch.Tensor) -> None:
    if pull.shape[-1] != NUM_EXPERTS:
        raise ValueError(f"dense-pull requires {NUM_EXPERTS} experts, got {pull.shape}")


# ======================================================================
# 117/123 C14 LRPP: dh/dt = -h/tau + sigmoid(W h + U x) - gamma*R(h)
# R(h) := tanh(h)  (declared definition; canon leaves R_nemesis undefined)
# ======================================================================
class LRPP(nn.Module):
    def __init__(self, dim: int, tau: float = 1.0, gamma: float = 0.1,
                 dt: float = 0.1, enabled: bool = False):
        super().__init__()
        if tau <= 0 or dt <= 0:
            raise ValueError("tau/dt must be > 0")
        self.tau, self.gamma, self.dt, self.enabled = tau, gamma, dt, enabled
        self.W = nn.Linear(dim, dim, bias=False)
        self.U = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.W.weight); nn.init.zeros_(self.U.weight)

    def derivative(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return -h / self.tau + torch.sigmoid(self.W(h) + self.U(x)) \
            - self.gamma * torch.tanh(h)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return h  # exact identity at init / when gated off
        return h + self.dt * self.derivative(h, x)


def lrpp_boost(c_prev: float, contributions: Sequence[float], alpha: float,
               rho: Sequence[float], kappa: float) -> float:
    """NextVerse LRPP variant (8-Formulas.md:805):
    C_t = C_{t-1} + sum_a(A_a * alpha * rho_a) / (1 + kappa).
    Canonical: quillan_canon_formulas.lrpp_boost."""
    return _canon.lrpp_boost(c_prev, contributions, alpha, rho=rho,
                             kappa=kappa)


# =+
# 117 C13 TOKEN_LATENCY + C16 DNNL (M/M/c Erlang-C)
# ======================================================================
def token_latency(v_lm6: float, t_seq: float, t_par: float, n_nodes: int,
                  kappa: float, delta_diff: float) -> float:
    """L = (1/v) * max(T_seq + T_par/N, kappa*N*log N) + delta_diff.
    Historical lane3 argument order; canonical (core_lane1 order):
    quillan_canon_formulas.token_latency."""
    return _canon.token_latency(t_seq, t_par, n_nodes, v_lm6=v_lm6,
                                kappa=kappa, delta_diff=delta_diff)


erlang_c = _canon.erlang_c  # Erlang-C P(wait), M/M/c, rho<1 required


def dnnl_wait(c: int, lam: float, mu: float, warden_interrupt: float = 0.0,
              dt_scan: float = 0.0) -> float:
    """W_q = C(c,rho)/(c*mu - lam) + I_w * dt_scan  (8-Formulas.md:188).
    Canonical: quillan_canon_formulas.dnnl_queue_wait."""
    return _canon.dnnl_queue_wait(c, lam, mu, i_warden=warden_interrupt,
                                  dt_scan=dt_scan)


# ======================================================================
# 117 C17 JHFR: L_IB = I(X;Z) - beta*I(Z;Y) + xi*||Z-Z_council||^2
# I(X;Z) exact KL for diagonal Gaussian q(z|x) vs N(0,I);
# I(Z;Y) >= H(Y) - CE declared variational lower bound.
# ======================================================================
def jhfr_ib_loss(mu: torch.Tensor, logvar: torch.Tensor,
                 y_logits: torch.Tensor, y: torch.Tensor,
                 z: torch.Tensor, z_council: torch.Tensor,
                 beta: float = 1.0, xi: float = 0.1) -> Dict[str, torch.Tensor]:
    """Lane3 JHFR dict entry point.  Canonical:
    quillan_canon_formulas.jhfr_ib_components (KL I(X;Z), H(Y)-CE lower
    bound I(Z;Y), batch-mean tether, xi default 0.1)."""
    return _canon.jhfr_ib_components(mu, logvar, y_logits, y, z, z_council,
                                     beta=beta, xi=xi)


class JHFRAux(nn.Module):
    """Coeff-0 identity: adds coeff * L_IB to a base loss when enabled."""
    def __init__(self, coeff: float = 0.0, beta: float = 1.0, xi: float = 0.1):
        super().__init__()
        self.coeff, self.beta, self.xi = coeff, beta, xi

    def forward(self, base: torch.Tensor, **kw) -> torch.Tensor:
        if self.coeff == 0.0:
            return base
        return base + self.coeff * jhfr_ib_loss(beta=self.beta, xi=self.xi, **kw)["loss"]


# ======================================================================
# 117 C18 LMCB Hopfield binding over all 34 expert states (dense):
# E = -1/2 sum_{a!=b} s_a^T M_ab s_b - sum_a theta_a^T s_a,
# M symmetric, M_aa = 0 (canon constraints, enforced by construction).
# ======================================================================
def lmcb_energy(states: torch.Tensor, m_raw: torch.Tensor,
                theta: torch.Tensor) -> torch.Tensor:
    """states [34,d], m_raw [34,34] (symmetrized, diag zeroed), theta [34,d].
    The exactly-34 constraint is this lane's dense-binding rule, enforced
    here; canonical energy: quillan_canon_formulas.lmcb_binding_energy."""
    _check_pull(states.T if states.dim() == 2 else states)
    if states.shape[0] != NUM_EXPERTS:
        raise ValueError("states must be [34, d] (dense all-expert binding)")
    return _canon.lmcb_binding_energy(states, m_raw, theta)


class LMCBAux(nn.Module):
    def __init__(self, dim: int, coeff: float = 0.0):
        super().__init__()
        self.coeff = coeff
        self.m_raw = nn.Parameter(torch.zeros(NUM_EXPERTS, NUM_EXPERTS))
        self.theta = nn.Parameter(torch.zeros(NUM_EXPERTS, dim))

    def forward(self, base: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        if self.coeff == 0.0:
            return base
        return base + self.coeff * lmcb_energy(states, self.m_raw, self.theta)


# ======================================================================
# 117 C19 JSSC Wasserstein-2 (exact 1-D empirical; Gaussian closed form)
# ======================================================================
w2_1d = _canon.w2_1d  # exact equal-n empirical W2 (sorted pairing)


def w2_gaussian(mu1: torch.Tensor, cov1: torch.Tensor,
                mu2: torch.Tensor, cov2: torch.Tensor) -> torch.Tensor:
    """Historical lane3 name.  NOTE: returns W2**2 (squared), as it
    always did -- canonical name is
    quillan_canon_formulas.wasserstein2_gaussian_squared."""
    return _canon.wasserstein2_gaussian_squared(mu1, cov1, mu2, cov2)


class JSSCAux(nn.Module):
    def __init__(self, coeff: float = 0.0):
        super().__init__()
        self.coeff = coeff

    def forward(self, base: torch.Tensor, semantic: torch.Tensor,
                symbolic: torch.Tensor) -> torch.Tensor:
        if self.coeff == 0.0:
            return base
        return base + self.coeff * w2_1d(semantic, symbolic) ** 2


# ======================================================================
# 117 C20 QPS discrete Riccati (LQR), Q/R scaled by E_Omega load
# P_t = A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q ;  K = ...
# ======================================================================
# Canonical: quillan_canon_formulas.qps_riccati_recursion.  Returns
# (ps, ks): ps[i] = P after step i, ks[i] = gain from P before step i.
# Q/R scaled by 1+abs(e_omega); R PD / Q PSD validated (registry C20).
riccati_recursion = _canon.riccati_recursion


# =+
# 121 E_ICE: I_S=(depth*coherence)/S_min; Gamma=1/((1-att)*latency)
# capped 1e6; E_Omega = I_S * Gamma^2 * kB*T*ln2 * scale_factor
# ======================================================================
# Canonical: quillan_canon_formulas.EICE (this lane's dataclass semantics:
# compute-time clamping, gamma_ceiling, monte_carlo; lane2 compute_*
# aliases included).  Re-exported under the historical names.
KB, TEMP_K, LANDAUER = _canon.KB, _canon.TEMP_K, _canon.LANDAUER
EICE = _canon.EICE


# ======================================================================
# 98 Novelty Explorer + 96 Emergent Goal Formation (IMGEP)
# ======================================================================
def knn_novelty(x: torch.Tensor, archive: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Novelty = mean distance to k nearest archive points (per query row)."""
    if archive.shape[0] == 0:
        raise ValueError("empty archive: novelty undefined, not invented")
    d = torch.cdist(x, archive)
    return d.topk(min(k, archive.shape[0]), dim=1, largest=False).values.mean(1)


def competence_progress(errors_before: Sequence[float],
                        errors_after: Sequence[float]) -> float:
    """IMGEP competence progress = mean error reduction (can be negative)."""
    if not errors_before or len(errors_before) != len(errors_after):
        raise ValueError("paired non-empty error lists required")
    return sum(b - a for b, a in zip(errors_before, errors_after)) / len(errors_before)


def intrinsic_reward(novelty: float, progress: float,
                     w_novelty: float = 1.0, w_progress: float = 1.0) -> float:
    return w_novelty * novelty + w_progress * progress


def select_goal(goals: Sequence[str], rewards: Sequence[float]) -> str:
    if not goals or len(goals) != len(rewards):
        raise ValueError("goals/rewards mismatch")
    return goals[max(range(len(goals)), key=lambda i: rewards[i])]


class NoveltyPullBonus(nn.Module):
    """pull' = softmax(log pull + coeff * novelty_per_expert); coeff 0 = identity,
    all 34 pull > 0 always (dense-pull preserved)."""
    def __init__(self, coeff: float = 0.0):
        super().__init__()
        self.coeff = coeff

    def forward(self, pull: torch.Tensor, novelty: torch.Tensor) -> torch.Tensor:
        _check_pull(pull)
        if self.coeff == 0.0:
            return pull
        return torch.softmax(pull.clamp_min(1e-12).log() + self.coeff * novelty, dim=-1)


# ======================================================================
# 91 Drift: Behavior Loop Tracker -- EWMA of dense pull vs anchor
# ======================================================================
class BehaviorLoopTracker:
    def __init__(self, anchor: torch.Tensor, alpha: float = 0.1,
                 alert_kl: float = 0.1):
        _check_pull(anchor)
        if not 0 < alpha <= 1:
            raise ValueError("alpha in (0,1]")
        self.anchor = (anchor / anchor.sum()).float()
        self.ewma = self.anchor.clone()
        self.alpha, self.alert_kl, self.steps = alpha, alert_kl, 0

    def update(self, pull: torch.Tensor) -> Dict[str, object]:
        _check_pull(pull)
        p = pull.float().mean(0) if pull.dim() > 1 else pull.float()
        p = p / p.sum()
        self.ewma = (1 - self.alpha) * self.ewma + self.alpha * p
        self.steps += 1
        kl = float((self.ewma.clamp_min(1e-12)
                    * (self.ewma.clamp_min(1e-12).log()
                       - self.anchor.clamp_min(1e-12).log())).sum())
        return {"kl_drift": kl, "alert": kl > self.alert_kl, "steps": self.steps}


class DriftAnchorPenalty(nn.Module):
    def __init__(self, coeff: float = 0.0):
        super().__init__()
        self.coeff = coeff

    def forward(self, base: torch.Tensor, pull: torch.Tensor,
                anchor: torch.Tensor) -> torch.Tensor:
        _check_pull(pull)
        if self.coeff == 0.0:
            return base
        pbar = (pull.float().mean(0) if pull.dim() > 1 else pull.float()).clamp_min(1e-12)
        q = (anchor.float() / anchor.float().sum()).clamp_min(1e-12)
        return base + self.coeff * (pbar * (pbar.log() - q.log())).sum()


# ======================================================================
# 77 Dataset SOTA: shingle Jaccard (exact) + MinHash estimate + dedup
# ======================================================================
def shingles(text: str, n: int = 3) -> set:
    toks = re.findall(r"\w+", text.lower())
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def minhash_signature(s: set, num_perm: int = 64, seed: int = 0) -> Tuple[int, ...]:
    if not s:
        raise ValueError("empty shingle set")
    sig = []
    for i in range(num_perm):
        sig.append(min(int(hashlib.sha256(f"{seed}:{i}:{x}".encode()).hexdigest()[:8], 16)
                       for x in s))
    return tuple(sig)


def minhash_jaccard_estimate(a: Tuple[int, ...], b: Tuple[int, ...]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("signature length mismatch")
    return sum(x == y for x, y in zip(a, b)) / len(a)


def dedup_filter(texts: Sequence[str], threshold: float = 0.8) -> List[int]:
    """Keep first occurrence; drop near-dups with exact shingle Jaccard
    >= threshold. Returns kept indices (order preserved)."""
    kept, kept_sets = [], []
    for i, t in enumerate(texts):
        s = shingles(t)
        if any(jaccard(s, ks) >= threshold for ks in kept_sets):
            continue
        kept.append(i); kept_sets.append(s)
    return kept


# ======================================================================
# 71 Stakes: exponential-decay stake state + affinity pull modulation
# (spec: update_stakes decay_rate, exp_decay halflife, council affinity)
# ======================================================================
def exp_decay(t: float, halflife: float) -> float:
    if halflife <= 0:
        raise ValueError("halflife>0")
    return 0.5 ** (t / halflife)


@dataclass
class StakeState:
    stakes: Dict[str, float] = field(default_factory=dict)

    def update(self, new: Dict[str, float], decay_rate: float = 0.1) -> None:
        if not 0 <= decay_rate <= 1:
            raise ValueError("decay_rate in [0,1]")
        for k, v in new.items():
            old = self.stakes.get(k, 0.0)
            self.stakes[k] = (1 - decay_rate) * old + decay_rate * float(v)

    def level(self) -> float:
        return sum(self.stakes.values()) / len(self.stakes) if self.stakes else 0.0


class StakesPullModulation(nn.Module):
    """pull' = softmax(log pull + coeff * affinity[34] * stake_level)."""
    def __init__(self, coeff: float = 0.0):
        super().__init__()
        self.coeff = coeff

    def forward(self, pull: torch.Tensor, affinity: torch.Tensor,
                stake_level: float) -> torch.Tensor:
        _check_pull(pull); _check_pull(affinity)
        if self.coeff == 0.0:
            return pull
        return torch.softmax(pull.clamp_min(1e-12).log()
                             + self.coeff * affinity * stake_level, dim=-1)


# ======================================================================
# 73 Ronin Flow State: sub-agent contract (status enum, idempotency,
# heartbeat) -- harness checker, no model claim
# ======================================================================
FLOW_STATUSES = {"TASK_COMPLETE", "TASK_FAILED", "NEEDS_CLARIFICATION",
                 "PROGRESS_UPDATE"}


@dataclass
class FlowContractChecker:
    seen_keys: set = field(default_factory=set)
    last_heartbeat: Dict[str, float] = field(default_factory=dict)

    def report(self, agent: str, status: str, idempotency_key: str,
               now: float, heartbeat_timeout: float = 300.0) -> Dict[str, object]:
        if status not in FLOW_STATUSES:
            raise ValueError(f"unknown status {status!r}")
        duplicate = idempotency_key in self.seen_keys
        self.seen_keys.add(idempotency_key)
        prev = self.last_heartbeat.get(agent)
        stale = prev is not None and (now - prev) > heartbeat_timeout
        self.last_heartbeat[agent] = now
        return {"agent": agent, "status": status, "duplicate": duplicate,
                "heartbeat_stale": stale,
                "terminal": status in {"TASK_COMPLETE", "TASK_FAILED"}}


# ======================================================================
# 95 User cognition: exact Bayes posterior over discrete user states
# ======================================================================
def bayes_update(prior: torch.Tensor, likelihood: torch.Tensor) -> torch.Tensor:
    if prior.shape != likelihood.shape or (prior < 0).any() or (likelihood < 0).any():
        raise ValueError("matching non-negative prior/likelihood required")
    post = prior.float() * likelihood.float()
    if post.sum() <= 0:
        raise ValueError("zero total evidence: posterior undefined")
    return post / post.sum()


def posterior_entropy(post: torch.Tensor) -> float:
    p = post.float().clamp_min(1e-12)
    return float(-(p * p.log()).sum())


# ======================================================================
# 100 Deep research: iterative search stopping (coverage gain / budget)
# ======================================================================
def research_should_continue(coverage_history: Sequence[float],
                             budget_left: int, min_gain: float = 0.01) -> bool:
    if budget_left <= 0:
        return False
    if len(coverage_history) < 2:
        return True
    return (coverage_history[-1] - coverage_history[-2]) >= min_gain


def query_is_redundant(query: str, prior_queries: Sequence[str],
                       threshold: float = 0.8) -> bool:
    s = shingles(query, n=2)
    return any(jaccard(s, shingles(q, n=2)) >= threshold for q in prior_queries)


# ======================================================================
# 101 Emotional intelligence: valence-arousal quadrant + regulation EMA
# ======================================================================
def valence_arousal_quadrant(valence: float, arousal: float) -> str:
    if not (-1 <= valence <= 1 and -1 <= arousal <= 1):
        raise ValueError("valence/arousal in [-1,1]")
    return ("positive" if valence >= 0 else "negative") + "-" + \
           ("activated" if arousal >= 0 else "calm")


class RegulationEMA:
    def __init__(self, alpha: float = 0.2):
        self.alpha, self.state = alpha, 0.0

    def update(self, valence: float) -> float:
        self.state = (1 - self.alpha) * self.state + self.alpha * valence
        return self.state


# ======================================================================
# 102 Creativity: divergent-thinking metrics (fluency/flexibility/
# originality vs caller-supplied corpus frequencies -- none invented)
# ======================================================================
def divergent_metrics(responses: Sequence[str], categories: Sequence[str],
                      corpus_freq: Dict[str, float]) -> Dict[str, float]:
    if len(responses) != len(categories):
        raise ValueError("responses/categories mismatch")
    if not responses:
        return {"fluency": 0.0, "flexibility": 0.0, "originality": 0.0}
    originality = sum(1.0 - corpus_freq.get(r, 0.0) for r in responses) / len(responses)
    return {"fluency": float(len(responses)),
            "flexibility": float(len(set(categories))),
            "originality": float(originality)}


# ======================================================================
# 103 Explainability: Integrated Gradients (completeness axiom)
# ======================================================================
def integrated_gradients(fn, x: torch.Tensor, baseline: torch.Tensor,
                         steps: int = 50) -> torch.Tensor:
    """IG_i = (x_i-base_i) * mean_alpha dF(base+alpha*(x-base))/dx_i.
    Sum of attributions ~= F(x)-F(baseline) (exact for linear fn)."""
    if steps < 1:
        raise ValueError("steps>=1")
    total = torch.zeros_like(x, dtype=torch.float32)
    for s in range(steps):
        alpha = (s + 0.5) / steps
        point = (baseline + alpha * (x - baseline)).float().requires_grad_(True)
        grad = torch.autograd.grad(fn(point), point)[0]
        total = total + grad.detach()
    return (x - baseline).float() * total / steps


# ======================================================================
# 108 Recursive introspection: self-model prediction error +
# contradiction between introspection levels (cosine)
# ======================================================================
def self_model_error(predicted: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    return (predicted - actual).pow(2).mean()


def level_contradiction(level_a: torch.Tensor, level_b: torch.Tensor) -> torch.Tensor:
    """1 - cosine(level_a, level_b): 0 = consistent, 2 = opposite."""
    return 1.0 - F.cosine_similarity(level_a.flatten(), level_b.flatten(), dim=0)


class IntrospectionAux(nn.Module):
    def __init__(self, coeff: float = 0.0):
        super().__init__()
        self.coeff = coeff

    def forward(self, base: torch.Tensor, predicted: torch.Tensor,
                actual: torch.Tensor) -> torch.Tensor:
        if self.coeff == 0.0:
            return base
        return base + self.coeff * self_model_error(predicted, actual)


# ======================================================================
# 110 Convergence: council agreement (all 34, dense) + CUSUM breakthrough
# ======================================================================
def council_agreement(states: torch.Tensor) -> float:
    """Mean pairwise cosine over all 34 expert states."""
    if states.shape[0] != NUM_EXPERTS:
        raise ValueError("states must be [34, d]")
    n = F.normalize(states.float(), dim=1)
    gram = n @ n.T
    off = gram - torch.diag(torch.diag(gram))
    return float(off.sum() / (NUM_EXPERTS * (NUM_EXPERTS - 1)))


class CUSUMDetector:
    """One-sided CUSUM: S_t = max(0, S_{t-1} + (x_t - mu0 - slack))."""
    def __init__(self, mu0: float = 0.0, slack: float = 0.05, threshold: float = 0.5):
        self.mu0, self.slack, self.threshold, self.s = mu0, slack, threshold, 0.0

    def update(self, x: float) -> bool:
        self.s = max(0.0, self.s + (x - self.mu0 - self.slack))
        return self.s > self.threshold


def breakthrough_score(agreement: float, novelty: float) -> float:
    """Convergence x novelty: high only when council agrees on something new."""
    return agreement * novelty


# ======================================================================
# 122/123 Formula registry verifier: 35 E + 23 C + 5 S = 63
# ======================================================================
REGISTRY_FAMILIES = {"E": 35, "C": 23, "S": 5}
REGISTRY_UNWIRED_AT_AUDIT = ["C14 LRPP", "C16 DNNL", "C17 JHFR", "C18 LMCB",
                             "C19 JSSC", "C20 QPS", "C13 TOKEN_LATENCY"]
VERDICT_SCALE = {"LEGIT", "LEGIT-CORE", "PARTIAL", "BROKEN", "MISMATCH",
                 "CONFLICTED"}


def verify_registry(counts: Dict[str, int], verdicts: Sequence[str]) -> Dict[str, object]:
    total = sum(counts.values())
    return {"total": total, "expected": 63,
            "counts_match": counts == REGISTRY_FAMILIES,
            "verdicts_valid": all(v in VERDICT_SCALE for v in verdicts),
            "ok": total == 63 and counts == REGISTRY_FAMILIES
                  and all(v in VERDICT_SCALE for v in verdicts)}


# ======================================================================
# 127 Must-know E-family gaps: BLEU / ROUGE-N / VAE-ELBO / diffusion /
# Q-learning / Xavier (exact, caller-supplied inputs only)
# ======================================================================
def _ngrams(toks: Sequence[str], n: int) -> Counter:
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def bleu(candidate: Sequence[str], reference: Sequence[str], max_n: int = 4) -> float:
    if not candidate or not reference:
        return 0.0
    log_p = 0.0
    for n in range(1, max_n + 1):
        cand, ref = _ngrams(candidate, n), _ngrams(reference, n)
        clipped = sum(min(c, ref[g]) for g, c in cand.items())
        total = max(sum(cand.values()), 1)
        if clipped == 0:
            return 0.0
        log_p += math.log(clipped / total) / max_n
    bp = 1.0 if len(candidate) > len(reference) else \
        math.exp(1 - len(reference) / len(candidate))
    return bp * math.exp(log_p)


def rouge_n(candidate: Sequence[str], reference: Sequence[str], n: int = 1) -> float:
    cand, ref = _ngrams(candidate, n), _ngrams(reference, n)
    denom = sum(ref.values())
    if denom == 0:
        return 0.0
    return sum(min(c, ref[g]) for g, c in cand.items()) / denom


def vae_elbo_loss(recon: torch.Tensor, x: torch.Tensor, mu: torch.Tensor,
                  logvar: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Negative ELBO = MSE recon + KL(q(z|x)||N(0,I)) per sample."""
    recon_loss = (recon - x).pow(2).sum(-1).mean()
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1).mean()
    return {"loss": recon_loss + kl, "recon": recon_loss, "kl": kl,
            "elbo": -(recon_loss + kl)}


def diffusion_forward(x0: torch.Tensor, alpha_bar_t: float,
                      noise: torch.Tensor) -> torch.Tensor:
    """q(x_t|x_0): x_t = sqrt(alpha_bar) x_0 + sqrt(1-alpha_bar) eps."""
    if not 0.0 <= alpha_bar_t <= 1.0:
        raise ValueError("alpha_bar_t in [0,1]")
    return math.sqrt(alpha_bar_t) * x0 + math.sqrt(1 - alpha_bar_t) * noise


def q_learning_update(q: float, reward: float, gamma: float,
                      max_next_q: float, alpha: float) -> float:
    return q + alpha * (reward + gamma * max_next_q - q)


def xavier_bound(fan_in: int, fan_out: int) -> float:
    if fan_in < 1 or fan_out < 1:
        raise ValueError("fan_in/fan_out >= 1")
    return math.sqrt(6.0 / (fan_in + fan_out))


# File-number partition for this lane (asserted in tests; 68 files)
NEW_TECHNIQUE = [71, 73, 77, 91, 95, 96, 98, 100, 101, 102, 103, 108,
                 110, 117, 121, 122, 123, 127]
ALREADY_IMPLEMENTED_DUPLICATE = [70, 75, 78, 80, 81, 88, 93, 94, 97, 107,
                                 130, 131, 132, 133, 136, 137]
JD_OWN_VISION = [79, 89, 90, 105, 106, 109, 111, 112, 113, 114, 115, 118,
                 124, 126, 128]
EXTERNAL_REFERENCE = [72, 74, 92, 99, 104, 119, 120, 125, 129]
NON_DOC = [76, 82, 83, 84, 85, 86, 87, 116, 134, 135]
