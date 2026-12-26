"""Paper 133 -- Custom Formulas Architecture v7.0 (JD formulas), selective.

Source verdict (ALL-PAPERS-INTEGRATION-MAP.md row 133): the legacy
QuantumFormulasEngine aux terms were stacked with no CE evidence any of
them helps; prune to individually-ablated terms. So this module implements
exactly four terms, each behind its OWN sub-flag, all default OFF, never
chained/stacked in one path:

  1. AQCS superposition   -- phase-weighted council combine
  2. EEMF projection      -- Lueders projection + renormalization
  3. TrajectoryODE brake  -- nemesis recoil s*tanh(w_recoil(s))
  4. Dense-pull load cap  -- beta*sum(max(0, load-cap)^2) penalty only

Master flag ``use_133_custom_formulas`` (registry, default OFF) only
constructs Paper133Hook; with no sub-flag on, every term is inert and
apply(hidden) is exact identity. Enable ONE sub-flag per A/B probe:
``use_133_aqcs`` / ``use_133_eemf`` / ``use_133_trajectory_ode`` /
``use_133_load_balance`` (cfg booleans, or cfg["paper133_terms"] list).

Identity-at-init guarantees (exact, tested in tests/test_paper133.py):
  - AQCS: phases 0, eta 1, and L2-normalized pull r (sum r_i^2 = 1)
    => output == classical combine sum_i r_i * state_i, imag == 0.
  - EEMF: projector Pi = I => density/state returned unchanged.
  - TrajectoryODE: w_recoil zero-init => step(s) == s exactly.
  - Load cap: penalty only -- it never modifies/zeroes the pull, so all
    34 dense pulls stay > 0; penalty == 0 when no load exceeds cap.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

__all__ = [
    "PAPER_ID", "FLAG", "SUBFLAGS", "NUM_EXPERTS",
    "aqcs_coefficients", "aqcs_superposition", "AQCSCombine",
    "eemf_project_density", "eemf_project_state", "EEMFProjection",
    "TrajectoryODE", "dense_pull_load_penalty", "DensePullLoadCap",
    "Paper133Hook",
]

PAPER_ID = 133
FLAG = "use_133_custom_formulas"
SUBFLAGS = {
    "aqcs": "use_133_aqcs",
    "eemf": "use_133_eemf",
    "trajectory_ode": "use_133_trajectory_ode",
    "load_balance": "use_133_load_balance",
}
NUM_EXPERTS = 34  # dense-pull binding: all 34, never top-k/sparse


# ------------------------------------------------------------------ AQCS
def aqcs_coefficients(r: torch.Tensor, eta: Optional[torch.Tensor] = None,
                      theta: Optional[torch.Tensor] = None):
    """c_i = r_i*eta_i*e^{i*theta_i}/sqrt(Z), Z = sum_i (r_i*eta_i)^2.

    r: [..., N] pull/amplitudes. Returns (complex c [..., N], Z [...]).
    """
    if eta is None:
        eta = torch.ones_like(r)
    if theta is None:
        theta = torch.zeros_like(r)
    amp = r.float() * eta.float()
    z = amp.pow(2).sum(dim=-1)
    scale = amp / z.clamp_min(1e-12).sqrt().unsqueeze(-1)
    c = torch.complex(scale * theta.float().cos(),
                      scale * theta.float().sin())
    return c, z


def aqcs_superposition(states: torch.Tensor, r: torch.Tensor,
                       eta: Optional[torch.Tensor] = None,
                       theta: Optional[torch.Tensor] = None) -> torch.Tensor:
    """|Psi> = sum_i c_i |C_i>. states [..., N, D] real, r [..., N].

    Returns complex [..., D]. Phases create interference: theta_i = pi
    flips expert i's contribution sign instead of merely reweighting it.
    """
    if states.shape[-2] != r.shape[-1]:
        raise ValueError(f"states experts {states.shape[-2]} != r {r.shape[-1]}")
    c, _z = aqcs_coefficients(r, eta, theta)
    return torch.einsum("...n,...nd->...d", c, states.float().to(c.dtype))


class AQCSCombine(nn.Module):
    """Learnable phases theta and log-eta (zero-init => eta=1).

    Theta is small-nonzero-init (0.01*sin(i), deterministic), NOT zero:
    at theta=0 the phase gradient of any magnitude/real-part loss is
    exactly 0 (d|Psi|^2/dtheta_i = 2Re[Psi* i c_i s_i] = 0 for real Psi),
    so zero-init phases would be a stationary, inert point. The exact
    identity case is functional: theta=0, eta=1, L2-normalized r =>
    classical combine (aqcs_superposition). Module init is near-identity
    (~1e-4 relative), declared, and grad flows to theta/log_eta.
    """

    def __init__(self, num_experts: int = NUM_EXPERTS):
        super().__init__()
        idx = torch.arange(num_experts, dtype=torch.float32)
        self.theta = nn.Parameter(0.01 * torch.sin(idx + 1.0))
        self.log_eta = nn.Parameter(torch.zeros(num_experts))

    def forward(self, states: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return aqcs_superposition(states, r, eta=self.log_eta.exp(),
                                  theta=self.theta)


# ------------------------------------------------------------------ EEMF
def eemf_project_density(rho: torch.Tensor, projector: torch.Tensor) -> torch.Tensor:
    """Lueders: rho' = Pi rho Pi^H / Tr(Pi rho Pi^H).

    rho [..., D, D] (trace-1 for a density matrix), Pi [D, D] or [..., D, D].
    Pi = I and Tr(rho) = 1 => rho' == rho exactly.
    """
    pi = projector.to(rho.dtype)
    num = pi @ rho @ pi.mH
    denom = torch.diagonal(num, dim1=-2, dim2=-1).sum(-1)
    return num / denom.clamp_min(1e-12)[..., None, None]


def eemf_project_state(h: torch.Tensor, projector: torch.Tensor) -> torch.Tensor:
    """State form: Pi h renormalized to ||h||. Pi = I => h exactly."""
    pi = projector.to(h.dtype)
    ph = torch.einsum("...ij,...j->...i", pi, h) if pi.dim() > 2 \
        else h @ pi.mH
    scale = h.norm(dim=-1) / ph.norm(dim=-1).clamp_min(1e-12)
    return ph * scale.unsqueeze(-1)


class EEMFProjection(nn.Module):
    """Ethics-subspace projector Pi = U U^T, U [D, rank] orthonormal-init.

    Default rank = D with U = I, so Pi = I and projection is exact
    identity at init while grad still flows to U. rank < D starts from
    the first `rank` basis directions (declared non-identity: it really
    projects onto that subspace from step 0).
    """

    def __init__(self, dim: int, rank: Optional[int] = None):
        super().__init__()
        rank = dim if rank is None else int(rank)
        if not 1 <= rank <= dim:
            raise ValueError(f"eemf rank {rank} outside [1, {dim}]")
        u = torch.zeros(dim, rank)
        u[:rank, :rank] = torch.eye(rank)
        self.basis = nn.Parameter(u)  # U; Pi = U U^T

    @property
    def projector(self) -> torch.Tensor:
        return self.basis @ self.basis.mH

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return eemf_project_state(h, self.projector)

    def density(self, rho: torch.Tensor) -> torch.Tensor:
        return eemf_project_density(rho, self.projector)


# ----------------------------------------------------------- TrajectoryODE
class TrajectoryODE(nn.Module):
    """ds/dt = drive - s*tanh(w_recoil(s)); step = s + dt*ds/dt.

    Nemesis brake, literal formula: brake is bounded elementwise by |s|
    (|tanh| <= 1). With dt=1/no drive, step = s*(1-tanh(w_recoil(s))):
    sign is always preserved; it damps toward 0 where w_recoil(s) > 0
    and recoils (amplifies, capped <2x per step) where w_recoil(s) < 0.
    w_recoil is zero-init, so step(s) == s exactly at init; grad to
    w_recoil.weight is -s s^T != 0, so training can engage it.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.w_recoil = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.w_recoil.weight)

    def brake(self, s: torch.Tensor) -> torch.Tensor:
        return s * torch.tanh(self.w_recoil(s))

    def derivative(self, s: torch.Tensor,
                   drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        d = -self.brake(s)
        return d if drive is None else d + drive

    def step(self, s: torch.Tensor, dt: float = 1.0,
             drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        return s + dt * self.derivative(s, drive)

    forward = step


# ------------------------------------------------- dense-pull load penalty
def dense_pull_load_penalty(pull: torch.Tensor, cap: Optional[float] = None,
                            beta: float = 1.0,
                            capacity_factor: float = 2.0) -> torch.Tensor:
    """beta * sum_i max(0, load_i - cap)^2, load = mean pull over tokens.

    pull [..., N] (dense, all N experts every token). Default
    cap = capacity_factor / N. Penalty ONLY: the pull itself is never
    modified, masked, or zeroed -- overloaded experts get a gradient
    pushing their load down, nobody gets switched off.
    """
    n = pull.shape[-1]
    if cap is None:
        cap = capacity_factor / n
    load = pull.float().reshape(-1, n).mean(dim=0)
    excess = (load - float(cap)).clamp_min(0.0)
    return float(beta) * excess.pow(2).sum()


class DensePullLoadCap(nn.Module):
    def __init__(self, num_experts: int = NUM_EXPERTS, beta: float = 1.0,
                 capacity_factor: float = 2.0, cap: Optional[float] = None):
        super().__init__()
        self.beta = float(beta)
        self.cap = float(cap) if cap is not None \
            else float(capacity_factor) / num_experts

    def forward(self, pull: torch.Tensor) -> torch.Tensor:
        return dense_pull_load_penalty(pull, cap=self.cap, beta=self.beta)


# ------------------------------------------------------------------- hook
class Paper133Hook(nn.Module):
    """Registry hook. Master flag constructs it; each term additionally
    needs its own sub-flag (default OFF) -- terms are never stacked by
    default and apply(hidden) is always exact identity (no term is wired
    into the forward path; callers invoke one term at its hook point).
    """

    paper_id, flag = PAPER_ID, FLAG

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        super().__init__()
        cfg = dict(cfg or {})
        self.enabled = bool(cfg.get(FLAG, False))
        terms = set(cfg.get("paper133_terms") or ())
        unknown = terms - set(SUBFLAGS)
        if unknown:
            raise ValueError(f"unknown paper133 terms {sorted(unknown)}; "
                             f"valid {sorted(SUBFLAGS)}")
        self.term_enabled = {
            name: bool(cfg.get(subflag, False)) or name in terms
            for name, subflag in SUBFLAGS.items()
        }
        dim = int(cfg.get("hidden_dim", cfg.get("hidden", 64)))
        n = int(cfg.get("num_experts", NUM_EXPERTS))
        # Constructed only when the term is on: master-on/all-off adds
        # zero parameters, so default state_dict is unchanged.
        self.aqcs_mod = AQCSCombine(n) if self.term_enabled["aqcs"] else None
        self.eemf_mod = EEMFProjection(
            dim, rank=cfg.get("paper133_eemf_rank")) \
            if self.term_enabled["eemf"] else None
        self.ode_mod = TrajectoryODE(dim) \
            if self.term_enabled["trajectory_ode"] else None
        self.load_mod = DensePullLoadCap(
            n, beta=float(cfg.get("paper133_load_beta", 1.0)),
            capacity_factor=float(cfg.get("paper133_capacity_factor", 2.0)),
            cap=cfg.get("paper133_load_cap")) \
            if self.term_enabled["load_balance"] else None

    def _require(self, term: str) -> None:
        if not self.enabled:
            raise RuntimeError(f"paper 133 hook disabled ({FLAG}=False)")
        if not self.term_enabled[term]:
            raise RuntimeError(
                f"paper 133 term '{term}' disabled ({SUBFLAGS[term]}=False); "
                "terms are individually ablated, never stacked by default")

    def apply(self, hidden: torch.Tensor) -> torch.Tensor:
        """Forward-path identity: no 133 term runs inside apply()."""
        return hidden

    def aqcs(self, states: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        self._require("aqcs")
        return self.aqcs_mod(states, r)

    def eemf_state(self, h: torch.Tensor) -> torch.Tensor:
        self._require("eemf")
        return self.eemf_mod(h)

    def eemf_density(self, rho: torch.Tensor) -> torch.Tensor:
        self._require("eemf")
        return self.eemf_mod.density(rho)

    def trajectory_step(self, s: torch.Tensor, dt: float = 1.0,
                        drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        self._require("trajectory_ode")
        return self.ode_mod.step(s, dt=dt, drive=drive)

    def load_penalty(self, pull: torch.Tensor) -> torch.Tensor:
        self._require("load_balance")
        return self.load_mod(pull)
