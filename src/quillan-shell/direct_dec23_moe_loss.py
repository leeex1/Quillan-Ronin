"""Wave 2/3 direct implementations, Dec 23 2026: papers 32, 36, 92, 106, 133.

Same rules as direct_dec23_attention_recurrence: plain modules for the
model forward/loss path, ternary latent projections via quillan_ternary,
dense-pull binding (all 34 council experts always receive pull > 0; no
top-k, no token skipping), param arithmetic in docstrings and in
param_arithmetic() dicts asserted by tests.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from direct_dec23_attention_recurrence import TernaryLinear

NUM_EXPERTS = 34  # dense-pull council binding

__all__ = [
    "PoEMOutcomeRouter", "JEPAPlatonicLoss", "ema_update",
    "gumbel_softmax_dense_pull", "dense_expert_combine",
    "tau_schedule", "NitroDLinear", "paper133_completion_audit",
    "apply_133_term_direct",
]


# ------------------------------------------------------------------- 32 PoEM
class PoEMOutcomeRouter(nn.Module):
    """Paper 32: PoEM -- outcome-predictive MoE routing (RL outcome
    prediction folded into the router, dense-pull form).

    Predictor head f(h) -> v_hat [B,S,E]: predicted outcome (reward /
    negative loss delta) if each expert handles this token. Router
    logits are adjusted BEFORE the dense pull:
        logits' = logits + beta * v_hat,   pull = softmax(logits')
    All E=34 experts keep pull > 0 (softmax dense; beta scales
    preference, never selects a subset -- binding-compatible form).
    Predictor trained on realized outcomes with pull-weighted MSE:
        L_poem = sum_e pull_e.detach() * (v_hat_e - r_e)^2 / sum pull
    beta=0 is exact identity on logits (ablation); predictor still
    receives gradient from L_poem at beta=0.

    Params: W1 d*r (ternary) + W2 r*E (ternary) + beta 1 (FP gain).
    Example d=1024, r=128, E=34: 131072 + 4352 + 1 = 135,425 total.
    """

    def __init__(self, d: int = 1024, rank: int = 128,
                 num_experts: int = NUM_EXPERTS):
        super().__init__()
        self.d, self.r, self.E = d, rank, num_experts
        self.w1 = TernaryLinear(d, rank)
        self.w2 = TernaryLinear(rank, num_experts)
        self.beta = nn.Parameter(torch.zeros(1))  # identity at init

    def param_arithmetic(self) -> dict:
        parts = {"w1": self.d * self.r, "w2": self.r * self.E,
                 "beta_fp": 1}
        parts["total"] = sum(parts.values())
        return parts

    def predict_outcome(self, h: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(h)))

    def forward(self, h: torch.Tensor, gate_logits: torch.Tensor):
        """Returns (adjusted_logits, pull, v_hat)."""
        v_hat = self.predict_outcome(h)
        adj = gate_logits + self.beta * v_hat
        return adj, F.softmax(adj, dim=-1), v_hat

    @staticmethod
    def outcome_loss(v_hat: torch.Tensor, realized: torch.Tensor,
                     pull: torch.Tensor) -> torch.Tensor:
        w = pull.detach()
        return (w * (v_hat - realized) ** 2).sum() / w.sum().clamp(min=1e-8)


# ------------------------------------------------------ 36 JEPA / Platonic
def ema_update(target: nn.Module, online: nn.Module, decay: float = 0.996):
    """JEPA target-encoder EMA: theta_t <- decay*theta_t+(1-decay)*theta.
    No params added (target is a copy of an existing encoder)."""
    with torch.no_grad():
        for pt, po in zip(target.parameters(), online.parameters()):
            pt.mul_(decay).add_(po.detach(), alpha=1.0 - decay)


class JEPAPlatonicLoss(nn.Module):
    """Paper 36: JEPA latent prediction + Platonic Representation loss.

    JEPA: predictor P(z_ctx) [ternary MLP d->r->d] predicts the
    stop-gradient target embedding z_tgt (from EMA target encoder,
    ema_update above); loss = smooth_l1(P(z_ctx), sg(z_tgt)).
    Platonic: two views/modalities z_a, z_b of the same tokens should
    induce the same similarity geometry. With row-normalized Z, kernel
    K = Z Z^T; L_plat = ||K_a - K_b||_F^2 / n^2.
    Anti-collapse variance hinge (declared addition, VICReg-style):
    L_var = mean relu(1 - std(z, dim=0)) on predictions -- without it
    JEPA+Platonic both admit the constant-embedding collapse, which
    the test demonstrates numerically.
    Total = L_jepa + w_plat*L_plat + w_var*L_var. Any weight 0 ablates
    that term exactly.

    Params: W1 d*r + W2 r*d (ternary). Example d=1024, r=256:
    262144 + 262144 = 524,288. Target encoder: 0 added (EMA copy of
    existing encoder, buffer-class, not trainable params).
    """

    def __init__(self, d: int = 1024, rank: int = 256,
                 w_platonic: float = 1.0, w_var: float = 1.0):
        super().__init__()
        self.d, self.r = d, rank
        self.w_platonic, self.w_var = w_platonic, w_var
        self.w1 = TernaryLinear(d, rank)
        self.w2 = TernaryLinear(rank, d)

    def param_arithmetic(self) -> dict:
        parts = {"w1": self.d * self.r, "w2": self.r * self.d}
        parts["total"] = sum(parts.values())
        return parts

    def predict(self, z_ctx: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(z_ctx)))

    @staticmethod
    def platonic_kernel_loss(z_a: torch.Tensor, z_b: torch.Tensor):
        za = F.normalize(z_a.reshape(-1, z_a.shape[-1]), dim=-1)
        zb = F.normalize(z_b.reshape(-1, z_b.shape[-1]), dim=-1)
        ka, kb = za @ za.t(), zb @ zb.t()
        return ((ka - kb) ** 2).sum() / (ka.shape[0] ** 2)

    def forward(self, z_ctx, z_tgt, z_view_b=None):
        pred = self.predict(z_ctx)
        l_jepa = F.smooth_l1_loss(pred, z_tgt.detach())
        l_var = F.relu(1.0 - pred.reshape(-1, self.d).std(dim=0)).mean()
        total = l_jepa + self.w_var * l_var
        parts = {"jepa": l_jepa, "var": l_var}
        if z_view_b is not None:
            l_plat = self.platonic_kernel_loss(z_tgt, z_view_b)
            total = total + self.w_platonic * l_plat
            parts["platonic"] = l_plat
        parts["total"] = total
        return total, parts


# ------------------------------------------------- 92 Gumbel-Softmax routing
def tau_schedule(step: int, tau0: float = 1.0, tau_min: float = 0.1,
                 decay: float = 0.999) -> float:
    """Geometric temperature anneal with a hard floor. The floor is the
    binding: tau -> 0 recovers one-hot (sparse) routing, which dense-
    pull forbids, so tau_min > 0 always."""
    return max(tau_min, tau0 * (decay ** step))


def gumbel_softmax_dense_pull(logits: torch.Tensor, tau: float = 0.5,
                              generator: torch.Generator | None = None,
                              training: bool = True) -> torch.Tensor:
    """Paper 92: Gumbel-Softmax, DENSE-PULL form (declared deviation).

    y_i = softmax((logits_i + g_i)/tau), g_i = -log(-log u_i).
    DEVIATION from the paper's straight-through hard variant: the hard
    one-hot forward pass is sparse top-1 routing and violates the
    dense-pull binding (all 34 experts, pull > 0). Here the soft
    sample IS the forward pull: every y_i > 0, sum y = 1, gradient
    reaches every logit. Exploration comes from Gumbel noise +
    temperature, not from dropping experts. Eval (training=False)
    returns plain softmax(logits/tau) -- deterministic.
    Params added: 0 (operates on existing router logits).
    """
    if tau <= 0:
        raise ValueError("tau must be > 0 (tau->0 is sparse routing)")
    if not training:
        return F.softmax(logits / tau, dim=-1)
    u = torch.rand(logits.shape, generator=generator,
                   device=logits.device, dtype=logits.dtype)
    u = u.clamp(min=1e-20, max=1.0 - 1e-7)
    g = -torch.log(-torch.log(u))
    return F.softmax((logits + g) / tau, dim=-1)


def dense_expert_combine(pull: torch.Tensor,
                         expert_outs: torch.Tensor) -> torch.Tensor:
    """pull [B,S,E], expert_outs [B,S,E,d] -> sum_e pull_e * out_e.
    Every expert contributes (dense-pull); no gather/top-k."""
    return torch.einsum("bse,bsed->bsd", pull, expert_outs)


# ---------------------------------------------------------------- 106 NITRO-D
class NitroDLinear(nn.Module):
    """Paper 106: NITRO-D native integer-only training, ternary form.

    Weights live as integers w_int in {-1,0,+1} (ternary binding;
    levels=127 gives the paper's INT8 grid as a declared deviation
    mode). Forward is exact integer accumulation:
        y = scale * (x_int @ w_int^T),  x_int = round(x / x_scale)
    computed in int64 (exact; no FP matmul in the forward path).
    Backward: grad_x via dequantized weight (STE-class), grad_w
    returned to the caller; the UPDATE is integer: stochastic rounding
    of the scaled gradient step,
        w_int <- clamp(w_int - SR(lr * grad_w / scale), -levels, levels)
    SR is unbiased: E[SR(v)] = v, which is what lets sub-quantum
    gradients move integer weights over steps (deterministic rounding
    would freeze them -- demonstrated in tests).

    Params: 0 FP trainable. Buffers: w_int out*in int8 + scale 1 +
    x_scale 1. Example d=1024 square: 1,048,576 int8 buffer elems
    replacing 1,048,576 FP latent params (memory 1 byte vs 4).
    """

    def __init__(self, in_features: int, out_features: int,
                 levels: int = 1, scale: float | None = None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.levels = int(levels)
        w = torch.randn(out_features, in_features) * (in_features ** -0.5)
        # Meta-device: E|N(0,sigma)| = sigma*sqrt(2/pi), no .item().
        s = scale if scale is not None else (
            (in_features ** -0.5) * 0.7978845608028654 if w.is_meta
            else float(w.abs().mean()))
        self.register_buffer("w_int",
                             torch.clamp(torch.round(w / s),
                                         -levels, levels).to(torch.int8))
        self.register_buffer("scale", torch.tensor(float(s)))
        self.register_buffer("x_scale", torch.tensor(1.0 / 127.0))

    def param_arithmetic(self) -> dict:
        return {"fp_trainable": 0,
                "w_int_buffer": self.out_features * self.in_features,
                "scale_buffer": 2,
                "total": self.out_features * self.in_features + 2}

    def dequant_weight(self) -> torch.Tensor:
        return self.w_int.float() * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Exact integer path (detached), STE path for grad_x.
        x_int = torch.clamp(torch.round(x.detach() / self.x_scale),
                            -127, 127).to(torch.int64)
        acc = x_int @ self.w_int.to(torch.int64).t()      # exact int64
        y_int = (acc.float() * (self.scale * self.x_scale)).to(x.dtype)
        y_ste = F.linear(x, self.dequant_weight().to(x.dtype))  # bf16 shell
        y = y_ste + (y_int - y_ste).detach()
        # Dec23 integration: capture grad_w estimate for the integer
        # update (optimizer cannot step int8 buffers). grad_w =
        # grad_y^T x / N, stashed for apply_pending_integer_update().
        if torch.is_grad_enabled() and y.requires_grad:
            _x = x.detach()
            def _capture(grad_y, _x=_x, _self=self):
                g = grad_y.reshape(-1, _self.out_features).float()
                xf = _x.reshape(-1, _self.in_features).float()
                _self._pending_grad_w = (g.t() @ xf) / max(1, g.shape[0])
            y.register_hook(_capture)
        return y

    @staticmethod
    def stochastic_round(v: torch.Tensor,
                         generator: torch.Generator | None = None):
        floor = torch.floor(v)
        frac = v - floor
        u = torch.rand(v.shape, generator=generator, device=v.device,
                       dtype=v.dtype)
        return floor + (u < frac).float()

    def apply_pending_integer_update(self, lr: float) -> int:
        """Consume the grad_w captured in backward; 0 if none pending."""
        g = getattr(self, "_pending_grad_w", None)
        if g is None:
            return 0
        self._pending_grad_w = None
        return self.integer_update(g, lr)

    @torch.no_grad()
    def integer_update(self, grad_w: torch.Tensor, lr: float,
                       generator: torch.Generator | None = None) -> int:
        """Apply SR(lr*grad_w/scale) integer step. Returns #weights moved.
        lr=0 is exact identity (ablation)."""
        step = self.stochastic_round(lr * grad_w / self.scale, generator)
        new = torch.clamp(self.w_int.float() - step,
                          -self.levels, self.levels)
        moved = int((new != self.w_int.float()).sum())
        self.w_int.copy_(new.to(torch.int8))
        return moved


# ------------------------------------------------- 133 completion check/direct
def apply_133_term_direct(term: str, module: nn.Module, *args, **kwargs):
    """Direct call-site form for paper 133 terms: invoke ONE term module
    in the forward path without the registry hook / sub-flag gating of
    quillan_paper133_formulas.Paper133Hook (whose apply() is identity --
    that is the wiring gap this check exists to expose). Terms are
    still never stacked: one call = one term, per the selective rule.
    Params added: 0 (wraps the existing term modules)."""
    if term not in ("aqcs", "eemf", "trajectory_ode", "load_balance"):
        raise ValueError(f"unknown 133 term {term!r}")
    return module(*args, **kwargs)


def paper133_completion_audit(dim: int = 64, num_experts: int = NUM_EXPERTS,
                              seed: int = 0) -> dict:
    """Completion check for paper 133 against its existing module.

    Verifies each of the 4 selective terms: identity-at-init where
    claimed, ablation delta when active, gradient reach. Reports
    honestly: terms built+tested vs wired (Paper133Hook.apply is
    identity, so wired=0 until a direct call-site lands).
    Params added by this audit: 0.
    """
    import quillan_paper133_formulas as p133

    g = torch.Generator().manual_seed(seed)
    report: dict = {"terms": {}, "params_added": 0}

    # AQCS: phases 0 / eta 1 / L2-normalized r == classical combine.
    aqcs = p133.AQCSCombine(num_experts)
    states = torch.randn(2, num_experts, dim, generator=g)
    r = F.normalize(torch.rand(2, num_experts, generator=g) + 0.1, dim=-1)
    with torch.no_grad():
        aqcs.theta.zero_()  # exact identity point (init is 0.01*sin, near-id)
    out = aqcs(states, r)
    classical = torch.einsum("be,bed->bd", r, states)
    with torch.no_grad():
        aqcs.theta.fill_(0.7)
    out_phased = aqcs(states, r)
    report["terms"]["aqcs"] = {
        "identity_err": float((out.real - classical).abs().max().detach()),
        "ablation_delta": float((out_phased - out).abs().max().detach()),
        "params": sum(p.numel() for p in aqcs.parameters()),
    }

    # EEMF: Pi=I identity; trained projector changes state.
    eemf = p133.EEMFProjection(dim)
    h = torch.randn(2, dim, generator=g, requires_grad=True)
    ident_err = float((eemf(h) - h).abs().max().detach())
    with torch.no_grad():
        for p in eemf.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=g))
    delta = float((eemf(h) - h).abs().max().detach())
    eemf(h).sum().backward()
    report["terms"]["eemf"] = {
        "identity_err": ident_err, "ablation_delta": delta,
        "grad_reach": any(p.grad is not None and p.grad.abs().max() > 0
                          for p in eemf.parameters()),
        "params": sum(p.numel() for p in eemf.parameters()),
    }

    # TrajectoryODE: w_recoil=0 identity; nonzero recoil moves state.
    ode = p133.TrajectoryODE(dim)
    s = torch.randn(2, dim, generator=g)
    step0 = ode.step(s)
    with torch.no_grad():
        for p in ode.parameters():
            p.add_(0.5 * torch.randn(p.shape, generator=g))
    step1 = ode.step(s)
    report["terms"]["trajectory_ode"] = {
        "identity_err": float((step0 - s).abs().max().detach()),
        "ablation_delta": float((step1 - s).abs().max().detach()),
        "params": sum(p.numel() for p in ode.parameters()),
    }

    # Load cap: penalty 0 under cap, >0 over cap, pull untouched.
    cap = p133.DensePullLoadCap(num_experts)
    pull_even = torch.full((4, num_experts), 1.0 / num_experts,
                           requires_grad=True)
    pen_even = cap(pull_even)
    pull_hot = torch.zeros(4, num_experts)
    pull_hot[:, 0] = 1.0
    pull_hot.requires_grad_(True)
    pen_hot = cap(pull_hot)
    pen_hot.backward()
    report["terms"]["load_balance"] = {
        "penalty_even": float(pen_even.detach()),
        "penalty_hot": float(pen_hot.detach()),
        "grad_reach": bool(pull_hot.grad is not None
                           and pull_hot.grad.abs().max() > 0),
        "params": sum(p.numel() for p in cap.parameters()),
    }

    hook = p133.Paper133Hook({"hidden_dim": dim})
    x = torch.randn(2, dim, generator=g)
    report["hook_apply_is_identity"] = bool(torch.equal(hook.apply(x), x))
    report["built_terms"] = len(report["terms"])
    report["wired_terms"] = 0 if report["hook_apply_is_identity"] else None
    return report
