#!/usr/bin/env python3
"""Canonical implementations of the formulas that were duplicated between
``quillan_core_lane1`` (numpy/scalar), ``quillan_knowledge_lane3`` (torch)
and, for E_ICE, ``quillan_knowledge_lane2``.

This module is the ONE implementation.  The lane modules re-export or wrap
these functions with their historical names/signatures; they contain no
second copy of the math.

Dispatch contract
-----------------
- Tensor input  -> torch computation, differentiable (autograd) wherever the
  formula is differentiable; sorting/quantile pieces are piecewise-constant
  in their indices, exactly as in the lane3 originals.
- Scalar / list / numpy input -> the exact scalar/numpy expression from the
  original lane (no estimator, no approximation), returning float/ndarray.
- Torch is imported opportunistically: without it the scalar/numpy paths
  still work (preserving core_lane1's numpy-only usability); tensor paths
  and ``EICE.monte_carlo`` then raise.

Semantic differences found between the duplicates, and what was kept
--------------------------------------------------------------------
TOKEN_LATENCY (id13/C13): identical math.  Argument ORDER differed
  (core: t_seq,t_par,n_nodes,v_lm6=1,kappa=1,delta_diff=0; lane3:
  v_lm6,t_seq,t_par,n_nodes,kappa,delta_diff, all required).  Canonical
  keeps the core order/defaults; the lane3 shim reorders.  Lane3's explicit
  ``comm=0 if n_nodes==1`` is redundant (log 1 = 0) and dropped.  Core's
  ``max(...)/v`` kept over lane3's ``(1/v)*max(...)`` (can differ by 1 ulp).
DNNL Erlang-C (id16/C16): identical math; tail written core-style
  ``a**c/c! * c/(c-a)`` vs lane3 ``a**c/(c!*(1-rho))`` -- algebraically
  equal.  Wait formula identical; only the warden parameter name differed
  (``i_warden`` core vs ``warden_interrupt`` lane3).  Canonical name is
  ``dnnl_queue_wait(..., i_warden=...)`` with ``warden_interrupt`` accepted
  as a keyword alias; lane3 shim keeps its exact signature.
JHFR IB (id17/C17): same loss skeleton, different MI inputs, tether
  normalisation and defaults.  Core: caller-supplied exact I(X;Z), I(Z;Y),
  tether ``||Z-Zc||^2`` summed over all entries, xi default 1.0, returns
  ``(loss, analytic grad)``.  Lane3: I(X;Z) = diagonal-Gaussian KL,
  I(Z;Y) >= H(Y)-CE variational lower bound (declared), tether
  batch-mean of per-row squared norm, xi default 0.1, returns dict.
  Canonical: one primitive ``jhfr_ib_loss(i_xz, i_zy, z, z_council, beta,
  xi, tether_reduction)`` (core defaults) plus ``jhfr_ib_components(...)``
  computing lane3's KL/LB estimators and feeding the same primitive with
  ``tether_reduction="batch_mean"`` and xi=0.1.  Both entry points keep
  their exact historical behaviour through shims.  Core's exact
  ``mutual_information`` (no lane3 counterpart) also lives here.
LMCB (id18/C18): identical energy; both symmetrise coupling and zero its
  diagonal.  Core allowed any number of states A and returned
  ``(energy, grad)``; lane3 enforced exactly 34 states and returned a
  tensor.  Canonical allows any A (the 34-expert constraint is a lane3
  binding rule, enforced in its shim, not part of the formula) and
  provides ``lmcb_binding_energy`` / ``lmcb_binding_grad`` /
  ``lmcb_binding_energy_and_grad`` / ``lmcb_binding_step``.
JSSC W2 (id19/C19): three different objects.  Core: exact weighted
  discrete OT in N-D under metric tensor g (scipy LP; exact 1-D quantile
  form without scipy; N-D without scipy raised).  Lane3: ``w2_1d`` exact
  equal-n unweighted empirical W2 (sorted pairing, differentiable) and
  ``w2_gaussian`` which despite its name returns W2**2, not W2.
  Canonical keeps all three, naming the Gaussian one honestly
  ``wasserstein2_gaussian_squared`` (lane3 shim ``w2_gaussian`` preserves
  the squared semantics).  Two core defects fixed and declared: (1) the
  no-scipy 1-D fallback silently IGNORED the metric -- canonical applies
  g[0,0] there too, matching the scipy branch; (2) weights were assumed
  to be probability weights summing to 1 (other equal totals crashed or
  misbehaved) -- canonical handles any equal positive total mass and
  raises ValueError on negative weights / unequal totals (previously an
  LP-infeasibility RuntimeError or IndexError).  Tensor input to
  ``jssc_wasserstein2`` is supported for the 1-D quantile form
  (differentiable in the support points, weights constant); N-D tensor
  OT raises, directing callers to the numpy exact solver / ``w2_1d``.
QPS Riccati (id20/C20): same recursion, four differences.  (a) E_Omega
  scaling: core ``1+e_omega``, lane3 ``1+abs(e_omega)``.  Canonical keeps
  lane3's ``1+abs(...)``: E_Omega is a load (>= 0 physically; identical
  there), and a negative signed scale could flip Q/R indefinite and
  produce silent garbage.  This changes core ``qps_solve`` only for
  e_omega < 0.  (b) Validation: lane3 required R positive-definite and Q
  PSD (registry C20 caveat), core checked nothing.  Canonical validates
  in both ``qps_solve`` and ``qps_riccati_recursion`` (invalid inputs now
  raise ValueError instead of solving garbage).  (c) Return shape: core
  ``qps_solve`` returns (final P, gain from final P); lane3
  ``riccati_recursion`` returns (list of P after each step, list of gains
  computed from the P BEFORE each step) -- so lane3 ``ks[-1]`` is not the
  gain of ``ps[-1]`` except at convergence.  Both shapes preserved.
  (d) Core allowed horizon=0 (P=Q_scaled); lane3 required steps>=1.
  Both preserved per entry point; negative horizon now raises.
LRPP boost (NextVerse variant): identical math
  ``C + sum(A*alpha*rho)/(1+kappa)``.  Core: rho defaults to ones, kappa
  defaults 0, numpy sum.  Lane3: rho/kappa required, length-checked,
  python sum.  Canonical ``lrpp_boost`` has core defaults and lane3's
  length check for sequence inputs; list inputs use the python sum,
  ndarray inputs the numpy sum, tensor inputs are differentiable.
E_ICE: lane3 dataclass (compute-time clamping of coherence/attention/
  latency, gamma_ceiling parameter, monte_carlo) vs lane2 plain class
  (construction-time clamping incl. depth>=0 int, entropy_min>=1 int,
  scale_factor>=1, method names compute_I_S/compute_Gamma_max/
  compute_E_omega).  Canonical is the lane3 dataclass plus lane2's
  compute_* aliases and class constants (KB/T/TEMP_K/CEILING/LANDAUER).
  The lane2 shim subclasses it and applies lane2's construction clamping
  before delegating, so lane2 callers see identical values; direct
  canonical use keeps lane3 semantics (e.g. negative depth is not
  clamped, scale_factor < 1 is honoured).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar, Optional

import numpy as np

try:  # tensor paths are differentiable where the formula allows it
    import torch
    import torch.nn.functional as _F
except ImportError:  # scalar/numpy exact paths remain available
    torch = None
    _F = None

N_COUNCIL = 34
NUM_EXPERTS = 34

__all__ = [
    "N_COUNCIL", "NUM_EXPERTS",
    "token_latency", "erlang_c", "dnnl_queue_wait", "dnnl_wait",
    "mutual_information", "jhfr_tether", "jhfr_ib_loss",
    "jhfr_ib_components",
    "lmcb_binding_energy", "lmcb_binding_grad",
    "lmcb_binding_energy_and_grad", "lmcb_binding_step",
    "w2_1d", "wasserstein2_gaussian_squared", "w2_gaussian_squared",
    "jssc_wasserstein2",
    "qps_riccati_step", "qps_riccati_recursion", "riccati_recursion",
    "qps_solve",
    "lrpp_boost",
    "KB", "TEMP_K", "LANDAUER", "EICE",
]


def _is_tensor(x) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _any_tensor(*xs) -> bool:
    return any(_is_tensor(x) for x in xs)


def _value(x) -> float:
    """Scalar value for validation only (never used in the math)."""
    if _is_tensor(x):
        return float(x.detach().reshape(()))
    return float(x)


def _a(x):
    return np.asarray(x, dtype=float)


def _promote_tensors(*xs):
    """Convert xs to tensors sharing the promoted dtype of tensor inputs."""
    tensors = [x for x in xs if _is_tensor(x)]
    dtype = tensors[0].dtype
    for t in tensors[1:]:
        dtype = torch.promote_types(dtype, t.dtype)
    if not dtype.is_floating_point:
        dtype = torch.get_default_dtype()
    device = tensors[0].device
    return [x.to(dtype) if _is_tensor(x)
            else torch.as_tensor(x, dtype=dtype, device=device) for x in xs]


# ---------------------------------------------------------- id13/C13 latency
def token_latency(t_seq, t_par, n_nodes, v_lm6=1.0, kappa=1.0,
                  delta_diff=0.0):
    """L = max(T_seq + T_par/N, kappa*N*log N)/v_LM6 + delta_diff.

    Scalar inputs: exact float (core_lane1 expression).  Tensor inputs:
    differentiable torch result (max is piecewise, subgradient at the kink).
    """
    if _value(n_nodes) < 1 or _value(v_lm6) <= 0:
        raise ValueError("n_nodes>=1, v_lm6>0")
    if _any_tensor(t_seq, t_par, v_lm6, kappa, delta_diff):
        ts, tp, v, k, d = _promote_tensors(t_seq, t_par, v_lm6, kappa,
                                            delta_diff)
        comm = k * n_nodes * math.log(n_nodes)  # log(1)=0: no special case
        return torch.maximum(ts + tp / n_nodes, comm) / v + d
    return (max(t_seq + t_par / n_nodes,
                kappa * n_nodes * math.log(n_nodes)) / v_lm6) + delta_diff


# ---------------------------------------------------------- id16/C16 DNNL queue
def erlang_c(c, lam, mu):
    """Exact Erlang-C P(wait) for M/M/c, offered load a=lam/mu < c.

    Differentiable in lam/mu when they are tensors.
    """
    if c < 1 or _value(mu) <= 0 or _value(lam) < 0:
        raise ValueError("c>=1, mu>0, lam>=0")
    a = lam / mu
    if _value(a) >= c:
        raise ValueError("unstable queue: lam/mu >= c")
    terms = sum(a ** k / math.factorial(k) for k in range(c))
    tail = a ** c / math.factorial(c) * c / (c - a)
    return tail / (terms + tail)


def dnnl_queue_wait(c, lam, mu, i_warden=0.0, dt_scan=0.0, *,
                    warden_interrupt=None):
    """W_q = C(c,rho)/(c*mu-lam) + I_w*dt_scan.  rho=lam/(c*mu).

    ``warden_interrupt`` is the knowledge_lane3 name for ``i_warden``,
    accepted as a keyword alias.
    """
    if warden_interrupt is not None:
        i_warden = warden_interrupt
    return erlang_c(c, lam, mu) / (c * mu - lam) + i_warden * dt_scan


dnnl_wait = dnnl_queue_wait  # knowledge_lane3 name


# ---------------------------------------------------------- id17/C17 JHFR / IB
def mutual_information(joint):
    """Exact I(X;Y) (nats) from a joint pmf matrix.

    Numpy/list input returns float (core_lane1 expression); tensor input
    returns a differentiable tensor (gradient is the exact derivative on
    entries with p>0, 0 on p==0 entries).
    """
    if _is_tensor(joint):
        p = joint
        if bool((p < 0).any()) or abs(_value(p.sum()) - 1) > 1e-6:
            raise ValueError("joint pmf")
        px, py = p.sum(1, keepdim=True), p.sum(0, keepdim=True)
        ratio = (p / (px @ py)).clamp_min(1e-300)
        return torch.where(p > 0, p * ratio.log(),
                           torch.zeros_like(p)).sum()
    p = _a(joint)
    if (p < 0).any() or abs(p.sum() - 1) > 1e-6:
        raise ValueError("joint pmf")
    px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / (px @ py)[nz])).sum())


def jhfr_tether(z, z_council, reduction="sum"):
    """||Z-Z_council||^2 term.  reduction="sum": sum over all entries
    (core_lane1).  reduction="batch_mean": mean over batch of per-row
    squared norm, i.e. ``(z-zc).pow(2).sum(-1).mean()`` (knowledge_lane3,
    z is [batch, dim])."""
    if _any_tensor(z, z_council):
        d = _promote_tensors(z, z_council)
        sq = (d[0] - d[1]).pow(2)
        if reduction == "sum":
            return sq.sum()
        if reduction == "batch_mean":
            return sq.sum(-1).mean()
        raise ValueError(f"unknown tether reduction {reduction!r}")
    d = _a(z) - _a(z_council)
    if reduction == "sum":
        return float(d.ravel() @ d.ravel())
    if reduction == "batch_mean":
        return float((d ** 2).sum(-1).mean())
    raise ValueError(f"unknown tether reduction {reduction!r}")


def jhfr_ib_loss(i_xz, i_zy, z, z_council, beta=1.0, xi=1.0,
                 tether_reduction="sum"):
    """L_IB = I(X;Z) - beta*I(Z;Y) + xi*tether(Z, Z_council).  (id17/C17)

    The MI terms are inputs: exact values (e.g. ``mutual_information``,
    core_lane1 style) or estimators (``jhfr_ib_components``, lane3 style).
    No estimator is invented here.  Return type follows the inputs
    (float for scalar/numpy, differentiable tensor for tensor inputs).
    """
    return i_xz - beta * i_zy + xi * jhfr_tether(z, z_council,
                                                 tether_reduction)


def jhfr_ib_components(mu, logvar, y_logits, y, z, z_council,
                       beta=1.0, xi=0.1):
    """knowledge_lane3 JHFR: I(X;Z) exact KL for diagonal Gaussian
    q(z|x) vs N(0,I); I(Z;Y) >= H(Y)-CE declared variational lower bound;
    tether batch-mean.  Returns dict(loss, i_xz, i_zy_lb, tether) of
    differentiable tensors, computed through ``jhfr_ib_loss``."""
    if torch is None:
        raise RuntimeError("jhfr_ib_components requires torch")
    i_xz = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1).mean()
    ce = _F.cross_entropy(y_logits, y)
    p = torch.bincount(y, minlength=y_logits.shape[-1]).float()
    p = p / p.sum()
    h_y = -(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum()
    i_zy_lb = h_y - ce
    tether = jhfr_tether(z, z_council, "batch_mean")
    loss = jhfr_ib_loss(i_xz, i_zy_lb, z, z_council, beta=beta, xi=xi,
                        tether_reduction="batch_mean")
    return {"loss": loss, "i_xz": i_xz, "i_zy_lb": i_zy_lb,
            "tether": tether}


# ---------------------------------------------------------- id18/C18 LMCB
def _sym_zero_diag(m):
    """Symmetrise coupling and zero its diagonal (canon constraints,
    enforced by construction in both lanes)."""
    if _is_tensor(m):
        m = 0.5 * (m + m.T)
        return m - torch.diag(torch.diag(m))
    m = 0.5 * (m + m.T)
    np.fill_diagonal(m, 0.0)
    return m


def lmcb_binding_energy(states, coupling, theta):
    """E = -1/2 sum_{a!=b} s_a^T M_ab s_b - sum_a theta_a^T s_a.  (id18/C18)

    states [A,D], coupling [A,A] (scalar cross-modal blocks), theta [A,D].
    Any A; the all-34 constraint is enforced by the lane3 shim, not here.
    Tensor input -> differentiable scalar tensor; numpy/list -> float.
    """
    if _any_tensor(states, coupling, theta):
        s, m, th = _promote_tensors(states, coupling, theta)
        m = _sym_zero_diag(m)
        gram = s @ s.T                      # [A,A] s_a^T s_b
        return -0.5 * (m * gram).sum() - (th * s).sum()
    s, m, th = _a(states), _sym_zero_diag(_a(coupling)), _a(theta)
    return -0.5 * float(np.einsum('ad,ab,bd->', s, m, s)) \
        - float((th * s).sum())


def lmcb_binding_grad(states, coupling, theta):
    """dE_bind/dstates = -M_sym0 @ states - theta (analytic; identical to
    autograd through ``lmcb_binding_energy`` for tensor inputs)."""
    if _any_tensor(states, coupling, theta):
        s, m, th = _promote_tensors(states, coupling, theta)
        return -(_sym_zero_diag(m) @ s) - th
    s, m, th = _a(states), _sym_zero_diag(_a(coupling)), _a(theta)
    return -np.einsum('ab,bd->ad', m, s) - th


def lmcb_binding_energy_and_grad(states, coupling, theta):
    """(energy, grad wrt states) -- the core_lane1 return shape."""
    return (lmcb_binding_energy(states, coupling, theta),
            lmcb_binding_grad(states, coupling, theta))


def lmcb_binding_step(states, coupling, theta, step=0.1):
    """Gradient descent on E_bind (energy-minimising binding update)."""
    g = lmcb_binding_grad(states, coupling, theta)
    if _is_tensor(states):
        return states - step * g
    return _a(states) - step * g


# ---------------------------------------------------------- id19/C19 JSSC W2
def w2_1d(a, b):
    """Exact W2 between 1-D empirical samples (equal n): sorted pairing.
    Tensor input -> differentiable tensor; numpy/list -> float."""
    if _any_tensor(a, b):
        a, b = _promote_tensors(a, b)
        if a.numel() != b.numel() or a.numel() == 0:
            raise ValueError("equal non-empty sample counts required")
        return ((a.flatten().sort().values
                 - b.flatten().sort().values) ** 2).mean().sqrt()
    a, b = _a(a).ravel(), _a(b).ravel()
    if a.size != b.size or a.size == 0:
        raise ValueError("equal non-empty sample counts required")
    return float(np.sqrt(np.mean((np.sort(a) - np.sort(b)) ** 2)))


def wasserstein2_gaussian_squared(mu1, cov1, mu2, cov2):
    """W2^2 between Gaussians:
    ||mu1-mu2||^2 + Tr(C1+C2-2(C1^1/2 C2 C1^1/2)^1/2).

    NOTE: this returns the SQUARED distance.  knowledge_lane3 called it
    ``w2_gaussian``; the value was always W2**2 (its test expects 25.0
    for a (3,4) mean shift).  The lane3 shim preserves that semantics.
    Differentiable in mu/cov (eigh-based matrix square root)."""
    if torch is None:
        raise RuntimeError("wasserstein2_gaussian_squared requires torch")
    mu1, cov1, mu2, cov2 = _promote_tensors(mu1, cov1, mu2, cov2)

    def sqrtm(m):
        vals, vecs = torch.linalg.eigh(0.5 * (m + m.T))
        return vecs @ torch.diag(vals.clamp_min(0).sqrt()) @ vecs.T

    s1 = sqrtm(cov1)
    inner = sqrtm(s1 @ cov2 @ s1)
    return (mu1 - mu2).pow(2).sum() + torch.trace(cov1 + cov2 - 2 * inner)


w2_gaussian_squared = wasserstein2_gaussian_squared


def _quantile_segments(wx_sorted, wy_sorted):
    """Merged quantile edges for 1-D exact OT.  Returns (total_mass,
    [(width, i, j), ...]) with W2^2 = sum(width*(xs[i]-ys[j])^2)/total."""
    cx, cy = np.cumsum(wx_sorted), np.cumsum(wy_sorted)
    total = float(cx[-1])
    edges = np.unique(np.concatenate([[0.0], cx, cy, [total]]))
    segments = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        mid = 0.5 * (lo + hi)
        segments.append((float(hi - lo),
                         int(np.searchsorted(cx, mid, 'right')),
                         int(np.searchsorted(cy, mid, 'right'))))
    return total, segments


def jssc_wasserstein2(x, wx, y, wy, metric=None):
    """Exact discrete W2: sqrt(min_gamma sum gamma_ij (x_i-y_j)^T g (x_i-y_j))
    s.t. gamma row/col sums = wx/wy.  (id19/C19)

    Numpy/list input: solved exactly as an LP via scipy if present, else
    the exact 1-D quantile form; N-D without scipy raises RuntimeError
    (no approximate/greedy solver is substituted).  The 1-D form applies
    the metric g[0,0] (core_lane1's fallback silently ignored it).
    Tensor input: 1-D quantile form, differentiable in x/y with weights
    treated as constants; N-D tensor input raises RuntimeError.
    Weights must be non-negative with equal positive total mass.
    """
    tensor_in = _any_tensor(x, wx, y, wy, metric)
    if tensor_in:
        x_t = x if _is_tensor(x) else torch.as_tensor(_a(x))
        y_t = y if _is_tensor(y) else torch.as_tensor(_a(y))
        if x_t.dim() == 1:
            x_t = x_t[:, None]
        if y_t.dim() == 1:
            y_t = y_t[:, None]
        if x_t.shape[1] != 1 or y_t.shape[1] != 1:
            raise RuntimeError(
                "N-D tensor OT is not differentiable here; use numpy "
                "jssc_wasserstein2 (exact LP), w2_1d, or "
                "wasserstein2_gaussian_squared")
        wx_n = _a(wx.detach().cpu().numpy() if _is_tensor(wx) else wx)
        wy_n = _a(wy.detach().cpu().numpy() if _is_tensor(wy) else wy)
        _check_ot_weights(wx_n, wy_n, x_t.shape[0], y_t.shape[0])
        g00 = 1.0 if metric is None else metric[0, 0] \
            if _is_tensor(metric) else float(_a(metric)[0, 0])
        ox = np.argsort(x_t.detach().cpu().numpy()[:, 0])
        oy = np.argsort(y_t.detach().cpu().numpy()[:, 0])
        xs = x_t[torch.as_tensor(ox, device=x_t.device), 0]
        ys = y_t[torch.as_tensor(oy, device=y_t.device), 0]
        total, segments = _quantile_segments(wx_n[ox], wy_n[oy])
        cost = sum(w * (xs[i] - ys[j]) ** 2 for w, i, j in segments)
        return (g00 * cost / total).clamp_min(0).sqrt() \
            if _is_tensor(g00) else math.sqrt(max(g00, 0.0)) \
            * (cost / total).sqrt()

    x, y, wx, wy = _a(x), _a(y), _a(wx), _a(wy)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    _check_ot_weights(wx, wy, x.shape[0], y.shape[0])
    g = np.eye(x.shape[1]) if metric is None else _a(metric)
    diff = x[:, None, :] - y[None, :, :]
    cost = np.einsum('ijd,de,ije->ij', diff, g, diff)
    try:
        from scipy.optimize import linprog
    except ImportError:
        # exact for 1-D: W2^2 = (1/m) int_0^m |F^-1-G^-1|^2 du
        if x.shape[1] != 1:
            raise RuntimeError("scipy required for ND exact OT")
        ox, oy = np.argsort(x[:, 0]), np.argsort(y[:, 0])
        xs, ys = x[ox, 0], y[oy, 0]
        total, segments = _quantile_segments(wx[ox], wy[oy])
        sq = sum(w * (xs[i] - ys[j]) ** 2 for w, i, j in segments) / total
        return math.sqrt(max(float(g[0, 0]) * sq, 0.0))
    n, m = cost.shape
    a_eq = np.zeros((n + m, n * m))
    for i in range(n):
        a_eq[i, i * m:(i + 1) * m] = 1
    for j in range(m):
        a_eq[n + j, j::m] = 1
    r = linprog(cost.ravel(), A_eq=a_eq, b_eq=np.concatenate([wx, wy]),
                bounds=(0, None), method='highs')
    if not r.success:
        raise RuntimeError(f"OT LP failed: {r.message}")
    return math.sqrt(max(r.fun / float(wx.sum()), 0.0))


def _check_ot_weights(wx, wy, n=None, m=None):
    if (n is not None and wx.shape != (n,)) or \
            (m is not None and wy.shape != (m,)):
        raise ValueError("OT weight lengths must match support sizes")
    if (wx < 0).any() or (wy < 0).any():
        raise ValueError("OT weights must be non-negative")
    if wx.sum() <= 0 or abs(wx.sum() - wy.sum()) > 1e-9 * max(wx.sum(), 1.0):
        raise ValueError("OT weights must have equal positive total mass")


# ---------------------------------------------------------- id20/C20 QPS Riccati
def qps_riccati_step(p_next, a, b, q, r):
    """P_t = A'P A - A'P B (R+B'P B)^-1 B'P A + Q.  (id20/C20) Symmetrised.
    Tensor inputs -> differentiable tensor; numpy/list -> ndarray."""
    if _any_tensor(p_next, a, b, q, r):
        p, a, b, q, r = _promote_tensors(p_next, a, b, q, r)
        k = torch.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        out = a.T @ p @ a - a.T @ p @ b @ k + q
        return 0.5 * (out + out.T)
    p, a, b, q, r = _a(p_next), _a(a), _a(b), _a(q), _a(r)
    k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    out = a.T @ p @ a - a.T @ p @ b @ k + q
    return 0.5 * (out + out.T)


def _check_qr(q_s, r_s):
    """Registry C20 caveat (knowledge_lane3): R positive-definite,
    Q positive semi-definite.  Checked on values; no gradient flows
    through the check."""
    if _is_tensor(q_s):
        r_min = float(torch.linalg.eigvalsh(
            0.5 * (r_s + r_s.T).detach()).min())
        q_min = float(torch.linalg.eigvalsh(
            0.5 * (q_s + q_s.T).detach()).min())
    else:
        r_min = float(np.linalg.eigvalsh(0.5 * (r_s + r_s.T)).min())
        q_min = float(np.linalg.eigvalsh(0.5 * (q_s + q_s.T)).min())
    if r_min <= 0:
        raise ValueError("R must be positive definite (registry C20)")
    if q_min < -1e-9:
        raise ValueError("Q must be positive semi-definite (registry C20)")


def _qps_prepare(a, b, q, r, e_omega):
    """Backend dispatch + E_Omega scaling.  Scale is 1+abs(e_omega)
    (knowledge_lane3; core_lane1 used 1+e_omega -- identical for the
    physical e_omega>=0, see module docstring)."""
    scale = 1.0 + abs(e_omega)
    if _any_tensor(a, b, q, r):
        a, b, q, r = _promote_tensors(a, b, q, r)
        q_s, r_s = q * scale, r * scale
    else:
        a, b = _a(a), _a(b)
        q_s, r_s = _a(q) * scale, _a(r) * scale
    _check_qr(q_s, r_s)
    return a, b, q_s, r_s


def qps_riccati_recursion(a, b, q, r, steps, e_omega=0.0,
                          p_terminal=None):
    """Backward Riccati recursion, knowledge_lane3 return shape:
    (ps, ks) where ps[i] is P after step i and ks[i] is the gain
    K=(R+B'PB)^-1 B'PA computed from P BEFORE step i (u=-Kx).
    Q,R scaled by 1+abs(e_omega).  steps>=1.  Tensor inputs are
    differentiable; numpy/list inputs return ndarrays."""
    if steps < 1:
        raise ValueError("steps>=1")
    a, b, q_s, r_s = _qps_prepare(a, b, q, r, e_omega)
    if p_terminal is None:
        p = q_s.clone() if _is_tensor(q_s) else q_s.copy()
    elif _is_tensor(a):
        p = _promote_tensors(p_terminal, a)[0].clone()
    else:
        p = _a(p_terminal).copy()
    ps, ks = [], []
    for _ in range(steps):
        if _is_tensor(a):
            k = torch.linalg.solve(r_s + b.T @ p @ b, b.T @ p @ a)
        else:
            k = np.linalg.solve(r_s + b.T @ p @ b, b.T @ p @ a)
        p = qps_riccati_step(p, a, b, q_s, r_s)
        ps.append(p)
        ks.append(k)
    return ps, ks


riccati_recursion = qps_riccati_recursion  # knowledge_lane3 name


def qps_solve(a, b, q, r, horizon, e_omega=0.0):
    """Backward Riccati recursion, core_lane1 return shape:
    (P0, gain K=(R+B'P0B)^-1 B'P0A for u=-Kx) with P0 after ``horizon``
    steps from P=Q_scaled (horizon=0 allowed).  Q,R dynamically scaled
    by E_Omega load as Q*(1+abs(E)), R*(1+abs(E)) (source states
    scaling, not its form -- declared; abs per knowledge_lane3).
    Tensor inputs are differentiable; numpy/list return ndarrays."""
    if horizon < 0:
        raise ValueError("horizon>=0")
    a, b, q_s, r_s = _qps_prepare(a, b, q, r, e_omega)
    p = q_s.clone() if _is_tensor(q_s) else q_s.copy()
    for _ in range(horizon):
        p = qps_riccati_step(p, a, b, q_s, r_s)
    if _is_tensor(a):
        gain = torch.linalg.solve(r_s + b.T @ p @ b, b.T @ p @ a)
    else:
        gain = np.linalg.solve(r_s + b.T @ p @ b, b.T @ p @ a)
    return p, gain


# ---------------------------------------------------------- LRPP boost variant
def lrpp_boost(c_prev, contributions, alpha, rho=None, kappa=0.0):
    """NextVerse LRPP variant: C_t = C_{t-1} + sum_a(A_a*alpha*rho_a)/(1+kappa).

    rho defaults to ones and kappa to 0 (core_lane1 reduced variant);
    sequence inputs are length-checked (knowledge_lane3).  List/tuple
    inputs use the exact python sum, ndarray inputs the numpy sum,
    tensor inputs are differentiable.  kappa is scalar (applied to the
    sum), as in both originals despite per-agent notation in the source.
    """
    if _any_tensor(c_prev, contributions, alpha, rho, kappa):
        contrib = contributions if _is_tensor(contributions) \
            else torch.as_tensor(_a(contributions))
        rho_t = torch.ones_like(contrib) if rho is None else (
            rho if _is_tensor(rho) else torch.as_tensor(
                _a(rho), dtype=contrib.dtype, device=contrib.device))
        if contrib.shape != rho_t.shape:
            raise ValueError("contributions/rho length mismatch")
        return c_prev + (contrib * alpha * rho_t).sum() / (1.0 + kappa)
    if isinstance(contributions, (list, tuple)) and \
            not isinstance(rho, np.ndarray):
        rho_seq = [1.0] * len(contributions) if rho is None else rho
        if len(contributions) != len(rho_seq):
            raise ValueError("contributions/rho length mismatch")
        return c_prev + sum(a_ * alpha * r_
                            for a_, r_ in zip(contributions, rho_seq)) \
            / (1.0 + kappa)
    rho_arr = np.ones_like(_a(contributions)) if rho is None else _a(rho)
    return c_prev + float((_a(contributions) * alpha * rho_arr).sum()) \
        / (1.0 + kappa)


# ---------------------------------------------------------- E_ICE
KB, TEMP_K = 1.380649e-23, 300.0
LANDAUER = KB * TEMP_K * math.log(2.0)


@dataclass
class EICE:
    """E_ICE full model (knowledge_lane3 dataclass semantics):
    I_S=(depth*coherence)/S_min; Gamma=1/((1-attention)*latency) capped
    at gamma_ceiling; E_Omega = I_S * Gamma^2 * kB*T*ln2 * scale_factor.
    Coherence/attention/latency are clamped at compute time.

    knowledge_lane2's compute_I_S/compute_Gamma_max/compute_E_omega
    names and KB/T/CEILING/LANDAUER constants are provided as aliases;
    lane2's construction-time clamping lives in its shim subclass.
    """
    depth: int = 100
    coherence: float = 0.99
    entropy_min: float = 1_000_000_000.0
    attention: float = 0.95
    latency: float = 5e-4
    scale_factor: float = 1e12
    gamma_ceiling: float = 1e6

    KB: ClassVar[float] = KB
    T: ClassVar[float] = TEMP_K
    TEMP_K: ClassVar[float] = TEMP_K
    CEILING: ClassVar[float] = 1e6
    LANDAUER: ClassVar[float] = LANDAUER

    def i_s(self, entropy: Optional[float] = None) -> float:
        e = self.entropy_min if entropy is None else entropy
        return 0.0 if e <= 0 else self.depth * min(max(self.coherence, 0), 1) / e

    def gamma_max(self) -> float:
        distraction = max(abs(1.0 - min(max(self.attention, 0), 1)), 1e-12)
        return min(1.0 / (distraction * max(self.latency, 1e-12)),
                   self.gamma_ceiling)

    def e_omega(self, entropy: Optional[float] = None) -> float:
        return self.i_s(entropy) * self.gamma_max() ** 2 * LANDAUER \
            * self.scale_factor

    def verify_chain(self, rtol: float = 1e-6) -> bool:
        denom = self.i_s() * LANDAUER * self.scale_factor
        if denom == 0:
            return self.e_omega() == 0.0
        return math.isclose(self.e_omega() / denom, self.gamma_max() ** 2,
                            rel_tol=rtol)

    def monte_carlo(self, noise_std_rel: float = 0.1, n_runs: int = 1000,
                    seed: int = 42) -> dict:
        if torch is None:
            raise RuntimeError("EICE.monte_carlo requires torch")
        g = torch.Generator().manual_seed(seed)
        noisy = (self.entropy_min + torch.randn(n_runs, generator=g)
                 * abs(noise_std_rel) * self.entropy_min).clamp_min(1.0)
        vals = torch.tensor([self.e_omega(float(e)) for e in noisy])
        mean, sem = float(vals.mean()), float(vals.std() / math.sqrt(n_runs))
        return {"mean": mean, "sem": sem, "ci_low": mean - 1.96 * sem,
                "ci_high": mean + 1.96 * sem, "n_runs": n_runs}

    # knowledge_lane2 method names (identical chain)
    def compute_I_S(self, entropy_override: Optional[float] = None) -> float:
        return self.i_s(entropy_override)

    def compute_Gamma_max(self) -> float:
        return self.gamma_max()

    def compute_E_omega(self, entropy_override: Optional[float] = None) -> float:
        return self.e_omega(entropy_override)
