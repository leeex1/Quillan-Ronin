"""P1 misc direct modules (ALL-PAPERS-INTEGRATION-MAP rows 1, 5, 13,
14/82-84, 37, 146, 149, 157). Harness/helpers only: no training, no
publishing, dense-pull only (no top-k/capacity/dropping anywhere here).

Already existed and is WRAPPED, not duplicated:
- quillan_dense_pull.z_loss [146], switch_balance_loss [149]
- quillan_ternary.quantize_weight/activation/int4 clipped STE [157]
- quillan_eggroll.plain_es_update [82], awd_l1_proximal [84],
  drift_metrics [83], eggroll_batched_forward [14]
New here: phase profiler + overhead [1], delete-checklist guard [5],
xMem-lite launch gate [13], ES stopping rule [83], Loopback readout
[37], Switch aux wiring/single-count audit [149], and exactness
verify helpers for [14/82/84/146/157].

Importing this module sets NO global torch/CUDA flags (row 5 guard).
"""
import ast
import inspect
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from quillan_dense_pull import switch_balance_loss, z_loss
from quillan_eggroll import (awd_l1_proximal, drift_metrics,
                             eggroll_batched_forward, plain_es_update,
                             zscore_rewards)
from quillan_ternary import (quantize_activation,
                             quantize_activation_int4_absmean,
                             quantize_weight)

__all__ = [
    "PhaseProfiler", "measure_profiler_overhead",
    "DELETE_CHECKLIST", "snapshot_global_cuda_flags",
    "assert_flags_unchanged", "scan_delete_checklist",
    "assert_no_delete_checklist_violations",
    "MemoryConfig", "estimate_memory", "launch_gate", "assert_launch_fits",
    "plain_es_update_exact", "verify_plain_es_update",
    "awd_l1_proximal_exact", "verify_awd_l1_proximal",
    "verify_eggroll_batched_forward", "es_drift_report", "es_stopping_rule",
    "LoopbackReadout", "loopback_unroll",
    "switch_balance_aux", "combine_aux_loss", "verify_switch_balance",
    "verify_z_loss_gradient", "verify_clipped_ste",
]

# ---------------------------------------------------------------- row 1
class PhaseProfiler:
    """Phase timing harness [1]. Injectable clock (seconds) for tests.
    Phases accumulate across steps; summary reports phase ms, wall ms,
    coverage = phase_sum/wall, and per-phase share. No CUDA sync or
    global state is touched; on GPU the caller syncs inside the phase
    if it wants kernel time rather than launch time (declared)."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self._clock = clock
        self.phase_ms: Dict[str, float] = {}
        self.phase_calls: Dict[str, int] = {}
        self.steps = 0
        self._step_t0: Optional[float] = None
        self.wall_ms = 0.0

    @contextmanager
    def phase(self, name: str):
        t0 = self._clock()
        try:
            yield
        finally:
            dt = (self._clock() - t0) * 1000.0
            self.phase_ms[name] = self.phase_ms.get(name, 0.0) + dt
            self.phase_calls[name] = self.phase_calls.get(name, 0) + 1

    @contextmanager
    def step(self):
        t0 = self._clock()
        try:
            yield
        finally:
            self.wall_ms += (self._clock() - t0) * 1000.0
            self.steps += 1

    def begin_step(self):
        """Manual step timing for loops that cannot wrap in a context
        manager ([1] runner train_segment). Pair with end_step()."""
        self._step_t0 = self._clock()

    def end_step(self):
        if self._step_t0 is None:
            raise RuntimeError("end_step without begin_step ([1] profiler)")
        self.wall_ms += (self._clock() - self._step_t0) * 1000.0
        self.steps += 1
        self._step_t0 = None

    def begin_phase(self, name: str):
        if not hasattr(self, "_phase_t0"):
            self._phase_t0 = {}
        self._phase_t0[name] = self._clock()

    def end_phase(self, name: str):
        t0 = self._phase_t0.pop(name)
        self.phase_ms[name] = self.phase_ms.get(name, 0.0) + \
            (self._clock() - t0) * 1000.0
        self.phase_calls[name] = self.phase_calls.get(name, 0) + 1

    def summary(self) -> Dict[str, object]:
        phase_sum = sum(self.phase_ms.values())
        return {
            "steps": self.steps,
            "wall_ms": self.wall_ms,
            "phase_ms": dict(self.phase_ms),
            "phase_calls": dict(self.phase_calls),
            "phase_sum_ms": phase_sum,
            "coverage": phase_sum / self.wall_ms if self.wall_ms > 0 else 0.0,
            "unattributed_ms": self.wall_ms - phase_sum,
            "phase_share": {k: (v / phase_sum if phase_sum > 0 else 0.0)
                            for k, v in self.phase_ms.items()},
            "mean_step_ms": self.wall_ms / self.steps if self.steps else 0.0,
        }


def measure_profiler_overhead(workload: Callable[[], object],
                              repeats: int = 50) -> Dict[str, float]:
    """Overhead [1]: same workload plain vs inside one phase, best-of
    timing per repeat batch. Returns ms/call both ways and overhead
    fraction; map gate is overhead <2% on real workloads (tiny
    synthetic workloads will read higher -- reported, not hidden)."""
    if repeats < 1:
        raise ValueError("repeats < 1")
    workload()  # warmup, untimed
    # Interleaved rounds so machine-load drift hits both arms alike.
    prof = PhaseProfiler()
    plain_total = profiled_total = 0.0
    rounds = 5
    per_round = max(1, repeats // rounds)
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(per_round):
            workload()
        plain_total += time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(per_round):
            with prof.phase("workload"):
                workload()
        profiled_total += time.perf_counter() - t0
    n = rounds * per_round
    plain_ms = plain_total * 1000.0 / n
    profiled_ms = profiled_total * 1000.0 / n
    overhead = profiled_ms - plain_ms
    return {"plain_ms_per_call": plain_ms,
            "profiled_ms_per_call": profiled_ms,
            "overhead_ms_per_call": overhead,
            "overhead_frac": overhead / plain_ms if plain_ms > 0 else 0.0,
            "repeats": float(n)}


# ---------------------------------------------------------------- row 5
DELETE_CHECKLIST = (
    "no CUDAOptimizationPack import/use in model code",
    "no torch.backends.cuda.matmul.allow_tf32 assignment at import",
    "no torch.backends.cudnn.allow_tf32/benchmark/deterministic assignment at import",
    "no torch.set_float32_matmul_precision call at import",
    "kernel/profiling hygiene benchmarked via row-1 profiler, not global flags",
)

_FORBIDDEN = (
    ("CUDAOptimizationPack", "CUDAOptimizationPack (delete-list pack)"),
    ("allow_tf32", "TF32 global flag"),
    ("set_float32_matmul_precision", "global matmul precision"),
    ("cudnn.benchmark", "cudnn.benchmark global"),
    ("cudnn.deterministic", "cudnn.deterministic global"),
)


def snapshot_global_cuda_flags() -> Dict[str, object]:
    snap: Dict[str, object] = {
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
    }
    getter = getattr(torch, "get_float32_matmul_precision", None)
    snap["float32_matmul_precision"] = getter() if getter else None
    return snap


def assert_flags_unchanged(before: Dict[str, object]) -> Dict[str, object]:
    """Assert no TF32/global side effects since `before` snapshot."""
    after = snapshot_global_cuda_flags()
    changed = {k: (before.get(k), after.get(k)) for k in after
               if before.get(k) != after.get(k)}
    if changed:
        raise AssertionError(f"global CUDA/TF32 flags changed: {changed}")
    return after


def scan_delete_checklist(source: Optional[str] = None,
                          path: Optional[str] = None) -> Dict[str, object]:
    """Static scan (never executes the source) for delete-list items:
    CUDAOptimizationPack references and global TF32/cudnn assignments.
    Reads are flagged too for allow_tf32 -- the checklist is about the
    model not depending on the pack/flags at all; callers may inspect
    `violations` and waive a pure read explicitly, never silently."""
    if (source is None) == (path is None):
        raise ValueError("pass exactly one of source= or path=")
    text = Path(path).read_text() if path is not None else source
    violations = []
    for lineno, line in enumerate(text.splitlines(), 1):
        code = line.split("#", 1)[0]
        for needle, label in _FORBIDDEN:
            if needle in code:
                violations.append({"line": lineno, "item": label,
                                   "text": line.strip()})
    # AST pass: confirm it parses; a syntax error is reported, not hidden.
    parse_error = None
    try:
        ast.parse(text)
    except SyntaxError as e:  # pragma: no cover - defensive
        parse_error = str(e)
    return {"ok": not violations and parse_error is None,
            "violations": violations, "parse_error": parse_error,
            "checklist": list(DELETE_CHECKLIST),
            "path": path}


def assert_no_delete_checklist_violations(source=None, path=None):
    report = scan_delete_checklist(source=source, path=path)
    if not report["ok"]:
        raise AssertionError(
            f"delete-checklist violations: {report['violations']} "
            f"parse_error={report['parse_error']}")
    return report


# --------------------------------------------------------------- row 13
@dataclass
class MemoryConfig:
    """Declared-config memory estimate inputs (xMem-lite [13]).
    Coefficients are declared, not xMem-exact: activation_factor =
    stored activation elements per token per hidden unit per layer
    (16 matches the legacy XMemEstimator coefficient); logits_copies
    counts fp32 logits + grad over the frozen 200,005 vocab."""
    n_params: int
    batch_size: int = 1
    seq_len: int = 128
    hidden_dim: int = 1024
    n_layer: int = 6
    vocab_size: int = 200005
    n_experts: int = 34            # dense-pull: all experts, every token
    param_bytes: int = 4           # fp32 latent master
    grad_bytes_per_param: int = 4
    optimizer_bytes_per_param: int = 8   # Adam m+v fp32; ES lane: 0
    activation_bytes: int = 2
    activation_factor: float = 16.0
    logits_copies: float = 2.0
    fragmentation_factor: float = 1.10
    cuda_context_bytes: int = 500 * 1024 ** 2
    device: str = "cuda"

    def validate(self):
        for name in ("n_params", "batch_size", "seq_len", "hidden_dim",
                     "n_layer", "vocab_size", "n_experts"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} < 1")
        for name in ("param_bytes", "grad_bytes_per_param",
                     "optimizer_bytes_per_param", "activation_bytes",
                     "cuda_context_bytes"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} < 0")
        if self.activation_factor < 0 or self.logits_copies < 0:
            raise ValueError("negative activation/logits coefficient")
        if self.fragmentation_factor < 1.0:
            raise ValueError("fragmentation_factor < 1.0 understates peak")
        return self


def estimate_memory(cfg: MemoryConfig) -> Dict[str, object]:
    """Peak estimate breakdown in bytes. Persistent: params+grads+
    optimizer. Transient peak adds activations + fp32 logits + dense
    pull logits, scaled by fragmentation, plus CUDA context."""
    cfg.validate()
    tokens = cfg.batch_size * cfg.seq_len
    parts = {
        "params_bytes": cfg.n_params * cfg.param_bytes,
        "grads_bytes": cfg.n_params * cfg.grad_bytes_per_param,
        "optimizer_bytes": cfg.n_params * cfg.optimizer_bytes_per_param,
        "activations_bytes": int(tokens * cfg.hidden_dim * cfg.n_layer
                                 * cfg.activation_factor
                                 * cfg.activation_bytes),
        "logits_bytes": int(tokens * cfg.vocab_size * 4 * cfg.logits_copies),
        "pull_logits_bytes": tokens * cfg.n_experts * 4,
    }
    subtotal = sum(parts.values())
    context = cfg.cuda_context_bytes if cfg.device == "cuda" else 0
    total = int(subtotal * cfg.fragmentation_factor) + context
    return {**parts, "subtotal_bytes": subtotal,
            "fragmentation_factor": cfg.fragmentation_factor,
            "cuda_context_bytes": context,
            "total_bytes": total, "total_mb": total / 1024 ** 2}


def launch_gate(cfg: MemoryConfig, capacity_bytes: int,
                safety_margin_frac: float = 0.05) -> Dict[str, object]:
    """Refuse oversized configs before OOM [13]: fits iff estimate
    <= capacity*(1-margin). Zero false-negative fits is the bias:
    margin + fragmentation err toward refusing."""
    if capacity_bytes < 1:
        raise ValueError("capacity_bytes < 1")
    if not 0.0 <= safety_margin_frac < 1.0:
        raise ValueError("safety_margin_frac outside [0,1)")
    est = estimate_memory(cfg)
    budget = int(capacity_bytes * (1.0 - safety_margin_frac))
    fits = est["total_bytes"] <= budget
    return {"fits": bool(fits), "estimate": est,
            "capacity_bytes": int(capacity_bytes), "budget_bytes": budget,
            "headroom_bytes": budget - est["total_bytes"],
            "safety_margin_frac": safety_margin_frac,
            "reason": "fits" if fits else
                      f"refused: est {est['total_mb']:.1f}MB > budget "
                      f"{budget / 1024 ** 2:.1f}MB "
                      f"(capacity {capacity_bytes / 1024 ** 2:.1f}MB)"}


def assert_launch_fits(cfg: MemoryConfig, capacity_bytes: int,
                       safety_margin_frac: float = 0.05):
    gate = launch_gate(cfg, capacity_bytes, safety_margin_frac)
    if not gate["fits"]:
        raise MemoryError(gate["reason"])
    return gate


# ---------------------------------------------------------- rows 14/82-84
def plain_es_update_exact(theta, eps, rewards, alpha=5e-4):
    """[82] plain full-theta ES update, wrapped from quillan_eggroll:
    theta += (alpha/N) sum z_n eps_n, z = z-scored rewards."""
    return plain_es_update(theta, eps, rewards, alpha=alpha)


def verify_plain_es_update(theta, eps, rewards, alpha=5e-4,
                           tol: float = 1e-6) -> Dict[str, object]:
    """Independent recomputation of the [82] formula vs the wrapper."""
    got = plain_es_update_exact(theta, eps, rewards, alpha)
    z = zscore_rewards(rewards)
    manual = theta + alpha * torch.tensordot(z, eps.float(), dims=1) / z.numel()
    err = float((got - manual).abs().max()) if got.numel() else 0.0
    return {"max_abs_err": err, "tol": tol, "passed": err < tol,
            "population": int(z.numel()), "alpha": alpha}


def awd_l1_proximal_exact(theta, theta0, alpha=5e-4, lam=0.01):
    """[84] AWD l1 proximal, wrapped: |diff|<=alpha*lam -> theta0 exact."""
    return awd_l1_proximal(theta, theta0, alpha=alpha, lam=lam)


def verify_awd_l1_proximal(theta, theta0, alpha=5e-4, lam=0.01
                           ) -> Dict[str, object]:
    got = awd_l1_proximal_exact(theta, theta0, alpha, lam)
    diff = theta - theta0
    thresh = alpha * lam
    inside = diff.abs() <= thresh
    manual = theta0 + torch.sign(diff) * (diff.abs() - thresh).clamp_min(0)
    return {"max_abs_err": float((got - manual).abs().max()),
            "threshold": thresh,
            "zeroed_exact": bool(torch.equal(got[inside], theta0[inside])),
            "zeroed_frac": float(inside.float().mean()),
            "passed": bool(torch.equal(got, manual))}


def verify_eggroll_batched_forward(u, M, A, B, sigma=0.001,
                                   tol: float = 1e-5) -> Dict[str, object]:
    """[14] batched population forward vs naive per-member
    u(M+sigma/sqrt(r) A B^T)^T; sigma=0 must be base repeated exact."""
    got = eggroll_batched_forward(u, M, A, B, sigma=sigma)
    n, _, r = A.shape
    naive = torch.stack([
        u @ (M + (sigma / math.sqrt(r)) * (A[i] @ B[i].T)).T
        for i in range(n)])
    err = float((got - naive).abs().max()) if got.numel() else 0.0
    return {"max_abs_err": err, "tol": tol, "passed": err < tol,
            "sigma": sigma, "population": n}


def es_drift_report(theta, theta0) -> Dict[str, float]:
    """[83] drift telemetry, wrapped from quillan_eggroll."""
    return drift_metrics(theta, theta0)


def es_stopping_rule(history: Sequence[Dict[str, float]],
                     patience: int = 3,
                     min_target_gain: float = 1e-4,
                     max_prior_drop: float = 0.02,
                     max_drift: Optional[float] = None
                     ) -> Dict[str, object]:
    """[83] post-convergence stopping rule. history entries:
    {target, prior, drift} per generation (higher target/prior =
    better). Stop when, over the last `patience` generations, target
    gain <= min_target_gain AND (drift grew OR prior dropped) --
    flat target with growing norm / forgetting. Hard stops: drift
    above max_drift, or prior drop from generation 0 beyond
    max_prior_drop. An improving segment never stops on flatness."""
    if patience < 1:
        raise ValueError("patience < 1")
    hist = list(history)
    if not hist:
        return {"stop": False, "reason": "no history", "generations": 0}
    for h in hist:
        for k in ("target", "prior", "drift"):
            if k not in h:
                raise ValueError(f"history entry missing {k!r}: {h}")
    last = hist[-1]
    if max_drift is not None and last["drift"] > max_drift:
        return {"stop": True, "generations": len(hist),
                "reason": f"drift {last['drift']:.6g} > max_drift {max_drift}"}
    prior_drop_total = hist[0]["prior"] - last["prior"]
    if prior_drop_total > max_prior_drop:
        return {"stop": True, "generations": len(hist),
                "reason": f"prior drop {prior_drop_total:.6g} > "
                          f"max_prior_drop {max_prior_drop}"}
    if len(hist) <= patience:
        return {"stop": False, "generations": len(hist),
                "reason": "insufficient history for patience window"}
    window_start = hist[-1 - patience]
    target_gain = last["target"] - window_start["target"]
    drift_growth = last["drift"] - window_start["drift"]
    prior_drop = window_start["prior"] - last["prior"]
    flat = target_gain <= min_target_gain
    worsening = drift_growth > 0 or prior_drop > 0
    stop = bool(flat and worsening)
    return {"stop": stop, "generations": len(hist),
            "target_gain_window": target_gain,
            "drift_growth_window": drift_growth,
            "prior_drop_window": prior_drop,
            "reason": ("flat target + growing drift/forgetting"
                       if stop else
                       "target still improving" if not flat else
                       "flat but drift/prior stable")}


# --------------------------------------------------------------- row 37
class LoopbackReadout(nn.Module):
    """[37] Loopback readout on a shared block, fixed R for all tokens.
    Readout h_out = lam*h_R + q*h_0 with identity init lam=1, q=0
    (step-0 parity exact: h_out == h_R bit-for-bit). R is fixed at
    construction; forward takes no per-token/per-call depth override
    (no early exit, no token skipping)."""

    def __init__(self, R: int = 2, hidden_dim: Optional[int] = None):
        super().__init__()
        if R < 1:
            raise ValueError(f"R={R} < 1: fixed depth is >=1 for every token")
        self.R = int(R)
        self.hidden_dim = hidden_dim
        shape = (hidden_dim,) if hidden_dim else ()
        self.lam = nn.Parameter(torch.ones(shape))
        self.q = nn.Parameter(torch.zeros(shape))

    def forward(self, h_initial: torch.Tensor,
                h_final: torch.Tensor) -> torch.Tensor:
        if h_initial.shape != h_final.shape:
            raise ValueError(f"shape mismatch {h_initial.shape} vs "
                             f"{h_final.shape}")
        return self.lam * h_final + self.q * h_initial

    def extra_repr(self):
        return f"R={self.R}, hidden_dim={self.hidden_dim}"


def loopback_unroll(block_fn: Callable[[torch.Tensor], torch.Tensor],
                    h0: torch.Tensor, readout: LoopbackReadout
                    ) -> torch.Tensor:
    """Apply the shared block exactly readout.R times (all tokens,
    every pass), then the identity-init readout."""
    h = h0
    for _ in range(readout.R):
        h = block_fn(h)
    return readout(h0, h)


# -------------------------------------------------------------- row 149
def switch_balance_aux(pull: torch.Tensor, alpha: float) -> torch.Tensor:
    """[149] wiring helper: alpha * switch_balance_loss(pull), wrapped
    from quillan_dense_pull (dense-pull form, min alpha at uniform).
    No top-1/capacity/dropping -- every expert computes every token."""
    if alpha < 0:
        raise ValueError("alpha < 0")
    return alpha * switch_balance_loss(pull)


def combine_aux_loss(base_loss: torch.Tensor, pull: torch.Tensor,
                     alpha: float,
                     other_terms: Optional[Dict[str, torch.Tensor]] = None
                     ) -> Dict[str, object]:
    """Single-counted aux wiring [149]: total = base + alpha*switch +
    other_terms. Raises if other_terms already carries a switch term
    (double-count guard); audit reports exactly one switch term."""
    other = dict(other_terms or {})
    dup = [k for k in other if "switch" in k.lower()]
    if dup:
        raise ValueError(f"switch term already in other_terms {dup}: "
                         "would double-count [149]")
    switch_term = switch_balance_aux(pull, alpha)
    total = base_loss + switch_term
    for v in other.values():
        total = total + v
    return {"total": total, "switch_balance": switch_term,
            "alpha": alpha, "switch_term_count": 1,
            "other_terms": sorted(other)}


def verify_switch_balance(n_experts: int = 34, alpha: float = 0.01,
                          tol: float = 1e-6) -> Dict[str, object]:
    """Uniform pull -> aux == alpha exactly; skewed pull -> gradient
    wrt pull logits pushes the dominant expert down (toward uniform)."""
    uniform = torch.full((8, n_experts), 1.0 / n_experts)
    uniform_aux = float(switch_balance_aux(uniform, alpha))
    logits = torch.zeros(8, n_experts, requires_grad=True)
    with torch.no_grad():
        logits[:, 0] = 4.0
    pull = F.softmax(logits, dim=-1)
    switch_balance_aux(pull, alpha).backward()
    grad_dom = float(logits.grad[:, 0].mean())
    grad_rest = float(logits.grad[:, 1:].mean())
    return {"uniform_aux": uniform_aux, "alpha": alpha,
            "uniform_err": abs(uniform_aux - alpha),
            "grad_dominant": grad_dom, "grad_rest_mean": grad_rest,
            "passed": abs(uniform_aux - alpha) < tol
                      and grad_dom > 0 > grad_rest}


# -------------------------------------------------------------- row 146
def verify_z_loss_gradient(pull_logits: torch.Tensor,
                           tol: float = 1e-5) -> Dict[str, object]:
    """[146] z-loss gradient check, wrapped z_loss: autograd vs
    analytic d/dlogit mean(lse^2) = 2*lse*softmax/N (N tokens)."""
    x = pull_logits.detach().float().clone().requires_grad_(True)
    if x.dim() != 2:
        raise ValueError("pull_logits must be [tokens, experts]")
    z_loss(x).backward()
    lse = torch.logsumexp(x.detach(), dim=-1, keepdim=True)
    analytic = 2 * lse * F.softmax(x.detach(), dim=-1) / x.shape[0]
    abs_err = float((x.grad - analytic).abs().max())
    scale = float(analytic.abs().max()) or 1.0
    rel_err = abs_err / scale
    return {"max_abs_err": abs_err, "max_rel_err": rel_err, "tol": tol,
            "passed": rel_err < tol, "tokens": int(x.shape[0]),
            "max_pull_logit": float(x.detach().max())}


# -------------------------------------------------------------- row 157
def verify_clipped_ste(tol: float = 0.0) -> Dict[str, object]:
    """[157] clipped STE verify, wrapping quillan_ternary quantizers.
    (a) leak defaults are 0 everywhere (signature audit);
    (b) isolated clip proxy grad is exactly 1 inside, 0 outside --
        the mechanism quantize_* builds on (end-to-end weight grad
        also flows through computed gamma, so no mask-exact claim
        is made for the full quantizer);
    (c) quantize_weight forward values are exactly {-gamma,0,gamma}."""
    defaults = {}
    for fn in (quantize_weight, quantize_activation,
               quantize_activation_int4_absmean):
        defaults[fn.__name__] = inspect.signature(fn).parameters["leak"].default
    # Strictly inside/outside: at exactly +-1 torch clamp picks
    # subgradient 0 (measure-zero boundary, declared not hidden).
    x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], requires_grad=True)
    torch.clamp(x, -1.0, 1.0).sum().backward()
    expected_grad = [0.0, 1.0, 1.0, 1.0, 0.0]
    grad_ok = x.grad.tolist() == expected_grad
    torch.manual_seed(0)
    w = torch.randn(8, 32)
    gamma = w.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
    ratio = quantize_weight(w) / gamma
    ternary_ok = bool(torch.all((ratio == -1) | (ratio == 0) | (ratio == 1)))
    return {"leak_defaults": defaults,
            "leak_zero_everywhere": all(v == 0.0 for v in defaults.values()),
            "proxy_grad": x.grad.tolist(),
            "proxy_grad_exact": grad_ok,
            "ternary_forward_exact": ternary_ok,
            "passed": grad_ok and ternary_ok
                      and all(v == 0.0 for v in defaults.values())}
