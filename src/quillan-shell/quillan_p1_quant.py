"""P1 quantization direct modules (ALL-PAPERS-INTEGRATION-MAP rows
12, 57, 60, 61, 62, 65). Build-tree only; not wired into oni/runner yet.

Scope locks (JD): strict ternary weights, dense-pull only -- no top-k,
no sparse, no token skipping anywhere in this module. Every transform
below is dense over all elements.

Row 12 NVFP4-extract: ONLY RHT sign-flips + stochastic rounding are
extracted (for BitLinear activations / latent updates). FP4 weights are
quarantined: ``assert_no_fp4_weights`` fails loud on FP4/E2M1/NVFP4
names or dtypes, and the ternary audit (row 61) rejects FP4-grid values.
There is deliberately no FP4 quantizer in this file.

Row 57 Beyond-1.58: Fisher-weighted bit/param-budget reallocation over
LoRA-rank / activation-bit sites with total params EXACTLY preserved
(integer largest-remainder), plus p0 (zero-state occupancy) reporting
against the analytic 1-exp(-1/2) ~= 0.393469.

Row 60 BitNet a4.8: per-site INT4-absmean activation quant (Eq.7 form,
identical numerics to quillan_ternary.quantize_activation_int4_absmean;
parity is test-asserted), INT8-absmax intermediates, per-site toggle.
TopK sparsification from [60] is rejected (no token skipping).

Row 61 BitNet b1.58 era: explicit per-tensor vs per-row gamma
declaration per tensor + ternary audit. Undeclared tensors fail the
audit (100%-declared gate); binary ({-g,+g}, no zero state) and FP4-grid
tensors are caught, not passed as ternary.

Row 62 BitNet 2B4T: two-stage weight-decay schedule WD -> 0.1 -> 0
(linear per stage, exact at stage boundaries), with optional logging.
No invented LR numbers here; LR schedule stays the runner's business.

Row 65 BitNet v2 H-BitLinear: normalized Walsh-Hadamard transform
(block-wise) + outlier max/mean ratio reporting, for Wo/Wdown sites.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

__all__ = [
    # row 65 / 12 transforms
    "hadamard_transform", "outlier_ratio", "hadamard_outlier_report",
    "HadamardBlockDeclaration", "apply_hadamard_block",
    "rht_signs", "apply_rht", "inverse_rht",
    # row 12 stochastic rounding + FP4 quarantine
    "stochastic_round", "assert_no_fp4_weights", "FP4QuarantineError",
    "export_fp4_weights",
    # row 60 per-site activation quant
    "quantize_activation_int4_absmean", "quantize_activation_int8_absmax",
    "ActivationQuantSite", "SiteQuantizer", "quantize_activation_at_site",
    # row 61 gamma declaration + ternary audit
    "GammaDeclaration", "gamma_values", "quantize_ternary_declared",
    "audit_ternary", "audit_state_dict_ternary",
    # row 57 Fisher bit-budget + p0
    "BudgetSite", "reallocate_bit_budget", "p0_report", "P0_ANALYTIC",
    # row 62 two-stage WD
    "two_stage_wd", "TwoStageWDSchedule",
]

P0_ANALYTIC = 1.0 - math.exp(-0.5)  # 0.3934693402873666 [57]


# ----------------------------------------------------------------------
# Row 65: Hadamard transform + outlier ratio. Row 12 RHT builds on it.
# ----------------------------------------------------------------------
def _check_pow2(n: int, what: str) -> None:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"{what}={n} must be a positive power of 2")


def hadamard_transform(x: torch.Tensor, block_size: int | None = None,
                       normalize: bool = True) -> torch.Tensor:
    """Dense normalized Walsh-Hadamard transform over the last dim
    (FWHT butterfly, O(n log n)). ``block_size`` (power of 2, divides
    last dim) transforms within blocks -- the declared H-BitLinear
    block for Wo/Wdown sites [65]. Self-inverse when normalized."""
    n = x.shape[-1]
    block = n if block_size is None else int(block_size)
    _check_pow2(block, "block_size")
    if n % block != 0:
        raise ValueError(f"block_size {block} does not divide last dim {n}")
    y = x.float().reshape(*x.shape[:-1], n // block, block).clone()
    h = 1
    while h < block:
        y = y.reshape(*y.shape[:-1], block // (2 * h), 2, h)
        a, b = y[..., 0, :].clone(), y[..., 1, :].clone()
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        y = y.reshape(*x.shape[:-1], n // block, block)
        h *= 2
    y = y.reshape(x.shape)
    if normalize:
        y = y / math.sqrt(block)
    return y.to(x.dtype) if x.is_floating_point() else y


def outlier_ratio(x: torch.Tensor) -> float:
    """max|x| / mean|x| over the last dim, averaged over rows [65 gate:
    Hadamard must cut this >=2x at Wo/Wdown]. Zero tensor -> 0.0."""
    xf = x.detach().float()
    mean = xf.abs().mean(dim=-1)
    peak = xf.abs().amax(dim=-1)
    ratio = torch.where(mean > 0, peak / mean.clamp(min=1e-12),
                        torch.zeros_like(mean))
    return float(ratio.mean())


def hadamard_outlier_report(x: torch.Tensor,
                            block_size: int | None = None) -> dict:
    before = outlier_ratio(x)
    after = outlier_ratio(hadamard_transform(x, block_size))
    return {"outlier_ratio_before": before, "outlier_ratio_after": after,
            "reduction_factor": (before / after) if after > 0 else float("inf"),
            "block_size": block_size or x.shape[-1]}


_HADAMARD_SITE_TOKENS = {"wo", "wdown", "down", "oproj", "downproj"}


@dataclass(frozen=True)
class HadamardBlockDeclaration:
    """Declared H-BitLinear site [65]: Hadamard + INT4 at Wo/Wdown only.

    ``block_size=0`` is the default and is exactly inert (identity,
    baseline parity); the declaration still reports itself loudly via
    ``declaration()`` so an inert site is never mistaken for an active
    one. ``block_size>0`` must be a power of 2 dividing the last dim
    (checked at apply time, loud) and the site name must declare a
    Wo/Wdown token -- Hadamard at any other site is refused, per the
    exclusive ACT-SITE pick (65 owns Wo/Wdown, 60 owns other sites).
    The transformed basis must be paired with the matching transformed
    weight in the model; this site function alone does not wire oni.
    """
    site: str
    block_size: int = 0
    quantize_int4: bool = True
    leak: float = 0.0

    def __post_init__(self):
        if self.block_size < 0:
            raise ValueError(f"hadamard block_size {self.block_size} < 0")
        if self.block_size:
            _check_pow2(self.block_size, "hadamard block_size")
            tokens = {t for t in
                      "".join(c if c.isalnum() else " " for c in
                              self.site.lower()).split()}
            if not (tokens & _HADAMARD_SITE_TOKENS
                    or "wdown" in self.site.lower().replace("_", "")
                    or "downproj" in self.site.lower().replace("_", "")):
                raise ValueError(
                    f"hadamard site {self.site!r} does not declare "
                    f"Wo/Wdown; [65] is exclusive to Wo/Wdown sites")

    @property
    def enabled(self) -> bool:
        return self.block_size > 0

    def declaration(self) -> dict:
        return {"site": self.site, "block_size": self.block_size,
                "enabled": self.enabled, "inert": not self.enabled,
                "quantize_int4": self.quantize_int4,
                "paper": 65, "act_site_owner": "65_hadamard_int4"}

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return apply_hadamard_block(x, self)


def apply_hadamard_block(x: torch.Tensor,
                         decl: HadamardBlockDeclaration) -> torch.Tensor:
    """Block 0: exact identity (declared inert). Block >0: normalized
    block Hadamard then INT4-absmean quant [65]; changes output."""
    if not decl.enabled:
        return x
    if x.shape[-1] % decl.block_size != 0:
        raise ValueError(
            f"hadamard block {decl.block_size} does not divide last "
            f"dim {x.shape[-1]} at site {decl.site!r}")
    y = hadamard_transform(x, block_size=decl.block_size)
    if decl.quantize_int4:
        y = quantize_activation_int4_absmean(y, leak=decl.leak)
    return y


# ----------------------------------------------------------------------
# Row 12: RHT sign-flips + stochastic rounding ONLY. FP4 quarantined.
# ----------------------------------------------------------------------
def rht_signs(dim: int, generator: torch.Generator | None = None,
              device=None) -> torch.Tensor:
    """Random +/-1 sign vector for the Randomized Hadamard Transform
    [12 extract]. Caller owns seeding via ``generator`` (reproducible)."""
    _check_pow2(dim, "dim")
    bits = torch.randint(0, 2, (dim,), generator=generator, device=device)
    return bits.float() * 2.0 - 1.0


def apply_rht(x: torch.Tensor, signs: torch.Tensor,
              block_size: int | None = None) -> torch.Tensor:
    """RHT(x) = H(signs * x), normalized. Dense; spreads outliers
    before activation quant. Signs broadcast over leading dims; with
    block_size, signs must be block-length and tile across blocks."""
    block = block_size or x.shape[-1]
    if signs.shape[-1] != block:
        raise ValueError(f"signs len {signs.shape[-1]} != block {block}")
    tiled = signs.float().repeat(x.shape[-1] // block)
    return hadamard_transform(x.float() * tiled, block_size=block)


def inverse_rht(y: torch.Tensor, signs: torch.Tensor,
                block_size: int | None = None) -> torch.Tensor:
    """Exact inverse of apply_rht (H self-inverse, signs self-inverse)."""
    block = block_size or y.shape[-1]
    if signs.shape[-1] != block:
        raise ValueError(f"signs len {signs.shape[-1]} != block {block}")
    tiled = signs.float().repeat(y.shape[-1] // block)
    return hadamard_transform(y.float(), block_size=block) * tiled


def stochastic_round(x: torch.Tensor, step: float = 1.0,
                     generator: torch.Generator | None = None) -> torch.Tensor:
    """Unbiased stochastic rounding to the ``step`` grid [12 extract]:
    E[SR(x)] = x exactly (round up w.p. = fractional part). For latent
    weight updates / activation grids -- never FP4 weight storage."""
    if step <= 0:
        raise ValueError(f"step {step} must be > 0")
    scaled = x.float() / step
    lo = torch.floor(scaled)
    frac = scaled - lo
    up = (torch.rand(scaled.shape, generator=generator,
                      device=x.device) < frac).float()
    return (lo + up) * step


class FP4QuarantineError(RuntimeError):
    """Raised when an FP4/E2M1/NVFP4 weight is found where strict
    ternary is required (row 12 quarantine)."""


_FP4_MARKERS = ("fp4", "e2m1", "nvfp4", "float4")


def assert_no_fp4_weights(state_dict_or_names) -> dict:
    """Row 12 quarantine gate: scan tensor names + dtypes; any FP4 /
    E2M1 / NVFP4 marker raises FP4QuarantineError. Accepts a state dict
    or an iterable of names. Returns scan summary when clean."""
    if hasattr(state_dict_or_names, "items"):
        items = list(state_dict_or_names.items())
    else:
        items = [(str(n), None) for n in state_dict_or_names]
    offenders = []
    for name, tensor in items:
        low = name.lower()
        dtype = str(getattr(tensor, "dtype", "")).lower()
        if any(m in low or m in dtype for m in _FP4_MARKERS):
            offenders.append(name)
    if offenders:
        raise FP4QuarantineError(
            f"FP4 weights quarantined (row 12), found: {offenders}")
    return {"scanned": len(items), "fp4_tensors": 0, "ok": True}


def export_fp4_weights(*args, **kwargs):
    """Row 12 quarantine: there is NO FP4 export path. Any call fails
    loud; exported weights are strict ternary (row 61 audit) only."""
    raise FP4QuarantineError(
        "FP4 export quarantined (row 12): strict ternary export only; "
        "RHT + stochastic rounding are the only NVFP4 extracts")


# ----------------------------------------------------------------------
# Row 60: per-site INT4-absmean activation quant (dense, no TopK).
# ----------------------------------------------------------------------
def _ste_clipped(xs: torch.Tensor, lo: float, hi: float,
                 leak: float) -> torch.Tensor:
    """Clipped-STE round: forward RoundClip, backward passes inside
    [lo,hi], scaled by ``leak`` outside (matches quillan_ternary)."""
    if not 0.0 <= leak < 1.0:
        raise ValueError(f"ste leak {leak} outside [0,1)")
    x_q = torch.round(torch.clamp(xs, lo, hi))
    # inclusive-boundary mask: clamp() grad is 0 AT bound; documented
    # mask passes inside [lo,hi] inclusive (matches quillan_ternary fix)
    inside = ((xs.detach() >= lo) & (xs.detach() <= hi)).to(xs.dtype)
    grad_factor = inside + leak * (1.0 - inside)
    proxy = xs * grad_factor + (xs.detach() * (1.0 - grad_factor))
    # forward value must equal clamped xs (+leak tail); rebuild exactly:
    fwd = torch.clamp(xs, lo, hi)
    if leak:
        fwd = fwd + leak * (xs - fwd)
    proxy = fwd.detach() + (proxy - proxy.detach())
    return proxy + (x_q - fwd).detach()


def quantize_activation_int4_absmean(x: torch.Tensor,
                                     leak: float = 0.0) -> torch.Tensor:
    """a4.8 [60] Eq.7: (beta/sqrt7)*RoundClip(sqrt7*x/beta, -8, 7),
    beta = per-token mean|x|. Dense over every element."""
    beta = x.detach().abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)  # detached scale
    xs = math.sqrt(7.0) * x / beta
    return _ste_clipped(xs, -8.0, 7.0, leak) * (beta / math.sqrt(7.0))


def quantize_activation_int8_absmax(x: torch.Tensor,
                                    leak: float = 0.0) -> torch.Tensor:
    """Per-token absmax INT8 [-127,127] intermediate [60 a4.8]."""
    scale = 127.0 / x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)  # detached
    return _ste_clipped(x * scale, -127.0, 127.0, leak) / scale


@dataclass
class ActivationQuantSite:
    """One declared activation-quant site (e.g. 'h.0.attn_in',
    'h.0.wo_in'). bits=4 -> INT4-absmean, bits=8 -> INT8-absmax.
    Toggling ``enabled`` must change output (not inert) -- tested."""
    name: str
    bits: int = 4
    enabled: bool = True
    leak: float = 0.0
    last_stats: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.bits not in (4, 8):
            raise ValueError(f"site {self.name}: bits {self.bits} not in (4, 8)")

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            self.last_stats = {"site": self.name, "enabled": False}
            return x
        y = (quantize_activation_int4_absmean(x, self.leak) if self.bits == 4
             else quantize_activation_int8_absmax(x, self.leak))
        with torch.no_grad():
            beta = x.detach().abs().mean(dim=-1)
            self.last_stats = {
                "site": self.name, "enabled": True, "bits": self.bits,
                "beta_mean": float(beta.mean()),
                "max_abs_err": float((y.detach() - x.detach()).abs().max()),
                "changed_frac": float((y.detach() != x.detach()).float().mean()),
            }
        return y


class SiteQuantizer:
    """Registry of declared per-site quantizers. Unknown site = loud
    error (an undeclared site silently passing FP is the inert-wiring
    failure this module exists to prevent)."""

    def __init__(self, sites: list[ActivationQuantSite]):
        self.sites = {s.name: s for s in sites}
        if len(self.sites) != len(sites):
            raise ValueError("duplicate activation-quant site names")

    def apply(self, site: str, x: torch.Tensor) -> torch.Tensor:
        if site not in self.sites:
            raise KeyError(f"undeclared activation-quant site {site!r}; "
                           f"declared: {sorted(self.sites)}")
        return self.sites[site](x)

    def set_enabled(self, site: str, enabled: bool) -> None:
        if site not in self.sites:
            raise KeyError(f"undeclared activation-quant site {site!r}")
        self.sites[site].enabled = bool(enabled)

    def declaration(self) -> dict:
        return {n: {"bits": s.bits, "enabled": s.enabled}
                for n, s in sorted(self.sites.items())}


def quantize_activation_at_site(x: torch.Tensor,
                                site: ActivationQuantSite) -> torch.Tensor:
    """Functional form of the declared per-site quantizer [60]:
    enabled INT4/INT8 site transforms x; disabled site is identity."""
    return site(x)


# ----------------------------------------------------------------------
# Row 61: gamma declaration + ternary audit.
# ----------------------------------------------------------------------
GAMMA_MODES = ("per_tensor", "per_row")


@dataclass(frozen=True)
class GammaDeclaration:
    """Declared gamma scope for one ternary tensor [61]. Papers use
    per_tensor (absmean over the tensor); shipped Quillan checkpoints
    trained per_row -- a declared deviation, chosen explicitly here,
    never silently. bias=False is the [61] ternary-linear rule."""
    mode: str = "per_tensor"
    bias: bool = False

    def __post_init__(self):
        if self.mode not in GAMMA_MODES:
            raise ValueError(f"gamma mode {self.mode!r} not in {GAMMA_MODES}")
        if self.bias:
            raise ValueError("ternary linears are bias=False per [61]; "
                             "declare legacy biases as audit exceptions")


def gamma_values(w: torch.Tensor, decl: GammaDeclaration,
                 eps: float = 1e-5) -> torch.Tensor:
    """Absmean gamma: per_tensor -> scalar tensor; per_row -> [out,1]."""
    if decl.mode == "per_row":
        return w.detach().float().abs().mean(dim=-1, keepdim=True).clamp(min=eps)
    return w.detach().float().abs().mean().clamp(min=eps)


def quantize_ternary_declared(w: torch.Tensor, decl: GammaDeclaration,
                              leak: float = 0.0) -> torch.Tensor:
    """{-gamma,0,+gamma} = gamma*RoundClip(w/gamma,-1,1) [61 Eqs.1-3],
    clipped STE. Gamma computed (absmean), not a learned parameter."""
    gamma = gamma_values(w, decl).to(w.dtype)
    return _ste_clipped(w / gamma, -1.0, 1.0, leak) * gamma


# E2M1 FP4 magnitudes (row 12 quarantine detection grid).
_FP4_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _looks_fp4_grid(values: torch.Tensor) -> bool:
    """True if distinct magnitudes sit on a scaled E2M1 grid with >2
    nonzero levels (ternary has exactly 1 nonzero magnitude)."""
    mags = torch.unique(values.abs())
    mags = mags[mags > 0]
    if mags.numel() <= 2:
        return False
    scale = float(mags.min()) / 0.5  # smallest E2M1 step unit
    grid = torch.tensor(_FP4_E2M1) * scale
    return bool(all(torch.any(torch.isclose(m, grid, rtol=1e-4, atol=1e-6))
                    for m in mags))


def audit_ternary(w: torch.Tensor, decl: GammaDeclaration | None,
                  name: str = "", min_numel_binary_check: int = 64) -> dict:
    """Audit an EXPORTED (already-quantized) tensor against its gamma
    declaration. Catches: undeclared (decl=None), FP4-grid values,
    binary {-g,+g} with no zero state, and off-grid values. A latent
    FP tensor fails here by design -- audit what you export."""
    base = {"name": name, "numel": int(w.numel()), "ok": False,
            "failures": [], "p0": None, "gamma_mode": None}
    if decl is None:
        base["failures"].append("undeclared gamma (row 61: 100% declared)")
        return base
    base["gamma_mode"] = decl.mode
    if any(m in name.lower() for m in _FP4_MARKERS):
        base["failures"].append("FP4-quarantined name (row 12)")
        return base
    wf = w.detach().float()
    # Recover gamma from the tensor itself: nonzero magnitude level(s).
    # per_row: per-row nonzero magnitude must be single-valued per row.
    if decl.mode == "per_row" and wf.dim() >= 2:
        ratios_ok, p0s, gammas = True, [], []
        for row in wf.reshape(wf.shape[0], -1):
            nz = torch.unique(row[row != 0].abs())
            if nz.numel() > 1:
                ratios_ok = False
            gammas.append(float(nz[0]) if nz.numel() else 0.0)
            p0s.append(float((row == 0).float().mean()))
        base["p0"] = float(sum(p0s) / len(p0s)) if p0s else None
        base["gamma_mean"] = float(sum(gammas) / len(gammas)) if gammas else 0.0
        if not ratios_ok:
            base["failures"].append(
                "per-row magnitudes not in {-gamma,0,+gamma}")
    else:
        nz = torch.unique(wf[wf != 0].abs())
        base["p0"] = float((wf == 0).float().mean())
        base["gamma_mean"] = float(nz[0]) if nz.numel() == 1 else None
        base["nonzero_levels"] = int(nz.numel())
        if nz.numel() > 1:
            base["failures"].append(
                f"{nz.numel()} nonzero magnitude levels, ternary allows 1")
    if _looks_fp4_grid(wf):
        base["failures"].append("values on FP4 E2M1 grid (row 12 quarantine)")
    if (base["p0"] == 0.0 and w.numel() >= min_numel_binary_check
            and not base["failures"]):
        base["failures"].append(
            "binary {-gamma,+gamma}: zero state absent (p0=0), not ternary")
    base["ok"] = not base["failures"]
    return base


def audit_state_dict_ternary(state_dict: dict,
                             declarations: dict,
                             exceptions: dict | None = None) -> dict:
    """Whole-export audit [61]: every tensor must be either declared
    ternary (GammaDeclaration in ``declarations``) or a declared
    exception with a reason (embeddings/norms/routers/...). FP4 names
    raise via the row-12 quarantine before anything passes."""
    assert_no_fp4_weights(state_dict)
    exceptions = exceptions or {}
    rows, declared = [], 0
    for name, tensor in state_dict.items():
        if name in declarations:
            declared += 1
            rows.append(audit_ternary(tensor, declarations[name], name))
        elif name in exceptions:
            rows.append({"name": name, "ok": True, "category": "exception",
                         "reason": exceptions[name], "failures": []})
        else:
            rows.append(audit_ternary(tensor, None, name))
    total = len(state_dict)
    return {"ok": all(r["ok"] for r in rows) and total > 0,
            "declared_frac": (declared + len([n for n in exceptions
                                              if n in state_dict]))
                             / total if total else 0.0,
            "ternary_tensors": declared, "total_tensors": total,
            "rows": rows}


# ----------------------------------------------------------------------
# Row 57: Fisher bit-budget reallocation (params exact-equal) + p0.
# ----------------------------------------------------------------------
@dataclass
class BudgetSite:
    """One reallocation site: a LoRA-rank block or activation-bit site.
    ``params`` = current parameter count; ``fisher`` = total Fisher
    sensitivity of the site (sum of diagonal / ablation delta >= 0)."""
    name: str
    params: int
    fisher: float
    kind: str = "lora_rank"  # or "activation_bits"

    def __post_init__(self):
        if self.params <= 0:
            raise ValueError(f"site {self.name}: params must be > 0")
        if self.fisher < 0 or not math.isfinite(self.fisher):
            raise ValueError(f"site {self.name}: fisher must be finite >= 0")
        if self.kind not in ("lora_rank", "activation_bits"):
            raise ValueError(f"site {self.name}: unknown kind {self.kind!r}")


def reallocate_bit_budget(sites: list[BudgetSite],
                          min_params_per_site: int = 0) -> dict:
    """Reallocate the SAME total params across sites ∝ Fisher weight
    [57]: dense-pull/ternary locked, only the budget moves. Integer
    largest-remainder => sum(new_params) == sum(params) EXACTLY.
    All-zero Fisher -> equal split. Returns per-site new_params/delta."""
    if not sites:
        raise ValueError("no budget sites")
    if min_params_per_site < 0:
        raise ValueError("min_params_per_site must be >= 0")
    total = sum(s.params for s in sites)
    floor_total = min_params_per_site * len(sites)
    if floor_total > total:
        raise ValueError(f"min floor {floor_total} exceeds total {total}")
    pool = total - floor_total
    weights = [s.fisher for s in sites]
    if sum(weights) <= 0:
        weights = [1.0] * len(sites)
    wsum = sum(weights)
    exact = [pool * w / wsum for w in weights]
    alloc = [int(math.floor(e)) for e in exact]
    remainder = pool - sum(alloc)  # 0 <= remainder < len(sites)
    order = sorted(range(len(sites)),
                   key=lambda i: (-(exact[i] - alloc[i]), sites[i].name))
    for i in order[:remainder]:
        alloc[i] += 1
    rows = [{"name": s.name, "kind": s.kind, "params_before": s.params,
             "params_after": min_params_per_site + a,
             "delta": min_params_per_site + a - s.params,
             "fisher": s.fisher}
            for s, a in zip(sites, alloc)]
    after = sum(r["params_after"] for r in rows)
    assert after == total, f"param budget drift {after} != {total}"
    return {"total_params_before": total, "total_params_after": after,
            "exact_equal": after == total, "sites": rows}


def p0_report(codes_or_weights: torch.Tensor) -> dict:
    """Zero-state occupancy p0 of ternary codes/weights vs analytic
    1-exp(-1/2) ~= 0.393469 [57]; gate |p0-analytic| <= 0.05 where
    the analytic claim is made."""
    t = codes_or_weights.detach()
    p0 = float((t == 0).float().mean()) if t.numel() else 0.0
    return {"p0": p0, "p0_analytic": P0_ANALYTIC,
            "delta": p0 - P0_ANALYTIC,
            "within_0.05": abs(p0 - P0_ANALYTIC) <= 0.05,
            "numel": int(t.numel())}


# ----------------------------------------------------------------------
# Row 62: two-stage weight-decay schedule WD -> 0.1 -> 0 (logged).
# ----------------------------------------------------------------------
def two_stage_wd(step: int, total_steps: int, wd_start: float,
                 mid_step: int, wd_mid: float = 0.1,
                 wd_end: float = 0.0) -> float:
    """Linear stage 1: wd_start -> wd_mid (0.1) over [0, mid_step];
    linear stage 2: wd_mid -> wd_end (0) over [mid_step, total_steps].
    Exact at step=0 (wd_start), mid_step (wd_mid), >=total (wd_end).
    Monotonic non-increasing; wd_start >= wd_mid >= wd_end >= 0."""
    if total_steps <= 0 or not (0 < mid_step < total_steps):
        raise ValueError(f"need 0 < mid_step({mid_step}) < "
                         f"total_steps({total_steps})")
    if not (wd_start >= wd_mid >= wd_end >= 0.0):
        raise ValueError(f"need wd_start>=wd_mid>=wd_end>=0, got "
                         f"{wd_start}, {wd_mid}, {wd_end}")
    s = min(max(int(step), 0), total_steps)
    if s <= mid_step:
        return wd_start + (wd_mid - wd_start) * (s / mid_step)
    return wd_mid + (wd_end - wd_mid) * ((s - mid_step)
                                         / (total_steps - mid_step))


class TwoStageWDSchedule:
    """Callable schedule for the runner; every call optionally appends
    {step, wd, stage} to ``log`` so the logged WD hitting 0.1 then 0
    is auditable after the run [62 gate]."""

    def __init__(self, total_steps: int, wd_start: float, mid_step: int,
                 wd_mid: float = 0.1, wd_end: float = 0.0,
                 log: list | None = None):
        # validate eagerly via one probe call
        two_stage_wd(0, total_steps, wd_start, mid_step, wd_mid, wd_end)
        self.total_steps, self.wd_start = total_steps, wd_start
        self.mid_step, self.wd_mid, self.wd_end = mid_step, wd_mid, wd_end
        self.log = log

    def __call__(self, step: int) -> float:
        wd = two_stage_wd(step, self.total_steps, self.wd_start,
                          self.mid_step, self.wd_mid, self.wd_end)
        if self.log is not None:
            self.log.append({"step": int(step), "wd": wd,
                             "stage": 1 if step <= self.mid_step else 2})
        return wd

    def apply_to_optimizer(self, optimizer, step: int) -> float:
        """Set wd on every param group (logged); returns the wd used."""
        wd = self(step)
        for group in optimizer.param_groups:
            group["weight_decay"] = wd
        return wd
