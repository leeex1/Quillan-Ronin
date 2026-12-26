"""lm_head dtype options (Phase 7 flag / PHASE8-PREP, Task 1e).

The head is read densely every token (all 200,005 vocab rows), tied
or not, so its dtype dominates the ~100 tok/s bandwidth bar:
Mini (H=896) FP32 head = 716.8 MB/token, Flagship (H=2048) =
1638.4 MB/token (scales excluded; exact bytes in
``lm_head_bandwidth_table``).

Options built here, neither wired into any shipped default:
- ``Int8LmHead``: per-row symmetric INT8 (absmax/127 per vocab row).
  Per-row over per-tensor because vocab rows have wildly different
  norms (frequent vs rare tokens); one tensor-wide scale would crush
  small rows to a few codes. Cost is one FP32 scale per row
  (200,005 x 4 B = 0.8 MB, included in storage accounting).
- ``TernaryLmHead``: I2_S-compatible 2-bit packing
  ({-1:00, 0:01, +1:10}, canonical ``quillan_ternary.pack_i2s``)
  with per-row absmean gamma (legacy checkpoint identity mode;
  per-tensor selectable). 4x smaller again than INT8.

RECOMMENDATION (pending JD decision, see ``lm_head_recommendation``):
INT8 per-row is the safe default -- smallest change from FP head
numerics, 4x bandwidth cut. Ternary only if a CE/logit-parity probe
on a REAL checkpoint (``lm_head_parity_probe`` on held-out batches)
shows a delta inside a JD-set tolerance; its accuracy cost is
currently UNMEASURED and no tiny/synthetic number here claims it.
This module changes no shipped dtype/default anywhere; importing it
has no side effects.

Honesty note on speed: the reference ``forward`` dequantizes to a
dense FP weight, so it proves numerics/storage, not tok/s. The
bandwidth table is the bytes a fused packed kernel would read per
token; realising it needs that kernel (quillan.cpp lane), measured
on JD's box.
"""
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # bare import when src/ is on sys.path (shipped convention)
    from quillan_ternary import GAMMA_MODES, VOCAB_SIZE, pack_i2s, unpack_i2s, weight_gamma
except ImportError:  # pragma: no cover - package-style fallback
    from .quillan_ternary import GAMMA_MODES, VOCAB_SIZE, pack_i2s, unpack_i2s, weight_gamma

MINI_HIDDEN = 896
FLAGSHIP_HIDDEN = 2048
DEFAULT_LABEL = "tiny/synthetic -- NOT a quality number, NOT a gate pass"
RECOMMENDED_DEFAULT = "int8_per_row"


def _check_weight_2d(w: torch.Tensor, what: str = "weight") -> None:
    if not isinstance(w, torch.Tensor) or w.dim() != 2:
        raise ValueError(f"{what} must be a 2D tensor [vocab, hidden], got "
                         f"{type(w).__name__} shape {getattr(w, 'shape', None)}")
    if not w.dtype.is_floating_point:
        raise ValueError(f"{what} must be floating point, got {w.dtype}")


# ------------------------------------------------------------------
# INT8 per-row quantize / dequantize
# ------------------------------------------------------------------
def quantize_int8_per_row(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8: scale = absmax(row)/127 (FP32 [vocab,1]),
    codes in [-127,127]. Zero rows get scale 1.0 and zero codes.
    Round-trip error per element <= scale/2 by construction."""
    _check_weight_2d(w)
    wf = w.detach().float()
    scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(wf / scale).clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_int8_per_row(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if q.dtype != torch.int8 or q.dim() != 2:
        raise ValueError(f"q must be int8 [vocab, hidden], got {q.dtype} {tuple(q.shape)}")
    if scale.shape != (q.size(0), 1):
        raise ValueError(f"scale must be [vocab,1]=({q.size(0)},1), got {tuple(scale.shape)}")
    return q.float() * scale.float()


# ------------------------------------------------------------------
# Ternary I2_S quantize / dequantize
# ------------------------------------------------------------------
def quantize_ternary_i2s(w: torch.Tensor, gamma_mode: str = "per_row"
                         ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """Ternary {-gamma,0,+gamma} codes packed I2_S (2-bit, per-row
    padding to a multiple of 4). Returns (packed uint8
    [vocab, ceil(hidden/4)], gamma, orig_shape). Gamma is computed
    (absmean), not learned -- param-neutral, as in quillan_ternary."""
    _check_weight_2d(w)
    if gamma_mode not in GAMMA_MODES:
        raise ValueError(f"gamma_mode {gamma_mode!r} not in {GAMMA_MODES}")
    wf = w.detach().float()
    gamma = weight_gamma(wf, gamma_mode)
    codes = torch.round(torch.clamp(wf / gamma, -1.0, 1.0))
    return pack_i2s(codes), gamma, (int(w.size(0)), int(w.size(1)))


def dequantize_ternary_i2s(packed: torch.Tensor, gamma: torch.Tensor,
                           orig_shape: Sequence[int]) -> torch.Tensor:
    if packed.dtype != torch.uint8 or packed.dim() != 2:
        raise ValueError(f"packed must be uint8 [vocab, ceil(hidden/4)], got "
                         f"{packed.dtype} {tuple(packed.shape)}")
    if len(orig_shape) != 2 or packed.size(0) != orig_shape[0] \
            or packed.size(1) != math.ceil(orig_shape[1] / 4):
        raise ValueError(f"packed shape {tuple(packed.shape)} inconsistent with "
                         f"orig_shape {tuple(orig_shape)}")
    return unpack_i2s(packed, tuple(orig_shape)) * gamma.float()


# ------------------------------------------------------------------
# Head modules (reference forward: dequantize, then dense matmul)
# ------------------------------------------------------------------
class Int8LmHead(nn.Module):
    """Per-row INT8 lm_head. Buffers only (no trainable params):
    ``weight_int8`` [vocab, hidden], ``weight_scale`` [vocab, 1],
    optional ``bias`` [vocab]."""

    def __init__(self, weight_int8: torch.Tensor, weight_scale: torch.Tensor,
                 bias: Optional[torch.Tensor] = None):
        super().__init__()
        if weight_int8.dtype != torch.int8 or weight_int8.dim() != 2:
            raise ValueError("weight_int8 must be int8 [vocab, hidden]")
        if weight_scale.shape != (weight_int8.size(0), 1):
            raise ValueError("weight_scale must be [vocab, 1]")
        self.out_features, self.in_features = int(weight_int8.size(0)), int(weight_int8.size(1))
        self.register_buffer("weight_int8", weight_int8)
        self.register_buffer("weight_scale", weight_scale.float())
        if bias is not None:
            if bias.shape != (self.out_features,):
                raise ValueError(f"bias must be [vocab]=({self.out_features},)")
            self.register_buffer("bias", bias.detach().float())
        else:
            self.bias = None

    @classmethod
    def from_weight(cls, weight: torch.Tensor,
                   bias: Optional[torch.Tensor] = None) -> "Int8LmHead":
        q, scale = quantize_int8_per_row(weight)
        return cls(q, scale, bias)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "Int8LmHead":
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"from_linear expects nn.Linear, got {type(linear).__name__}")
        return cls.from_weight(linear.weight.detach(),
                               None if linear.bias is None else linear.bias.detach())

    def dequantized_weight(self) -> torch.Tensor:
        return dequantize_int8_per_row(self.weight_int8, self.weight_scale)

    def storage_bytes(self) -> int:
        n = self.weight_int8.numel() + self.weight_scale.numel() * 4
        return n + (self.bias.numel() * 4 if self.bias is not None else 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.float(), self.dequantized_weight(), self.bias)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"dtype=int8_per_row, storage_bytes={self.storage_bytes()}")


class TernaryLmHead(nn.Module):
    """I2_S ternary lm_head. Buffers: ``weight_packed`` uint8
    [vocab, ceil(hidden/4)], ``weight_gamma`` ([vocab,1] per-row or
    scalar per-tensor), optional ``bias`` [vocab]."""

    def __init__(self, weight_packed: torch.Tensor, weight_gamma: torch.Tensor,
                 orig_shape: Sequence[int], bias: Optional[torch.Tensor] = None,
                 gamma_mode: str = "per_row"):
        super().__init__()
        if gamma_mode not in GAMMA_MODES:
            raise ValueError(f"gamma_mode {gamma_mode!r} not in {GAMMA_MODES}")
        # Validate via dequantize shape rules before registering.
        dequantize_ternary_i2s(weight_packed, weight_gamma, orig_shape)
        self.out_features, self.in_features = int(orig_shape[0]), int(orig_shape[1])
        self.gamma_mode = gamma_mode
        self.register_buffer("weight_packed", weight_packed)
        self.register_buffer("weight_gamma", weight_gamma.float())
        if bias is not None:
            if bias.shape != (self.out_features,):
                raise ValueError(f"bias must be [vocab]=({self.out_features},)")
            self.register_buffer("bias", bias.detach().float())
        else:
            self.bias = None

    @classmethod
    def from_weight(cls, weight: torch.Tensor, bias: Optional[torch.Tensor] = None,
                    gamma_mode: str = "per_row") -> "TernaryLmHead":
        packed, gamma, shape = quantize_ternary_i2s(weight, gamma_mode)
        return cls(packed, gamma, shape, bias, gamma_mode)

    @classmethod
    def from_linear(cls, linear: nn.Linear, gamma_mode: str = "per_row") -> "TernaryLmHead":
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"from_linear expects nn.Linear, got {type(linear).__name__}")
        return cls.from_weight(linear.weight.detach(),
                               None if linear.bias is None else linear.bias.detach(),
                               gamma_mode)

    def dequantized_weight(self) -> torch.Tensor:
        return dequantize_ternary_i2s(
            self.weight_packed, self.weight_gamma,
            (self.out_features, self.in_features))

    def storage_bytes(self) -> int:
        n = self.weight_packed.numel() + self.weight_gamma.numel() * 4
        return n + (self.bias.numel() * 4 if self.bias is not None else 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.float(), self.dequantized_weight(), self.bias)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"dtype=ternary_i2s, gamma_mode={self.gamma_mode!r}, "
                f"storage_bytes={self.storage_bytes()}")


# ------------------------------------------------------------------
# Bandwidth table (exact bytes; MB = 1e6 bytes, PHASE8 convention)
# ------------------------------------------------------------------
def lm_head_bandwidth_table(vocab: int = VOCAB_SIZE,
                            hidden_dims: Optional[Mapping[str, int]] = None,
                            tok_per_s: float = 100.0) -> Dict[str, Any]:
    """Bytes/token read for the dense lm_head, per model shape/dtype.

    ``weight_bytes_per_token`` excludes scales (matches PHASE8-PREP
    table: Mini FP32 716.8 MB, INT8 179.2, ternary 44.8; Flagship
    1638.4 / 409.6 / 102.4). ``total_bytes_per_token_incl_scales``
    adds per-row FP32 scales/gammas. Ternary uses exact I2_S packed
    size vocab*ceil(hidden/4), not a fractional-bit estimate.
    """
    if int(vocab) <= 0 or float(tok_per_s) <= 0:
        raise ValueError("vocab and tok_per_s must be positive")
    shapes = dict(hidden_dims) if hidden_dims is not None else {
        "mini": MINI_HIDDEN, "flagship": FLAGSHIP_HIDDEN}
    if not shapes or any(int(h) <= 0 for h in shapes.values()):
        raise ValueError("hidden_dims must map names to positive hidden sizes")
    models: Dict[str, Any] = {}
    for name, hidden in shapes.items():
        hidden = int(hidden)
        params = int(vocab) * hidden
        rows = {
            "fp32": (params * 4, 0),
            "fp16_bf16": (params * 2, 0),
            "int8_per_row": (params, int(vocab) * 4),
            "ternary_i2s": (int(vocab) * math.ceil(hidden / 4), int(vocab) * 4),
        }
        models[name] = {
            "hidden_dim": hidden, "vocab": int(vocab), "params": params,
            "dtypes": {
                dtype: {
                    "weight_bytes_per_token": weight_bytes,
                    "scale_bytes_per_token": scale_bytes,
                    "total_bytes_per_token_incl_scales": weight_bytes + scale_bytes,
                    "mb_per_token": weight_bytes / 1e6,
                    "mb_per_token_incl_scales": (weight_bytes + scale_bytes) / 1e6,
                    "gb_per_s_at_target": weight_bytes * float(tok_per_s) / 1e9,
                    "gb_per_s_at_target_incl_scales":
                        (weight_bytes + scale_bytes) * float(tok_per_s) / 1e9,
                } for dtype, (weight_bytes, scale_bytes) in rows.items()},
        }
    return {
        "vocab": int(vocab), "tok_per_s_target": float(tok_per_s),
        "models": models,
        "note": "head read is dense per token even when tied; mb = 1e6 bytes; "
                "reference forwards dequantize dense -- bandwidth is realised "
                "only by a fused packed kernel, tok/s unmeasured here; "
                "accuracy cost of int8/ternary head is UNMEASURED until a "
                "real-checkpoint parity probe",
        "recommended_default_pending_jd": RECOMMENDED_DEFAULT,
    }


# ------------------------------------------------------------------
# Parity / CE probe + recommendation
# ------------------------------------------------------------------
def lm_head_parity_probe(weight: torch.Tensor, hidden_batches: Iterable[torch.Tensor],
                         targets: Optional[Iterable[torch.Tensor]] = None,
                         bias: Optional[torch.Tensor] = None,
                         gamma_mode: str = "per_row",
                         label: str = DEFAULT_LABEL) -> Dict[str, Any]:
    """Logit + CE delta of INT8 / ternary heads vs the FP reference.

    ``hidden_batches``: tensors [..., hidden]; ``targets`` (optional,
    same leading shape) token ids for CE. Without targets CE fields
    are None -- reported as unmeasured, never fabricated. Identical
    hidden batches feed all three heads.
    """
    _check_weight_2d(weight)
    vocab, hidden = int(weight.size(0)), int(weight.size(1))
    batches = list(hidden_batches)
    if not batches:
        raise ValueError("lm_head_parity_probe needs at least one hidden batch")
    target_list: Optional[List[torch.Tensor]] = None
    if targets is not None:
        target_list = list(targets)
        if len(target_list) != len(batches):
            raise ValueError("targets must align 1:1 with hidden_batches")
    for i, h in enumerate(batches):
        if not isinstance(h, torch.Tensor) or h.dim() < 1 or h.size(-1) != hidden:
            raise ValueError(f"hidden_batches[{i}] must be [..., {hidden}], got "
                             f"{getattr(h, 'shape', type(h).__name__)}")
        if target_list is not None and tuple(target_list[i].shape) != tuple(h.shape[:-1]):
            raise ValueError(f"targets[{i}] shape {tuple(target_list[i].shape)} != "
                             f"hidden leading shape {tuple(h.shape[:-1])}")

    heads = {"int8_per_row": Int8LmHead.from_weight(weight, bias),
             "ternary_i2s": TernaryLmHead.from_weight(weight, bias, gamma_mode)}
    ref_w = weight.detach().float()
    ref_bias = None if bias is None else bias.detach().float()
    stats: Dict[str, Dict[str, float]] = {
        k: {"max_abs_logit_delta": 0.0, "sum_abs_logit_delta": 0.0,
            "n_logits": 0, "argmax_agree": 0, "n_positions": 0,
            "ce_sum": 0.0} for k in heads}
    ref_ce_sum = 0.0
    with torch.no_grad():
        for i, h in enumerate(batches):
            ref_logits = F.linear(h.float(), ref_w, ref_bias)
            if target_list is not None:
                ref_ce_sum += float(F.cross_entropy(
                    ref_logits.reshape(-1, vocab), target_list[i].reshape(-1),
                    reduction="sum"))
            for name, head in heads.items():
                logits = head(h)
                delta = (logits - ref_logits).abs()
                s = stats[name]
                s["max_abs_logit_delta"] = max(s["max_abs_logit_delta"], float(delta.max()))
                s["sum_abs_logit_delta"] += float(delta.sum())
                s["n_logits"] += int(delta.numel())
                s["argmax_agree"] += int((logits.argmax(-1) == ref_logits.argmax(-1)).sum())
                s["n_positions"] += int(ref_logits[..., 0].numel())
                if target_list is not None:
                    s["ce_sum"] += float(F.cross_entropy(
                        logits.reshape(-1, vocab), target_list[i].reshape(-1),
                        reduction="sum"))
    n_pos = stats["int8_per_row"]["n_positions"]
    options: Dict[str, Any] = {}
    for name, s in stats.items():
        ce = (s["ce_sum"] / n_pos) if target_list is not None else None
        options[name] = {
            "max_abs_logit_delta": s["max_abs_logit_delta"],
            "mean_abs_logit_delta": s["sum_abs_logit_delta"] / max(s["n_logits"], 1),
            "argmax_agreement": s["argmax_agree"] / max(s["n_positions"], 1),
            "ce": ce,
            "ce_delta_vs_fp": (ce - ref_ce_sum / n_pos) if ce is not None else None,
            "storage_bytes": heads[name].storage_bytes(),
        }
    return {
        "label": label, "probe": "lm_head_parity",
        "vocab": vocab, "hidden_dim": hidden, "gamma_mode": gamma_mode,
        "n_batches": len(batches), "n_positions": n_pos,
        "identical_hidden_batches_all_heads": True,
        "fp_reference_ce": (ref_ce_sum / n_pos) if target_list is not None else None,
        "options": options,
        "gate_claim": "none -- measured deltas only; ternary adoption needs "
                      "real-checkpoint held-out delta inside a JD-set tolerance",
    }


def lm_head_recommendation(ce_delta_int8: Optional[float] = None,
                           ce_delta_ternary: Optional[float] = None,
                           jd_ce_tolerance: Optional[float] = None) -> Dict[str, Any]:
    """Default recommendation, honestly conditioned on measurement.

    INT8 per-row is the safe default pending JD's decision. Ternary
    is recommended only when a measured CE delta AND a JD-set
    tolerance are both supplied and the delta is inside it; missing
    numbers keep the recommendation at INT8 with the probe listed
    as still owed -- never promoted on synthetic data.
    """
    if jd_ce_tolerance is not None and jd_ce_tolerance < 0:
        raise ValueError("jd_ce_tolerance must be >= 0")
    for name, v in (("ce_delta_int8", ce_delta_int8), ("ce_delta_ternary", ce_delta_ternary)):
        if v is not None and not math.isfinite(v):
            raise ValueError(f"{name} must be finite when supplied, got {v}")
    ternary_ok = (ce_delta_ternary is not None and jd_ce_tolerance is not None
                  and ce_delta_ternary <= jd_ce_tolerance)
    return {
        "recommended": "ternary_i2s" if ternary_ok else RECOMMENDED_DEFAULT,
        "default_pending_jd_decision": RECOMMENDED_DEFAULT,
        "ce_delta_int8_measured": ce_delta_int8,
        "ce_delta_ternary_measured": ce_delta_ternary,
        "jd_ce_tolerance": jd_ce_tolerance,
        "ternary_condition_met": ternary_ok,
        "rationale": ("ternary CE delta inside JD tolerance; 16x FP32 bandwidth cut"
                      if ternary_ok else
                      "INT8 per-row: 4x FP32 bandwidth cut, smallest numerics "
                      "change; ternary (16x) only after real-checkpoint CE "
                      "probe passes a JD-set tolerance -- currently "
                      + ("unmeasured" if ce_delta_ternary is None
                         else "measured but no JD tolerance / outside it")),
        "still_needs": [] if ternary_ok else [
            "JD lm_head dtype decision",
            "real-checkpoint held-out lm_head_parity_probe (INT8 + ternary)",
            "fused packed kernel + JD-box tok/s before any speed claim"],
        "shipped_defaults_changed": False,
    }
