"""Phase 2 canonical ternary numerics (JD 2026-12-16: right, not fake).

Decisions (paper evidence in PHASE2-REPORT.md / map v2 entries 01):
- Weight scale gamma: papers [61][62][65] use PER-TENSOR absmean.
  Shipped Quillan checkpoints were trained PER-ROW (oni mean(dim=-1)).
  Default stays per_row for checkpoint identity (forward unchanged);
  per_tensor is the paper-canonical mode for new training, selectable
  explicitly and A/B-measured before any checkpoint migration.
  Per-row is a DECLARED deviation, never claimed as exact b1.58.
- Activation quant: PER-TOKEN absmax INT8 [-127,127].
  [61] pp.2-3 per-token, [62] p.2 per-token, [65] p.3 Eq.5 per-token.
  bitnet.cpp paper [63] pp.2,6 says per-tensor -- conflicts with the
  training papers; training papers win. "Lossless" in quillan.cpp
  means exact vs THIS graph. [-127,127] symmetric is a declared
  deviation from [60]/[65] [-128,127]; kept for checkpoint identity.
- STE: clipped proxy [157] -- gradient passes inside clip range,
  leak (default 0) outside. Forward unchanged at insertion.
  Theorem scope is binary-activation/Gaussian/2-layer; ternary-weight
  use is principled analogy (match-at-extrema), NOT proof. STE is
  biased [147] p.7 -- never claim unbiased.
- Scales are COMPUTED (absmean/absmax of latent/activations), not
  learned parameters, per [61] Eqs.1-3. No scale parameters added:
  param-neutral, checkpoint-compatible. Scales are treated as
  CONSTANTS in backward (detached): gamma/beta/scale coupling
  otherwise leaks gradient outside the clip (lane-c-status measured
  grad ~0.994 where clipped STE requires 0; reproduced 0.879 on
  [0.01,0.02,10] INT4) and distorts inside-clip grad (1.879 vs 1).
  Detach is backward-only; forward values are bit-identical.
- Vocab frozen 200,005. Dense-pull 34, no token skipping.
"""
import hashlib
import math

import torch
import torch.nn.functional as F

VOCAB_SIZE = 200005
GAMMA_MODES = ("per_row", "per_tensor")
DEFAULT_GAMMA_MODE = "per_row"  # legacy checkpoint identity; see header
ACT_BITS = 8
ACT_QMAX = 127


def weight_gamma(w: torch.Tensor, mode: str = DEFAULT_GAMMA_MODE,
                 eps: float = 1e-5) -> torch.Tensor:
    """Absmean scale gamma. per_row: [out,1]; per_tensor: scalar tensor."""
    if mode == "per_row":
        return w.abs().mean(dim=-1, keepdim=True).clamp(min=eps)
    if mode == "per_tensor":
        return w.abs().mean().clamp(min=eps)
    raise ValueError(f"gamma mode {mode!r} not in {GAMMA_MODES}")


def _clipped_ste_round_clip(xs: torch.Tensor, lo: float, hi: float,
                            leak: float) -> torch.Tensor:
    """RoundClip(xs, lo, hi) forward; clipped-STE backward.

    Grad wrt xs is exactly 1 for lo<=xs<=hi (inclusive) and `leak`
    outside. The boundary correction is load-bearing: clamp()'s own
    derivative is 0 AT lo/hi, which would silently zero the grad of
    e.g. every per-token absmax element (scaled value exactly +-127)
    and any weight with |w/gamma| exactly 1. Forward is unchanged:
    the correction term is exactly 0 in value.
    """
    clipped = torch.clamp(xs, lo, hi)
    q = torch.round(clipped)
    proxy = clipped + leak * (xs - clipped) if leak else clipped
    at_bound = (xs.detach() == lo) | (xs.detach() == hi)
    proxy = proxy + torch.where(
        at_bound, (xs - xs.detach()) * (1.0 - leak), torch.zeros_like(xs))
    return proxy + (q - proxy).detach()


def quantize_weight(w: torch.Tensor, mode: str = DEFAULT_GAMMA_MODE,
                    eps: float = 1e-5, leak: float = 0.0) -> torch.Tensor:
    """Ternary {-gamma,0,+gamma}, RoundClip(w/gamma,-1,1) [61] Eqs.1-3.

    Backward: clipped STE -- d/dw passes where |w/gamma|<=1, scaled by
    `leak` outside (default 0). Forward identical to legacy identity-STE
    version; only backward changes. Gamma is detached (constant scale):
    undetached, d(gamma)/dw leaks grad to outside-clip weights and
    cross-couples rows; detached, grad is exactly 1 inside / leak outside.
    """
    if not 0.0 <= leak < 1.0:
        raise ValueError(f"ste leak {leak} outside [0,1)")
    gamma = weight_gamma(w.detach(), mode, eps)
    return _clipped_ste_round_clip(w / gamma, -1.0, 1.0, leak) * gamma


def quantize_activation(x: torch.Tensor, leak: float = 0.0) -> torch.Tensor:
    """Per-token absmax INT8 [-127,127], clipped STE.

    Note: under per-token absmax every element satisfies |x*scale|<=127
    by construction, so the clip mask is all-ones (vacuous) -- the
    clipped form matters at INT4-absmean sites below and is kept here
    so train/export/runtime share one formula. Scale is detached
    (constant), same rule as gamma/beta: undetached absmax coupling
    distorts the max element's grad (0.997 vs 1 on [0.01,0.02,10]).
    """
    if not 0.0 <= leak < 1.0:
        raise ValueError(f"ste leak {leak} outside [0,1)")
    scale = ACT_QMAX / x.detach().abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5)
    return _clipped_ste_round_clip(x * scale, -ACT_QMAX, ACT_QMAX, leak) / scale


def quantize_activation_int4_absmean(x: torch.Tensor,
                                     leak: float = 0.0) -> torch.Tensor:
    """a4.8 [60] Eq.7 / v2 [65] Eq.6: (beta/sqrt7)*RoundClip(sqrt7*x/beta,-8,7),
    beta=mean(|x|) per token. Clipped STE mask is nontrivial here.
    Beta is detached (constant scale): undetached, the dominant
    outside-clip element still received grad ~0.88-0.99 via d(beta)/dx
    (lane-c-status bug) and inside-clip grad was distorted to ~1.88;
    detached, grad is exactly 1 inside [-8,7] / leak outside.
    Forward unchanged. Not wired into shipped sites yet (Phase 2 A/B
    candidate); TopK sparsification from [60] is rejected (no token
    skipping)."""
    if not 0.0 <= leak < 1.0:
        raise ValueError(f"ste leak {leak} outside [0,1)")
    beta = x.detach().abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
    xs = math.sqrt(7.0) * x / beta
    return _clipped_ste_round_clip(xs, -8.0, 7.0, leak) * (beta / math.sqrt(7.0))


def pack_i2s(x_ternary: torch.Tensor) -> torch.Tensor:
    """I2_S 2-bit packing {-1:00, 0:01, +1:10} [59][63], 4 weights/byte,
    low bits first. Padding trits are 0 (code 01)."""
    orig_shape = x_ternary.shape
    q = torch.clamp(torch.round(x_ternary), -1.0, 1.0).to(torch.int64)
    code = (q + 1).to(torch.uint8)
    rem = (-orig_shape[-1]) % 4
    if rem:  # pad per row (last dim), never across rows
        code = F.pad(code, (0, rem), value=1)
    c = code.reshape(*orig_shape[:-1], -1, 4)
    return c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)


def unpack_i2s(packed: torch.Tensor, orig_shape) -> torch.Tensor:
    codes = torch.stack([(packed >> s) & 0x03 for s in (0, 2, 4, 6)], dim=-1)
    codes = codes.reshape(*packed.shape[:-1], packed.shape[-1] * 4)
    return codes[..., :orig_shape[-1]].to(torch.float32) - 1.0


# ------------------------------------------------------------------
# Declared exception list. Categories:
#   ternary   -- declared ternary, audited {-1,0,+1}*gamma
#   exception -- declared non-ternary with reason, must stay untouched
#   gap       -- non-ternary backbone NOT yet migrated; declared gap,
#                never silently called ternary or exception-by-design
# ------------------------------------------------------------------
EXCEPTION_RULES = [
    ("embedding", ("wte.", "token_memory", "embed"), "embeddings FP [64] p.3 higher precision; [61] silent, declared here"),
    ("lm_head", ("lm_head.",), "output head FP, declared (vocab 200,005 frozen)"),
    ("norm", ("ln_", "_norm", "norm.", "norm_"), "norms FP [61][62] SubLN/RMSNorm"),
    ("router_pull", ("router", "pull_gate", "moe_gate", "gate.weight", "prior"), "fp32 routers/pull-gates, dense-pull math [57] leverage argument"),
    ("lora_factor", ("lora_A", "lora_B", ".experts."), "Council LoRA-rank factors FP; rank budget is the scale-in knob (Phase 3)"),
    ("bias", (".bias",), "biases FP; ternary linears should be bias=False per [61] (legacy biases declared)"),
]


def classify_name(name: str):
    """Name-based classification for state-dict audit. Returns
    (category, reason). Module-type audit in audit_model overrides
    for BitLinear/PackedTernaryLinear weights."""
    low = name.lower()
    for cat, pats, reason in EXCEPTION_RULES:
        if any(p.lower() in low for p in pats):
            return ("exception:" + cat, reason)
    if "quillan_finalizer_q" in low:
        return ("exception:finalizer_fp", "BitLinear with quantize_weight=False in oni -- FP by construction, declared")
    if "prism.vectors" in low:
        return ("ternary", "BitLinear prism weight")
    if any(k in low for k in ("c_attn.weight", "c_proj.weight", "c_fc.weight",
                              "q1_bridge", "q2_bridge")):
        return ("gap", "backbone linear not yet BitLinear in default config; migration measured, not silent")
    core = ("h.", "wte.", "lm_head.", "q1_bridge", "q2_bridge",
            "ingest_gate", "ln_f", "quillan_finalizer", "quillan_comm")
    if not low.startswith(core):
        return ("exception:pack_fp",
                "paper-pack/harness module FP; per-pack ternary decision in its phase, declared not silent")
    return ("undeclared", "core tensor with no rule -- audit must fail loud")


def audit_tensor_ternary(w: torch.Tensor, mode: str = DEFAULT_GAMMA_MODE):
    """Quantize latent w, verify values in {-gamma,0,+gamma} exactly."""
    with torch.no_grad():
        gamma = weight_gamma(w.detach().float(), mode)
        q = quantize_weight(w.detach().float(), mode)
        ratio = q / gamma
        ok = bool(torch.all((ratio == -1) | (ratio == 0) | (ratio == 1)))
        return {"ok": ok, "zero_frac": float((ratio == 0).float().mean()),
                "gamma_mean": float(gamma.mean()), "gamma_min": float(gamma.min()),
                "gamma_max": float(gamma.max()), "numel": int(w.numel())}


def audit_model(model, mode: str = DEFAULT_GAMMA_MODE):
    """Whole-model ternary audit. Declared-ternary tensors verified;
    exceptions hashed before/after (audit must not mutate); gaps and
    undeclared listed. passed_declared != whole-model strict ternary."""
    sd = model.state_dict()
    hashes_before = {k: hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
                     for k, v in sd.items() if v.numel() < 5_000_000}
    bitlinear = {n + ".weight" for n, m in model.named_modules()
                 if type(m).__name__ in ("BitLinear", "PackedTernaryLinear")
                 and getattr(m, "quantize_weight", True)}
    rows, counts = [], {}
    for name, tensor in sd.items():
        if name in bitlinear and tensor.dtype.is_floating_point and tensor.dim() == 2:
            cat, reason = "ternary", "BitLinear/PackedTernaryLinear weight (module type)"
        elif name.endswith("weight_packed"):
            cat, reason = "ternary", "packed ternary buffer (I2_S/5-trit)"
        elif name.endswith("weight_scale"):
            cat, reason = "exception:scale", "computed/exported scale, not a weight"
        else:
            cat, reason = classify_name(name)
        counts[cat] = counts.get(cat, 0) + 1
        row = {"name": name, "category": cat, "reason": reason,
               "shape": list(tensor.shape), "numel": int(tensor.numel())}
        if cat == "ternary" and tensor.dtype.is_floating_point and tensor.dim() == 2:
            row.update(audit_tensor_ternary(tensor, mode))
        rows.append(row)
    hashes_after = {k: hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
                    for k, v in model.state_dict().items() if v.numel() < 5_000_000}
    ternary_rows = [r for r in rows if r["category"] == "ternary" and "ok" in r]
    return {
        "mode": mode, "counts": counts, "rows": rows,
        "declared_ternary_ok": all(r["ok"] for r in ternary_rows) and bool(ternary_rows),
        "declared_ternary_tensors": len(ternary_rows),
        "gap_tensors": [r["name"] for r in rows if r["category"] == "gap"],
        "undeclared_tensors": [r["name"] for r in rows if r["category"] == "undeclared"],
        "exceptions_untouched": hashes_before == hashes_after,
        "whole_model_strict_ternary": not any(
            r["category"] in ("gap", "undeclared") for r in rows),
    }


def ce_probe(model, token_batches, label="tiny/random"):
    """CE probe harness: train-graph vs eval-graph CE on fixed batches.
    Ready for real checkpoint: caller loads weights, passes held-out
    token batches [B,T] (targets = shifted inputs). Tiny/random runs
    must keep label honest -- not a quality number."""
    results = {}
    for mode_name, training in (("train_graph", True), ("eval_graph", False)):
        model.train(training)
        total, ntok = 0.0, 0
        with torch.no_grad():
            for batch in token_batches:
                out = model(batch)
                logits = out[0] if isinstance(out, tuple) else out
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                    batch[:, 1:].reshape(-1), reduction="sum")
                total += float(loss); ntok += batch[:, 1:].numel()
        results[mode_name + "_ce"] = total / max(ntok, 1)
    results["ce_delta_train_minus_eval"] = results["train_graph_ce"] - results["eval_graph_ce"]
    results["label"] = label
    results["vocab_size"] = VOCAB_SIZE
    return results
