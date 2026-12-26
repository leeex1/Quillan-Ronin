"""Backbone BitLinear migration (Phase 2 declared gap, Task 1a).

Declared gap (PHASE2-REPORT.md): backbone ``c_attn`` / ``c_proj`` /
``c_fc`` are plain ``nn.Linear`` in the default config
(``use_packed_ternary=False``), so whole-model strict ternary is
FALSE today. This module is the measured migration path, not a
silent default change:

- Nothing here runs on import and nothing converts unless the caller
  explicitly passes a config dict with ``enabled=True`` (or calls the
  CE probe, which is itself an explicit request and restores the
  model afterwards by default).
- Conversion swaps ``nn.Linear`` -> ``BitLinear`` (below) in place,
  reusing the *same* weight/bias ``Parameter`` objects. State-dict
  keys, shapes, dtypes and tensor values are therefore bit-exact
  preserved and an existing checkpoint loads with ``strict=True``
  into the converted model (and vice versa).
- The class is named ``BitLinear`` deliberately: the Phase 2 audit
  (``quillan_ternary.audit_model``) recognises ternary weights by
  module type name + ``quantize_weight`` attribute, so a migrated
  backbone stops being reported as a gap only because it genuinely
  quantizes through the canonical ``quillan_ternary`` primitives.
- A state dict alone cannot encode "this linear is BitLinear" --
  keys are identical by design. ``convert_state_dict`` therefore
  reports what *would* convert and returns an unchanged-key copy;
  the graph change happens only in the module tree. Loading that
  state dict into a plain model stays plain; loading it into a
  converted model is strict-clean. Both facts are stated in the
  report, never blurred.
- Whether migration is *acceptable* is a CE question on a real
  checkpoint (Mini CE 5.611 / PPL 273.4, Flagship CE 3.670 /
  PPL 39.25 baselines; target PPL <= 7; CE < 1.0 is a kill flag).
  ``ce_delta_probe`` measures before/after CE on identical batches
  and labels its report; tiny/synthetic numbers are harness proof
  only and never a gate pass. Go/no-go remains JD's after the probe
  on real weights.

JD binding constraints honoured: dense-pull / no token skipping are
untouched (this only changes linear weight/activation numerics),
scale-in sizes unchanged (param-neutral, no scale parameters --
gamma is computed, per quillan_ternary), strict ternary honest
(``quantize_weight=False`` configs are refused, not relabelled).
"""
import math
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # bare import when src/ is on sys.path (shipped convention)
    from quillan_ternary import GAMMA_MODES, quantize_activation, quantize_weight
except ImportError:  # pragma: no cover - package-style fallback
    from .quillan_ternary import GAMMA_MODES, quantize_activation, quantize_weight

DEFAULT_BACKBONE_LEAVES: Tuple[str, ...] = ("c_attn", "c_proj", "c_fc")
# q1/q2 bridges are also Phase 2 gaps; they are opt-in patterns, not
# default, because Task 1a scopes the backbone trio. Pass
# patterns=DEFAULT_BACKBONE_LEAVES + ("q1_bridge", "q2_bridge") to
# include them explicitly.
OPTIONAL_BRIDGE_LEAVES: Tuple[str, ...] = ("q1_bridge", "q2_bridge")

# Leaf names that must never be migrated by this tool: declared
# exceptions (embeddings, lm_head, norms, routers, LoRA factors,
# finalizers) or names too generic to identify a backbone linear.
_FORBIDDEN_LEAVES = frozenset({
    "lm_head", "wte", "wpe", "token_memory", "embed", "embedding",
    "ln_f", "norm", "router", "pull_gate", "moe_gate", "gate",
    "prior", "lora_a", "lora_b", "experts", "finalizer",
    "quillan_finalizer_q", "prism", "weight", "bias", "linear",
    "proj", "attn", "fc", "head", "c_", "c",
})
_LEAF_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

DEFAULT_LABEL = "tiny/synthetic -- NOT a quality number, NOT a gate pass"


class BitLinear(nn.Linear):
    """Ternary BitLinear-compatible linear, checkpoint-identical keys.

    Same parameter layout as ``nn.Linear`` (``weight`` [out, in],
    optional ``bias`` [out]) and same attribute contract as the
    shipped oni BitLinear (``quantize_weight``, ``quantize_act``,
    ``gamma_mode``, ``ste_leak``), delegating to the canonical
    Phase 2 primitives: per-row (legacy checkpoint identity) or
    per-tensor (paper-canonical) absmean gamma, clipped STE,
    per-token INT8 activation quant when ``quantize_act``.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 quantize_act: bool = True, quantize_weight: bool = True,
                 gamma_mode: str = "per_row", ste_leak: float = 0.0):
        if gamma_mode not in GAMMA_MODES:
            raise ValueError(f"gamma_mode {gamma_mode!r} not in {GAMMA_MODES}")
        if not 0.0 <= float(ste_leak) < 1.0:
            raise ValueError(f"ste_leak {ste_leak} outside [0,1)")
        super().__init__(in_features, out_features, bias)
        self.quantize_act = bool(quantize_act)
        self.quantize_weight = bool(quantize_weight)
        self.gamma_mode = gamma_mode
        self.ste_leak = float(ste_leak)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (quantize_weight(self.weight, mode=self.gamma_mode, leak=self.ste_leak)
             if self.quantize_weight else self.weight)
        x_q = quantize_activation(x, leak=self.ste_leak) if self.quantize_act else x
        return F.linear(x_q, w, self.bias)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, quantize_weight={self.quantize_weight}, "
                f"quantize_act={self.quantize_act}, gamma_mode={self.gamma_mode!r}")


# Descriptive alias; the canonical name stays BitLinear (see header).
MigratedBitLinear = BitLinear


# ------------------------------------------------------------------
# Config validation -- refuse ambiguity, never guess
# ------------------------------------------------------------------
def validate_migration_config(config: Optional[Mapping[str, Any]] = None,
                              patterns: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Normalise + validate a migration config dict.

    Recognised keys: ``enabled`` (bool, default False -- conversion
    is opt-in), ``patterns``/``backbone_leaves`` (exact leaf names),
    ``gamma_mode`` (per_row|per_tensor), ``ste_leak`` ([0,1)),
    ``quantize_act`` (bool), ``quantize_weight`` (must be True;
    False would relabel FP weights as migrated -- refused).
    Unknown keys are refused so a typo cannot silently no-op.
    """
    cfg: Dict[str, Any] = dict(config) if config is not None else {}
    known = {"enabled", "patterns", "backbone_leaves", "gamma_mode",
             "ste_leak", "quantize_act", "quantize_weight"}
    unknown = sorted(set(cfg) - known)
    if unknown:
        raise ValueError(f"unknown migration config keys {unknown}; known {sorted(known)}")
    if patterns is not None and ("patterns" in cfg or "backbone_leaves" in cfg):
        raise ValueError("patterns given both as argument and in config -- ambiguous, refusing")
    leaves = patterns if patterns is not None else cfg.get(
        "patterns", cfg.get("backbone_leaves", DEFAULT_BACKBONE_LEAVES))
    leaves = validate_patterns(leaves)
    gamma_mode = cfg.get("gamma_mode", "per_row")
    if gamma_mode not in GAMMA_MODES:
        raise ValueError(f"gamma_mode {gamma_mode!r} not in {GAMMA_MODES}")
    ste_leak = float(cfg.get("ste_leak", 0.0))
    if not 0.0 <= ste_leak < 1.0:
        raise ValueError(f"ste_leak {ste_leak} outside [0,1)")
    if cfg.get("quantize_weight", True) is not True:
        raise ValueError("quantize_weight=False refused: migration must actually "
                         "quantize, not relabel FP backbone weights as ternary")
    enabled = cfg.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"enabled must be bool, got {type(enabled).__name__}")
    return {"enabled": enabled, "patterns": leaves, "gamma_mode": gamma_mode,
            "ste_leak": ste_leak, "quantize_act": bool(cfg.get("quantize_act", True)),
            "quantize_weight": True}


def validate_patterns(patterns: Sequence[str]) -> Tuple[str, ...]:
    """Exact leaf names only. Wildcards, dotted paths, substrings,
    duplicates and declared-exception/generic names are refused --
    an ambiguous pattern must fail loud, not match half the model."""
    if isinstance(patterns, (str, bytes)) or not patterns:
        raise ValueError("patterns must be a non-empty sequence of exact leaf names")
    out: List[str] = []
    for p in patterns:
        if not isinstance(p, str) or not _LEAF_RE.match(p):
            raise ValueError(
                f"pattern {p!r} refused: exact leaf names only "
                "(no wildcards, dots, or substrings)")
        if p.lower() in _FORBIDDEN_LEAVES:
            raise ValueError(
                f"pattern {p!r} refused: declared exception or too generic "
                "to identify a backbone linear")
        if p in out:
            raise ValueError(f"duplicate pattern {p!r} refused")
        out.append(p)
    return tuple(out)


def _leaf(name: str) -> str:
    return name.rsplit(".", 1)[-1]


# ------------------------------------------------------------------
# Audit
# ------------------------------------------------------------------
def audit_backbone_linears(model_or_state_dict: Any,
                           patterns: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Audit plain-Linear backbone tensors by exact leaf-name pattern.

    Accepts an ``nn.Module`` (module types known: plain vs already
    BitLinear vs packed vs ambiguous) or a state-dict mapping (types
    unknowable from keys alone -- reported as such, never guessed).
    """
    leaves = validate_patterns(patterns if patterns is not None else DEFAULT_BACKBONE_LEAVES)
    entries: List[Dict[str, Any]] = []
    if isinstance(model_or_state_dict, nn.Module):
        source = "model"
        for name, module in model_or_state_dict.named_modules():
            if not name or _leaf(name) not in leaves:
                continue
            entries.append(_audit_module_entry(name, module))
    elif isinstance(model_or_state_dict, Mapping):
        source = "state_dict"
        sd = model_or_state_dict
        for key in sorted(sd):
            if not key.endswith(".weight") or _leaf(key[:-len(".weight")]) not in leaves:
                continue
            tensor = sd[key]
            entries.append({
                "name": key[:-len(".weight")], "weight_key": key,
                "module_type": None,
                "category": "backbone_tensor_type_unknown",
                "shape": list(tensor.shape) if hasattr(tensor, "shape") else None,
                "numel": int(tensor.numel()) if hasattr(tensor, "numel") else None,
                "bias_present": (key[:-len(".weight")] + ".bias") in sd,
                "note": "state-dict keys are identical for plain nn.Linear and "
                        "BitLinear by design; module type cannot be inferred",
            })
    else:
        raise TypeError("audit_backbone_linears expects nn.Module or state-dict mapping, "
                        f"got {type(model_or_state_dict).__name__}")
    counts: Dict[str, int] = {}
    for e in entries:
        counts[e["category"]] = counts.get(e["category"], 0) + 1
    return {
        "source": source, "patterns": list(leaves), "entries": entries,
        "counts": counts,
        "plain_linear_backbone": [e["name"] for e in entries
                                  if e["category"] == "gap_plain_linear"],
        "already_ternary": [e["name"] for e in entries
                            if e["category"] in ("already_bitlinear", "already_packed_ternary")],
        "ambiguous": [e["name"] for e in entries if e["category"] == "ambiguous_module_type"],
        "whole_backbone_ternary": bool(entries) and not any(
            e["category"] in ("gap_plain_linear", "ambiguous_module_type",
                              "bitlinear_quantize_weight_false") for e in entries)
        if source == "model" else None,
        "note": ("whole_backbone_ternary is None for state dicts: type is "
                 "unknowable from keys alone" if source == "state_dict" else
                 "backbone scope only; whole-model strict ternary also needs "
                 "quillan_ternary.audit_model (exceptions/gaps elsewhere)"),
    }


def _audit_module_entry(name: str, module: nn.Module) -> Dict[str, Any]:
    type_name = type(module).__name__
    weight = getattr(module, "weight", None)
    if type(module) is nn.Linear:
        category = "gap_plain_linear"
    elif type_name == "PackedTernaryLinear":
        category = "already_packed_ternary"
    elif isinstance(module, nn.Linear) and type_name == "BitLinear":
        category = ("already_bitlinear" if getattr(module, "quantize_weight", False)
                    else "bitlinear_quantize_weight_false")
    else:
        category = "ambiguous_module_type"
    return {
        "name": name, "weight_key": name + ".weight", "module_type": type_name,
        "category": category,
        "shape": list(weight.shape) if isinstance(weight, torch.Tensor) else None,
        "numel": int(weight.numel()) if isinstance(weight, torch.Tensor) else None,
        "bias_present": getattr(module, "bias", None) is not None,
        "quantize_weight": getattr(module, "quantize_weight", None),
        "gamma_mode": getattr(module, "gamma_mode", None),
    }


# ------------------------------------------------------------------
# In-place conversion (explicit opt-in only, atomic on refusal)
# ------------------------------------------------------------------
def convert_backbone_to_bitlinear(model: nn.Module,
                                  config: Optional[Mapping[str, Any]] = None,
                                  patterns: Optional[Sequence[str]] = None,
                                  label: str = DEFAULT_LABEL) -> Dict[str, Any]:
    """Swap plain backbone ``nn.Linear`` -> ``BitLinear`` in place.

    No-op (model untouched, report says why) unless
    ``config["enabled"] is True``. All targets are validated before
    any swap, so a refusal leaves the model exactly as found.
    Weight/bias ``Parameter`` objects are reused, preserving values,
    identity, dtype, device and ``requires_grad`` bit-exactly.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be nn.Module, got {type(model).__name__}")
    cfg = validate_migration_config(config, patterns)
    audit_before = audit_backbone_linears(model, cfg["patterns"])
    report: Dict[str, Any] = {
        "label": label, "config": {**cfg, "patterns": list(cfg["patterns"])},
        "converted": [], "skipped_already_ternary": audit_before["already_ternary"],
        "audit_before_counts": audit_before["counts"],
    }
    if not cfg["enabled"]:
        report.update(enabled=False, model_touched=False,
                      reason="config enabled is not True; shipped behaviour unchanged")
        return report
    if audit_before["ambiguous"]:
        raise ValueError(f"ambiguous backbone module types at {audit_before['ambiguous']}; "
                         "refusing partial conversion")
    fp_bitlinear = [e["name"] for e in audit_before["entries"]
                    if e["category"] == "bitlinear_quantize_weight_false"]
    if fp_bitlinear:
        raise ValueError(f"BitLinear(quantize_weight=False) at {fp_bitlinear} is FP by "
                         "construction; refusing to silently re-quantize it")

    modules = dict(model.named_modules())
    # Shared/tied parameter check: swapping a tied weight would change
    # the other owner's graph too -- ambiguous, refuse.
    param_owners: Dict[int, List[str]] = {}
    for pname, param in model.named_parameters(remove_duplicate=False):
        param_owners.setdefault(id(param), []).append(pname)

    targets = []
    for name in audit_before["plain_linear_backbone"]:
        module = modules[name]
        if module.weight.dim() != 2:
            raise ValueError(f"{name}.weight is {module.weight.dim()}D, expected 2D; refusing")
        for suffix, param in (("weight", module.weight), ("bias", module.bias)):
            if param is not None and len(param_owners.get(id(param), [])) > 1:
                raise ValueError(
                    f"{name}.{suffix} is tied/shared with "
                    f"{param_owners[id(param)]}; refusing ambiguous conversion")
        parent_name, _, leaf = name.rpartition(".")
        parent = modules[parent_name] if parent_name else model
        targets.append((name, parent, leaf, module))

    sd_before = {k: (tuple(v.shape), v.dtype) for k, v in model.state_dict().items()}
    for name, parent, leaf, old in targets:
        new = BitLinear(old.in_features, old.out_features, bias=old.bias is not None,
                        quantize_act=cfg["quantize_act"], quantize_weight=True,
                        gamma_mode=cfg["gamma_mode"], ste_leak=cfg["ste_leak"])
        new.weight = old.weight          # same Parameter object: bit-exact
        new.bias = old.bias
        new.train(old.training)
        setattr(parent, leaf, new)
        report["converted"].append(name)

    sd_after = {k: (tuple(v.shape), v.dtype) for k, v in model.state_dict().items()}
    audit_after = audit_backbone_linears(model, cfg["patterns"])
    report.update(
        enabled=True, model_touched=bool(targets),
        state_dict_keys_shapes_dtypes_preserved=(sd_before == sd_after),
        weights_bit_exact=True,  # same Parameter objects, verified by identity below
        parameter_identity_preserved=all(
            dict(model.named_modules())[n].weight is old.weight
            for n, _p, _l, old in targets),
        audit_after_counts=audit_after["counts"],
        plain_linear_backbone_after=audit_after["plain_linear_backbone"],
        whole_backbone_ternary_after=audit_after["whole_backbone_ternary"],
        note="checkpoint loads strict=True across the swap (identical keys); "
             "acceptability still needs ce_delta_probe on a real checkpoint",
    )
    if not report["state_dict_keys_shapes_dtypes_preserved"]:
        raise RuntimeError("internal error: conversion changed state-dict layout")
    return report


def revert_backbone_to_linear(model: nn.Module, names: Sequence[str]) -> List[str]:
    """Swap named BitLinear modules back to plain nn.Linear, reusing
    the same Parameter objects. Used by the CE probe restore path."""
    modules = dict(model.named_modules())
    reverted = []
    for name in names:
        module = modules.get(name)
        if module is None or type(module).__name__ != "BitLinear":
            raise ValueError(f"{name!r} is not a BitLinear module; cannot revert")
        parent_name, _, leaf = name.rpartition(".")
        parent = modules[parent_name] if parent_name else model
        plain = nn.Linear(module.in_features, module.out_features,
                          bias=module.bias is not None)
        plain.weight = module.weight
        plain.bias = module.bias
        plain.train(module.training)
        setattr(parent, leaf, plain)
        reverted.append(name)
    return reverted


# ------------------------------------------------------------------
# State-dict level converter / compatibility
# ------------------------------------------------------------------
def convert_state_dict(state_dict: Mapping[str, torch.Tensor],
                       config: Optional[Mapping[str, Any]] = None,
                       patterns: Optional[Sequence[str]] = None,
                       label: str = DEFAULT_LABEL) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """State-dict-level migration report + unchanged-key copy.

    Keys/shapes/values are identical before and after by design, so
    the returned dict shares tensors with the input (documented, not
    cloned). The report names the backbone tensors that a module-tree
    conversion would target; it does NOT claim the state dict itself
    became ternary.
    """
    cfg = validate_migration_config(config, patterns)
    audit = audit_backbone_linears(state_dict, cfg["patterns"])
    new_sd = dict(state_dict)
    report = {
        "label": label, "enabled": cfg["enabled"],
        "config": {**cfg, "patterns": list(cfg["patterns"])},
        "backbone_tensors": [e["weight_key"] for e in audit["entries"]],
        "would_convert_modules": [e["name"] for e in audit["entries"]] if cfg["enabled"] else [],
        "keys_preserved": list(new_sd.keys()) == list(state_dict.keys()),
        "shapes_preserved": all(tuple(new_sd[k].shape) == tuple(v.shape)
                                for k, v in state_dict.items()),
        "tensors_shared_not_cloned": True,
        "state_dict_itself_ternary": False,
        "note": "identical keys by design; ternary-ness lives in the module "
                "tree (convert_backbone_to_bitlinear), not in the state dict. "
                "Load strict=True into a converted model to migrate a checkpoint.",
    }
    return new_sd, report


def check_state_dict_compat(reference: Mapping[str, torch.Tensor],
                            candidate: Mapping[str, torch.Tensor]) -> Dict[str, Any]:
    """Strict-load compatibility report (missing/unexpected/shape)."""
    missing = sorted(set(reference) - set(candidate))
    unexpected = sorted(set(candidate) - set(reference))
    shape_mismatch = sorted(
        k for k in set(reference) & set(candidate)
        if tuple(reference[k].shape) != tuple(candidate[k].shape))
    return {"strict_load_ok": not (missing or unexpected or shape_mismatch),
            "missing_keys": missing, "unexpected_keys": unexpected,
            "shape_mismatch_keys": shape_mismatch}


# ------------------------------------------------------------------
# CE-delta probe (identical batches, labelled, non-fabricating)
# ------------------------------------------------------------------
def _default_loss_fn(model: nn.Module, batch: Any) -> torch.Tensor:
    """Shifted-token CE for token batches [B, T]; model(batch) ->
    logits or (logits, ...). Custom graphs pass their own loss_fn."""
    if not isinstance(batch, torch.Tensor) or batch.dim() != 2 or batch.size(1) < 2:
        raise ValueError("default loss_fn needs token batches [B,T>=2]; "
                         "pass loss_fn= for other batch shapes")
    out = model(batch)
    logits = out[0] if isinstance(out, tuple) else out
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                           batch[:, 1:].reshape(-1))


def _mean_ce(model: nn.Module, batches: List[Any],
             loss_fn: Callable[[nn.Module, Any], Any]) -> float:
    """Mean of per-batch CE values (equal weight per batch; a
    token-weighted probe should fold weighting into loss_fn)."""
    values = []
    with torch.no_grad():
        for batch in batches:
            loss = loss_fn(model, batch)
            values.append(float(loss.item() if isinstance(loss, torch.Tensor) else loss))
    return sum(values) / len(values)


def ce_delta_probe(model: nn.Module, batches: Iterable[Any],
                   loss_fn: Optional[Callable[[nn.Module, Any], Any]] = None,
                   config: Optional[Mapping[str, Any]] = None,
                   label: str = DEFAULT_LABEL,
                   restore_after: bool = True) -> Dict[str, Any]:
    """Before/after CE of backbone BitLinear migration, same batches.

    Calling the probe is the explicit opt-in: with ``config=None`` it
    probes the default migration config; a config with
    ``enabled=False`` is refused as ambiguous. Both passes run in
    eval mode on the identical materialised batch objects (a
    nondeterministic eval graph would confound the delta -- stated in
    the report). By default the model is restored to plain linears
    afterwards; ``restore_after=False`` leaves it converted for the
    caller to keep or discard. Numbers are reported as measured,
    including non-finite ones (flagged, never replaced).
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be nn.Module, got {type(model).__name__}")
    materialised = list(batches)
    if not materialised:
        raise ValueError("ce_delta_probe needs at least one batch; refusing to fabricate")
    cfg_in = dict(config) if config is not None else {}
    if cfg_in.get("enabled", True) is not True:
        raise ValueError("ce_delta_probe with enabled=False is ambiguous; "
                         "omit config or set enabled=True")
    cfg_in["enabled"] = True
    cfg = validate_migration_config(cfg_in)
    loss = loss_fn if loss_fn is not None else _default_loss_fn

    was_training = model.training
    model.eval()
    try:
        ce_before = _mean_ce(model, materialised, loss)
        conversion = convert_backbone_to_bitlinear(model, cfg, label=label)
        model.eval()
        ce_after = _mean_ce(model, materialised, loss)
    finally:
        if restore_after and 'conversion' in locals() and conversion.get("converted"):
            revert_backbone_to_linear(model, conversion["converted"])
        model.train(was_training)

    finite = math.isfinite(ce_before) and math.isfinite(ce_after)
    return {
        "label": label,
        "probe": "backbone_bitlinear_migration_ce_delta",
        "config": {**cfg, "patterns": list(cfg["patterns"])},
        "n_batches": len(materialised),
        "identical_batches_both_passes": True,
        "eval_mode_both_passes": True,
        "ce_before": ce_before, "ce_after": ce_after,
        "ce_delta_after_minus_before": (ce_after - ce_before) if finite else float("nan"),
        "ppl_before": math.exp(ce_before) if math.isfinite(ce_before) and ce_before < 700 else float("inf"),
        "ppl_after": math.exp(ce_after) if math.isfinite(ce_after) and ce_after < 700 else float("inf"),
        "finite": finite,
        "converted_modules": conversion["converted"],
        "model_restored_to_plain": bool(restore_after),
        "ce_after_below_1_kill_flag": bool(finite and ce_after < 1.0),
        "ppl_after_at_or_below_7": bool(finite and ce_after <= math.log(7.0)),
        "gate_claim": "none -- measured delta only; PPL<=7 / CE<1.0 flags are "
                      "context, real-checkpoint held-out probe + JD go/no-go decide",
        "confound_note": "delta is migration-only only if eval forward is "
                         "deterministic on these batches",
        "baselines_context": "Mini CE 5.611/PPL 273.4, Flagship CE 3.670/PPL 39.25 "
                             "(reported, not re-measured here)",
    }
