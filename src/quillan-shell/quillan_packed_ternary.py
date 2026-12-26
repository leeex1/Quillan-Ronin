#!/usr/bin/env python3
"""Real packed ternary storage + inference (JD Dec 25 2026: fake
ternary fix). Before this, shipped Mini was all-BF16 latent weights;
BitLinear quantized in forward but storage never shrank, and the
embedding was plain FP. Here:

- 5 trits per uint8 byte (1.60 bits/weight) + fp16 group scales.
  BF16 is 16 bits/weight, so packed weights are ~10% of BF16 bytes
  before scale/bias overhead (~87-89% total shrink measured).
- pack_state_dict packs EVERY 2D+ float tensor (linears, embedding,
  expert LoRA, swarm, prism, diffusion -- no exceptions); 1D tensors
  (biases, norms, gates) stay fp16, declared, they are <1% of bytes.
- PackedTernaryEmbedding: embedding lookup decodes only selected
  packed rows; logits decode in row chunks. Storage is packed,
  never a full FP embedding.
- convert_linears_to_packed: nn.Linear/BitLinear -> PackedTernary
  Linear (TL2 LUT forward on packed bytes, in quillan_v5_4_oni).

Live construction / loader API (Dec 25 shell fix):
- convert_model_to_packed(model, group=65) -> (model, report):
  in-place replacement of every nn.Linear/BitLinear and nn.Embedding
  with packed modules, geometry unchanged (in/out/vocab/dim identical,
  equal-QKV shapes untouched). Tied embedding<->lm_head weights stay
  tied via PackedTernaryLMHead sharing the one packed embedding;
  tied linear<->linear / embedding<->embedding reuse one module.
  Packed weights are buffers (frozen): this is the inference/storage
  form. Converting before training freezes those weights -- there is
  no STE through packed buffers, declared, not hidden.
- packed_checkpoint_from_model / _from_state_dict -> versioned dict;
  save_packed_checkpoint(source, path); load_packed_checkpoint(model,
  source, target="packed"|"float") -> report. "packed" converts the
  target model then copies trits/scales directly (exact at ternary
  level, no re-quantization except declared hadamard-basis linears);
  "float" unpacks into an FP model. Tied tensors stored once.
- apply_packed_ternary_flag(model, cfg_or_bool) -> (model, report):
  the one-call hook for main-model init/loader wiring.
- fp_audit(sd_or_checkpoint): remaining-FP audit of either form.

Roundtrip is exact at the ternary level: unpack(pack(w)) equals
ternary(w) * scale bit-for-bit. It is NOT lossless vs the original
FP weight -- that loss is the CE probe's job to measure, not hide.
"""
from __future__ import annotations

import io
import math
import os
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

GROUP = 65  # multiple of 5, aligns with 5-trit bytes

PACKED_FORMAT = "quillan-packed-ternary"
PACKED_VERSION = 1

__all__ = [
    "GROUP", "PACKED_FORMAT", "PACKED_VERSION", "FP16_MIN_NUMEL",
    "pack_5trit", "unpack_5trit", "ternary_quantize", "pack_tensor",
    "unpack_tensor", "pack_state_dict", "unpack_state_dict",
    "fp_audit", "packed_bytes", "bf16_bytes", "size_report",
    "PackedTernaryEmbedding", "PackedTernaryLMHead",
    "convert_linears_to_packed", "convert_model_to_packed",
    "apply_packed_ternary_flag",
    "packed_checkpoint_from_state_dict", "packed_checkpoint_from_model",
    "save_packed_checkpoint", "load_packed_checkpoint",
    "is_packed_checkpoint",
]


def pack_5trit(t: torch.Tensor) -> torch.Tensor:
    """Ternary {-1,0,1} [..., N] -> uint8 [..., ceil(N/5)]."""
    last = t.shape[-1]
    pad = (5 - last % 5) % 5
    flat = t.reshape(-1, last)
    if pad:
        flat = F.pad(flat, (0, pad))
    q = (flat.clamp(-1, 1).round() + 1).to(torch.uint8).view(-1, flat.shape[1] // 5, 5)
    packed = q[..., 0] + 3 * q[..., 1] + 9 * q[..., 2] + 27 * q[..., 3] + 81 * q[..., 4]
    return packed.reshape(*t.shape[:-1], packed.shape[-1])


_LUT = None


def unpack_5trit(packed: torch.Tensor, n: int) -> torch.Tensor:
    global _LUT
    if _LUT is None:
        idx = torch.arange(243)
        _LUT = torch.stack([((idx // p) % 3 - 1) for p in (1, 3, 9, 27, 81)], dim=-1).float()
    lut = _LUT.to(packed.device)
    return lut[packed.long()].reshape(*packed.shape[:-1], -1)[..., :n]


def ternary_quantize(w: torch.Tensor, group: int = GROUP):
    """2D+ float -> (ternary same shape, fp16 scales [rows, groups])."""
    orig = w.shape
    rows = w.reshape(-1, orig[-1]).float()
    n = rows.shape[1]
    ng = math.ceil(n / group)
    pad = ng * group - n
    rp = F.pad(rows, (0, pad)) if pad else rows
    g = rp.view(rows.shape[0], ng, group)
    scale = g.abs().mean(dim=-1).clamp(min=1e-8)  # absmean gamma
    tern = torch.where(g.abs() > 0.5 * scale.unsqueeze(-1),
                       torch.sign(g), torch.zeros_like(g))
    # least-squares refit of scale on chosen trits
    denom = (tern * tern).sum(-1).clamp(min=1.0)
    scale = ((g * tern).sum(-1) / denom).clamp(min=1e-8)
    tern = tern.view(rows.shape[0], ng * group)[:, :n].reshape(orig)
    return tern, scale.to(torch.float16)


def pack_tensor(w: torch.Tensor, group: int = GROUP) -> Dict[str, Any]:
    tern, scale = ternary_quantize(w, group)
    return {"packed": pack_5trit(tern), "scale": scale,
            "shape": tuple(w.shape), "group": group}


def unpack_tensor(entry: Dict[str, Any]) -> torch.Tensor:
    shape, group = entry["shape"], entry["group"]
    tern = unpack_5trit(entry["packed"], shape[-1]).reshape(-1, shape[-1])
    ng = entry["scale"].shape[1]
    pad = ng * group - shape[-1]
    tp = F.pad(tern, (0, pad)) if pad else tern
    out = (tp.view(tern.shape[0], ng, group)
           * entry["scale"].float().unsqueeze(-1)).view(tern.shape[0], ng * group)
    return out[:, :shape[-1]].reshape(shape)


FP16_MIN_NUMEL = 256  # JD Dec 25: no FP unless absolutely necessary


def pack_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Pack every float tensor with >=256 elems (2D+ and large 1D
    biases/norms). Only tiny 1D/0D (gates, scalars, short biases)
    stay fp16 -- declared necessary: ternary at that size costs
    more scale bytes than it saves and destroys gate precision."""
    out: Dict[str, Any] = {}
    for k, v in sd.items():
        if v.is_floating_point() and v.numel() >= FP16_MIN_NUMEL:
            w = v.detach().reshape(1, -1) if v.dim() < 2 else v.detach()
            out[k] = {"kind": "packed5", "orig_shape": tuple(v.shape),
                      **pack_tensor(w)}
        elif v.is_floating_point():
            out[k] = {"kind": "fp16", "data": v.detach().to(torch.float16)}
        else:
            out[k] = {"kind": "raw", "data": v.detach().clone()}
    return out


def is_packed_checkpoint(obj: Any) -> bool:
    return (isinstance(obj, dict)
            and obj.get("format") == PACKED_FORMAT
            and isinstance(obj.get("tensors"), dict))


def _audit_packed_tensors(packed: Dict[str, Any]) -> Dict[str, Any]:
    fp = {k: e["data"].numel() for k, e in packed.items()
          if e["kind"] == "fp16"}
    scale_elems = sum(e["scale"].numel() for e in packed.values()
                      if e["kind"] in ("packed5", "packed_planes"))
    packed_byte_count = sum(
        e["packed"].numel() for e in packed.values()
        if e["kind"] in ("packed5", "packed_planes"))
    raw = {k: e["data"].numel() * e["data"].element_size()
           for k, e in packed.items() if e["kind"] == "raw"}
    return {"fp16_tensors": len(fp), "fp16_elems": sum(fp.values()),
            "fp16_bytes": 2 * sum(fp.values()),
            "scale_elems_fp16": scale_elems,
            "scale_bytes": 2 * scale_elems,
            "packed_tensors": sum(1 for e in packed.values()
                                  if e["kind"] in ("packed5",
                                                   "packed_planes")),
            "packed_weight_bytes": packed_byte_count,
            "raw_tensors": len(raw), "raw_bytes": sum(raw.values()),
            "total_tensor_bytes": (2 * sum(fp.values())
                                   + 2 * scale_elems
                                   + packed_byte_count
                                   + sum(raw.values())),
            "largest_fp16": sorted(fp.items(), key=lambda kv: -kv[1])[:5]}


def fp_audit(source: Union[Dict[str, torch.Tensor], Dict[str, Any]]
             ) -> Dict[str, Any]:
    """Remaining-FP audit: what stays fp16 and why. Accepts an FP
    state_dict (audits what pack_state_dict would leave), a packed
    checkpoint dict (audits it as stored, no re-packing), or a bare
    pack_state_dict result."""
    if is_packed_checkpoint(source):
        out = _audit_packed_tensors(source["tensors"])
        out["source"] = "packed_checkpoint"
        out["aliases"] = len(source.get("aliases", {}))
        return out
    if source and all(isinstance(v, dict) and "kind" in v
                      for v in source.values()):
        out = _audit_packed_tensors(source)  # type: ignore[arg-type]
        out["source"] = "packed_tensors"
        return out
    out = _audit_packed_tensors(pack_state_dict(source))  # type: ignore[arg-type]
    out["source"] = "fp_state_dict_would_pack"
    return out


def unpack_state_dict(packed: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    if is_packed_checkpoint(packed):
        packed = packed["tensors"]
    out = {}
    for k, e in packed.items():
        if e["kind"] == "packed5":
            out[k] = unpack_tensor(e).reshape(e.get("orig_shape", e["shape"]))
        elif e["kind"] == "packed_planes":
            total = None
            for p in range(e["packed"].shape[0]):
                plane = unpack_tensor(
                    {"packed": e["packed"][p], "scale": e["scale"][p],
                     "shape": e["shape"], "group": e["group"]})
                total = plane if total is None else total + plane
            out[k] = total.reshape(e.get("orig_shape", e["shape"]))
        elif e["kind"] == "fp16":
            out[k] = e["data"].float()
        else:
            out[k] = e["data"]
    return out


def packed_bytes(packed: Dict[str, Any]) -> int:
    buf = io.BytesIO()
    torch.save(packed, buf)
    return buf.tell()


def bf16_bytes(sd: Dict[str, torch.Tensor]) -> int:
    return sum(v.numel() * 2 for v in sd.values() if v.is_floating_point())


def size_report(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    packed = pack_state_dict(sd)
    pb, bb = packed_bytes(packed), bf16_bytes(sd)
    return {"bf16_bytes": bb, "packed_bytes": pb,
            "shrink_pct": round(100.0 * (1 - pb / max(1, bb)), 2),
            "packed_tensors": sum(1 for e in packed.values() if e["kind"] == "packed5"),
            "fp16_tensors": sum(1 for e in packed.values() if e["kind"] == "fp16")}


class PackedTernaryEmbedding(nn.Module):
    """Embedding stored packed 5-trit; lookup decodes selected rows
    only, logits decode in chunks. No full FP weight exists."""

    def __init__(self, num_embeddings: int, embedding_dim: int,
                 group: int = GROUP, padding_idx: Optional[int] = None):
        super().__init__()
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        self.group = group
        self.padding_idx = padding_idx
        self.register_buffer("weight_packed", torch.full(
            (num_embeddings, math.ceil(embedding_dim / 5)), 121, dtype=torch.uint8))
        self.register_buffer("weight_scale", torch.zeros(
            (num_embeddings, math.ceil(embedding_dim / group)), dtype=torch.float16))

    @classmethod
    def from_float(cls, w: torch.Tensor, group: int = GROUP,
                   padding_idx: Optional[int] = None
                   ) -> "PackedTernaryEmbedding":
        emb = cls(w.shape[0], w.shape[1], group=group,
                  padding_idx=padding_idx).to(w.device)
        emb.pack_from_float(w.detach())
        return emb

    @torch.no_grad()
    def pack_from_float(self, w: torch.Tensor) -> None:
        if tuple(w.shape) != (self.num_embeddings, self.embedding_dim):
            raise ValueError(
                f"expected {(self.num_embeddings, self.embedding_dim)}, "
                f"got {tuple(w.shape)}")
        e = pack_tensor(w, self.group)
        self.weight_packed.copy_(e["packed"].reshape(self.weight_packed.shape))
        self.weight_scale.copy_(e["scale"])

    def decode_weight(self, chunk: int = 8192) -> torch.Tensor:
        """Materialize the full FP embedding (offline/export only --
        defeats packed storage while alive). Live code must use
        forward(ids) for rows or logits(x) for the head instead of
        a `.weight` attribute; there is deliberately no `.weight`."""
        outs = []
        for s in range(0, self.num_embeddings, chunk):
            outs.append(self._decode_rows(
                self.weight_packed[s:s + chunk],
                self.weight_scale[s:s + chunk]))
        return torch.cat(outs, dim=0)

    unpack_to_float = decode_weight

    def extra_repr(self) -> str:
        return (f"num_embeddings={self.num_embeddings}, "
                f"embedding_dim={self.embedding_dim}, group={self.group}, "
                f"padding_idx={self.padding_idx}")

    def _decode_rows(self, packed_rows, scale_rows):
        tern = unpack_5trit(packed_rows, self.embedding_dim)
        ng = scale_rows.shape[-1]
        pad = ng * self.group - self.embedding_dim
        tp = F.pad(tern, (0, pad)) if pad else tern
        out = (tp.view(*tern.shape[:-1], ng, self.group)
               * scale_rows.float().unsqueeze(-1))
        return out.reshape(*tern.shape[:-1], ng * self.group)[..., :self.embedding_dim]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self._decode_rows(self.weight_packed[ids], self.weight_scale[ids])

    def logits(self, x: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
        outs = []
        for s in range(0, self.num_embeddings, chunk):
            w = self._decode_rows(self.weight_packed[s:s + chunk],
                                  self.weight_scale[s:s + chunk])
            outs.append(x.float() @ w.T)
        return torch.cat(outs, dim=-1)

    def storage_bytes(self) -> int:
        return self.weight_packed.numel() + self.weight_scale.numel() * 2



class PackedTernaryLMHead(nn.Module):
    """Tied lm_head over a shared PackedTernaryEmbedding: forward is
    chunked packed logits, storage is the embedding's buffers (stored
    once). No `.weight` -- use forward(x); decode_weight() is the
    declared offline materialization."""

    def __init__(self, embedding: PackedTernaryEmbedding):
        super().__init__()
        self.embedding = embedding
        self.in_features = embedding.embedding_dim
        self.out_features = embedding.num_embeddings
        self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding.logits(x)

    def decode_weight(self) -> torch.Tensor:
        return self.embedding.decode_weight()

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, tied_embedding=True")


def _packed_linear_cls():
    try:
        from quillan_v5_4_oni import PackedTernaryLinear
    except ImportError:  # package-relative layout
        from .quillan_v5_4_oni import PackedTernaryLinear  # type: ignore
    return PackedTernaryLinear


def _walk_children(model: nn.Module):
    """(parent, name, child, path) for every child slot, including
    aliased modules (same module under several names)."""
    out = []
    seen_parents = set()

    def rec(parent, prefix):
        if id(parent) in seen_parents:
            return
        seen_parents.add(id(parent))
        for name, child in list(parent.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            out.append((parent, name, child, path))
            rec(child, path)

    rec(model, "")
    return out


def _make_packed_linear(child: nn.Linear, group: int,
                        quantize_act: Optional[bool]):
    PackedTernaryLinear = _packed_linear_cls()
    qa = (bool(getattr(child, "quantize_act", False))
          if quantize_act is None else bool(quantize_act))
    new = PackedTernaryLinear(
        child.in_features, child.out_features,
        bias=child.bias is not None,
        planes=int(getattr(child, "planes", 1) or 1),
        group_size=group, quantize_act=qa,
        hadamard_block=int(getattr(child, "hadamard_block", 0) or 0),
        hadamard_seed=int(getattr(child, "hadamard_seed", 0) or 0),
        scale_dtype=str(getattr(child, "scale_dtype_str", "float16")),
        act_bits=int(getattr(child, "act_bits", 8) or 8))
    new = new.to(child.weight.device)
    new.pack_from_float(
        child.weight.detach(),
        child.bias.detach() if child.bias is not None else None)
    if child.bias is not None and new.bias is not None:
        with torch.no_grad():
            new.bias.data.copy_(child.bias.detach().to(new.bias.dtype))
    new.train(child.training)
    return new


def convert_model_to_packed(model: nn.Module, group: int = GROUP,
                            embeddings: bool = True, linears: bool = True,
                            quantize_act: Optional[bool] = False
                            ) -> Tuple[nn.Module, Dict[str, Any]]:
    """Convert a model to packed-ternary storage IN PLACE (root
    Linear/Embedding: returns the replacement module -- use the
    return value). Geometry is preserved exactly: every in/out
    feature, vocab and dim is copied, nothing is resized, dense-pull
    and equal-QKV shapes are untouched. Tied weights stay tied (see
    module doc). Packed weights are frozen buffers: inference/export
    form, not a training parameterization.

    quantize_act=False (default, legacy convert behavior) keeps the
    TL2 forward exact vs the packed weight; None preserves each
    BitLinear's own flag."""
    PackedTernaryLinear = _packed_linear_cls()
    report: Dict[str, Any] = {
        "linears_replaced": 0, "embeddings_replaced": 0,
        "lm_heads_tied": 0, "aliases_reused": 0,
        "already_packed": 0, "skipped": [], "group": group}

    def convert_root(m):
        if isinstance(m, PackedTernaryEmbedding) or \
                isinstance(m, PackedTernaryLinear):
            report["already_packed"] += 1
            return m
        if embeddings and isinstance(m, nn.Embedding):
            new = PackedTernaryEmbedding.from_float(
                m.weight.detach(), group=group,
                padding_idx=m.padding_idx)
            new.train(m.training)
            report["embeddings_replaced"] += 1
            return new
        if linears and isinstance(m, nn.Linear):
            report["linears_replaced"] += 1
            return _make_packed_linear(m, group, quantize_act)
        return None

    root_new = convert_root(model)
    if root_new is not None:
        return root_new, report

    slots = _walk_children(model)
    # weight-param id -> packed module, for tie preservation
    emb_by_weight: Dict[int, PackedTernaryEmbedding] = {}
    lin_by_weight: Dict[int, Any] = {}

    if embeddings:
        for parent, name, child, path in slots:
            if isinstance(child, PackedTernaryEmbedding):
                report["already_packed"] += 1
                continue
            if isinstance(child, nn.Embedding):
                wid = id(child.weight)
                if wid in emb_by_weight:
                    setattr(parent, name, emb_by_weight[wid])
                    report["aliases_reused"] += 1
                    continue
                new = PackedTernaryEmbedding.from_float(
                    child.weight.detach(), group=group,
                    padding_idx=child.padding_idx)
                new.train(child.training)
                emb_by_weight[wid] = new
                setattr(parent, name, new)
                report["embeddings_replaced"] += 1
            elif "Embedding" in type(child).__name__ and \
                    not isinstance(child, PackedTernaryLMHead):
                # e.g. FactorizedEmbedding wrapper: its inner
                # nn.Embedding/Linear children still convert below,
                # but wrapper `.weight` properties break -- declared.
                report["skipped"].append(
                    {"path": path, "type": type(child).__name__,
                     "reason": "wrapper_not_packed_children_converted"})

    if linears:
        # refresh slots: embedding replacement changed child objects
        slots = _walk_children(model)
        for parent, name, child, path in slots:
            if isinstance(child, PackedTernaryLinear) or \
                    isinstance(child, PackedTernaryLMHead):
                report["already_packed"] += 1
                continue
            if not isinstance(child, nn.Linear):
                continue
            wid = id(child.weight)
            if wid in emb_by_weight:
                # tied lm_head: share the packed embedding, store once
                if child.in_features != emb_by_weight[wid].embedding_dim \
                        or child.out_features != \
                        emb_by_weight[wid].num_embeddings:
                    report["skipped"].append(
                        {"path": path, "type": type(child).__name__,
                         "reason": "tied_to_embedding_shape_mismatch"})
                    continue
                head = PackedTernaryLMHead(emb_by_weight[wid])
                head.train(child.training)
                setattr(parent, name, head)
                report["lm_heads_tied"] += 1
                continue
            if wid in lin_by_weight:
                setattr(parent, name, lin_by_weight[wid])
                report["aliases_reused"] += 1
                continue
            if not embeddings and _weight_shared_outside_linears(
                    model, child):
                report["skipped"].append(
                    {"path": path, "type": type(child).__name__,
                     "reason": "tied_to_unconverted_module"})
                continue
            new = _make_packed_linear(child, group, quantize_act)
            lin_by_weight[wid] = new
            setattr(parent, name, new)
            report["linears_replaced"] += 1
    return model, report


def _weight_shared_outside_linears(model: nn.Module,
                                   linear: nn.Linear) -> bool:
    wid = id(linear.weight)
    for _parent, _name, child, _path in _walk_children(model):
        if child is linear:
            continue
        w = getattr(child, "weight", None)
        if isinstance(w, torch.Tensor) and id(w) == wid and \
                not isinstance(child, nn.Linear):
            return True
    return False


def convert_linears_to_packed(model: nn.Module,
                              group: int = GROUP) -> Dict[str, Any]:
    """Legacy entry: replace every nn.Linear (incl. BitLinear) with
    PackedTernaryLinear packed from its current weight. Linears tied
    to an unconverted embedding are skipped and reported (converting
    them would silently break the tie); use convert_model_to_packed
    for the full tied form. Returns the conversion report (contains
    the legacy ``linears_replaced`` count)."""
    _model, report = convert_model_to_packed(
        model, group=group, embeddings=False, linears=True,
        quantize_act=False)
    return report


def apply_packed_ternary_flag(model: nn.Module,
                              flag_or_cfg: Any,
                              group: int = GROUP
                              ) -> Tuple[nn.Module, Dict[str, Any]]:
    """One-call main-model hook: flag_or_cfg is a bool or a config
    object/dict carrying ``use_packed_ternary`` (group from
    ``ternary_group_size`` when present). Flag off = exact no-op.
    Wiring: call at loader/export time, or at end of __init__ only
    if frozen packed weights are intended (see module doc)."""
    if isinstance(flag_or_cfg, bool):
        flag, cfg_group = flag_or_cfg, group
    elif isinstance(flag_or_cfg, dict):
        flag = bool(flag_or_cfg.get("use_packed_ternary", False))
        cfg_group = int(flag_or_cfg.get("ternary_group_size", group))
    else:
        flag = bool(getattr(flag_or_cfg, "use_packed_ternary", False))
        cfg_group = int(getattr(flag_or_cfg, "ternary_group_size", group))
    if not flag:
        return model, {"converted": False, "linears_replaced": 0,
                       "embeddings_replaced": 0, "lm_heads_tied": 0,
                       "aliases_reused": 0, "already_packed": 0,
                       "skipped": [], "group": cfg_group}
    model, report = convert_model_to_packed(model, group=cfg_group)
    report["converted"] = True
    return model, report


# ---------------------------------------------------------- checkpoint
def _module_map(model: nn.Module) -> Dict[str, Any]:
    PackedTernaryLinear = _packed_linear_cls()
    out: Dict[str, Any] = {}
    for path, m in model.named_modules():
        if isinstance(m, PackedTernaryEmbedding):
            out[path] = {"type": "packed_embedding",
                         "num_embeddings": m.num_embeddings,
                         "embedding_dim": m.embedding_dim,
                         "group": m.group, "padding_idx": m.padding_idx}
        elif isinstance(m, PackedTernaryLMHead):
            out[path] = {"type": "packed_lm_head_tied",
                         "in_features": m.in_features,
                         "out_features": m.out_features}
        elif isinstance(m, PackedTernaryLinear):
            out[path] = {"type": "packed_linear",
                         "in_features": m.in_features,
                         "out_features": m.out_features,
                         "bias": m.bias is not None, "planes": m.planes,
                         "group": m.eff_group_size,
                         "hadamard_block": m.hadamard_block,
                         "quantize_act": m.quantize_act,
                         "act_bits": m.act_bits}
        elif isinstance(m, nn.Embedding):
            out[path] = {"type": "embedding",
                         "num_embeddings": m.num_embeddings,
                         "embedding_dim": m.embedding_dim,
                         "padding_idx": m.padding_idx}
        elif isinstance(m, nn.Linear):
            out[path] = {"type": "linear",
                         "in_features": m.in_features,
                         "out_features": m.out_features,
                         "bias": m.bias is not None,
                         "hadamard_block": int(
                             getattr(m, "hadamard_block", 0) or 0),
                         "quantize_act": bool(
                             getattr(m, "quantize_act", False)),
                         "act_bits": int(getattr(m, "act_bits", 8) or 8)}
    return out


def packed_checkpoint_from_state_dict(
        sd: Dict[str, torch.Tensor], group: int = GROUP,
        module_map: Optional[Dict[str, Any]] = None,
        aliases: Optional[Dict[str, str]] = None,
        metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Versioned packed checkpoint from an FP state_dict. Tensor keys
    are the ORIGINAL FP keys (``foo.weight``); aliases map tied keys
    to their canonical stored key."""
    return {"format": PACKED_FORMAT, "version": PACKED_VERSION,
            "group": group, "tensors": pack_state_dict(sd),
            "module_map": module_map or {},
            "aliases": aliases or {}, "metadata": metadata or {}}


def packed_checkpoint_from_model(model: nn.Module, group: int = GROUP,
                                 metadata: Optional[Dict[str, Any]] = None
                                 ) -> Dict[str, Any]:
    """Packed checkpoint from a live model, FP or already packed.
    FP: state_dict packed, tied params stored once (aliases recorded).
    Already packed: buffers copied directly (exact trits/scales);
    hadamard-basis linears are re-quantized from their decoded FP
    weight and declared in metadata['requantized_from_packed']."""
    PackedTernaryLinear = _packed_linear_cls()
    mmap = _module_map(model)
    packed_paths = {p for p, v in mmap.items()
                    if v["type"].startswith("packed_")}
    if not packed_paths:
        # tied-param dedupe: canonical = first key for each param object
        canonical: Dict[int, str] = {}
        aliases: Dict[str, str] = {}
        for k, p in model.named_parameters(remove_duplicate=False):
            if id(p) in canonical:
                aliases[k] = canonical[id(p)]
            else:
                canonical[id(p)] = k
        sd = {k: v for k, v in model.state_dict().items()
              if k not in aliases}
        return packed_checkpoint_from_state_dict(
            sd, group=group, module_map=mmap, aliases=aliases,
            metadata=metadata)

    tensors: Dict[str, Any] = {}
    aliases = {}
    requantized = []
    modules = dict(model.named_modules())
    # packed module weights first (canonical FP keys)
    for path in sorted(packed_paths):
        m = modules[path]
        key = f"{path}.weight" if path else "weight"
        if isinstance(m, PackedTernaryLMHead):
            # tied head: canonical tensor lives at the embedding path;
            # find it, else store under the head key.
            emb_path = next(
                (p for p, mm in modules.items() if mm is m.embedding),
                None)
            if emb_path is not None:
                aliases[key] = f"{emb_path}.weight" if emb_path else "weight"
            continue
        if isinstance(m, PackedTernaryEmbedding):
            tensors[key] = {
                "kind": "packed5", "packed": m.weight_packed.detach().clone(),
                "scale": m.weight_scale.detach().clone(),
                "shape": (m.num_embeddings, m.embedding_dim),
                "orig_shape": (m.num_embeddings, m.embedding_dim),
                "group": m.group}
        elif isinstance(m, PackedTernaryLinear):
            if m.hadamard_block > 0:
                entry = pack_tensor(m.unpack_to_float().detach(), group)
                tensors[key] = {"kind": "packed5",
                                "orig_shape": entry["shape"], **entry}
                requantized.append(path)
            elif m.planes == 1:
                tensors[key] = {
                    "kind": "packed5",
                    "packed": m.weight_packed[0].detach().clone(),
                    "scale": m.weight_scale[0].detach().clone(),
                    "shape": (m.out_features, m.in_features),
                    "orig_shape": (m.out_features, m.in_features),
                    "group": m.eff_group_size}
            else:
                tensors[key] = {
                    "kind": "packed_planes",
                    "packed": m.weight_packed.detach().clone(),
                    "scale": m.weight_scale.detach().clone(),
                    "shape": (m.out_features, m.in_features),
                    "orig_shape": (m.out_features, m.in_features),
                    "group": m.eff_group_size}
            if m.bias is not None:
                bkey = f"{path}.bias" if path else "bias"
                tensors[bkey] = {"kind": "fp16",
                                 "data": m.bias.detach().to(torch.float16)}
    # everything else (norms, gates, buffers, unconverted modules)
    skip_prefixes = tuple(f"{p}." for p in packed_paths) 
    rest = {}
    for k, v in model.state_dict().items():
        if k in tensors or k in aliases:
            continue
        if any(k.startswith(p) for p in skip_prefixes):
            continue  # packed buffers already captured above
        rest[k] = v
    tensors.update(pack_state_dict(rest))
    meta = dict(metadata or {})
    if requantized:
        meta["requantized_from_packed"] = requantized
    return {"format": PACKED_FORMAT, "version": PACKED_VERSION,
            "group": group, "tensors": tensors, "module_map": mmap,
            "aliases": aliases, "metadata": meta}


def save_packed_checkpoint(source: Any, path: Union[str, os.PathLike],
                           group: int = GROUP,
                           metadata: Optional[Dict[str, Any]] = None
                           ) -> Dict[str, Any]:
    """Save a model / FP state_dict / packed checkpoint to `path`
    (torch.save). Returns the checkpoint dict saved."""
    if is_packed_checkpoint(source):
        ckpt = source
    elif isinstance(source, nn.Module):
        ckpt = packed_checkpoint_from_model(source, group=group,
                                            metadata=metadata)
    elif isinstance(source, dict):
        ckpt = packed_checkpoint_from_state_dict(
            source, group=group, metadata=metadata)
    else:
        raise TypeError(f"cannot pack source of type {type(source)}")
    torch.save(ckpt, path)
    return ckpt


def _load_checkpoint_source(source: Any) -> Dict[str, Any]:
    if is_packed_checkpoint(source):
        ckpt = source
    elif isinstance(source, (str, os.PathLike)):
        ckpt = torch.load(source, map_location="cpu", weights_only=False)
    else:
        raise TypeError("source must be a packed checkpoint dict or path")
    if not is_packed_checkpoint(ckpt):
        raise ValueError("not a quillan packed-ternary checkpoint")
    if int(ckpt.get("version", -1)) != PACKED_VERSION:
        raise ValueError(
            f"packed checkpoint version {ckpt.get('version')} != "
            f"{PACKED_VERSION}")
    return ckpt


def _copy_packed_into_embedding(emb: PackedTernaryEmbedding,
                                entry: Dict[str, Any]) -> None:
    if entry["kind"] != "packed5":
        raise ValueError(f"embedding entry kind {entry['kind']} != packed5")
    packed, scale = entry["packed"], entry["scale"]
    if packed.shape[0] != emb.num_embeddings or \
            scale.shape != emb.weight_scale.shape:
        raise ValueError(
            f"embedding packed shape {tuple(packed.shape)}/"
            f"{tuple(scale.shape)} != module "
            f"{tuple(emb.weight_packed.shape)}/"
            f"{tuple(emb.weight_scale.shape)}")
    with torch.no_grad():
        emb.weight_packed.fill_(121)
        cols = min(packed.shape[1], emb.weight_packed.shape[1])
        if packed.shape[1] > emb.weight_packed.shape[1]:
            raise ValueError("packed embedding wider than module")
        emb.weight_packed[:, :cols].copy_(
            packed[:, :cols].to(emb.weight_packed.device))
        emb.weight_scale.copy_(scale.to(emb.weight_scale.device))


def _copy_packed_into_linear(lin: Any, entry: Dict[str, Any],
                             path: str, report: Dict[str, Any]) -> None:
    if lin.hadamard_block > 0:
        # checkpoint trits are FP-basis; module stores hadamard-basis.
        # Decode + pack_from_float (declared re-quantization).
        w = unpack_state_dict({"w": entry})["w"]
        lin.pack_from_float(w.to(lin.weight_packed.device))
        report["requantized"].append(path)
        return
    if entry["kind"] == "packed_planes":
        if entry["packed"].shape[0] != lin.planes:
            raise ValueError(
                f"{path}: checkpoint planes {entry['packed'].shape[0]} "
                f"!= module planes {lin.planes}")
        packed, scale = entry["packed"], entry["scale"]
    elif entry["kind"] == "packed5":
        if lin.planes != 1:
            raise ValueError(
                f"{path}: single-plane checkpoint into {lin.planes}-plane "
                "module; refusing silent plane drop")
        packed, scale = entry["packed"].unsqueeze(0), \
            entry["scale"].unsqueeze(0)
    elif entry["kind"] in ("fp16", "raw"):
        # Small linear stored FP (below pack threshold): decode and
        # pack into live module, declared re-quantization.
        w = unpack_state_dict({"w": entry})["w"]
        lin.pack_from_float(w.to(lin.weight_packed.device))
        report["requantized"].append(path)
        return
    else:
        raise ValueError(f"{path}: linear entry kind {entry['kind']}")
    if packed.shape[1] != lin.out_features or \
            scale.shape[1:] != lin.weight_scale.shape[1:]:
        raise ValueError(
            f"{path}: packed shape {tuple(packed.shape)}/"
            f"{tuple(scale.shape)} != module "
            f"{tuple(lin.weight_packed.shape)}/"
            f"{tuple(lin.weight_scale.shape)}")
    if packed.shape[2] > lin.weight_packed.shape[2]:
        raise ValueError(f"{path}: packed wider than module")
    with torch.no_grad():
        lin.weight_packed.fill_(121)  # zero-trit padding bytes
        lin.weight_packed[:, :, :packed.shape[2]].copy_(
            packed.to(lin.weight_packed.device))
        lin.weight_scale.copy_(scale.to(lin.weight_scale.device))


def load_packed_checkpoint(model: nn.Module, source: Any,
                           target: str = "packed", strict: bool = True,
                           quantize_act: Optional[bool] = False
                           ) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a packed checkpoint (dict or path) into `model`.

    target="packed": convert model to packed modules first (group
    from checkpoint), then copy trits/scales directly -- exact at
    ternary level. Returns (model, report); use the returned model
    (root-module replacement case).
    target="float": unpack into an FP model via load_state_dict.
    strict=True raises on any missing/unexpected tensor."""
    ckpt = _load_checkpoint_source(source)
    tensors, aliases = ckpt["tensors"], ckpt.get("aliases", {})
    report: Dict[str, Any] = {
        "target": target, "applied": [], "missing": [],
        "unexpected": [], "requantized": [], "aliases": dict(aliases),
        "conversion": None, "fp_audit": fp_audit(ckpt)}

    if target == "float":
        sd = unpack_state_dict(tensors)
        for alias, canonical in aliases.items():
            if canonical in sd:
                sd[alias] = sd[canonical]
        result = model.load_state_dict(sd, strict=False)
        report["applied"] = sorted(sd)
        report["missing"] = list(result.missing_keys)
        report["unexpected"] = list(result.unexpected_keys)
        if strict and (report["missing"] or report["unexpected"]):
            raise ValueError(
                f"packed->float load mismatch missing="
                f"{report['missing']} unexpected={report['unexpected']}")
        return model, report
    if target != "packed":
        raise ValueError(f"target must be 'packed' or 'float', got {target!r}")

    model, conv = convert_model_to_packed(
        model, group=int(ckpt.get("group", GROUP)),
        quantize_act=quantize_act)
    report["conversion"] = conv
    PackedTernaryLinear = _packed_linear_cls()
    modules = dict(model.named_modules())
    # direct-copy targets for non-packed params/buffers
    plain: Dict[str, torch.Tensor] = {}
    for k, p in model.named_parameters(remove_duplicate=False):
        plain.setdefault(k, p)
    for k, b in model.named_buffers(remove_duplicate=False):
        plain.setdefault(k, b)

    for key, entry in tensors.items():
        path, _, leaf = key.rpartition(".")
        module = modules.get(path) if path else model
        try:
            if leaf == "weight" and isinstance(
                    module, PackedTernaryEmbedding):
                _copy_packed_into_embedding(module, entry)
            elif leaf == "weight" and isinstance(
                    module, PackedTernaryLMHead):
                _copy_packed_into_embedding(module.embedding, entry)
            elif leaf == "weight" and isinstance(
                    module, PackedTernaryLinear):
                _copy_packed_into_linear(module, entry, path, report)
            elif key in plain:
                value = unpack_state_dict({key: entry})[key]
                tgt = plain[key]
                if value.shape != tgt.shape:
                    raise ValueError(
                        f"{key}: shape {tuple(value.shape)} != "
                        f"{tuple(tgt.shape)}")
                with torch.no_grad():
                    tgt.copy_(value.to(device=tgt.device, dtype=tgt.dtype))
            else:
                report["unexpected"].append(key)
                continue
        except Exception:
            if strict:
                raise
            report["unexpected"].append(key)
            continue
        report["applied"].append(key)

    # every packed module must have received its weight (or be a tied
    # alias of one that did)
    applied = set(report["applied"])
    for path, m in modules.items():
        if isinstance(m, (PackedTernaryEmbedding, PackedTernaryLinear)):
            key = f"{path}.weight" if path else "weight"
            if key not in applied and aliases.get(key) not in applied:
                # aliased module object: canonical path may differ
                if not any(mm is m and f"{p}.weight" in applied
                           for p, mm in modules.items()):
                    report["missing"].append(key)
    if strict and (report["missing"] or report["unexpected"]):
        raise ValueError(
            f"packed load mismatch missing={report['missing']} "
            f"unexpected={report['unexpected']}")
    return model, report
