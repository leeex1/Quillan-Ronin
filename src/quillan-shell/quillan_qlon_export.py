"""Real checkpoint -> .qlon v2 exporter + reader/parity + tokenizer wiring.

Phase 7 gap closure (task 1b). Honesty rules, enforced in code:
- No silent zero-fill, no silent drop, no invented tensor. Every source
  tensor is mapped by the explicit table below, declared-dropped with a
  reason, or the export FAILS listing it. Every required .qlon tensor
  (QLON-SPEC.md) must be present with the exact expected shape.
- Shipped gates: vocab == 200005 and experts == 34 (dense-pull, no
  token skipping) unless allow_tiny=True is passed explicitly for
  tiny/synthetic fixtures, which are labelled as such in the manifest
  and are never shipped models.
- Ternary backbone tensors are I2_S packed via quillan_ternary
  (pack_i2s / weight_gamma). FP tensors are stored f32 (spec dtype 0);
  f16/bf16 sources upcast exactly, f64 downcast is declared in the
  manifest and bounded in parity. Source dtype is always recorded.
- safetensors / tokenizers libraries are NOT required: a pure-Python
  safetensors reader (incl. sharded index) and a minimal ByteLevel-BPE
  tokenizer.json reader live here. Unsupported tokenizer pipelines
  fail loud instead of faking encode/decode. Byte-fallback is declared
  from the file, never assumed.
- Known real-checkpoint blockers fail loud, not silently approximated:
  Prism low-rank down/up pairs (canonical prism_rank=16) have no
  .qlon v2 tensor names yet, and PackedTernaryLinear 5-trit per-group
  scales are not representable as per-row gamma except the exact
  planes=1/groups=1 case, which is converted exactly.
"""
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quillan_ternary import pack_i2s, weight_gamma, VOCAB_SIZE  # noqa: E402

MAGIC = 0x514C4F4E
QLON_VERSION = 2
SHIPPED_VOCAB = VOCAB_SIZE  # 200005
SHIPPED_EXPERTS = 34
PRISM_VECTORS = ["Language", "Sentiment", "Context", "Intent", "Meta",
                 "Creativity", "Ethics", "Strategy", "Constraint"]
HEADER_U32 = ("vocab", "hidden", "ffn", "layers", "heads", "kv_heads",
              "head_dim", "experts", "recurrence", "prelude", "coda",
              "max_seq", "gamma_mode", "prism_rank", "grt_rank")
DTYPE_F32, DTYPE_I2S, DTYPE_TL21 = 0, 1, 2


class QlonExportError(RuntimeError):
    pass


def _sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _tensor_bytes(t):
    return t.detach().cpu().contiguous().numpy().tobytes()


# ----------------------------------------------------------------------
# Checkpoint loading: safetensors (pure python), torch .bin/.pt, dict
# ----------------------------------------------------------------------
_ST_DTYPES = {  # safetensors dtype -> (numpy dtype or None, torch dtype)
    "F64": (np.float64, torch.float64), "F32": (np.float32, torch.float32),
    "F16": (np.float16, torch.float16), "BF16": (None, torch.bfloat16),
    "I64": (np.int64, torch.int64), "I32": (np.int32, torch.int32),
    "I16": (np.int16, torch.int16), "I8": (np.int8, torch.int8),
    "U8": (np.uint8, torch.uint8), "BOOL": (np.bool_, torch.bool),
}


def read_safetensors(path):
    """Pure-Python safetensors reader (lib not installed in build venv).
    Validates header/offsets; overlapping or truncated data fails loud."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise QlonExportError(f"safetensors truncated (no header len): {path}")
    (hlen,) = struct.unpack_from("<Q", raw, 0)
    if 8 + hlen > len(raw):
        raise QlonExportError(f"safetensors header overruns file: {path}")
    try:
        header = json.loads(raw[8:8 + hlen].decode("utf-8"))
    except Exception as e:
        raise QlonExportError(f"safetensors header not JSON in {path}: {e}")
    body = raw[8 + hlen:]
    out, spans = {}, []
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dt, shape, (lo, hi) = meta["dtype"], list(meta["shape"]), meta["data_offsets"]
        if dt not in _ST_DTYPES:
            raise QlonExportError(f"safetensors dtype {dt!r} unsupported ({name})")
        if not (0 <= lo <= hi <= len(body)):
            raise QlonExportError(f"safetensors offsets out of range for {name}")
        spans.append((lo, hi, name))
        np_dt, torch_dt = _ST_DTYPES[dt]
        n = int(np.prod(shape)) if shape else 1
        chunk = body[lo:hi]
        if dt == "BF16":
            arr = np.frombuffer(chunk, dtype=np.uint16).copy()
            t = torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
        else:
            arr = np.frombuffer(chunk, dtype=np_dt).copy()
            t = torch.from_numpy(arr)
        if t.numel() != n:
            raise QlonExportError(
                f"safetensors {name}: {t.numel()} elems != shape {shape}")
        out[name] = t.reshape(shape).to(torch_dt)
    spans.sort()
    for (lo, hi, n1), (lo2, _hi2, n2) in zip(spans, spans[1:]):
        if lo2 < hi:
            raise QlonExportError(f"safetensors tensors overlap: {n1} / {n2}")
    return out


def _load_torch_file(path, allow_unsafe_torch_load=False):
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        if not allow_unsafe_torch_load:
            raise QlonExportError(
                f"torch.load(weights_only=True) failed for {path}: {e}. "
                "Pass allow_unsafe_torch_load=True only for a checkpoint "
                "you trust; it is never the default.")
        obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if isinstance(obj.get(key), dict) and obj[key] and all(
                    isinstance(v, torch.Tensor) for v in obj[key].values()):
                return dict(obj[key])
        if obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
            return dict(obj)
    raise QlonExportError(f"no tensor state_dict found in {path}")


def load_checkpoint_dir(ckpt_dir, allow_unsafe_torch_load=False):
    """Returns (config_dict, state_dict, source_description)."""
    d = Path(ckpt_dir)
    if not d.is_dir():
        raise QlonExportError(f"checkpoint dir not found: {d}")
    cfg_path = d / "config.json"
    if not cfg_path.is_file():
        raise QlonExportError(f"config.json missing in checkpoint dir {d}")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    index = d / "model.safetensors.index.json"
    single = d / "model.safetensors"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        sd = {}
        for shard in sorted(set(weight_map.values())):
            part = read_safetensors(d / shard)
            for k, v in part.items():
                if k in sd:
                    raise QlonExportError(f"duplicate tensor across shards: {k}")
                sd[k] = v
        missing = sorted(set(weight_map) - set(sd))
        if missing:
            raise QlonExportError(f"shards missing indexed tensors: {missing[:8]}")
        return config, sd, f"safetensors-sharded({len(set(weight_map.values()))})"
    if single.is_file():
        return config, read_safetensors(single), "model.safetensors"
    for cand in ("pytorch_model.bin", "model.bin", "checkpoint.pt",
                 "pytorch_model.pt"):
        if (d / cand).is_file():
            return config, _load_torch_file(d / cand, allow_unsafe_torch_load), cand
    raise QlonExportError(
        f"no model.safetensors / index / pytorch_model.bin in {d}")


# ----------------------------------------------------------------------
# Config normalization (HF names, oni names, nested tristack/loop dicts)
# ----------------------------------------------------------------------
def _pick(cfg, *names, nested=()):
    for n in names:
        if cfg.get(n) is not None:
            return cfg[n]
    for sub in nested:
        d = cfg.get(sub)
        if isinstance(d, dict):
            for n in names:
                if d.get(n) is not None:
                    return d[n]
    return None


def normalize_config(raw, allow_tiny=False, runtime_max_seq=4096,
                     gamma_mode="per_row"):
    """Raw checkpoint config -> .qlon header cfg + declared notes.
    Missing core dims fail loud; eps/rope/tau defaults are declared."""
    if not isinstance(raw, dict):
        raise QlonExportError("config must be a dict")
    notes = {"config_defaults_used": [], "runtime_max_seq_cap": None}
    vocab = _pick(raw, "vocab_size", "vocab")
    hidden = _pick(raw, "hidden_size", "hidden_dim", "hidden")
    ffn = _pick(raw, "intermediate_size", "ffn_dim", "ffn")
    layers = _pick(raw, "num_hidden_layers", "n_layer", "layers")
    heads = _pick(raw, "num_attention_heads", "n_head", "heads")
    kv_heads = _pick(raw, "num_key_value_heads", "kv_heads") or heads
    experts = _pick(raw, "num_experts", "experts")
    missing = [k for k, v in dict(vocab=vocab, hidden=hidden, ffn=ffn,
                                  layers=layers, heads=heads,
                                  experts=experts).items() if v is None]
    if missing:
        raise QlonExportError(f"config missing required fields: {missing}")
    head_dim = _pick(raw, "head_dim") or (int(hidden) // int(heads))
    recurrence = _pick(raw, "grt_recurrence", "recurrence",
                       nested=("tristack_loop", "loop_config"))
    if recurrence is None:
        raise QlonExportError("config missing grt_recurrence/recurrence")
    prelude = _pick(raw, "grt_prelude", "prelude")
    coda = _pick(raw, "grt_coda", "coda")
    loop = raw.get("loop_config") or {}
    if prelude is None and loop.get("core_start") is not None:
        prelude = int(loop["core_start"])
    if coda is None and loop.get("core_end") is not None:
        coda = int(layers) - int(loop["core_end"])
    if prelude is None or coda is None:
        raise QlonExportError(
            "config missing prelude/coda (grt_prelude/grt_coda or "
            "loop_config.core_start/core_end); refusing to invent partition")
    cfg_seq = _pick(raw, "max_position_embeddings", "max_seq_len", "max_seq")
    if cfg_seq is None:
        raise QlonExportError("config missing max_seq/max_position_embeddings")
    max_seq = min(int(cfg_seq), int(runtime_max_seq))
    if int(cfg_seq) > max_seq:
        notes["runtime_max_seq_cap"] = {
            "config_max_seq": int(cfg_seq), "qlon_max_seq": max_seq,
            "reason": "loader shipped gate max_seq<=4096 (KV slots); "
                      "runtime cap declared, config value preserved here"}
    def _defaulted(name, value, default):
        if value is None:
            notes["config_defaults_used"].append(f"{name}={default}")
            return default
        return value
    cfg = dict(
        vocab=int(vocab), hidden=int(hidden), ffn=int(ffn),
        layers=int(layers), heads=int(heads), kv_heads=int(kv_heads),
        head_dim=int(head_dim), experts=int(experts),
        recurrence=int(recurrence), prelude=int(prelude), coda=int(coda),
        max_seq=max_seq,
        gamma_mode=0 if gamma_mode == "per_row" else 1,
        prism_rank=int(_pick(raw, "prism_rank",
                             nested=("sovereign_topology",)) or 0),
        grt_rank=0,  # derived from grt.gate_in shape during mapping
        rope_base=float(_defaulted("rope_base",
                                   _pick(raw, "rope_theta", "rope_base"),
                                   500000.0)),
        eps=float(_defaulted("eps", _pick(raw, "rms_norm_eps", "eps"), 1e-5)),
        tau=float(_defaulted("tau", _pick(raw, "tau", "tau_max"), 1.0)),
        format=0,  # I2_S
        tied_lm_head=1 if raw.get("tie_word_embeddings") else 0,
    )
    if gamma_mode not in ("per_row", "per_tensor"):
        raise QlonExportError(f"gamma_mode {gamma_mode!r} not per_row/per_tensor")
    if cfg["heads"] % cfg["kv_heads"]:
        raise QlonExportError("heads % kv_heads != 0")
    if not allow_tiny:
        if cfg["vocab"] != SHIPPED_VOCAB:
            raise QlonExportError(
                f"vocab gate: {cfg['vocab']} != shipped {SHIPPED_VOCAB} "
                "(allow_tiny=True only for labelled tiny fixtures)")
        if cfg["experts"] != SHIPPED_EXPERTS:
            raise QlonExportError(
                f"experts gate: {cfg['experts']} != dense-pull {SHIPPED_EXPERTS}")
    elif cfg["experts"] != SHIPPED_EXPERTS:
        notes["tiny_experts_deviation"] = cfg["experts"]
    return cfg, notes


# ----------------------------------------------------------------------
# Tensor mapping: explicit table, declared drops, unmapped = fail
# ----------------------------------------------------------------------
# (regex on prefix-stripped name, qlon template, class)
# class: "ternary" | "f32". Templates use {l} {e} {i} groups.
_MAPPING = [
    (r"^(?:wte|embed_tokens|tok_emb|token_embedding)\.weight$", "tok_emb", "f32"),
    (r"^tok_emb$", "tok_emb", "f32"),
    (r"^lm_head\.weight$", "lm_head", "f32"),
    (r"^lm_head$", "lm_head", "f32"),
    (r"^(?:ln_f|final_norm|norm)\.weight$", "final_norm", "f32"),
    (r"^final_norm$", "final_norm", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.(?:ln_1|norm1)(?:\.weight)?$",
     "layers.{l}.norm1", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.(?:ln_2|norm2)(?:\.weight)?$",
     "layers.{l}.norm2", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.(?:attn\.)?c_attn\.weight$",
     "layers.{l}.c_attn", "ternary"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.c_attn$", "layers.{l}.c_attn", "ternary"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.(?:attn\.)?c_attn\.bias$",
     "layers.{l}.c_attn.bias", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.c_attn\.bias$",
     "layers.{l}.c_attn.bias", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.attn\.c_proj\.weight$",
     "layers.{l}.c_proj", "ternary"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.c_proj$", "layers.{l}.c_proj", "ternary"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.attn\.c_proj\.bias$",
     "layers.{l}.c_proj.bias", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.c_proj\.bias$",
     "layers.{l}.c_proj.bias", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.(?:attn\.)?prism\.w_gate\.weight$",
     "layers.{l}.prism.w_gate", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.prism\.w_gate$",
     "layers.{l}.prism.w_gate", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.prism\.(?P<i>\d)$",
     "layers.{l}.prism.{i}", "ternary"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.(?:moe\.)?c_fc\.weight$",
     "layers.{l}.c_fc", "ternary"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.c_fc$", "layers.{l}.c_fc", "ternary"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.(?:moe\.)?c_fc\.bias$",
     "layers.{l}.c_fc.bias", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.c_fc\.bias$", "layers.{l}.c_fc.bias", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.moe\.c_proj\.weight$",
     "layers.{l}.c_proj_ffn", "ternary"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.c_proj_ffn$",
     "layers.{l}.c_proj_ffn", "ternary"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.moe\.c_proj\.bias$",
     "layers.{l}.c_proj_ffn.bias", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.c_proj_ffn\.bias$",
     "layers.{l}.c_proj_ffn.bias", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.(?:moe\.)?pull_gate\.gate\.weight$",
     "layers.{l}.pull_gate", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.pull_gate$", "layers.{l}.pull_gate", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.(?:moe\.)?pull_gate\.prior$",
     "layers.{l}.pull_prior", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.pull_prior$", "layers.{l}.pull_prior", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.(?:moe\.)?moe_gate\.weight$",
     "layers.{l}.moe_gate", "f32"),  # [1,H] squeezed, declared transform
    (r"^(?:h|layers)\.(?P<l>\d+)\.moe_gate$", "layers.{l}.moe_gate", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.(?:moe\.)?moe_gate\.bias$",
     "layers.{l}.moe_gate.bias", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.moe_gate\.bias$",
     "layers.{l}.moe_gate.bias", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.(?:moe\.)?(?:evo_moe\.)?experts\.(?P<e>\d+)\.lora_A$",
     "layers.{l}.experts.{e}.lora_A", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.(?:moe\.)?(?:evo_moe\.)?experts\.(?P<e>\d+)\.lora_B$",
     "layers.{l}.experts.{e}.lora_B", "f32"),
    (r"^(?:h|layers)\.(?P<l>\d+)\.experts\.(?P<e>\d+)\.scaling$",
     "layers.{l}.experts.{e}.scaling", "f32"),
    (r"^(?:recurrence|grt)\.gate_in\.weight$", "grt.gate_in", "ternary"),
    (r"^grt\.gate_in$", "grt.gate_in", "ternary"),
    (r"^(?:recurrence|grt)\.gate_out\.weight$", "grt.gate_out", "ternary"),
    (r"^grt\.gate_out$", "grt.gate_out", "ternary"),
    (r"^(?:recurrence|grt)\.gate_out\.bias$", "grt.gate_out.bias", "f32"),
    (r"^grt\.gate_out\.bias$", "grt.gate_out.bias", "f32"),
    (r"^(?:recurrence|grt)\.iter_embed$", "grt.iter_embed", "f32"),
    (r"^grt\.iter_embed$", "grt.iter_embed", "f32"),
]
_MAPPING = [(re.compile(p), t, c) for p, t, c in _MAPPING]
_PRISM_VECTOR_RE = re.compile(
    r"^(?:h|layers)\.(?P<l>\d+)\.(?:attn\.)?prism\.vectors\.(?P<v>[A-Za-z]+)\.weight$")
_PRISM_LOWRANK_RE = re.compile(
    r"^(?:h|layers)\.\d+\.(?:attn\.)?prism\.(?:down|up)\.")
_PACKED_RE = re.compile(r"^(?P<base>.+)\.(?P<kind>weight_packed|weight_scale)$")

# Declared drops: (regex, reason). Anything else unmapped FAILS.
_DECLARED_DROPS = [
    (r"(?:^|\.)ste_pack\.dfa\.B$",
     "train-only DFA feedback matrix (Phase 1 declared drop)"),
    (r"\.experts\.\d+\.swarm\.",
     "CouncilExpert swarm is training-only; eval semantics = LoRA delta"),
    (r"(?:^|\.)swarm\.(?:clone_diversity|clone_coupling)$",
     "train-only swarm parameter"),
    (r"(?:^|\.)inv_freq$", "rotary buffer, recomputed from rope_base"),
    (r"(?:^|\.)_(?:cos|sin)$", "rotary cache buffer, recomputed"),
    (r"(?:^|\.)num_batches_tracked$", "norm bookkeeping buffer"),
]
_DECLARED_DROPS = [(re.compile(p), r) for p, r in _DECLARED_DROPS]


def _strip_prefix(name):
    for p in ("model.", "transformer.", "_orig_mod."):
        if name.startswith(p):
            return name[len(p):]
    return name


def _unpack_5trit(packed, in_features):
    """Base-3 5 trits/byte, low trit first (pack_5trit in oni)."""
    v = packed.to(torch.int64)
    trits = torch.stack([(v // (3 ** i)) % 3 for i in range(5)], dim=-1)
    return (trits.reshape(*packed.shape[:-1], -1)[..., :in_features]
            .float() - 1.0)


def map_state_dict(sd, cfg, raw_config=None, extra_drops=(),
                   packed_in_features=None):
    """Source state_dict -> ({qlon: entry}, drops, derived).
    entry: tensor (f32 latent/FP), cls, source, transform.
    Fails loud on unmapped / duplicate-conflict / unsupported packed."""
    raw_config = raw_config or {}
    mapped, drops, unmapped = {}, [], []
    extra = [re.compile(p) for p in extra_drops]
    packed = {}  # base -> {kind: (name, tensor)}
    names = sorted(sd)
    for name in names:
        t = sd[name]
        if not isinstance(t, torch.Tensor):
            raise QlonExportError(f"state_dict[{name!r}] is not a tensor")
        short = _strip_prefix(name)
        m = _PACKED_RE.match(short)
        if m:
            packed.setdefault(m.group("base"), {})[m.group("kind")] = (name, t)
            continue
        drop_reason = None
        for pat, reason in _DECLARED_DROPS:
            if pat.search(short):
                drop_reason = reason
                break
        if drop_reason is None and any(p.search(short) for p in extra):
            drop_reason = "caller-declared extra_drops"
        if drop_reason:
            drops.append({"source": name, "reason": drop_reason,
                          "shape": list(t.shape), "dtype": str(t.dtype)})
            continue
        if _PRISM_LOWRANK_RE.match(short):
            raise QlonExportError(
                f"{name}: Prism low-rank down/up pair has no .qlon v2 "
                "tensor names (spec has prism.0..8 full matrices only; "
                "canonical prism_rank=16). Composing down@up would drop "
                "the mid activation-quant and change semantics -- "
                "refusing to fake it. Spec/engine extension required.")
        qlon, cls, transform = None, None, None
        pm = _PRISM_VECTOR_RE.match(short)
        if pm:
            v = pm.group("v")
            if v not in PRISM_VECTORS:
                unmapped.append(name)
                continue
            qlon = f"layers.{pm.group('l')}.prism.{PRISM_VECTORS.index(v)}"
            cls = "ternary"
        else:
            for pat, tmpl, c in _MAPPING:
                mm = pat.match(short)
                if mm:
                    qlon = tmpl.format(**{k: v for k, v in
                                          mm.groupdict().items() if v})
                    cls = c
                    break
        if qlon is None:
            unmapped.append(name)
            continue
        tensor = t.detach().cpu()
        if qlon.endswith(".moe_gate") and tensor.dim() == 2 \
                and tensor.shape[0] == 1:
            tensor = tensor[0]
            transform = "squeeze [1,H]->[H]"
        entry = {"tensor": tensor, "cls": cls, "source": name,
                 "transform": transform, "source_dtype": str(t.dtype)}
        if qlon in mapped:
            prev = mapped[qlon]
            if prev["tensor"].shape == tensor.shape and torch.equal(
                    prev["tensor"].float(), tensor.float()):
                drops.append({"source": name,
                              "reason": f"identical duplicate of "
                                        f"{prev['source']} (shared module)",
                              "shape": list(t.shape), "dtype": str(t.dtype)})
                continue
            raise QlonExportError(
                f"duplicate mapping to {qlon}: {prev['source']} vs {name} "
                "with different values -- refusing to pick one")
        mapped[qlon] = entry
    # PackedTernaryLinear buffers: exact conversion only when the scale
    # structure is representable as qlon gamma (planes=1, one group/row).
    for base, parts in sorted(packed.items()):
        if set(parts) != {"weight_packed", "weight_scale"}:
            raise QlonExportError(
                f"{base}: incomplete packed pair {sorted(parts)}")
        # Resolve base through the .weight mapping rules.
        qlon = cls = None
        for pat, tmpl, c in _MAPPING:
            mm = pat.match(base + ".weight")
            if mm:
                qlon = tmpl.format(**{k: v for k, v in
                                      mm.groupdict().items() if v})
                cls = c
                break
        if qlon is None or cls != "ternary":
            raise QlonExportError(f"{base}.weight_packed: no ternary mapping")
        wp_name, wp = parts["weight_packed"]
        ws_name, ws = parts["weight_scale"]
        if wp.dim() != 3 or ws.dim() != 3:
            raise QlonExportError(
                f"{base}: packed shapes {list(wp.shape)}/{list(ws.shape)} "
                "!= [planes,out,G]/[planes,out,groups]")
        planes, out_f, _g = wp.shape
        if planes != 1 or ws.shape[2] != 1:
            raise QlonExportError(
                f"{base}: PackedTernaryLinear planes={planes} "
                f"scale_groups={ws.shape[2]} not representable as .qlon "
                "per-row/per-tensor gamma exactly -- refusing lossy "
                "conversion. Export latent weights or extend spec.")
        in_f = (packed_in_features or {}).get(base)
        if in_f is None:
            raise QlonExportError(
                f"{base}: packed ternary needs in_features to trim 5-trit "
                "padding; pass packed_in_features={base!r}: in_features} "
                "-- not guessing")
        trits = _unpack_5trit(wp[0], int(in_f))
        latent = trits * ws[0, :, 0:1].float()
        if qlon in mapped:
            raise QlonExportError(f"duplicate mapping to {qlon} (packed)")
        mapped[qlon] = {"tensor": latent, "cls": "ternary",
                        "source": f"{wp_name}+{ws_name}",
                        "transform": "5-trit packed planes=1/groups=1 exact "
                                     "decode to latent trits*scale",
                        "source_dtype": str(ws.dtype)}
    if unmapped:
        raise QlonExportError(
            f"{len(unmapped)} unmapped source tensors (no silent drop; "
            f"declare via extra_drops with reason or extend mapping): "
            + ", ".join(unmapped[:20])
            + (" ..." if len(unmapped) > 20 else ""))
    # Tied lm_head: present+equal -> declared drop; present+unequal -> fail.
    derived = []
    if cfg["tied_lm_head"] and "lm_head" in mapped:
        if "tok_emb" in mapped and torch.equal(
                mapped["lm_head"]["tensor"].float(),
                mapped["tok_emb"]["tensor"].float()):
            drops.append({"source": mapped["lm_head"]["source"],
                          "reason": "tied lm_head == tok_emb exactly",
                          "shape": list(mapped["lm_head"]["tensor"].shape),
                          "dtype": mapped["lm_head"]["source_dtype"]})
            del mapped["lm_head"]
        else:
            raise QlonExportError(
                "config tie_word_embeddings=true but lm_head present and "
                "!= tok_emb; refusing to drop a distinct head")
    # Expert scaling: float attr in oni, not a tensor. Derive alpha/rank.
    alpha = _pick(raw_config, "moe_lora_alpha", "lora_alpha")
    for l in range(cfg["layers"]):
        for e in range(cfg["experts"]):
            key = f"layers.{l}.experts.{e}.scaling"
            a_key = f"layers.{l}.experts.{e}.lora_A"
            if key not in mapped and a_key in mapped:
                if alpha is None:
                    raise QlonExportError(
                        f"{key} absent and config has no moe_lora_alpha/"
                        "lora_alpha to derive scaling=alpha/rank; "
                        "refusing to invent it")
                rank = mapped[a_key]["tensor"].shape[1]
                mapped[key] = {
                    "tensor": torch.tensor([float(alpha) / rank]),
                    "cls": "f32", "source": f"<derived alpha/rank>",
                    "transform": f"scaling={alpha}/{rank}",
                    "source_dtype": "float32"}
                derived.append(key)
    return mapped, drops, derived


def expected_shapes(cfg):
    """Required qlon tensors -> expected shape (None dim = any, checked
    for consistency). Optional biases validated separately if present."""
    H, F, V, hd = cfg["hidden"], cfg["ffn"], cfg["vocab"], cfg["head_dim"]
    qdim, kvdim = cfg["heads"] * hd, cfg["kv_heads"] * hd
    exp = {"tok_emb": (V, H), "final_norm": (H,),
           "grt.gate_in": (None, 2 * H), "grt.gate_out": (H, None),
           "grt.gate_out.bias": (H,),
           "grt.iter_embed": (cfg["recurrence"], None)}
    if not cfg["tied_lm_head"]:
        exp["lm_head"] = (V, H)
    for l in range(cfg["layers"]):
        L = f"layers.{l}."
        exp[L + "norm1"] = (H,)
        exp[L + "norm2"] = (H,)
        exp[L + "c_attn"] = (qdim + 2 * kvdim, H)
        exp[L + "c_attn.bias"] = (qdim + 2 * kvdim,)
        exp[L + "c_proj"] = (H, qdim)
        exp[L + "c_proj.bias"] = (H,)
        for i in range(9):
            exp[L + f"prism.{i}"] = (H, H)
        exp[L + "prism.w_gate"] = (H, H)
        exp[L + "c_fc"] = (2 * F, H)
        exp[L + "c_fc.bias"] = (2 * F,)
        exp[L + "c_proj_ffn"] = (H, F)
        exp[L + "c_proj_ffn.bias"] = (H,)
        exp[L + "pull_gate"] = (cfg["experts"], H)
        exp[L + "pull_prior"] = (cfg["experts"],)
        exp[L + "moe_gate"] = (H,)
        exp[L + "moe_gate.bias"] = (1,)  # engine m.get() requires biases
        for e in range(cfg["experts"]):
            exp[L + f"experts.{e}.lora_A"] = (H, None)
            exp[L + f"experts.{e}.lora_B"] = (None, H)
            exp[L + f"experts.{e}.scaling"] = (1,)
    return exp


_OPTIONAL_BIAS_ROWS = {}  # filled per-cfg in validate


def validate_mapped(mapped, cfg):
    """Missing/unexpected/shape gates. Sets cfg['grt_rank'] from data."""
    exp = expected_shapes(cfg)
    missing = sorted(set(exp) - set(mapped))
    if missing:
        raise QlonExportError(
            f"{len(missing)} required .qlon tensors missing (no zero-fill): "
            + ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else ""))
    H, F, hd = cfg["hidden"], cfg["ffn"], cfg["head_dim"]
    qdim, kvdim = cfg["heads"] * hd, cfg["kv_heads"] * hd
    opt_rows = {}  # biases are required: engine m.get() fail-louds
    unexpected = sorted(set(mapped) - set(exp) - set(opt_rows))
    if unexpected:
        raise QlonExportError(f"unexpected mapped tensors: {unexpected[:20]}")
    absent_biases = sorted(set(opt_rows) - set(mapped))
    for name, shape in exp.items():
        got = tuple(mapped[name]["tensor"].shape)
        if len(got) != len(shape) or any(
                s is not None and s != g for s, g in zip(shape, got)):
            raise QlonExportError(
                f"{name} shape {got} != expected {shape} "
                f"(source {mapped[name]['source']})")
    for name, rows in opt_rows.items():
        if name in mapped and tuple(mapped[name]["tensor"].shape) != (rows,):
            raise QlonExportError(f"{name} shape != ({rows},)")
    grt_rank = mapped["grt.gate_in"]["tensor"].shape[0]
    if mapped["grt.gate_out"]["tensor"].shape[1] != grt_rank or \
            mapped["grt.iter_embed"]["tensor"].shape[1] != grt_rank:
        raise QlonExportError("grt gate_in/gate_out/iter_embed rank mismatch")
    cfg["grt_rank"] = int(grt_rank)
    for l in range(cfg["layers"]):
        for e in range(cfg["experts"]):
            ra = mapped[f"layers.{l}.experts.{e}.lora_A"]["tensor"].shape[1]
            rb = mapped[f"layers.{l}.experts.{e}.lora_B"]["tensor"].shape[0]
            if ra != rb or ra < 1:
                raise QlonExportError(
                    f"layers.{l}.experts.{e} lora rank mismatch {ra}/{rb}")
    for name, entry in mapped.items():
        if entry["cls"] == "ternary" and entry["tensor"].dim() != 2:
            raise QlonExportError(f"ternary {name} must be 2D")
        if not entry["tensor"].dtype.is_floating_point:
            raise QlonExportError(
                f"{name} source dtype {entry['source_dtype']} not floating; "
                "declare-drop it or extend spec (no silent cast)")
    return absent_biases


# ----------------------------------------------------------------------
# Ternary quantization for export (exact recovery of already-ternary)
# ----------------------------------------------------------------------
def quantize_for_export(w, gamma_mode="per_row"):
    """Latent f32 -> (trits f32, gamma f32 1D, gamma_source).
    If rows are already exactly {-g,0,+g}, gamma=g is recovered exactly
    (absmean would shrink g by the zero fraction -- a real bug avoided).
    Otherwise gamma = absmean via quillan_ternary.weight_gamma."""
    w = w.detach().float()
    if gamma_mode == "per_tensor":
        nz = w[w != 0].abs()
        if nz.numel() and bool((nz == nz[0]).all()):
            gamma = nz[0].reshape(1)
            return torch.sign(w), gamma, "exact-ternary-recovered"
        gamma = weight_gamma(w, "per_tensor").reshape(1)
        trits = torch.round(torch.clamp(w / gamma[0], -1, 1))
        return trits, gamma, "absmean"
    rows_exact, gammas = 0, []
    gamma_absmean = weight_gamma(w, "per_row")  # [out,1]
    gamma = gamma_absmean.clone()
    for i in range(w.shape[0]):
        nz = w[i][w[i] != 0].abs()
        if nz.numel() and bool((nz == nz[0]).all()):
            gamma[i, 0] = nz[0]
            rows_exact += 1
    trits = torch.round(torch.clamp(w / gamma, -1, 1))
    src = (f"exact-ternary-recovered({rows_exact}/{w.shape[0]} rows)"
           if rows_exact else "absmean")
    return trits, gamma.reshape(-1), src


# ----------------------------------------------------------------------
# .qlon v2 writer + manifest
# ----------------------------------------------------------------------
def write_qlon(out_path, cfg, mapped, manifest_extra=None):
    gamma_mode = "per_row" if cfg["gamma_mode"] == 0 else "per_tensor"
    records, blobs = [], []
    for name in sorted(mapped):
        e = mapped[name]
        t = e["tensor"].detach().float().contiguous()
        rec = {"qlon_name": name, "source_name": e["source"],
               "class": e["cls"], "source_dtype": e["source_dtype"],
               "shape": list(t.shape), "transform": e["transform"],
               "source_sha256": _sha256_bytes(_tensor_bytes(e["tensor"]))}
        if e["cls"] == "ternary":
            trits, gamma, gsrc = quantize_for_export(t, gamma_mode)
            data = _tensor_bytes(pack_i2s(trits))
            rec.update(stored_dtype="I2_S", gamma_source=gsrc,
                       gamma=[float(g) for g in gamma],
                       gamma_min=float(gamma.min()),
                       gamma_max=float(gamma.max()),
                       zero_frac=float((trits == 0).float().mean()))
            blobs.append((name, DTYPE_I2S, tuple(t.shape), data,
                          _tensor_bytes(gamma)))
        else:
            data = _tensor_bytes(t)
            rec.update(stored_dtype="f32",
                       dtype_note=("exact upcast" if e["source_dtype"] in
                                   ("torch.float16", "torch.bfloat16",
                                    "torch.float32") else
                                   "declared downcast to f32"))
            blobs.append((name, DTYPE_F32, tuple(t.shape), data, b""))
        rec["stored_sha256"] = _sha256_bytes(data)
        rec["stored_nbytes"] = len(data)
        records.append(rec)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<II", MAGIC, QLON_VERSION))
        for k in HEADER_U32:
            f.write(struct.pack("<I", int(cfg[k])))
        f.write(struct.pack("<fff", cfg["rope_base"], cfg["eps"], cfg["tau"]))
        f.write(struct.pack("<II", int(cfg["format"]),
                            int(cfg["tied_lm_head"])))
        f.write(struct.pack("<I", len(blobs)))
        for name, dtype, shape, data, gamma in blobs:
            nb = name.encode()
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<II", dtype, len(shape)))
            for d in shape:
                f.write(struct.pack("<I", int(d)))
            f.write(struct.pack("<Q", len(data)))
            f.write(data)
            f.write(struct.pack("<I", len(gamma) // 4))
            f.write(gamma)
    manifest = {"format": "qlon", "version": QLON_VERSION,
                "qlon_sha256": _sha256_bytes(out_path.read_bytes()),
                "qlon_nbytes": out_path.stat().st_size,
                "header": {k: cfg[k] for k in HEADER_U32},
                "rope_base": cfg["rope_base"], "eps": cfg["eps"],
                "tau": cfg["tau"], "tied_lm_head": cfg["tied_lm_head"],
                "gamma_mode": gamma_mode, "tensors": records}
    if manifest_extra:
        manifest.update(manifest_extra)
    man_path = Path(str(out_path) + ".manifest.json")
    man_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    manifest["_manifest_path"] = str(man_path)
    manifest["_qlon_path"] = str(out_path)
    return manifest


def export_state_dict(sd, raw_config, out_path, allow_tiny=False,
                      extra_drops=(), runtime_max_seq=4096,
                      gamma_mode="per_row", source_desc="state_dict API",
                      packed_in_features=None):
    kw_packed = packed_in_features
    cfg, notes = normalize_config(raw_config, allow_tiny=allow_tiny,
                                  runtime_max_seq=runtime_max_seq,
                                  gamma_mode=gamma_mode)
    mapped, drops, derived = map_state_dict(
        sd, cfg, raw_config, extra_drops,
        packed_in_features=kw_packed)
    absent_biases = validate_mapped(mapped, cfg)
    extra = {"label": "tiny/synthetic" if allow_tiny else "real-checkpoint",
             "allow_tiny": bool(allow_tiny), "source": source_desc,
             "config_notes": notes, "declared_drops": drops,
             "derived_tensors": derived, "absent_optional_biases": absent_biases,
             "source_config_sha256": _sha256_bytes(
                 json.dumps(raw_config, sort_keys=True,
                            default=str).encode())}
    manifest = write_qlon(out_path, cfg, mapped, extra)
    return manifest, mapped, cfg


def export_checkpoint_dir(ckpt_dir, out_path, allow_tiny=False, **kw):
    config, sd, desc = load_checkpoint_dir(
        ckpt_dir, allow_unsafe_torch_load=kw.pop("allow_unsafe_torch_load",
                                                 False))
    return export_state_dict(sd, config, out_path, allow_tiny=allow_tiny,
                             source_desc=f"{desc} in {ckpt_dir}", **kw)


# ----------------------------------------------------------------------
# .qlon reader + parity harness
# ----------------------------------------------------------------------
def _unpack_i2s(data, shape):
    packed = np.frombuffer(data, dtype=np.uint8)
    rows, cols = shape
    per_row = (cols + 3) // 4
    if packed.size != rows * per_row:
        raise QlonExportError(
            f"I2_S nbytes {packed.size} != {rows}x{per_row} for {shape}")
    codes = np.stack([(packed >> s) & 3 for s in (0, 2, 4, 6)], axis=-1)
    codes = codes.reshape(rows, per_row * 4)[:, :cols]
    if (codes == 3).any():
        raise QlonExportError("I2_S code 3 present (invalid trit)")
    return codes.astype(np.float32) - 1.0


def _unpack_tl21(data, shape):
    n = int(np.prod(shape))
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8),
                         bitorder="little")
    need = ((n + 2) // 3) * 5
    if bits.size < need:
        raise QlonExportError("TL2_1 data truncated")
    vals = bits[:need].reshape(-1, 5) @ np.array([1, 2, 4, 8, 16])
    if (vals > 242).any():
        raise QlonExportError("TL2_1 group value >242 (invalid)")
    trits = np.stack([vals % 3, (vals // 3) % 3, (vals // 9) % 3],
                     axis=-1).ravel()[:n]
    return (trits.astype(np.float32) - 1.0).reshape(shape)


def read_qlon(path):
    """Parse + validate .qlon v2. Returns (cfg, {name: entry}) where
    entry.tensor is dequantized f32; ternary entries also carry trits
    and gamma. Truncation/duplicates/bad codes fail loud."""
    raw = Path(path).read_bytes()
    off = 0

    def take(fmt):
        nonlocal off
        size = struct.calcsize(fmt)
        if off + size > len(raw):
            raise QlonExportError(f".qlon truncated at offset {off}")
        vals = struct.unpack_from(fmt, raw, off)
        off += size
        return vals

    magic, version = take("<II")
    if magic != MAGIC:
        raise QlonExportError(f"bad magic {magic:#x}, not QLON")
    if version != QLON_VERSION:
        raise QlonExportError(
            f".qlon version {version} unsupported (v1 incomplete, rejected)")
    cfg = {k: take("<I")[0] for k in HEADER_U32}
    cfg["rope_base"], cfg["eps"], cfg["tau"] = take("<fff")
    cfg["format"], cfg["tied_lm_head"] = take("<II")
    if cfg["format"] in (2, 3):
        raise QlonExportError("TL1_0/TL2_0 lossy format rejected")
    (n_tensors,) = take("<I")
    tensors = {}
    for _ in range(n_tensors):
        (nlen,) = take("<I")
        if off + nlen > len(raw):
            raise QlonExportError(".qlon truncated in tensor name")
        name = raw[off:off + nlen].decode("utf-8")
        off += nlen
        if name in tensors:
            raise QlonExportError(f"duplicate tensor in .qlon: {name}")
        dtype, ndim = take("<II")
        shape = tuple(take("<I")[0] for _ in range(ndim))
        (nbytes,) = take("<Q")
        if off + nbytes > len(raw):
            raise QlonExportError(f".qlon truncated in tensor {name}")
        data = raw[off:off + nbytes]
        off += nbytes
        (n_gamma,) = take("<I")
        if off + 4 * n_gamma > len(raw):
            raise QlonExportError(f".qlon truncated in gamma {name}")
        gamma = np.frombuffer(raw[off:off + 4 * n_gamma],
                              dtype=np.float32).copy()
        off += 4 * n_gamma
        if dtype == DTYPE_F32:
            arr = np.frombuffer(data, dtype=np.float32)
            if arr.size != int(np.prod(shape)):
                raise QlonExportError(f"{name}: f32 size != shape {shape}")
            if n_gamma:
                raise QlonExportError(f"{name}: f32 tensor carries gamma")
            tensors[name] = {"cls": "f32", "shape": shape,
                             "tensor": torch.from_numpy(
                                 arr.copy().reshape(shape))}
        elif dtype in (DTYPE_I2S, DTYPE_TL21):
            if len(shape) != 2:
                raise QlonExportError(f"{name}: ternary must be 2D")
            want_gamma = shape[0] if cfg["gamma_mode"] == 0 else 1
            if n_gamma != want_gamma:
                raise QlonExportError(
                    f"{name}: n_gamma {n_gamma} != {want_gamma} "
                    f"(gamma_mode={cfg['gamma_mode']})")
            trits = (_unpack_i2s(data, shape) if dtype == DTYPE_I2S
                     else _unpack_tl21(data, shape))
            g = gamma.reshape(-1, 1) if cfg["gamma_mode"] == 0 else gamma[0]
            tensors[name] = {"cls": "ternary", "shape": shape,
                             "trits": torch.from_numpy(trits),
                             "gamma": torch.from_numpy(gamma),
                             "tensor": torch.from_numpy(trits * g)}
        else:
            raise QlonExportError(f"{name}: unknown dtype tag {dtype}")
    if off != len(raw):
        raise QlonExportError(
            f".qlon trailing bytes: {len(raw) - off} unparsed")
    return cfg, tensors


def parity_report(mapped, qlon_path, gamma_mode="per_row"):
    """Compare .qlon contents vs mapped source tensors.
    f32: exact (max delta 0 after declared f32 storage).
    ternary: stored trits/gamma must equal re-quantized source exactly;
    dequant-vs-latent delta reported bounded per tensor/class."""
    _cfg, tensors = read_qlon(qlon_path)
    if set(tensors) != set(mapped):
        raise QlonExportError(
            f"tensor set mismatch: only-qlon={sorted(set(tensors)-set(mapped))[:8]} "
            f"only-source={sorted(set(mapped)-set(tensors))[:8]}")
    per_tensor, classes = {}, {}
    for name in sorted(mapped):
        src = mapped[name]["tensor"].detach().float()
        got = tensors[name]
        delta = (got["tensor"] - src).abs()
        row = {"class": mapped[name]["cls"],
               "max_delta": float(delta.max()) if delta.numel() else 0.0,
               "mean_delta": float(delta.mean()) if delta.numel() else 0.0}
        if mapped[name]["cls"] == "f32":
            row["exact"] = bool(torch.equal(got["tensor"], src))
        else:
            trits, gamma, _ = quantize_for_export(src, gamma_mode)
            row["trits_exact"] = bool(torch.equal(got["trits"], trits))
            row["gamma_exact"] = bool(torch.equal(got["gamma"], gamma))
            row["exact"] = row["trits_exact"] and row["gamma_exact"]
        per_tensor[name] = row
        c = classes.setdefault(row["class"],
                               {"count": 0, "max_delta": 0.0,
                                "mean_delta_sum": 0.0, "all_exact": True})
        c["count"] += 1
        c["max_delta"] = max(c["max_delta"], row["max_delta"])
        c["mean_delta_sum"] += row["mean_delta"]
        c["all_exact"] = c["all_exact"] and row["exact"]
    for c in classes.values():
        c["mean_delta"] = c.pop("mean_delta_sum") / max(c["count"], 1)
    return {"per_tensor": per_tensor, "per_class": classes,
            "all_exact_where_required": all(
                r["exact"] for r in per_tensor.values())}


def logits_parity(fn_a, fn_b, token_batches):
    """Optional logits hook: two callables tokens(list[int])->logits
    array-like. Reports max/mean |dlogit| and argmax agreement.
    Caller supplies real-model vs engine callables; nothing faked."""
    max_d, mean_sum, agree, total = 0.0, 0.0, 0, 0
    for toks in token_batches:
        a = np.asarray(fn_a(list(toks)), dtype=np.float64).ravel()
        b = np.asarray(fn_b(list(toks)), dtype=np.float64).ravel()
        if a.shape != b.shape:
            raise QlonExportError(f"logits shape mismatch {a.shape} vs {b.shape}")
        d = np.abs(a - b)
        max_d = max(max_d, float(d.max()))
        mean_sum += float(d.mean())
        agree += int(a.argmax() == b.argmax())
        total += 1
    return {"batches": total, "max_abs_dlogit": max_d,
            "mean_abs_dlogit": mean_sum / max(total, 1),
            "argmax_agree": agree}


# ----------------------------------------------------------------------
# Tokenizer BPE wiring (tokenizers lib if present, else minimal parser)
# ----------------------------------------------------------------------
def _byte_encoder():
    """GPT-2 bytes->unicode map (ByteLevel pre-tokenizer alphabet)."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_ENC = _byte_encoder()
_BYTE_DEC = {v: k for k, v in _BYTE_ENC.items()}
_GPT2_PAT = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+")


class QlonTokenizer:
    """Minimal ByteLevel BPE over tokenizer.json. Unsupported
    normalizer/pre-tokenizer/model types fail loud at load."""

    def __init__(self, path):
        p = Path(path)
        if p.is_dir():
            p = p / "tokenizer.json"
        if not p.is_file():
            raise QlonExportError(f"tokenizer.json missing: {p} (fail loud, "
                                  "no byte-fallback fake)")
        self.path = str(p)
        spec = json.loads(p.read_text(encoding="utf-8"))
        model = spec.get("model") or {}
        if model.get("type") != "BPE":
            raise QlonExportError(
                f"tokenizer model type {model.get('type')!r} != BPE")
        self.byte_fallback = bool(model.get("byte_fallback", False))
        self.unk_token = model.get("unk_token")
        self.vocab = {str(k): int(v) for k, v in model["vocab"].items()}
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        self.added = {}
        for at in spec.get("added_tokens", []):
            self.added[at["content"]] = int(at["id"])
            self.id_to_token.setdefault(int(at["id"]), at["content"])
        if len(self.id_to_token) != len(set(self.id_to_token)):
            raise QlonExportError("tokenizer id collision")
        self.vocab_size = (max(self.id_to_token) + 1) if self.id_to_token else 0
        if self.vocab_size != len(self.id_to_token):
            raise QlonExportError(
                f"tokenizer vocab not contiguous: size {self.vocab_size} "
                f"vs {len(self.id_to_token)} ids")
        self.merges = {}
        for rank, merge in enumerate(model.get("merges", [])):
            pair = tuple(merge.split(" ")) if isinstance(merge, str) \
                else tuple(merge)
            if len(pair) != 2:
                raise QlonExportError(f"bad BPE merge entry: {merge!r}")
            self.merges[pair] = rank
        self._check_pipeline(spec.get("normalizer"), "normalizer")
        self._check_pipeline(spec.get("pre_tokenizer"), "pre_tokenizer")
        self._specials = sorted(self.added, key=len, reverse=True)

    @staticmethod
    def _check_pipeline(node, kind):
        if node is None:
            if kind == "pre_tokenizer":
                raise QlonExportError("tokenizer has no pre_tokenizer; "
                                      "refusing to guess splitting")
            return
        t = node.get("type")
        if t == "Sequence":
            for sub in node.get("pretokenizers") or node.get("normalizers") or []:
                QlonTokenizer._check_pipeline(sub, kind)
            return
        allowed = {"ByteLevel"} if kind == "pre_tokenizer" else set()
        if t not in allowed:
            raise QlonExportError(
                f"unsupported tokenizer {kind} type {t!r}; minimal BPE "
                "reader covers ByteLevel only -- install `tokenizers` "
                "or extend deliberately, not silently")

    def _bpe(self, word):
        symbols = list(word)
        while len(symbols) > 1:
            pairs = [(self.merges.get((symbols[i], symbols[i + 1]), math.inf), i)
                     for i in range(len(symbols) - 1)]
            rank, i = min(pairs)
            if rank == math.inf:
                break
            symbols[i:i + 2] = [symbols[i] + symbols[i + 1]]
        return symbols

    def _encode_chunk(self, text):
        ids = []
        for piece in _GPT2_PAT.findall(text):
            encoded = "".join(_BYTE_ENC[b] for b in piece.encode("utf-8"))
            for sym in self._bpe(encoded):
                if sym in self.vocab:
                    ids.append(self.vocab[sym])
                elif self.byte_fallback:
                    for ch in sym:
                        tok = f"<0x{_BYTE_DEC[ch]:02X}>"
                        if tok not in self.vocab:
                            raise QlonExportError(
                                f"byte_fallback declared but {tok} not in vocab")
                        ids.append(self.vocab[tok])
                elif self.unk_token and self.unk_token in self.vocab:
                    ids.append(self.vocab[self.unk_token])
                else:
                    raise QlonExportError(
                        f"BPE symbol {sym!r} not in vocab and no "
                        "byte_fallback/unk declared")
        return ids

    def encode(self, text):
        ids, rest = [], text
        while rest:
            hit = next((s for s in self._specials if rest.startswith(s)), None)
            if hit:
                ids.append(self.added[hit])
                rest = rest[len(hit):]
                continue
            nxt = min([rest.find(s, 1) for s in self._specials
                       if rest.find(s, 1) > 0] or [len(rest)])
            ids.extend(self._encode_chunk(rest[:nxt]))
            rest = rest[nxt:]
        return ids

    def decode(self, ids):
        out, buf = [], bytearray()

        def flush():
            if buf:
                out.append(bytes(buf).decode("utf-8", errors="strict"))
                buf.clear()
        for i in ids:
            tok = self.id_to_token.get(int(i))
            if tok is None:
                raise QlonExportError(f"token id {i} outside vocab")
            if tok in self.added and self.added[tok] == int(i):
                flush()
                out.append(tok)
            elif re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", tok):
                buf.append(int(tok[3:5], 16))
            else:
                for ch in tok:
                    if ch not in _BYTE_DEC:
                        raise QlonExportError(
                            f"token {tok!r} not in ByteLevel alphabet")
                    buf.append(_BYTE_DEC[ch])
        flush()
        return "".join(out)


def load_tokenizer(path, expected_vocab=None, allow_tiny=False):
    """Load + vocab gate. expected_vocab defaults to shipped 200005
    unless allow_tiny. Returns QlonTokenizer (or tokenizers-lib wrapper
    is intentionally not used: one code path, tested)."""
    tok = QlonTokenizer(path)
    want = expected_vocab
    if want is None and not allow_tiny:
        want = SHIPPED_VOCAB
    if want is not None and tok.vocab_size != int(want):
        raise QlonExportError(
            f"tokenizer vocab {tok.vocab_size} != expected {want} "
            "(allow_tiny only for labelled fixtures)")
    return tok


def tokenizer_roundtrip(tok, texts):
    rows = []
    for text in texts:
        ids = tok.encode(text)
        back = tok.decode(ids)
        rows.append({"text": text, "ids": ids, "decoded": back,
                     "ok": back == text})
    return {"vocab_size": tok.vocab_size,
            "byte_fallback_declared": tok.byte_fallback,
            "all_ok": all(r["ok"] for r in rows), "rows": rows}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="checkpoint dir -> .qlon v2")
    ap.add_argument("ckpt_dir")
    ap.add_argument("out")
    ap.add_argument("--allow-tiny", action="store_true",
                    help="labelled tiny/synthetic fixture only")
    ap.add_argument("--gamma-mode", default="per_row",
                    choices=("per_row", "per_tensor"))
    ap.add_argument("--extra-drop", action="append", default=[],
                    help="regex for caller-declared drop (repeatable)")
    args = ap.parse_args(argv)
    manifest, mapped, cfg = export_checkpoint_dir(
        args.ckpt_dir, args.out, allow_tiny=args.allow_tiny,
        extra_drops=tuple(args.extra_drop), gamma_mode=args.gamma_mode)
    rep = parity_report(mapped, args.out, gamma_mode=args.gamma_mode)
    print(json.dumps({"qlon": args.out, "sha256": manifest["qlon_sha256"],
                      "tensors": len(manifest["tensors"]),
                      "drops": len(manifest["declared_drops"]),
                      "parity_per_class": rep["per_class"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
