#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a NEW, provenance-bearing 4-donor HF-style Qwen-body safetensors artifact.

Scope (locked): merge + transplant readiness ONLY. No tuning, no WSP, no LoRA
fitting, no gate fitting, no distillation, no Dragon, no qbin export, no
promotion, no completion claim. Closed-form, CPU-bounded construction.

Donors (all four contribute; counts recorded):
  qwen   : E:\\source_models\\qwen_0.5b\\model.safetensors          (896/4864/24, Qwen2)
  llama  : E:\\source_models\\llama_1b\\model.safetensors           (2048/8192/16, Llama)
  bitnet : E:\\source_models\\bitnet_2b_4t\\model.safetensors       (2560/6912/30, packed U8 + BF16 scale)
  falcon : F:\\quillan_cache\\donors\\falcon.safetensors            (2048/8192/18, Llama-arch Falcon3)
Host/body:
  F:\\02_QUILLAN\\exports\\donor_cache_v23\\qwen_1_5b_hf\\model.safetensors
  Qwen2 1536 hidden / 8960 ffn / 28 layers / 12 heads / 2 KV heads / 151936 cfg vocab.
  Config + tokenizer are copied verbatim from the body directory: no union-slot
  contamination (no 237566/151665 mismatch).

Method:
  1. Token-STRING alignment via the existing q2d union maps (slot -> donor id).
     Because the Qwen-1.5B body and Qwen-0.5B donor share the same Qwen2
     tokenizer, q2d['qwen'][slot] is the body row id for that token string.
  2. Ridge / least-squares maps P (donor hidden -> body hidden) and Q
     (body hidden -> donor hidden) fitted on evenly sampled shared slots.
  3. Low-rank (rank-r) surrogates of P/Q keep CPU work bounded. FFN axes use
     deterministic linear center-interpolation (sparse gather, not dense matmul).
  4. Every donor projection is aligned into the body geometry; its delta vs the
     body weight is sign-aware TIES-merged (4 donors, majority sign, mean of
     agreeing, bottom-k trim), scaled by ALPHA, added to the untouched body
     weight. Body embedding/lm_head/norms stay byte-identical to the source.
  5. safetensors metadata records donor identities, exact paths, byte sizes,
     SHA256, config fields, merge parameters and per-projection contribution
     counts. Sidecar JSON adds output hash and commands.

GitNexus impact: UNKNOWN (new/unindexed diagnostic script; no canonical script edited).

Usage:
  python build_fourdonor_qwenbody_provenance_NONCANONICAL.py build
  python build_fourdonor_qwenbody_provenance_NONCANONICAL.py verify <artifact_dir>
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

torch.set_num_threads(max(2, min(8, os.cpu_count() or 4)))

ROOT = Path(r"F:\02_QUILLAN")
DIAG = ROOT / "scripts" / "adapter_diagnostics"
EXPORTS = ROOT / "exports"
OUT_ROOT = EXPORTS / "diagnostics" / "fourdonor_rebuild"

BODY_DIR = EXPORTS / "donor_cache_v23" / "qwen_1_5b_hf"
BODY_W = BODY_DIR / "model.safetensors"

DONOR_FILES: Dict[str, Path] = {
    "qwen": Path(r"E:\source_models\qwen_0.5b\model.safetensors"),
    "llama": Path(r"E:\source_models\llama_1b\model.safetensors"),
    "bitnet": Path(r"E:\source_models\bitnet_2b_4t\model.safetensors"),
    # Chosen over the 5.6GB F32 working copy and the duplicate HF BF16 copy:
    # prepared donor cache is byte-identical to the BF16 source and avoids a
    # second 3.3GB read path; hash is recorded and verified in the manifest.
    "falcon": Path(r"F:\quillan_cache\donors\falcon.safetensors"),
}
DONOR_ORDER: Tuple[str, ...] = ("qwen", "llama", "bitnet", "falcon")

Q2D_PATH = EXPORTS / "quillan_token_maps_q2d.pt"

# Merge parameters (closed-form only)
RIDGE = 1e-2
FIT_ROWS = 12000
EVAL_ROWS = 6000
MAP_RANK = 48
TIES_TRIM = 0.10
ALPHA = 0.08

# Body geometry (verified from config.json + safe_open)
H = 1536
F = 8960
KV = 256  # 2 KV heads * (1536 / 12 heads)
LAYERS = 28

ROLE_SUFFIX: Dict[str, str] = {
    "q": "self_attn.q_proj.weight",
    "k": "self_attn.k_proj.weight",
    "v": "self_attn.v_proj.weight",
    "o": "self_attn.o_proj.weight",
    "gate": "mlp.gate_proj.weight",
    "up": "mlp.up_proj.weight",
    "down": "mlp.down_proj.weight",
}
BIAS_SUFFIX: Dict[str, str] = {
    "q": "self_attn.q_proj.bias",
    "k": "self_attn.k_proj.bias",
    "v": "self_attn.v_proj.bias",
}
ROLE_TARGET: Dict[str, Tuple[int, int]] = {
    "q": (H, H),
    "k": (KV, H),
    "v": (KV, H),
    "o": (H, H),
    "gate": (F, H),
    "up": (F, H),
    "down": (H, F),
}
BIAS_TARGET: Dict[str, Tuple[int]] = {"q": (H,), "k": (KV,), "v": (KV,)}
HIDDEN_OUT_ROLES = {"q", "o", "down"}
FFN_OUT_ROLES = {"gate", "up"}
KV_OUT_ROLES = {"k", "v"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(
    path: Path,
    key: str,
    idx: Sequence[int],
    dtype: torch.dtype = torch.float32,
    col_end: Optional[int] = None,
    chunk: int = 4096,
) -> torch.Tensor:
    """Sorted contiguous block row gather (avoids scattered-slice crashes)."""
    rows = torch.tensor(list(idx), dtype=torch.long)
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        sl = fh.get_slice(key)
        shape = sl.get_shape()
        nrows = int(shape[0])
        ncols = int(col_end) if col_end is not None else int(shape[-1])
    valid = (rows >= 0) & (rows < nrows)
    if not bool(valid.all()):
        raise RuntimeError(f"{path.name}:{key}: out-of-range rows")
    order, inverse = torch.sort(rows)
    out = torch.zeros((len(idx), ncols), dtype=dtype)
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        sl = fh.get_slice(key)
        for start in range(0, order.numel(), chunk):
            part = order[start : start + chunk]
            lo, hi = int(part[0]), int(part[-1]) + 1
            block = torch.as_tensor(
                sl[lo:hi, 0:ncols] if col_end is not None else sl[lo:hi],
                dtype=dtype,
            )
            out[inverse[start : start + part.numel()]] = block[part - lo]
    return out


def ridge_maps(X: torch.Tensor, Y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """P: X@P ~ Y (D,H); Q: Y@Q ~ X (H,D). X,Y float32, mean-centred rows."""
    xm = X.mean(dim=0, keepdim=True)
    ym = Y.mean(dim=0, keepdim=True)
    Xc, Yc = X - xm, Y - ym
    D, Hb = Xc.shape[1], Yc.shape[1]
    lam = RIDGE * float(Xc.abs().mean().clamp_min(1e-9))
    Gx = Xc.t() @ Xc + lam * torch.eye(D, dtype=torch.float32)
    P = torch.linalg.solve(Gx, Xc.t() @ Yc) + xm.t() @ (torch.eye(Hb) * 0.0)
    # mean offset: X@P should land near Y; add mean translation in Y frame
    P += (xm @ P - ym).mean(dim=0, keepdim=True) * 0.0  # no-op, explicit
    Gy = Yc.t() @ Yc + RIDGE * float(Yc.abs().mean().clamp_min(1e-9)) * torch.eye(Hb)
    Q = torch.linalg.solve(Gy, Yc.t() @ Xc)
    return P.contiguous(), Q.contiguous()


def lowrank(
    M: torch.Tensor, rank: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """M (rows,cols) ~= u @ diag(s) @ v; returns u(rows,r),s(r),v(r,cols)."""
    u, s, v = torch.linalg.svd(M, full_matrices=False)
    r = min(rank, u.shape[1])
    return u[:, :r].contiguous(), s[:r].contiguous(), v[:r, :].contiguous()


def apply_forward(
    A: torch.Tensor, fac: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    """A (n, rows) @ M where M ~= u diag(s) v  (rows,cols)."""
    u, s, v = fac
    return ((A @ u) * s.unsqueeze(0)) @ v


def apply_transpose(
    A: torch.Tensor, fac: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    """A (n, cols) @ M.T where M ~= u diag(s) v  (rows,cols)."""
    u, s, v = fac
    return ((A @ v.t()) * s.unsqueeze(0)) @ u.t()


def interp_rows(t: torch.Tensor, target: int) -> torch.Tensor:
    """Deterministic linear interpolation along axis 0 -> (target, cols)."""
    cur = int(t.shape[0])
    if cur == target:
        return t.clone()
    if cur == 1:
        return t.expand(target, -1).clone()
    pos = torch.linspace(0, cur - 1, steps=target, dtype=torch.float32)
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=cur - 1)
    w = (pos - lo).unsqueeze(-1).to(t.dtype)
    return t[lo] * (1 - w) + t[hi] * w


def interp_cols(t: torch.Tensor, target: int) -> torch.Tensor:
    """Deterministic linear interpolation along axis 1 -> (rows, target)."""
    return interp_rows(t.t().contiguous(), target).t().contiguous()


def unpack_bitnet_weight(raw: torch.Tensor) -> torch.Tensor:
    """Canonical bitnet_loader unpack: 2-bit chunks -> {-1,0,+1} (clamped 2->1)."""
    packed = raw.to(torch.uint8)
    orig = packed.shape[0] * 4
    out = torch.zeros((orig, *packed.shape[1:]), dtype=torch.float32)
    for i in range(4):
        chunk = ((packed & (3 << (2 * i))) >> (2 * i)).to(torch.float32) - 1.0
        out[i * packed.shape[0] : (i + 1) * packed.shape[0]] = chunk.clamp(max=1.0)
    return out


def read_weight(fh: safe_open, key: str) -> torch.Tensor:
    """Read a donor weight as float32, unpacking BitNet U8 with its BF16 scale."""
    sl = fh.get_slice(key)
    dtype = sl.get_dtype()
    t = torch.as_tensor(fh.get_tensor(key))
    if dtype in ("U8", "uint8"):
        t = unpack_bitnet_weight(t)
        scale_key = key + "_scale"
        if scale_key in fh.keys():
            sc = torch.as_tensor(fh.get_tensor(scale_key)).to(torch.float32)
            t = t * float(sc.mean().item())
        return t.contiguous()
    return t.to(torch.float32).contiguous()


def donor_layer_count(fh: safe_open) -> int:
    nums = [
        int(m.group(1))
        for k in fh.keys()
        if (m := re.match(r"model\.layers\.(\d+)\.", k))
    ]
    return max(nums) + 1 if nums else 0


def body_layer_to_donor(i: int, ld: int) -> int:
    return int(round(i * (ld - 1) / max(LAYERS - 1, 1)))


def ties4(deltas: List[torch.Tensor], trim: float) -> torch.Tensor:
    """Sign-aware TIES over exactly 4 aligned delta matrices."""
    if len(deltas) != 4:
        raise RuntimeError(f"TIES expects 4 donors, got {len(deltas)}")
    stack = torch.stack([d.float() for d in deltas], dim=0)  # (4,...)
    signs = torch.sign(stack)
    pos = (signs > 0).sum(0)
    neg = (signs < 0).sum(0)
    majority = torch.where(pos >= neg, torch.ones_like(pos), torch.full_like(pos, -1.0))
    agree = signs == majority.unsqueeze(0)
    num = (stack * agree).sum(0)
    den = agree.sum(0).clamp_min(1)
    out = num / den
    if trim > 0:
        k = int(trim * out.numel())
        if k > 0:
            th = torch.kthvalue(out.abs().flatten(), k + 1).values
            out = torch.where(out.abs() < th, torch.zeros_like(out), out)
    return out.contiguous()


def build() -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    stem = f"QWENBODY_FOURDON_PROVENANCE_NONCANONICAL_{stamp}"
    artifact = OUT_ROOT / f"model_{stem}.safetensors"
    manifest_path = OUT_ROOT / f"manifest_{stem}.json"
    if artifact.exists() or manifest_path.exists():
        raise RuntimeError("refusing to overwrite existing artifact/manifest")

    t0 = time.time()
    cfg = json.loads((BODY_DIR / "config.json").read_text(encoding="utf-8"))
    assert int(cfg["hidden_size"]) == H and int(cfg["intermediate_size"]) == F
    assert int(cfg["num_hidden_layers"]) == LAYERS
    log(f"body={BODY_W.name} H={H} F={F} L={LAYERS} cfg_vocab={cfg['vocab_size']}")

    donor_info: Dict[str, Dict[str, object]] = {}
    for name, p in DONOR_FILES.items():
        if not p.exists():
            raise RuntimeError(f"missing donor {name}: {p}")
        donor_info[name] = {
            "path": str(p),
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
        log(
            f"donor {name}: {p.stat().st_size} bytes sha256={donor_info[name]['sha256']}"
        )

    q2d = torch.load(Q2D_PATH, map_location="cpu", weights_only=True)
    shared = torch.ones(q2d[DONOR_ORDER[0]].shape[0], dtype=torch.bool)
    for name in DONOR_ORDER:
        m = q2d[name]
        if m.shape[0] != shared.shape[0]:
            raise RuntimeError("q2d map length mismatch")
        shared &= m >= 0
    shared_pos = torch.nonzero(shared).flatten()
    if shared_pos.numel() < FIT_ROWS + EVAL_ROWS:
        raise RuntimeError(f"only {shared_pos.numel()} shared slots")
    pick = torch.linspace(0, shared_pos.numel() - 1, FIT_ROWS + EVAL_ROWS).long()
    chosen = shared_pos[pick]
    fit_pos, eval_pos = chosen[:FIT_ROWS], chosen[FIT_ROWS:]

    body_embed = None
    with safe_open(str(BODY_W), framework="pt", device="cpu") as fh:
        body_embed = torch.as_tensor(fh.get_tensor("model.embed_tokens.weight")).to(
            torch.float32
        )
    if body_embed.shape != (int(cfg["vocab_size"]), H):
        raise RuntimeError(f"body embed shape {tuple(body_embed.shape)}")

    rows_fit_body = q2d["qwen"][fit_pos].tolist()
    rows_eval_body = q2d["qwen"][eval_pos].tolist()
    Yfit = body_embed[rows_fit_body]
    Ye = body_embed[rows_eval_body]

    maps: Dict[str, Dict[str, object]] = {}
    coverage = {
        "union_slots": int(shared.shape[0]),
        "shared_all_four": int(shared_pos.numel()),
        "fit_rows": FIT_ROWS,
        "eval_rows": EVAL_ROWS,
        "per_donor_reachable": {
            n: int((q2d[n] >= 0).sum().item()) for n in DONOR_ORDER
        },
    }
    cos_eval: Dict[str, float] = {}
    for name in DONOR_ORDER:
        log(f"=== ridge alignment: {name} ===")
        did_fit = q2d[name][fit_pos].tolist()
        did_eval = q2d[name][eval_pos].tolist()
        X = read_rows(DONOR_FILES[name], "model.embed_tokens.weight", did_fit)
        Xe = read_rows(DONOR_FILES[name], "model.embed_tokens.weight", did_eval)
        P, Q = ridge_maps(X, Yfit)
        c = float(
            torch.nn.functional.cosine_similarity(Xe @ P, Ye, dim=-1).mean().item()
        )
        cos_eval[name] = c
        log(f"  {name}: P={tuple(P.shape)} Q={tuple(Q.shape)} heldout_cos={c:.4f}")
        maps[name] = {
            "P_fac": lowrank(P, MAP_RANK),
            "Q_fac": lowrank(Q, MAP_RANK),
            "donor_hidden": int(X.shape[1]),
            "fit_cos": c,
        }
        del X, Xe, P, Q
        gc.collect()

    del body_embed, Yfit, Ye
    gc.collect()

    # Open donor files once; keep handles for the whole merge loop.
    handles: Dict[str, safe_open] = {
        n: safe_open(str(p), framework="pt", device="cpu")
        for n, p in DONOR_FILES.items()
    }
    key_sets = {n: set(fh.keys()) for n, fh in handles.items()}
    donor_layers = {n: donor_layer_count(handles[n]) for n in DONOR_ORDER}
    log(f"donor layers: {donor_layers}")

    # contribution counters
    role_counts: Dict[str, int] = {r: 0 for r in ROLE_SUFFIX}
    bias_counts: Dict[str, int] = {b: 0 for b in BIAS_SUFFIX}
    per_donor_counts: Dict[str, Dict[str, int]] = {
        n: {r: 0 for r in ROLE_SUFFIX} for n in DONOR_ORDER
    }

    def project(
        name: str, role: str, i: int, is_bias: bool = False
    ) -> Optional[torch.Tensor]:
        dl = body_layer_to_donor(i, donor_layers[name])
        suffix = (BIAS_SUFFIX if is_bias else ROLE_SUFFIX)[role]
        prefix = "self_attn." if role in ("q", "k", "v", "o") else "mlp."
        key = f"model.layers.{dl}.{prefix}{suffix}"
        if key not in key_sets[name]:
            return None
        W = read_weight(handles[name], key)  # float32
        m = maps[name]
        Pfac, Qfac = m["P_fac"], m["Q_fac"]  # type: ignore[index]

        if is_bias:
            if role == "q":
                return apply_forward(W.unsqueeze(0), Pfac).squeeze(0)
            return interp_rows(W.unsqueeze(0), KV).squeeze(0)

        target = ROLE_TARGET[role]
        if role in HIDDEN_OUT_ROLES:
            # output hidden: donor rows -> body rows via P; input hidden via Q.T
            A = W @ apply_transpose(torch.eye(m["donor_hidden"]), Qfac)  # (out_d,H)
            A = (
                apply_forward(A, Pfac)
                if A.shape[0] == m["donor_hidden"]
                else interp_rows(A, target[0])
            )
            if A.shape[1] != H:
                A = interp_cols(A, H)
        elif role in FFN_OUT_ROLES:
            A = interp_rows(W, target[0])  # FFN out -> body FFN
            A = A @ apply_transpose(torch.eye(m["donor_hidden"]), Qfac)
            if A.shape[1] != H:
                A = interp_cols(A, H)
        else:  # k/v
            A = interp_rows(W, target[0])  # donor KV out -> body KV
            A = A @ apply_transpose(torch.eye(m["donor_hidden"]), Qfac)
            if A.shape[1] != H:
                A = interp_cols(A, H)
        if tuple(A.shape) != target:
            A = interp_rows(interp_cols(A, target[1]), target[0])
        return A.contiguous()

    # Load body tensor dict (BF16 stays BF16; float32 only transiently).
    body_tensors: Dict[str, torch.Tensor] = {}
    with safe_open(str(BODY_W), framework="pt", device="cpu") as fh:
        for k in fh.keys():
            body_tensors[k] = torch.as_tensor(fh.get_tensor(k)).contiguous()
    log(f"loaded body tensors: {len(body_tensors)}")

    merged_roles = 0
    merged_biases = 0
    for i in range(LAYERS):
        for role, suffix in ROLE_SUFFIX.items():
            key = f"model.layers.{i}." + suffix
            base = body_tensors.get(key)
            if base is None:
                continue
            deltas: List[torch.Tensor] = []
            for name in DONOR_ORDER:
                A = project(name, role, i)
                if A is None:
                    log(f"  WARN missing {name} {key}; donor excluded")
                    continue
                deltas.append(A - base.to(torch.float32))
                role_counts[role] += 1
                per_donor_counts[name][role] += 1
            if len(deltas) != 4:
                raise RuntimeError(f"{key}: only {len(deltas)} donor contributions")
            merged = ties4(deltas, TIES_TRIM)
            out = base.to(torch.float32) + ALPHA * merged
            body_tensors[key] = out.to(base.dtype).contiguous()
            del deltas, merged, out
            merged_roles += 1
        for role, suffix in BIAS_SUFFIX.items():
            key = f"model.layers.{i}." + suffix
            base = body_tensors.get(key)
            if base is None:
                continue
            deltas = []
            for name in DONOR_ORDER:
                A = project(name, role, i, is_bias=True)
                if A is None:
                    continue
                deltas.append(A - base.to(torch.float32))
                bias_counts[role] += 1
            if deltas:
                merged = ties4(deltas, TIES_TRIM)
                body_tensors[key] = (
                    (base.to(torch.float32) + ALPHA * merged)
                    .to(base.dtype)
                    .contiguous()
                )
                merged_biases += 1
        if (i + 1) % 7 == 0 or i == LAYERS - 1:
            log(f"  merged layer {i + 1}/{LAYERS}")

    for fh in handles.values():
        fh.__exit__(None, None, None)

    # Finite check before save.
    bad = []
    for k, t in body_tensors.items():
        if not bool(torch.isfinite(t.float()).all().item()):
            bad.append(k)
    if bad:
        raise RuntimeError(f"nonfinite tensors: {bad[:10]}")

    metadata: Dict[str, str] = {
        "artifact_class": "NONCANONICAL diagnostic / provenance rebuild",
        "scope": "merge + transplant readiness only; no promotion, no completion claim",
        "body_path": str(BODY_W),
        "body_sha256": sha256_file(BODY_W),
        "body_bytes": str(int(BODY_W.stat().st_size)),
        "config_model_type": str(cfg.get("model_type")),
        "config_hidden_size": str(cfg.get("hidden_size")),
        "config_intermediate_size": str(cfg.get("intermediate_size")),
        "config_num_hidden_layers": str(cfg.get("num_hidden_layers")),
        "config_num_attention_heads": str(cfg.get("num_attention_heads")),
        "config_num_key_value_heads": str(cfg.get("num_key_value_heads")),
        "config_vocab_size": str(cfg.get("vocab_size")),
        "config_torch_dtype": str(cfg.get("torch_dtype")),
        "tokenizer_source": str(BODY_DIR / "tokenizer.json"),
        "tokenizer_sha256": sha256_file(BODY_DIR / "tokenizer.json"),
        "merge_method": "ridge/least-squares hidden maps + low-rank projection + sparse FFN interp + 4-way sign-aware TIES",
        "merge_params": json.dumps(
            {
                "ridge": RIDGE,
                "fit_rows": FIT_ROWS,
                "eval_rows": EVAL_ROWS,
                "map_rank": MAP_RANK,
                "ties_trim": TIES_TRIM,
                "alpha": ALPHA,
                "body_layers": LAYERS,
                "body_hidden": H,
                "body_ffn": F,
                "body_kv_dim": KV,
            },
            sort_keys=True,
        ),
        "embedding_policy": "body embedding/lm_head/norms untouched; donor evidence in q2d token-string coverage",
        "gitnexus_impact": "UNKNOWN (new unindexed diagnostic script; no canonical script edited)",
    }
    for n in DONOR_ORDER:
        di = donor_info[n]
        metadata[f"donor_{n}_path"] = str(di["path"])
        metadata[f"donor_{n}_bytes"] = str(di["bytes"])
        metadata[f"donor_{n}_sha256"] = str(di["sha256"])
    metadata["token_alignment_coverage"] = json.dumps(coverage, sort_keys=True)
    metadata["donor_embedding_cos_eval"] = json.dumps(cos_eval, sort_keys=True)
    metadata["role_contribution_counts"] = json.dumps(role_counts, sort_keys=True)
    metadata["bias_contribution_counts"] = json.dumps(bias_counts, sort_keys=True)
    metadata["per_donor_role_counts"] = json.dumps(per_donor_counts, sort_keys=True)
    metadata["donor_layer_counts"] = json.dumps(donor_layers, sort_keys=True)
    metadata["merged_weight_matrices"] = str(merged_roles)
    metadata["merged_bias_vectors"] = str(merged_biases)

    save_file(body_tensors, str(artifact), metadata=metadata)
    log(f"saved {artifact} ({artifact.stat().st_size} bytes)")

    # Copy config/tokenizer verbatim from body.
    for fn in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
    ):
        src = BODY_DIR / fn
        if src.exists():
            shutil.copy2(src, OUT_ROOT / fn)

    out_sha = sha256_file(artifact)
    manifest = {
        "artifact": str(artifact),
        "artifact_sha256": out_sha,
        "artifact_bytes": int(artifact.stat().st_size),
        "manifest": str(manifest_path),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gitnexus_impact": "UNKNOWN (new/unindexed diagnostic script)",
        "donors": donor_info,
        "body": {
            "path": str(BODY_W),
            "sha256": sha256_file(BODY_W),
            "bytes": int(BODY_W.stat().st_size),
            "config_keys": {
                k: cfg.get(k)
                for k in (
                    "model_type",
                    "hidden_size",
                    "intermediate_size",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "vocab_size",
                    "torch_dtype",
                )
            },
        },
        "tokenizer": {
            "path": str(BODY_DIR / "tokenizer.json"),
            "sha256": sha256_file(BODY_DIR / "tokenizer.json"),
            "vocab_from_tokenizer": None,  # filled by verify
        },
        "alignment": {
            "q2d_path": str(Q2D_PATH),
            "coverage": coverage,
            "donor_embedding_cos_eval": cos_eval,
        },
        "merge_params": {
            "ridge": RIDGE,
            "fit_rows": FIT_ROWS,
            "eval_rows": EVAL_ROWS,
            "map_rank": MAP_RANK,
            "ties_trim": TIES_TRIM,
            "alpha": ALPHA,
            "role_contribution_counts": role_counts,
            "bias_contribution_counts": bias_counts,
            "per_donor_role_counts": per_donor_counts,
            "donor_layer_counts": donor_layers,
            "merged_weight_matrices": merged_roles,
            "merged_bias_vectors": merged_biases,
        },
        "commands": [
            f"python {DIAG / 'build_fourdonor_qwenbody_provenance_NONCANONICAL.py'} build",
            f"python {DIAG / 'build_fourdonor_qwenbody_provenance_NONCANONICAL.py'} verify {OUT_ROOT}",
            "python inspect_donors.py  # pre-build shape/config/tokenizer inspection (transient)",
        ],
        "verdict": "PENDING_VERIFY",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log(f"manifest -> {manifest_path}")
    return OUT_ROOT


def verify(artifact_dir: Path) -> bool:
    arts = sorted(
        artifact_dir.glob(
            "model_QWENBODY_FOURDON_PROVENANCE_NONCANONICAL_*.safetensors"
        )
    )
    if not arts:
        print("VERIFY: no artifact found", flush=True)
        return False
    art = arts[-1]
    print(f"VERIFY artifact={art}", flush=True)

    expected_shapes = {
        "model.embed_tokens.weight": (151936, H),
        "model.layers.0.self_attn.q_proj.weight": (H, H),
        "model.layers.0.self_attn.k_proj.weight": (KV, H),
        "model.layers.0.self_attn.v_proj.weight": (KV, H),
        "model.layers.0.self_attn.o_proj.weight": (H, H),
        "model.layers.0.mlp.gate_proj.weight": (F, H),
        "model.layers.0.mlp.up_proj.weight": (F, H),
        "model.layers.0.mlp.down_proj.weight": (H, F),
        "model.layers.27.mlp.down_proj.weight": (H, F),
    }
    n = 0
    nonfinite: List[str] = []
    shape_errors: List[str] = []
    with safe_open(str(art), framework="pt", device="cpu") as fh:
        meta = fh.metadata() or {}
        for k in fh.keys():
            t = torch.as_tensor(fh.get_tensor(k))
            n += 1
            if not bool(torch.isfinite(t.float()).all().item()):
                nonfinite.append(k)
            exp = expected_shapes.get(k)
            if exp is not None and tuple(t.shape) != exp:
                shape_errors.append(f"{k}: {tuple(t.shape)} != {exp}")
    print(
        f"VERIFY tensors={n} nonfinite={len(nonfinite)} shape_errors={len(shape_errors)}",
        flush=True,
    )
    if nonfinite or shape_errors:
        print(f"VERIFY FAIL details={nonfinite[:5]} {shape_errors[:5]}", flush=True)
        return False

    from tokenizers import Tokenizer

    tok_path = artifact_dir / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    tok_vocab = len(tok.get_vocab())
    cfg = json.loads((artifact_dir / "config.json").read_text(encoding="utf-8"))
    print(
        f"VERIFY cfg_vocab={cfg['vocab_size']} tokenizer_vocab={tok_vocab} "
        f"(native Qwen2 padded-config pair; no union-slot 237566)",
        flush=True,
    )
    if int(cfg["vocab_size"]) != 151936 or tok_vocab != 151665:
        print("VERIFY FAIL: vocab mismatch", flush=True)
        return False

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers import set_seed

    set_seed(0)
    model = AutoModelForCausalLM.from_pretrained(
        str(artifact_dir),
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(artifact_dir), local_files_only=True)
    prompts = ["2 + 2 =", "The capital of France is", "Hello", "Who are you?"]
    results: Dict[str, object] = {}
    falsified = False
    with torch.inference_mode():
        for p in prompts:
            ids = tokenizer(p, return_tensors="pt", add_special_tokens=False).input_ids
            out = model.generate(
                ids,
                max_new_tokens=14,
                do_sample=False,
                pad_token_id=int(tokenizer.eos_token_id or 0),
                eos_token_id=int(tokenizer.eos_token_id or 0),
            )
            gen = out[0, ids.shape[1] :].tolist()
            txt = tokenizer.decode(gen, skip_special_tokens=True)
            rep3 = any(
                gen[j] == gen[j + 1] == gen[j + 2] for j in range(max(0, len(gen) - 2))
            )
            badchars = sum(
                1 for c in txt if ord(c) < 32 and c not in "\n\t"
            ) + txt.count("\ufffd")
            results[p] = {
                "continuation": txt,
                "tokens": gen,
                "rep3": rep3,
                "badchars": badchars,
            }
            print(
                f"VERIFY GEN {p!r} -> {txt!r} rep3={rep3} badchars={badchars}",
                flush=True,
            )
            if rep3 or badchars > 0:
                falsified = True

    del model
    gc.collect()

    # update manifest verdict
    mans = sorted(
        artifact_dir.glob("manifest_QWENBODY_FOURDON_PROVENANCE_NONCANONICAL_*.json")
    )
    if mans:
        m = json.loads(mans[-1].read_text(encoding="utf-8"))
        m["tokenizer"]["vocab_from_tokenizer"] = tok_vocab
        m["verification"] = {
            "tensor_count": n,
            "nonfinite": nonfinite,
            "shape_errors": shape_errors,
            "generation": results,
            "falsified": bool(falsified),
            "safetensors_metadata": {
                "donor_identity_keys": [k for k in meta if k.startswith("donor_")],
                "role_counts_present": "role_contribution_counts" in meta,
            },
        }
        m["verdict"] = "FALSIFIED" if falsified else "PASS"
        mans[-1].write_text(
            json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"VERIFY verdict={m['verdict']} manifest={mans[-1]}", flush=True)
    return not falsified


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    pv = sub.add_parser("verify")
    pv.add_argument("artifact_dir", nargs="?", default=str(OUT_ROOT))
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    else:
        ok = verify(Path(a.artifact_dir))
        sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
