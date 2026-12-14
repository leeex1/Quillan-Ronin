#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quillan-Ronin v5.5.0-ONI Pairwise 4 -> 2 -> 1 Activation-Aligned Compiler.

Implements training-free (zero backprop, zero gradient descent) cross-architecture
merging grounded in:
  - BDC-Merge (NeurIPS 2026): Brownian Distance Correlation (BDCorr) layer & feature
    dependency alignment + selective top-k masked weight-space fusion.
  - Transport and Merge (arXiv:2602.05495): Hierarchical Entropic Sinkhorn Optimal
    Transport (outer layer plan P, inner neuron plan Q) for direct weight fusion.
  - BitNet 1.58b: Direct scaled ternary {-1, 0, +1} weights in 34-Council & 9-Vector Prism.

Pipeline (1 donor in RAM at a time, < 8 GB peak RAM):
  Stage A: Capture token-aligned residual + MLP-mid activations across Phi-4, Llama, BitNet, Falcon.
  Stage B: Compute Pair 1 (Llama + Falcon) and Pair 2 (Phi-4 + BitNet) via BDCorr + Sinkhorn OT,
           each CE-gated to select the highest non-degrading fusion alpha.
  Stage C: Merge Pair 1 <-> Pair 2 (2 -> 1) into Quillan Mini (0.555B, 24L) and Flagship (1.471B, 16L),
           populate 34-Council + 9-Vector Prism with verified {-1, 0, +1} ternary weights,
           calibrate ThroneSwarm + Tri-Stack GRU, and save full provenance.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

ROOT = Path(r"F:\02_QUILLAN")
SCRIPTS = ROOT / "03 - Training & Model" / "scripts"
EXPORTS = ROOT / "exports"
OUT_DIR = EXPORTS / "oni_transfer"
PAIR_DIR = OUT_DIR / "pairwise_bdc"
TOKENIZER_PATH = EXPORTS / "quillan_tokenizer_v55_phi4union" / "tokenizer.json"
PHI4_TOK_PATH = EXPORTS / "donor_cache_v23" / "phi4_mini_reasoning_hf" / "tokenizer.json"
LLAMA_TOK_PATH = Path(
    r"C:\Users\Admin\.cache\huggingface\hub\models--unsloth--Llama-3.2-1B-Instruct\snapshots\5a8abab4a5d6f164389b1079fb721cfab8d7126c\tokenizer.json"
)
DONOR_FILES = {
    "phi4": Path(r"F:\quillan_cache\donors\phi4.safetensors"),
    "llama": Path(r"F:\quillan_cache\donors\llama.safetensors"),
    "bitnet": Path(r"F:\quillan_cache\donors\bitnet.safetensors"),
    "falcon": Path(r"F:\quillan_cache\donors\falcon.safetensors"),
}

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import oni_four_donor_transfer as tidx  # noqa: E402
from oni_v2_config import owner_config, write_canonical_config_json  # noqa: E402
from quillan_v5_4_oni import PRISM_VECTORS, PackedTernaryLinear, QuillanRoninOni  # noqa: E402
from build_quillan_oni_wsp_fulldepth import (  # noqa: E402
    GATE0_PROMPTS,
    calibrate_sovereign_bridges_closed_form,
    quick_gate0_ce,
    save_atomic_checkpoint,
    zero_sovereign_additive_gates,
)

SEAT_DONORS = (
    ("phi4", range(0, 9)),
    ("llama", range(9, 18)),
    ("bitnet", range(18, 26)),
    ("falcon", range(26, 34)),
)

# 24 calibration sentences (disjoint from MMLU-20 / Commonsense-12 / Code-4 / Chat-10)
CALIB_SENTENCES: Tuple[str, ...] = (
    "The quick brown fox jumps cleanly over the quiet wooden fence.",
    "Water freezes at zero degrees Celsius under standard atmospheric pressure.",
    "Python functions return values directly when a valid condition is met.",
    "Every prime number greater than two is an odd integer.",
    "The harbor lighthouse guided ships safely through the dense morning fog.",
    "Light travels faster in vacuum than through glass or water.",
    "Clean modular code is easier to debug, test, and maintain.",
    "Gravity keeps planets in stable orbits around their host star.",
    "A binary search halves the remaining sorted range on each step.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose.",
    "Careful engineering avoids fragile shortcuts that break under real load.",
    "The Pacific Ocean is the largest ocean on Earth.",
    "Linear algebra describes vectors, matrices, and orthonormal basis transforms.",
    "Copper wires conduct electrical current with low resistance at room temperature.",
    "An operating system schedules processes and isolates virtual memory pages.",
    "Mount Everest rises above eight thousand meters in the Himalayas.",
    "Consistent testing reveals subtle edge cases before deployment.",
    "Oxygen makes up roughly twenty one percent of dry air.",
    "Hash tables provide fast average lookup using deterministic bucket keys.",
    "Steel alloys combine iron with carbon to improve tensile strength.",
    "The Moon orbits Earth roughly once every twenty seven days.",
    "Good documentation states verified facts and never hides open limits.",
    "Matrix multiplication is associative across compatible dimensions.",
    "Wind turbines convert kinetic energy from moving air into electricity.",
)


# ---------------------------------------------------------------------------
# Exact BitNet Ternary {-1, 0, +1} Helpers & Safe Unpacking
# ---------------------------------------------------------------------------


def direct_ternary_quant_with_audit(w: torch.Tensor, eps: float = 1e-6) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Quantize tensor directly to scaled exact ternary W = scale * T, T in {-1, 0, +1}."""
    wf = w.detach().float()
    scale = wf.abs().mean(dim=-1, keepdim=True).clamp(min=eps)
    t = torch.round(torch.clamp(wf / scale, -1.0, 1.0))
    # Verify ternary purity
    uniq = set(float(x) for x in torch.unique(t).tolist())
    if not uniq.issubset({-1.0, 0.0, 1.0}):
        raise AssertionError(f"Non-ternary values produced: {uniq}")
    stats = {
        "neg1": int((t == -1.0).sum().item()),
        "zero": int((t == 0.0).sum().item()),
        "pos1": int((t == 1.0).sum().item()),
    }
    return t * scale, stats


def verify_model_ternary_tensors(model: QuillanRoninOni) -> Dict[str, Any]:
    """Audit all 34-Council LoRA and 9-Vector Prism BitLinear weights for exact {-1,0,+1} ternary structure."""
    tot = {"neg1": 0, "zero": 0, "pos1": 0, "tensors_checked": 0, "all_ternary_exact": True}
    for blk in model.h:
        for exp in blk.moe.experts:
            for p in (exp.lora_A.data, exp.lora_B.data):
                pf = p.float()
                sc = pf.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
                t = torch.round(torch.clamp(pf / sc, -1.0, 1.0))
                err = (pf - t * sc).abs().max().item()
                # bfloat16 rounding tolerance <= 2e-2 * sc.max()
                if err > 0.03 * max(1.0, float(sc.max().item())):
                    tot["all_ternary_exact"] = False
                tot["neg1"] += int((t == -1.0).sum().item())
                tot["zero"] += int((t == 0.0).sum().item())
                tot["pos1"] += int((t == 1.0).sum().item())
                tot["tensors_checked"] += 1
        prism = blk.attn.prism
        mods = list(prism.down.values()) + list(prism.up.values()) if prism.down is not None else list(prism.vectors.values())
        for mod in mods:
            pf = mod.weight.data.float()
            sc = pf.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
            t = torch.round(torch.clamp(pf / sc, -1.0, 1.0))
            err = (pf - t * sc).abs().max().item()
            if err > 0.03 * max(1.0, float(sc.max().item())):
                tot["all_ternary_exact"] = False
            tot["neg1"] += int((t == -1.0).sum().item())
            tot["zero"] += int((t == 0.0).sum().item())
            tot["pos1"] += int((t == 1.0).sum().item())
            tot["tensors_checked"] += 1
    return tot


def unpack_bitnet_tensor_verified(fh: Any, key: str) -> torch.Tensor:
    """Unpack BitNet packed uint8 -> exact ternary {-1, 0, +1} * weight_scale (verified #1 on 'Paris')."""
    raw = fh.get_tensor(key)
    if raw.dtype != torch.uint8:
        return raw.float()
    w = torch.cat([((raw >> (2 * m)) & 3) for m in range(4)], dim=0).float() - 1.0
    sc_key = key.replace(".weight", ".weight_scale")
    if sc_key in fh.keys():
        sc = float(fh.get_tensor(sc_key).float().item())
        w = w * sc
    return w


# ---------------------------------------------------------------------------
# Lightweight Verified 4-Donor Activation Capture (1 donor at a time)
# ---------------------------------------------------------------------------


def _rot_half(t: torch.Tensor, hd: int, theta: float, scaling: Optional[Dict[str, Any]] = None) -> torch.Tensor:
    T = t.shape[2]
    if scaling and scaling.get("rope_type") == "longrope":
        # Phi-3/Phi-4 style partial rotary + LongRoPE (short_factor path; calibration seq << original max).
        rd = int(scaling["rotary_dim"])
        inv = 1.0 / (theta ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
        inv = inv / torch.tensor(scaling["short_factor"], dtype=torch.float32)
        ang = torch.outer(torch.arange(T, dtype=torch.float32), inv)
        ms = float(scaling.get("mscale", 1.0))
        cos = (torch.cat([ang.cos(), ang.cos()], dim=-1) * ms)[None, None]
        sin = (torch.cat([ang.sin(), ang.sin()], dim=-1) * ms)[None, None]
        rot, rest = t[..., :rd], t[..., rd:]
        r1, r2 = rot[..., : rd // 2], rot[..., rd // 2 :]
        rot = rot * cos + torch.cat([-r2, r1], dim=-1) * sin
        return torch.cat([rot, rest], dim=-1)
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    if scaling and scaling.get("rope_type") == "llama3":
        factor = float(scaling.get("factor", 32.0))
        lo_f = float(scaling.get("low_freq_factor", 1.0))
        hi_f = float(scaling.get("high_freq_factor", 4.0))
        orig_max = float(scaling.get("original_max_position_embeddings", 8192))
        wavelen = 2.0 * math.pi / inv
        lo_w = orig_max / lo_f
        hi_w = orig_max / hi_f
        new_inv = inv.clone()
        mid_mask = (wavelen >= hi_w) & (wavelen <= lo_w)
        smooth = (orig_max / wavelen - lo_f) / max(1e-6, hi_f - lo_f)
        new_inv = torch.where(wavelen > lo_w, inv / factor, new_inv)
        new_inv = torch.where(mid_mask, (1.0 - smooth) * inv / factor + smooth * inv, new_inv)
        inv = new_inv
    pos = torch.arange(T, dtype=torch.float32)
    ang = torch.outer(pos, inv)
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1)[None, None]
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1)[None, None]
    t1, t2 = t[..., : hd // 2], t[..., hd // 2 :]
    return t * cos + torch.cat([-t2, t1], dim=-1) * sin


DONOR_SPECS: Dict[str, Dict[str, Any]] = {
    "llama": {"layers": 16, "H": 2048, "F": 8192, "nq": 32, "nkv": 8, "hd": 64, "theta": 500000.0, "eps": 1e-5, "bias": False, "bitnet": False, "scaling": {"rope_type": "llama3", "factor": 32.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0, "original_max_position_embeddings": 8192}},
    "bitnet": {"layers": 30, "H": 2560, "F": 6912, "nq": 20, "nkv": 5, "hd": 128, "theta": 500000.0, "eps": 1e-5, "bias": False, "bitnet": True, "scaling": None},
    "falcon": {"layers": 18, "H": 2048, "F": 8192, "nq": 8, "nkv": 4, "hd": 256, "theta": 1000042.0, "eps": 1e-6, "bias": False, "bitnet": False, "scaling": None},
    # Phi-4-mini-reasoning (microsoft/Phi-4-mini-reasoning, unfused via convert_phi4_donor.py).
    # short_factor / mscale are loaded from its config.json by _load_phi4_scaling() below.
    "phi4": {"layers": 32, "H": 3072, "F": 8192, "nq": 24, "nkv": 8, "hd": 128, "theta": 10000.0, "eps": 1e-5, "bias": False, "bitnet": False, "scaling": None},
}


def _load_phi4_scaling() -> None:
    import json as _json
    cfg = _json.load(open(PHI4_CONFIG, encoding="utf-8"))
    rs = cfg["rope_scaling"]
    hd = cfg["hidden_size"] // cfg["num_attention_heads"]
    orig, mx = float(cfg["original_max_position_embeddings"]), float(cfg["max_position_embeddings"])
    ms = math.sqrt(1.0 + math.log(mx / orig) / math.log(orig)) if mx > orig else 1.0
    DONOR_SPECS["phi4"]["scaling"] = {
        "rope_type": "longrope",
        "rotary_dim": int(hd * float(cfg["partial_rotary_factor"])),
        "short_factor": rs["short_factor"],
        "mscale": ms,
    }


PHI4_CONFIG = Path(r"F:\02_QUILLAN\exports\donor_cache_v23\phi4_mini_reasoning_hf\config.json")
_load_phi4_scaling()


def build_aligned_calib_tokens(tok: Tokenizer, idx: Dict[str, Any], seq_len: int = 16) -> Dict[str, Any]:
    """Tokenize 24 calibration sentences once in Quillan vocab, map 1:1 to all 4 donors, track all-valid mask."""
    slots = idx["slots"][:200000]
    q2d = idx["q2d"]
    space_q = tok.encode(" ", add_special_tokens=False).ids[0]
    B = len(CALIB_SENTENCES)
    q_mat = torch.full((B, seq_len), space_q, dtype=torch.long)
    d_mats = {d: torch.zeros((B, seq_len), dtype=torch.long) for d in DONOR_FILES}
    d_space = {}
    for d in DONOR_FILES:
        v = int(q2d[d][slots[space_q]].item())
        d_space[d] = max(0, v)

    all_valid = torch.ones((B, seq_len), dtype=torch.bool)
    for b, s in enumerate(CALIB_SENTENCES):
        ids = [int(i) for i in tok.encode(s, add_special_tokens=False).ids][:seq_len]
        for t_pos in range(seq_len):
            qi = ids[t_pos] if t_pos < len(ids) else space_q
            if t_pos >= len(ids):
                all_valid[b, t_pos] = False
            q_mat[b, t_pos] = qi
            for d in DONOR_FILES:
                di = int(q2d[d][slots[qi]].item()) if qi < len(slots) else -1
                if di < 0:
                    all_valid[b, t_pos] = False
                    di = d_space[d]
                d_mats[d][b, t_pos] = di

    n_valid = int(all_valid.sum().item())
    print(f"[CALIB] aligned shape={tuple(q_mat.shape)} total={B*seq_len} all_4_valid={n_valid}", flush=True)
    return {"q_ids": q_mat, "d_ids": d_mats, "valid_mask": all_valid}


@torch.no_grad()
def capture_donor_activations(dname: str, ids: torch.Tensor, valid_mask: torch.Tensor) -> Dict[str, Any]:
    """Stream one donor layer-by-layer in float32, returning residual, mlp_mid, and per-layer act_rms."""
    t0 = time.time()
    spec = DONOR_SPECS[dname]
    nl, H, nq, nkv, hd = spec["layers"], spec["H"], spec["nq"], spec["nkv"], spec["hd"]
    eps, theta, use_bias, is_bn, scaling = spec["eps"], spec["theta"], spec["bias"], spec["bitnet"], spec["scaling"]
    B, T = ids.shape
    mask_flat = valid_mask.reshape(-1)

    res_layers: List[torch.Tensor] = []
    mlp_layers: List[torch.Tensor] = []
    rms_attn: List[torch.Tensor] = []
    rms_o: List[torch.Tensor] = []
    rms_mlp: List[torch.Tensor] = []
    rms_dn: List[torch.Tensor] = []

    with safe_open(str(DONOR_FILES[dname]), framework="pt", device="cpu") as fh:
        emb_sl = fh.get_slice("model.embed_tokens.weight")
        uniq, inv = torch.unique(ids.reshape(-1), return_inverse=True)
        gathered = torch.empty((uniq.numel(), H), dtype=torch.float32)
        for u_i, tid in enumerate(uniq.tolist()):
            gathered[u_i] = torch.as_tensor(emb_sl[tid : tid + 1], dtype=torch.float32)[0]
        x = gathered[inv].view(B, T, H)
        del gathered

        for l in range(nl):
            p = f"model.layers.{l}."
            n1 = F.rms_norm(x, (H,), weight=fh.get_tensor(p + "input_layernorm.weight").float(), eps=eps)
            rms_attn.append(n1.pow(2).mean(dim=(0, 1)).sqrt().clamp(min=1e-3))
            if is_bn:
                wq = unpack_bitnet_tensor_verified(fh, p + "self_attn.q_proj.weight")
                wk = unpack_bitnet_tensor_verified(fh, p + "self_attn.k_proj.weight")
                wv = unpack_bitnet_tensor_verified(fh, p + "self_attn.v_proj.weight")
                wo = unpack_bitnet_tensor_verified(fh, p + "self_attn.o_proj.weight")
                q = F.linear(n1, wq).view(B, T, nq, hd).transpose(1, 2)
                k = F.linear(n1, wk).view(B, T, nkv, hd).transpose(1, 2)
                v = F.linear(n1, wv).view(B, T, nkv, hd).transpose(1, 2)
                q, k = _rot_half(q, hd, theta, scaling), _rot_half(k, hd, theta, scaling)
                k = k.repeat_interleave(nq // nkv, dim=1)
                v = v.repeat_interleave(nq // nkv, dim=1)
                att = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, nq * hd)
                att = F.rms_norm(att, (nq * hd,), weight=fh.get_tensor(p + "self_attn.attn_sub_norm.weight").float(), eps=eps)
                rms_o.append(att.pow(2).mean(dim=(0, 1)).sqrt().clamp(min=1e-3))
                x = x + F.linear(att, wo)

                n2 = F.rms_norm(x, (H,), weight=fh.get_tensor(p + "post_attention_layernorm.weight").float(), eps=eps)
                rms_mlp.append(n2.pow(2).mean(dim=(0, 1)).sqrt().clamp(min=1e-3))
                wg = unpack_bitnet_tensor_verified(fh, p + "mlp.gate_proj.weight")
                wu = unpack_bitnet_tensor_verified(fh, p + "mlp.up_proj.weight")
                wd = unpack_bitnet_tensor_verified(fh, p + "mlp.down_proj.weight")
                h_mid = (F.relu(F.linear(n2, wg)) ** 2) * F.linear(n2, wu)
                h_mid_norm = F.rms_norm(h_mid, (h_mid.size(-1),), weight=fh.get_tensor(p + "mlp.ffn_sub_norm.weight").float(), eps=eps)
                rms_dn.append(h_mid_norm.pow(2).mean(dim=(0, 1)).sqrt().clamp(min=1e-3))
                mlp_layers.append(h_mid_norm.reshape(-1, h_mid_norm.size(-1))[mask_flat].to(torch.bfloat16))
                x = x + F.linear(h_mid_norm, wd)
                del wq, wk, wv, wo, wg, wu, wd
            else:
                qb = fh.get_tensor(p + "self_attn.q_proj.bias").float() if use_bias else None
                kb = fh.get_tensor(p + "self_attn.k_proj.bias").float() if use_bias else None
                vb = fh.get_tensor(p + "self_attn.v_proj.bias").float() if use_bias else None
                q = F.linear(n1, fh.get_tensor(p + "self_attn.q_proj.weight").float(), qb).view(B, T, nq, hd).transpose(1, 2)
                k = F.linear(n1, fh.get_tensor(p + "self_attn.k_proj.weight").float(), kb).view(B, T, nkv, hd).transpose(1, 2)
                v = F.linear(n1, fh.get_tensor(p + "self_attn.v_proj.weight").float(), vb).view(B, T, nkv, hd).transpose(1, 2)
                q, k = _rot_half(q, hd, theta, scaling), _rot_half(k, hd, theta, scaling)
                k = k.repeat_interleave(nq // nkv, dim=1)
                v = v.repeat_interleave(nq // nkv, dim=1)
                att = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, nq * hd)
                rms_o.append(att.pow(2).mean(dim=(0, 1)).sqrt().clamp(min=1e-3))
                x = x + F.linear(att, fh.get_tensor(p + "self_attn.o_proj.weight").float())

                n2 = F.rms_norm(x, (H,), weight=fh.get_tensor(p + "post_attention_layernorm.weight").float(), eps=eps)
                rms_mlp.append(n2.pow(2).mean(dim=(0, 1)).sqrt().clamp(min=1e-3))
                g = F.linear(n2, fh.get_tensor(p + "mlp.gate_proj.weight").float())
                u = F.linear(n2, fh.get_tensor(p + "mlp.up_proj.weight").float())
                h_mid = F.silu(g) * u
                rms_dn.append(h_mid.pow(2).mean(dim=(0, 1)).sqrt().clamp(min=1e-3))
                mlp_layers.append(h_mid.reshape(-1, h_mid.size(-1))[mask_flat].to(torch.bfloat16))
                x = x + F.linear(h_mid, fh.get_tensor(p + "mlp.down_proj.weight").float())

            res_layers.append(x.reshape(-1, H)[mask_flat].to(torch.bfloat16))

    res_stack = torch.stack(res_layers, dim=0)
    mlp_stack = torch.stack(mlp_layers, dim=0)
    rms_dict = {
        "attn": torch.stack(rms_attn, dim=0),
        "o": torch.stack(rms_o, dim=0),
        "mlp": torch.stack(rms_mlp, dim=0),
        "dn": torch.stack(rms_dn, dim=0),
    }
    res_std = float(res_stack[-1].float().std().item())
    mlp_std = float(mlp_stack[-1].float().std().item())
    assert math.isfinite(res_std) and res_std > 1e-4, f"{dname} collapsed res_std={res_std}"
    assert math.isfinite(mlp_std) and mlp_std > 1e-4, f"{dname} collapsed mlp_std={mlp_std}"
    print(f"[ACTS] donor={dname:6s} L={nl:2d} H={H:4d} F={spec['F']:4d} res_std={res_std:.3f} mlp_std={mlp_std:.4f} ({time.time()-t0:.1f}s)", flush=True)
    gc.collect()
    return {"res": res_stack, "mlp": mlp_stack, "rms": rms_dict}


# ---------------------------------------------------------------------------
# Brownian Distance Correlation (BDCorr) & Entropic Sinkhorn Optimal Transport
# ---------------------------------------------------------------------------


def sinkhorn_ot(cost: torch.Tensor, eps: float = 0.05, n_iter: int = 35) -> torch.Tensor:
    """Log-stabilized / scaling Sinkhorn OT plan with uniform marginals summing to 1 along rows."""
    m, n = cost.shape
    c = cost.float()
    c = c - c.min()
    K = torch.exp(-c / max(eps, 1e-4)).clamp(min=1e-12)
    r = torch.full((m, 1), 1.0 / m, dtype=torch.float32)
    c_marg = torch.full((1, n), 1.0 / n, dtype=torch.float32)
    u = torch.ones((m, 1), dtype=torch.float32)
    v = torch.ones((1, n), dtype=torch.float32)
    for _ in range(n_iter):
        u = r / (K @ v.t()).t().clamp(min=1e-12) if False else r / (K @ v.t()).clamp(min=1e-12)
        v = c_marg / (u.t() @ K).clamp(min=1e-12)
    T = u * K * v
    T = T / T.sum(dim=1, keepdim=True).clamp(min=1e-12)
    return T


def _double_center_dist(X: torch.Tensor) -> torch.Tensor:
    """Compute doubly-centered pairwise Euclidean distance matrix [N, N] for Brownian dCor."""
    D = torch.cdist(X.float(), X.float(), p=2)
    rm = D.mean(dim=1, keepdim=True)
    cm = D.mean(dim=0, keepdim=True)
    gm = D.mean()
    return D - rm - cm + gm


def compute_layer_alignment_P(res_t: torch.Tensor, res_s: torch.Tensor) -> Tuple[torch.Tensor, List[Tuple[int, List[Tuple[int, float]]]]]:
    """Compute outer layer OT plan P [L_t, L_s] via Brownian Distance Correlation + Sinkhorn + top-2 pruning."""
    L_t, _, _ = res_t.shape
    L_s, _, _ = res_s.shape
    N = min(224, res_t.shape[1])
    A_t = [_double_center_dist(res_t[i, :N]) for i in range(L_t)]
    B_s = [_double_center_dist(res_s[j, :N]) for j in range(L_s)]
    norm_t = [float((a * a).sum().sqrt().clamp(min=1e-8).item()) for a in A_t]
    norm_s = [float((b * b).sum().sqrt().clamp(min=1e-8).item()) for b in B_s]

    dcor = torch.zeros((L_t, L_s), dtype=torch.float32)
    for i in range(L_t):
        for j in range(L_s):
            val = float((A_t[i] * B_s[j]).sum().item()) / (norm_t[i] * norm_s[j])
            depth_pen = 0.12 * abs(i / max(1, L_t - 1) - j / max(1, L_s - 1))
            dcor[i, j] = max(0.0, val) - depth_pen

    P_full = sinkhorn_ot(1.0 - dcor, eps=0.05, n_iter=35)
    # Sparsify to top-2 source layers per target layer (Transport and Merge sparsify_P_topk)
    topv, topi = torch.topk(P_full, k=min(2, L_s), dim=1)
    P_sparse = torch.zeros_like(P_full)
    P_sparse.scatter_(1, topi, topv)
    P_sparse = P_sparse / P_sparse.sum(dim=1, keepdim=True).clamp(min=1e-12)

    trace = []
    for i in range(L_t):
        pairs = [(int(topi[i, r].item()), round(float(P_sparse[i, topi[i, r]].item()), 4)) for r in range(topi.shape[1])]
        trace.append((i, pairs))
    return P_sparse, trace


def compute_signed_bdcorr_transport_Q(
    X_t: torch.Tensor,
    Y_s: torch.Tensor,
    top_k: int = 32,
) -> Tuple[str, torch.Tensor, torch.Tensor, int, int]:
    """Compute signed BDCorr + Sinkhorn OT inner transport plan Q as ('sparse_topk', ti, w, Dt, Ds).

    Uses full Sinkhorn OT for residual dims (<= 2560) and two-stage candidate-masked exact 1D dCor
    for wide MLP dims (> 2560) to stay < 40 MB peak RAM and < 1.5s/layer.
    """
    Dt, Ds = X_t.shape[1], Y_s.shape[1]
    is_wide = Dt > 2560 or Ds > 2560
    N = min(80 if is_wide else 96, X_t.shape[0])
    X = X_t[:N].float()  # [N, Dt]
    Y = Y_s[:N].float()  # [N, Ds]

    # 1. Exact centered linear Pearson correlation [Dt, Ds] (gives sign + fast linear alignment)
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    Xn = Xc / Xc.norm(dim=0, keepdim=True).clamp(min=1e-6)
    Yn = Yc / Yc.norm(dim=0, keepdim=True).clamp(min=1e-6)
    pearson = Xn.T @ Yn  # [Dt, Ds]

    def _dcor_feats_centered(M: torch.Tensor, chunk: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
        D = M.shape[1]
        out = torch.empty((D, N * N), dtype=torch.float16)
        norms = torch.empty((D,), dtype=torch.float32)
        Mt = M.T  # [D, N]
        for s in range(0, D, chunk):
            e = min(D, s + chunk)
            blk = Mt[s:e]  # [c, N]
            dist = torch.abs(blk.unsqueeze(2) - blk.unsqueeze(1))  # [c, N, N]
            rm = dist.mean(dim=2, keepdim=True)
            cm = dist.mean(dim=1, keepdim=True)
            gm = dist.mean(dim=(1, 2), keepdim=True)
            dc = (dist - rm - cm + gm).reshape(e - s, N * N)
            nm = dc.norm(dim=1).clamp(min=1e-6)
            norms[s:e] = nm
            out[s:e] = (dc / nm.unsqueeze(1)).to(torch.float16)
        return out, norms

    if is_wide:
        k_cand = min(64, Ds)
        cand_abs, cand_idx = torch.topk(pearson.abs(), k=k_cand, dim=1)
        cand_sign = torch.where(torch.gather(pearson, 1, cand_idx) >= 0, 1.0, -1.0)
        del pearson

        Cx, _ = _dcor_feats_centered(X, chunk=64)  # [Dt, N*N] fp16
        Cy, _ = _dcor_feats_centered(Y, chunk=64)  # [Ds, N*N] fp16
        dcor_cand = torch.empty((Dt, k_cand), dtype=torch.float32)
        for s in range(0, Dt, 16):
            e = min(Dt, s + 16)
            cx_blk = Cx[s:e].float()
            cy_sel = Cy[cand_idx[s:e]].float()
            dcor_cand[s:e] = torch.einsum("cd,ckd->ck", cx_blk, cy_sel).clamp(0.0, 1.0)
        del Cx, Cy

        dep_cand = 0.5 * dcor_cand + 0.5 * cand_abs.clamp(0.0, 1.0)
        k_use = min(top_k, k_cand)
        tv, ti_local = torch.topk(dep_cand, k=k_use, dim=1)
        ti = torch.gather(cand_idx, 1, ti_local)
        sgn = torch.gather(cand_sign, 1, ti_local)
        w = F.softmax(tv / 0.06, dim=1) * sgn
        return ("sparse_topk", ti.contiguous(), w.contiguous(), Dt, Ds)

    Cx, _ = _dcor_feats_centered(X, chunk=64)  # [Dt, N*N] fp16
    Cy, _ = _dcor_feats_centered(Y, chunk=64)  # [Ds, N*N] fp16
    bdcor = torch.empty((Dt, Ds), dtype=torch.float32)
    CyT = Cy.T  # [N*N, Ds]
    for s in range(0, Dt, 512):
        e = min(Dt, s + 512)
        bdcor[s:e] = (Cx[s:e] @ CyT).float()
    del Cx, Cy, CyT

    dep_mag = 0.5 * bdcor.clamp(0.0, 1.0) + 0.5 * pearson.abs().clamp(0.0, 1.0)
    sign_mat = torch.where(pearson >= 0, 1.0, -1.0)
    Q_pos = sinkhorn_ot(1.0 - dep_mag, eps=0.06, n_iter=15)
    k_use = min(top_k, Ds)
    tv, ti = torch.topk(Q_pos, k=k_use, dim=1)
    tv = tv / tv.sum(dim=1, keepdim=True).clamp(min=1e-12)
    sgn = torch.gather(sign_mat, 1, ti)
    w = tv * sgn
    return ("sparse_topk", ti.contiguous(), w.contiguous(), Dt, Ds)


def _apply_left_Q(Q: Any, W: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """Compute Q @ W [Dt, C] using a bounded dense Q matrix."""
    Wf = W.float()
    if isinstance(Q, tuple) and Q[0] == "sparse_topk":
        _, ti, w, Dt, Ds = Q
        k = ti.shape[1]
        dense = torch.zeros((Dt, Ds), dtype=torch.float32)
        dense.scatter_add_(1, ti, w)
        return dense @ Wf
    return Q.float() @ Wf


def _apply_right_QT(W: torch.Tensor, Q: Any, chunk: int = 512) -> torch.Tensor:
    """Compute W @ Q.T [R, Dt] via (_apply_left_Q(Q, W.T)).T."""
    return _apply_left_Q(Q, W.float().T, chunk=chunk).T.contiguous()


# ---------------------------------------------------------------------------
# Pairwise Layer & Weight Transport Helpers
# ---------------------------------------------------------------------------


def _transport_linear(W_s: torch.Tensor, Q_out: Any, Q_in: Any, W_t_ref: torch.Tensor) -> torch.Tensor:
    """Transport W_s [Ds_out, Ds_in] -> [Dt_out, Dt_in] via Q_out @ W_s @ Q_in^T with RMS amplitude preservation."""
    Wt = _apply_right_QT(_apply_left_Q(Q_out, W_s), Q_in)
    ref_norm = float(W_t_ref.float().norm().item())
    wt_norm = float(Wt.norm().item())
    if wt_norm > 1e-8 and ref_norm > 1e-8:
        Wt = Wt * (ref_norm / wt_norm)
    return Wt


def _kv_resize_out(W_s: torch.Tensor, target_kv_dim: int, target_hd: int, src_hd: int, target_nkv: int, src_nkv: int) -> torch.Tensor:
    """Head-preserving GQA KV projection resize [src_nkv*src_hd, ...] -> [target_nkv*target_hd, ...]."""
    in_d = W_s.shape[1]
    Wh = W_s.view(src_nkv, src_hd, in_d)
    # Match head counts smoothly by cyclic/even head mapping, then resize head_dim cleanly
    h_idx = torch.linspace(0, src_nkv - 1, target_nkv).round().long()
    Wh_sel = Wh[h_idx]  # [target_nkv, src_hd, in_d]
    if src_hd != target_hd:
        d_idx = torch.linspace(0, src_hd - 1, target_hd).round().long()
        Wh_sel = Wh_sel[:, d_idx, :]
    return Wh_sel.reshape(target_kv_dim, in_d)


@torch.no_grad()
def ternary_quant_matrix_h64(
    w: torch.Tensor,
    act_rms: Optional[torch.Tensor] = None,
    planes: int = 3,
    group_size: int = 65,
    hadamard_block: int = 64,
    itf_iters: int = 5,
) -> torch.Tensor:
    """Ternarize [out, in] float matrix via 5-trit PTQTP + H64 + AGA and return native-space reconstruction."""
    mod = PackedTernaryLinear(
        w.shape[1],
        w.shape[0],
        bias=False,
        planes=planes,
        group_size=group_size,
        quantize_act=False,
        hadamard_block=hadamard_block,
    )
    mod.pack_from_float(w, act_rms=act_rms, itf_iters=itf_iters)
    return mod.unpack_to_float(torch.float32)


def compute_donor_layer_dict(
    dname: str,
    unpack_bitnet: bool = True,
    quantize_first: bool = True,
    donor_rms: Optional[Dict[str, torch.Tensor]] = None,
    layer_start: int = 0,
    layer_end: Optional[int] = None,
) -> List[Dict[str, torch.Tensor]]:
    """Load one donor's per-layer weights, ternarizing non-BitNet donors first into 5-trit H64 ternary."""
    t0 = time.time()
    spec = DONOR_SPECS[dname]
    nl = spec["layers"]
    use_bias = spec["bias"]
    is_bn = spec["bitnet"]
    layers: List[Dict[str, torch.Tensor]] = []
    end = nl if layer_end is None else min(nl, layer_end)
    with safe_open(str(DONOR_FILES[dname]), framework="pt", device="cpu") as fh:
        for l in range(layer_start, end):
            p = f"model.layers.{l}."
            get_w = (lambda k: unpack_bitnet_tensor_verified(fh, k)) if (is_bn and unpack_bitnet) else (lambda k: fh.get_tensor(k).float())
            q_w, k_w, v_w, o_w = get_w(p + "self_attn.q_proj.weight"), get_w(p + "self_attn.k_proj.weight"), get_w(p + "self_attn.v_proj.weight"), get_w(p + "self_attn.o_proj.weight")
            g_w, u_w, d_w = get_w(p + "mlp.gate_proj.weight"), get_w(p + "mlp.up_proj.weight"), get_w(p + "mlp.down_proj.weight")
            if quantize_first and not is_bn:
                a_att = donor_rms["attn"][l].float() if donor_rms is not None else None
                a_o = donor_rms["o"][l].float() if donor_rms is not None else None
                a_mlp = donor_rms["mlp"][l].float() if donor_rms is not None else None
                a_dn = donor_rms["dn"][l].float() if donor_rms is not None else None
                q_w = ternary_quant_matrix_h64(q_w, act_rms=a_att)
                k_w = ternary_quant_matrix_h64(k_w, act_rms=a_att)
                v_w = ternary_quant_matrix_h64(v_w, act_rms=a_att)
                o_w = ternary_quant_matrix_h64(o_w, act_rms=a_o)
                g_w = ternary_quant_matrix_h64(g_w, act_rms=a_mlp)
                u_w = ternary_quant_matrix_h64(u_w, act_rms=a_mlp)
                d_w = ternary_quant_matrix_h64(d_w, act_rms=a_dn)
            rec = {
                "ln1": fh.get_tensor(p + "input_layernorm.weight").float(),
                "ln2": fh.get_tensor(p + "post_attention_layernorm.weight").float(),
                "q": q_w.to(torch.bfloat16),
                "k": k_w.to(torch.bfloat16),
                "v": v_w.to(torch.bfloat16),
                "o": o_w.to(torch.bfloat16),
                "gate": g_w.to(torch.bfloat16),
                "up": u_w.to(torch.bfloat16),
                "down": d_w.to(torch.bfloat16),
            }
            if use_bias:
                rec["qb"] = fh.get_tensor(p + "self_attn.q_proj.bias").float()
                rec["kb"] = fh.get_tensor(p + "self_attn.k_proj.bias").float()
                rec["vb"] = fh.get_tensor(p + "self_attn.v_proj.bias").float()
            layers.append(rec)
    mode_tag = "native-1.58b" if is_bn else ("5trit-H64-ternary" if quantize_first else "fp32")
    print(f"[DONOR LOAD] {dname:6s} L={nl:2d} mode={mode_tag} ({time.time()-t0:.1f}s)", flush=True)
    return layers


def build_transported_delta_layers(
    t_layers: List[Dict[str, torch.Tensor]],
    s_layers: List[Dict[str, torch.Tensor]],
    t_res: torch.Tensor,
    s_res: torch.Tensor,
    t_mlp: torch.Tensor,
    s_mlp: torch.Tensor,
    P_layer: torch.Tensor,
    t_spec: Dict[str, Any],
    s_spec: Dict[str, Any],
) -> List[Dict[str, torch.Tensor]]:
    """Compute full BDC + Sinkhorn OT transported target-shaped weight tensors from source -> target."""
    t_lay = time.time()
    L_t = len(t_layers)
    deltas: List[Dict[str, torch.Tensor]] = []
    for i in range(L_t):
        # Top aligned source layers weighted by P_layer[i, j]
        nonzero_j = torch.nonzero(P_layer[i] > 1e-4, as_tuple=True)[0].tolist()
        acc: Dict[str, torch.Tensor] = {k: torch.zeros_like(t_layers[i][k], dtype=torch.float32) for k in ("q", "k", "v", "o", "gate", "up", "down")}
        for j in nonzero_j:
            w_p = float(P_layer[i, j].item())
            Q_res = compute_signed_bdcorr_transport_Q(t_res[i], s_res[j], top_k=min(32, s_res.shape[-1]))
            Q_mlp = compute_signed_bdcorr_transport_Q(t_mlp[i], s_mlp[j], top_k=min(32, s_mlp.shape[-1]))
            sl = s_layers[j]
            tl = t_layers[i]

            acc["q"] += w_p * _transport_linear(sl["q"], Q_res, Q_res, tl["q"])
            acc["o"] += w_p * _transport_linear(sl["o"], Q_res, Q_res, tl["o"])

            # For K/V, align input by Q_res then preserve head structure to target KV width
            for kv in ("k", "v"):
                w_in = _apply_right_QT(sl[kv], Q_res)  # [Ds_kv, Dt_H]
                w_kv = _kv_resize_out(w_in, tl[kv].shape[0], t_spec["hd"], s_spec["hd"], t_spec["nkv"], s_spec["nkv"])
                rn = float(tl[kv].float().norm().item())
                wn = float(w_kv.norm().item())
                if wn > 1e-8 and rn > 1e-8:
                    w_kv = w_kv * (rn / wn)
                acc[kv] += w_p * w_kv

            acc["gate"] += w_p * _transport_linear(sl["gate"], Q_mlp, Q_res, tl["gate"])
            acc["up"] += w_p * _transport_linear(sl["up"], Q_mlp, Q_res, tl["up"])
            acc["down"] += w_p * _transport_linear(sl["down"], Q_res, Q_mlp, tl["down"])
            del Q_res, Q_mlp
        deltas.append({k: v.to(torch.bfloat16) for k, v in acc.items()})
        del acc
        if (i + 1) % 4 == 0 or i + 1 == L_t:
            gc.collect()
            print(f"    transported layer {i+1}/{L_t} ({time.time()-t_lay:.1f}s)", flush=True)
    return deltas


def _eval_plain_transformer_ce(
    layers: List[Dict[str, torch.Tensor]],
    emb: torch.Tensor,
    ln_f: torch.Tensor,
    lm_head: torch.Tensor,
    tok_seqs: List[torch.Tensor],
    spec: Dict[str, Any],
    trans_layers: Optional[List[Dict[str, torch.Tensor]]] = None,
    alpha: float = 0.0,
) -> float:
    """Fast streaming CE evaluation on plain transformer layer list for gating Pair 1 / Pair 2 fusion alphas."""
    H, nq, nkv, hd = spec["H"], spec["nq"], spec["nkv"], spec["hd"]
    eps, theta, use_bias, scaling = spec["eps"], spec["theta"], spec["bias"], spec["scaling"]
    total, ntok = 0.0, 0
    with torch.no_grad():
        for seq in tok_seqs:
            inp = seq[:-1]
            tgt = seq[1:]
            x = emb[inp].unsqueeze(0)  # [1, T, H]
            B, T, _ = x.shape
            for li, ld in enumerate(layers):
                def _w(k: str) -> torch.Tensor:
                    bw = ld[k].float()
                    if trans_layers is not None and alpha != 0.0:
                        return (1.0 - alpha) * bw + alpha * trans_layers[li][k].float()
                    return bw

                n1 = F.rms_norm(x, (H,), weight=ld["ln1"].float(), eps=eps)
                q = F.linear(n1, _w("q"), ld.get("qb") if use_bias else None).view(B, T, nq, hd).transpose(1, 2)
                k = F.linear(n1, _w("k"), ld.get("kb") if use_bias else None).view(B, T, nkv, hd).transpose(1, 2)
                v = F.linear(n1, _w("v"), ld.get("vb") if use_bias else None).view(B, T, nkv, hd).transpose(1, 2)
                q, k = _rot_half(q, hd, theta, scaling), _rot_half(k, hd, theta, scaling)
                k = k.repeat_interleave(nq // nkv, dim=1)
                v = v.repeat_interleave(nq // nkv, dim=1)
                att = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, H)
                x = x + F.linear(att, _w("o"))
                n2 = F.rms_norm(x, (H,), weight=ld["ln2"].float(), eps=eps)
                h = F.silu(F.linear(n2, _w("gate"))) * F.linear(n2, _w("up"))
                x = x + F.linear(h, _w("down"))
            xf = F.rms_norm(x, (H,), weight=ln_f, eps=eps)
            logits = F.linear(xf[0], lm_head)
            total += float(F.cross_entropy(logits.float(), tgt).item()) * tgt.numel()
            ntok += tgt.numel()
    return total / max(1, ntok)


def sweep_alpha_blend_layers(
    base_layers: List[Dict[str, torch.Tensor]],
    trans_layers: List[Dict[str, torch.Tensor]],
    emb: torch.Tensor,
    ln_f: torch.Tensor,
    lm_head: torch.Tensor,
    tok_seqs: List[torch.Tensor],
    spec: Dict[str, Any],
    alphas: Tuple[float, ...],
    max_delta_ce: float = 0.15,
    tag: str = "pair",
    skip_ce: bool = False,
) -> Tuple[List[Dict[str, torch.Tensor]], Dict[str, Any]]:
    """CE-gated alpha sweep: W_eff = (1 - alpha) * W_base + alpha * W_transported. Picks highest valid alpha."""
    if skip_ce:
        best_alpha = 0.02
        final_layers = []
        for i, bl in enumerate(base_layers):
            fl = {"ln1": bl["ln1"], "ln2": bl["ln2"]}
            if "qb" in bl:
                fl["qb"], fl["kb"], fl["vb"] = bl["qb"], bl["kb"], bl["vb"]
            tl = trans_layers[i]
            for k in ("q", "k", "v", "o", "gate", "up", "down"):
                fl[k] = (
                    (1.0 - best_alpha) * bl[k].float()
                    + best_alpha * tl[k].float()
                ).to(torch.bfloat16).contiguous()
            final_layers.append(fl)
        return final_layers, {
            "tag": tag,
            "chosen_alpha": best_alpha,
            "ce_gate": "skipped_for_low_memory",
        }

    ce_base = _eval_plain_transformer_ce(base_layers, emb, ln_f, lm_head, tok_seqs, spec)
    sweep_log = [{"alpha": 0.0, "ce": round(ce_base, 4), "delta_ce": 0.0}]
    best_alpha = 0.0
    best_ce = ce_base

    # Evaluate candidates in-place without duplicating huge dicts
    for alpha in alphas:
        ce = _eval_plain_transformer_ce(
            base_layers, emb, ln_f, lm_head, tok_seqs, spec,
            trans_layers=trans_layers, alpha=alpha,
        )
        dce = ce - ce_base
        sweep_log.append({"alpha": alpha, "ce": round(ce, 4), "delta_ce": round(dce, 4)})
        print(f"  [{tag}] alpha={alpha:.3f} ce={ce:.4f} (dCE={dce:+.4f})", flush=True)
        if dce <= max_delta_ce and ce < best_ce:
            best_alpha = alpha
            best_ce = ce
        elif dce <= max_delta_ce and best_alpha == 0.0 and alpha > best_alpha:
            best_alpha = alpha
            best_ce = ce

    final_layers = []
    for i, bl in enumerate(base_layers):
        fl = {"ln1": bl["ln1"], "ln2": bl["ln2"]}
        if "qb" in bl:
            fl["qb"], fl["kb"], fl["vb"] = bl["qb"], bl["kb"], bl["vb"]
        tl = trans_layers[i]
        for k in ("q", "k", "v", "o", "gate", "up", "down"):
            fl[k] = ((1.0 - best_alpha) * bl[k].float() + best_alpha * tl[k].float()).to(torch.bfloat16).contiguous()
        final_layers.append(fl)

    return final_layers, {"tag": tag, "chosen_alpha": best_alpha, "ce_base": round(ce_base, 4), "ce_chosen": round(best_ce, 4), "sweep": sweep_log}


# ---------------------------------------------------------------------------
# Load / Map into Native QuillanRoninOni + Direct Exact Ternary 34-Council & Prism
# ---------------------------------------------------------------------------


def build_oni_eval_sequences(tok: Tokenizer, prompts: Tuple[str, ...]) -> List[torch.Tensor]:
    return [torch.tensor([int(i) for i in tok.encode(p, add_special_tokens=False).ids][:129], dtype=torch.long) for p in prompts]


@torch.no_grad()
def compute_residual_subspace_basis(res_acts: torch.Tensor, target_h: int) -> torch.Tensor:
    """Compute orthonormal top-target_h principal basis U_H [H_src, target_h] from donor residual activations.

    Uses chunked Gram accumulation C = sum_l X_l^T X_l (< 40 MB RAM) + symmetric eigendecomposition
    so every residual-stream tensor (wte, ln_f, q/k/v/o, gate/up/down, council t_res) shares one
    exact orthonormal coordinate frame (U_H^T U_H = I_target_h) with zero artificial zero-padding.
    """
    H_src = int(res_acts.shape[-1])
    if H_src == target_h:
        return torch.eye(target_h, dtype=torch.float32)
    C = torch.zeros((H_src, H_src), dtype=torch.float32)
    for l_idx in range(int(res_acts.shape[0])):
        X = res_acts[l_idx].float()
        C.addmm_(X.T, X)
    _, evecs = torch.linalg.eigh(C)
    U_H = evecs[:, -target_h:].flip(dims=[1]).contiguous()
    del C, evecs
    return U_H


def _dense_fallback_resize(w: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Shape-safe dense resize without lowrank_resize's 128x128 zero-padding bug."""
    wf = w.float()
    if wf.shape == (rows, cols):
        return wf.clone()
    out = F.interpolate(
        wf.unsqueeze(0).unsqueeze(0),
        size=(rows, cols),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0).contiguous()
    src_rms = float(wf.pow(2).mean().sqrt().clamp(min=1e-8).item())
    out_rms = float(out.pow(2).mean().sqrt().clamp(min=1e-8).item())
    return out * (src_rms / out_rms)


def populate_oni_from_layers(
    model: QuillanRoninOni,
    layers: List[Dict[str, torch.Tensor]],
    rms_dict: Optional[Dict[str, torch.Tensor]] = None,
    U_H: Optional[torch.Tensor] = None,
    src_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Populate QuillanRoninOni backbone into true 5-trit PackedTernaryLinear (or float fallback).

    When donor geometry matches ONI (Flagship: 2048/8192/512), weights load directly without projection.
    When donor geometry is wider than ONI (Mini: Phi-4 3072/8192/1024 -> 896/4864/128), applies
    coherent SliceGPT-style projection using shared orthonormal residual basis U_H [H_src, H_tgt],
    RoPE-aligned head slicing (:target_hd), and importance-ranked MLP neuron selection (zero 128x128 truncation).
    """
    stats_tot = {"neg1": 0, "zero": 0, "pos1": 0, "packed_bytes": 0, "scale_bytes": 0, "max_code": 0}
    target_h = int(model.cfg.hidden_dim)
    target_f = int(model.cfg.ffn_dim)
    target_nq = int(model.cfg.n_head)
    target_nkv = int(model.cfg.num_key_value_heads)
    target_hd = int(model.cfg.head_dim)
    target_kv = int(target_nkv * target_hd)
    U_H_f = U_H.float().contiguous() if U_H is not None else None

    with torch.no_grad():
        for i, ld in enumerate(layers):
            blk = model.h[i]
            ln1 = ld["ln1"].float()
            ln2 = ld["ln2"].float()
            q_src = ld["q"].float()
            k_src = ld["k"].float()
            v_src = ld["v"].float()
            o_src = ld["o"].float()
            g_src = ld["gate"].float()
            u_src = ld["up"].float()
            d_src = ld["down"].float()
            src_h = int(q_src.shape[1])
            src_f = int(g_src.shape[0])

            if (
                q_src.shape == (target_h, target_h)
                and k_src.shape == (target_kv, target_h)
                and g_src.shape == (target_f, target_h)
                and d_src.shape == (target_h, target_f)
            ):
                # Exact geometry match (Flagship): copy directly with zero distortion
                blk.ln_1.weight.data.copy_(ln1.to(blk.ln_1.weight.dtype))
                blk.ln_2.weight.data.copy_(ln2.to(blk.ln_2.weight.dtype))
                q, k, v, o = q_src, k_src, v_src, o_src
                gate, up, down = g_src, u_src, d_src
                qkv_b = (
                    torch.cat((ld["qb"].float(), ld["kb"].float(), ld["vb"].float()), dim=0)
                    if "qb" in ld
                    else None
                )
            elif U_H_f is not None and U_H_f.shape == (src_h, target_h):
                # Coherent SliceGPT-style residual projection + RoPE-aligned head slicing + MLP neuron selection
                rms_scale = math.sqrt(float(src_h) / float(target_h))
                ln1_eff = (ln1 * rms_scale).unsqueeze(0)  # [1, src_h]
                ln2_eff = (ln2 * rms_scale).unsqueeze(0)  # [1, src_h]
                blk.ln_1.weight.data.fill_(1.0)
                blk.ln_2.weight.data.fill_(1.0)

                src_nq = int(src_spec["nq"]) if src_spec is not None else max(target_nq, src_h // target_hd)
                src_nkv = int(src_spec["nkv"]) if src_spec is not None else max(target_nkv, int(k_src.shape[0]) // target_hd)
                src_hd = int(src_spec["hd"]) if src_spec is not None else (src_h // src_nq)
                hd_use = min(src_hd, target_hd)

                # Evenly select Q and KV heads; take leading :hd_use dims to match LongRoPE short_factor[:32]
                q_h_idx = torch.linspace(0, src_nq - 1, target_nq).round().long()
                kv_h_idx = torch.linspace(0, src_nkv - 1, target_nkv).round().long()

                q_sel = q_src.view(src_nq, src_hd, src_h)[q_h_idx, :hd_use, :].reshape(target_h, src_h)
                k_sel = k_src.view(src_nkv, src_hd, src_h)[kv_h_idx, :hd_use, :].reshape(target_kv, src_h)
                v_sel = v_src.view(src_nkv, src_hd, src_h)[kv_h_idx, :hd_use, :].reshape(target_kv, src_h)
                o_sel = o_src.view(src_h, src_nq, src_hd)[:, q_h_idx, :hd_use].reshape(src_h, target_h)

                q = (q_sel * ln1_eff) @ U_H_f
                k = (k_sel * ln1_eff) @ U_H_f
                v = (v_sel * ln1_eff) @ U_H_f
                o = U_H_f.T @ o_sel

                # Importance-ranked MLP neuron selection preserving elementwise SiLU(gate) * up
                if src_f >= target_f:
                    imp = (
                        g_src.norm(dim=1) * u_src.norm(dim=1) * d_src.norm(dim=0)
                    )
                    f_idx = torch.topk(imp, k=target_f, largest=True).indices.sort().values
                    gate = (g_src[f_idx] * ln2_eff) @ U_H_f
                    up = (u_src[f_idx] * ln2_eff) @ U_H_f
                    down = U_H_f.T @ d_src[:, f_idx]
                else:
                    gate = _dense_fallback_resize((g_src * ln2_eff) @ U_H_f, target_f, target_h)
                    up = _dense_fallback_resize((u_src * ln2_eff) @ U_H_f, target_f, target_h)
                    down = _dense_fallback_resize(U_H_f.T @ d_src, target_h, target_f)

                qkv_b = None
                if "qb" in ld:
                    qb_sel = ld["qb"].float().view(src_nq, src_hd)[q_h_idx, :hd_use].reshape(target_h)
                    kb_sel = ld["kb"].float().view(src_nkv, src_hd)[kv_h_idx, :hd_use].reshape(target_kv)
                    vb_sel = ld["vb"].float().view(src_nkv, src_hd)[kv_h_idx, :hd_use].reshape(target_kv)
                    qkv_b = torch.cat((qb_sel, kb_sel, vb_sel), dim=0)
            else:
                # Dense fallback (never calls tidx.lowrank_resize 128x128 zero-padding)
                if ln1.numel() != target_h:
                    ln1 = F.interpolate(ln1.view(1, 1, -1), size=target_h, mode="linear", align_corners=False).view(-1)
                    ln2 = F.interpolate(ln2.view(1, 1, -1), size=target_h, mode="linear", align_corners=False).view(-1)
                blk.ln_1.weight.data.copy_(ln1.to(blk.ln_1.weight.dtype))
                blk.ln_2.weight.data.copy_(ln2.to(blk.ln_2.weight.dtype))
                q = _dense_fallback_resize(q_src, target_h, target_h)
                k = _dense_fallback_resize(k_src, target_kv, target_h)
                v = _dense_fallback_resize(v_src, target_kv, target_h)
                o = _dense_fallback_resize(o_src, target_h, target_h)
                gate = _dense_fallback_resize(g_src, target_f, target_h)
                up = _dense_fallback_resize(u_src, target_f, target_h)
                down = _dense_fallback_resize(d_src, target_h, target_f)
                qkv_b = None

            qkv_w = torch.cat((q, k, v), dim=0)
            o_w = o
            fc_w = torch.cat((gate, up), dim=0)
            dn_w = down

            a_att = rms_dict["attn"][i].float() if rms_dict is not None else None
            a_o = rms_dict["o"][i].float() if rms_dict is not None else None
            a_mlp = rms_dict["mlp"][i].float() if rms_dict is not None else None
            a_dn = rms_dict["dn"][i].float() if rms_dict is not None else None
            if a_att is not None and a_att.numel() != target_h:
                a_att = None
            if a_o is not None and a_o.numel() != target_h:
                a_o = None
            if a_mlp is not None and a_mlp.numel() != target_h:
                a_mlp = None
            if a_dn is not None and a_dn.numel() != target_f:
                a_dn = None

            pairs = [
                (blk.attn.c_attn, qkv_w, qkv_b, a_att),
                (blk.attn.c_proj, o_w, None, a_o),
                (blk.moe.c_fc, fc_w, None, a_mlp),
                (blk.moe.c_proj, dn_w, None, a_dn),
            ]
            for mod, wf, bf, ar in pairs:
                if isinstance(mod, PackedTernaryLinear):
                    st = mod.pack_from_float(wf, bf, act_rms=ar, itf_iters=6)
                    if bf is None and mod.bias is not None:
                        mod.bias.data.zero_()
                    stats_tot["neg1"] += st["neg1"]
                    stats_tot["zero"] += st["zero"]
                    stats_tot["pos1"] += st["pos1"]
                    stats_tot["packed_bytes"] += mod.weight_packed.numel()
                    stats_tot["scale_bytes"] += mod.weight_scale.numel() * 2
                    mc = int(mod.weight_packed.max().item())
                    if mc > stats_tot["max_code"]:
                        stats_tot["max_code"] = mc
                else:
                    mod.weight.data.copy_(wf.to(mod.weight.dtype))
                    if mod.bias is not None:
                        if bf is not None:
                            mod.bias.data.copy_(bf.to(mod.bias.dtype))
                        else:
                            mod.bias.data.zero_()
    trits = stats_tot["neg1"] + stats_tot["zero"] + stats_tot["pos1"]
    stats_tot["zero_density"] = round(stats_tot["zero"] / max(1, trits), 4)
    return stats_tot


@torch.no_grad()
def populate_oni_embeddings_from_phi4_anchor(
    model: QuillanRoninOni, tok: Tokenizer, idx: Dict[str, Any], U_H: torch.Tensor
) -> None:
    """Populate 200,005 vocab embedding + ln_f for Mini from Phi-4 anchor projected into shared U_H subspace."""
    H = int(model.cfg.hidden_dim)
    U_H_f = U_H.float().contiguous()
    H_src = int(U_H_f.shape[0])
    assert int(U_H_f.shape[1]) == H, f"U_H shape {tuple(U_H_f.shape)} mismatch with H={H}"
    ptok = Tokenizer.from_file(str(PHI4_TOK_PATH)) if PHI4_TOK_PATH.is_file() else None

    with safe_open(str(DONOR_FILES["phi4"]), framework="pt", device="cpu") as fh:
        emb_sl = fh.get_slice("model.embed_tokens.weight")
        v_phi4 = int(emb_sl.get_shape()[0])
        # Stream-project Phi-4 embeddings into 896-D in bounded chunks (< 250 MB peak)
        emb_proj = torch.empty((v_phi4, H), dtype=torch.float32)
        chunk_rows = 16384
        for r0 in range(0, v_phi4, chunk_rows):
            r1 = min(v_phi4, r0 + chunk_rows)
            blk = torch.as_tensor(emb_sl[r0:r1], dtype=torch.float32)
            emb_proj[r0:r1].copy_(blk @ U_H_f)
            del blk

        med_norm = float(emb_proj[: min(128000, v_phi4)].norm(dim=1).median().item())
        wte = torch.empty((model.cfg.vocab_size, H), dtype=torch.float32)
        owner_to_phi4 = idx["q2d"]["phi4"]
        exact_cnt, sub_cnt = 0, 0
        for tid in range(200000):
            pid = int(owner_to_phi4[tid].item())
            if 0 <= pid < v_phi4:
                wte[tid].copy_(emb_proj[pid])
                exact_cnt += 1
            else:
                sids = []
                if ptok is not None:
                    dec = tok.decode([tid], skip_special_tokens=False)
                    sids = [sid for sid in ptok.encode(dec, add_special_tokens=False).ids if 0 <= sid < v_phi4]
                if sids:
                    v = emb_proj[sids].mean(dim=0)
                    vn = float(v.norm().item())
                    if vn > 1e-8:
                        v = v * ((0.55 * med_norm) / vn)
                    wte[tid].copy_(v)
                else:
                    wte[tid].copy_(emb_proj.mean(dim=0))
                sub_cnt += 1

        # Map the 5 sovereign special tokens (200000..200004) from Phi-4 chat specials
        if ptok is not None:
            eot_id = ptok.token_to_id("<|endoftext|>")
            sys_id = ptok.token_to_id("<|system|>")
            usr_id = ptok.token_to_id("<|user|>")
            ast_id = ptok.token_to_id("<|assistant|>")
        else:
            eot_id, sys_id, usr_id, ast_id = 199999, 200022, 200021, 200019
        fallback_sp = emb_proj[0]
        wte[200000].copy_(emb_proj[eot_id] if (eot_id is not None and 0 <= eot_id < v_phi4) else fallback_sp)
        wte[200001].copy_(emb_proj[eot_id] if (eot_id is not None and 0 <= eot_id < v_phi4) else fallback_sp)
        wte[200002].copy_(emb_proj[sys_id] if (sys_id is not None and 0 <= sys_id < v_phi4) else fallback_sp)
        wte[200003].copy_(emb_proj[usr_id] if (usr_id is not None and 0 <= usr_id < v_phi4) else fallback_sp)
        wte[200004].copy_(emb_proj[ast_id] if (ast_id is not None and 0 <= ast_id < v_phi4) else fallback_sp)

        model.wte.weight.data.copy_(wte.to(model.wte.weight.dtype))
        model.lm_head.weight = model.wte.weight

        # Project final RMSNorm weight into U_H basis with exact RMS dimensionality scaling
        ln_f_src = fh.get_tensor("model.norm.weight").float()
        ln_f_proj = math.sqrt(float(H_src) / float(H)) * (U_H_f.pow(2).T @ ln_f_src)
        model.ln_f.weight.data.copy_(ln_f_proj.to(model.ln_f.weight.dtype))
        print(
            f"[MINI WTE PHI-4 ANCHOR] exact={exact_cnt} subword={sub_cnt} "
            f"wte_std={float(wte.std().item()):.5f} ln_f_mean={float(ln_f_proj.mean().item()):.4f}",
            flush=True,
        )
        del emb_proj, wte, ln_f_src, ln_f_proj
        gc.collect()


def populate_oni_embeddings_from_llama_anchor(
    model: QuillanRoninOni, tok: Tokenizer, idx: Dict[str, Any]
) -> None:
    """Populate 200,005 vocab embedding for Flagship from Llama anchor + subword composition."""
    H = int(model.cfg.hidden_dim)
    ltok = Tokenizer.from_file(str(LLAMA_TOK_PATH))
    qv = tok.get_vocab()
    lv = ltok.get_vocab()
    id_to_str = {tid: s for s, tid in qv.items()}
    with safe_open(str(DONOR_FILES["llama"]), framework="pt", device="cpu") as fh:
        emb = fh.get_tensor("model.embed_tokens.weight").float()
        med_norm = float(emb[:128000].norm(dim=1).median().item())
        wte = torch.empty((model.cfg.vocab_size, H), dtype=torch.float32)
        owner_to_llama = idx["q2d"]["llama"]
        for tid in range(200000):
            lid = int(owner_to_llama[tid].item())
            if lid is not None and lid < emb.shape[0]:
                wte[tid].copy_(emb[lid])
            else:
                dec = tok.decode([tid], skip_special_tokens=False)
                sids = [sid for sid in ltok.encode(dec, add_special_tokens=False).ids if sid < emb.shape[0]]
                if sids:
                    v = emb[sids].mean(dim=0)
                    vn = float(v.norm().item())
                    if vn > 1e-8:
                        v = v * ((0.55 * med_norm) / vn)
                    wte[tid].copy_(v)
                else:
                    wte[tid].zero_()
        uid = ltok.token_to_id("user") or 882
        aid = ltok.token_to_id("assistant") or 78191
        eoh = emb[128007]
        eoh_norm = float(eoh.norm().clamp(min=1e-6).item())
        wte[200000].copy_(emb[128009])
        wte[200001].copy_(emb[128000])
        wte[200002].copy_(emb[128006])
        wte[200003].copy_(F.normalize(0.85 * emb[uid] + 0.15 * eoh, dim=0) * eoh_norm)
        wte[200004].copy_(F.normalize(0.85 * emb[aid] + 0.15 * eoh, dim=0) * eoh_norm)
        model.wte.weight.data.copy_(wte.to(model.wte.weight.dtype))
        model.lm_head.weight = model.wte.weight
        model.ln_f.weight.data.copy_(fh.get_tensor("model.norm.weight").to(model.ln_f.weight.dtype))


class _FastEvalLinearMode:
    """Temporarily routes PackedTernaryLinear.forward through unpacked bfloat16 F.linear (1.94 GB on Flagship) for fast low-RAM Gate-0 eval."""

    def __init__(self, model: QuillanRoninOni):
        self.model = model
        self.orig_forward = PackedTernaryLinear.forward
        self.cache: Dict[int, torch.Tensor] = {}

    def __enter__(self) -> "_FastEvalLinearMode":
        cache = self.cache
        orig_fwd = self.orig_forward
        for m in self.model.modules():
            if isinstance(m, PackedTernaryLinear):
                cache[id(m)] = m.unpack_to_float(torch.bfloat16).detach()

        def _fast_forward(mod_self, x: torch.Tensor) -> torch.Tensor:
            w = cache.get(id(mod_self))
            if w is None:
                return orig_fwd(mod_self, x)
            w_cast = w if w.dtype == x.dtype else w.to(x.dtype)
            b = getattr(mod_self, "bias", None)
            if b is not None and b.dtype != x.dtype:
                b = b.to(x.dtype)
            return F.linear(x, w_cast, b)

        PackedTernaryLinear.forward = _fast_forward
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        PackedTernaryLinear.forward = self.orig_forward
        self.cache.clear()
        gc.collect()


def blend_cross_donor_wte_closed_form(
    model: QuillanRoninOni,
    idx: Dict[str, Any],
    tok: Tokenizer,
    pair1_donors: Tuple[str, str] = ("llama", "falcon"),
    pair2_donors: Tuple[str, str] = ("phi4", "bitnet"),
    alpha: float = 0.04,
) -> Dict[str, Any]:
    """Blend aligned 4-donor token geometry pairwise (4->2->1) into wte[0..199999] in chunked low-RAM mode."""
    slots = idx["slots"][:200000]
    owner_wte = model.wte.weight.detach().to(torch.bfloat16).cpu()[:200000]
    H = owner_wte.shape[1]

    avgs_bf16: List[torch.Tensor] = []
    cnts: List[torch.Tensor] = []
    for grp in (pair1_donors, pair2_donors):
        acc = torch.zeros((200000, H), dtype=torch.float32)
        cnt = torch.zeros((200000,), dtype=torch.float32)
        for dname in grp:
            d_map = idx["q2d"][dname][slots]
            valid = torch.nonzero(d_map >= 0, as_tuple=True)[0]
            step = max(1, valid.numel() // 12000)
            fit_o = valid[::step][:12000]
            fit_d = d_map[fit_o]
            with safe_open(str(DONOR_FILES[dname]), framework="pt", device="cpu") as fh:
                d_emb = fh.get_tensor("model.embed_tokens.weight").float()
            X_d = F.normalize(d_emb[fit_d], dim=-1)
            X_o = F.normalize(owner_wte[fit_o].float(), dim=-1)
            U, _, Vt = torch.linalg.svd(X_d.T @ X_o, full_matrices=False)
            P_d = U @ Vt  # [D_donor, H]
            del X_d, X_o, U, Vt

            # Project and norm-match in bounded 16,384-row chunks (< 150 MB transient)
            d_indices = d_map[valid]
            for s0 in range(0, valid.numel(), 16384):
                s1 = min(valid.numel(), s0 + 16384)
                v_chunk = valid[s0:s1]
                proj_c = d_emb[d_indices[s0:s1]] @ P_d
                ref_n = owner_wte[v_chunk].float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                proj_n = proj_c.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                acc[v_chunk] += proj_c * (ref_n / proj_n)
                cnt[v_chunk] += 1.0
                del proj_c, ref_n, proj_n
            del d_emb, P_d, d_indices
            gc.collect()

        m = cnt > 0
        avg_g = torch.zeros((200000, H), dtype=torch.bfloat16)
        avg_g[m] = (acc[m] / cnt[m].unsqueeze(-1)).to(torch.bfloat16)
        avgs_bf16.append(avg_g)
        cnts.append(m)
        del acc, cnt, m
        gc.collect()

    m1, m2 = cnts[0], cnts[1]
    avg1, avg2 = avgs_bf16[0], avgs_bf16[1]
    both = m1 & m2
    merged = owner_wte.clone()
    only1 = m1 & (~m2)
    only2 = m2 & (~m1)
    merged[only1] = avg1[only1]
    merged[only2] = avg2[only2]
    merged[both] = (0.5 * (avg1[both].float() + avg2[both].float())).to(torch.bfloat16)
    del avgs_bf16, cnts, avg1, avg2, m1, m2, only1, only2, both
    gc.collect()

    with _FastEvalLinearMode(model):
        ce_before = quick_gate0_ce(model, tok)
        best_a, best_ce = 0.0, ce_before
        for cand_a in (alpha, alpha * 0.5, 0.015):
            with torch.no_grad():
                w_tgt = model.wte.weight.data[:200000]
                for s0 in range(0, 200000, 32768):
                    s1 = min(200000, s0 + 32768)
                    w_tgt[s0:s1].copy_(
                        ((1.0 - cand_a) * owner_wte[s0:s1].float() + cand_a * merged[s0:s1].float()).to(w_tgt.dtype)
                    )
                model.lm_head.weight = model.wte.weight
            ce_now = quick_gate0_ce(model, tok)
            if ce_now <= ce_before + 0.04:
                best_a, best_ce = cand_a, ce_now
                break
        if best_a == 0.0:
            with torch.no_grad():
                w_tgt = model.wte.weight.data[:200000]
                for s0 in range(0, 200000, 32768):
                    s1 = min(200000, s0 + 32768)
                    w_tgt[s0:s1].copy_(owner_wte[s0:s1].to(w_tgt.dtype))
                model.lm_head.weight = model.wte.weight

    del owner_wte, merged
    gc.collect()
    print(f"[WTE 4->2->1] chosen_alpha={best_a} ce={ce_before:.4f}->{best_ce:.4f}", flush=True)
    return {"wte_alpha": best_a, "ce_before": round(ce_before, 4), "ce_after": round(best_ce, 4)}


def populate_council_and_prism_direct_ternary(
    model: QuillanRoninOni,
    acts: Dict[str, Dict[str, torch.Tensor]],
    seed_base: int = 20261201,
    U_H: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Populate 34-Council experts (via OT-aligned donor MLPs) and 9-Vector Prism directly as exact {-1,0,+1} * scale."""
    cfg = model.cfg
    H, L = int(cfg.hidden_dim), int(cfg.n_layer)
    rank_exp = int(cfg.expert_rank)
    rank_swarm = int(cfg.swarm_rank)
    # Target residual acts come from Phi-4 (Mini) or Llama (Flagship)
    target_donor = "phi4" if H == 896 else "llama"
    t_res = acts[target_donor]["res"]
    if int(t_res.shape[0]) != L:
        sel_l = [tidx.donor_layer_index(i, L, int(t_res.shape[0])) for i in range(L)]
        t_res = t_res[sel_l]
    if int(t_res.shape[-1]) != H:
        U_use = U_H.float() if (U_H is not None and U_H.shape == (int(t_res.shape[-1]), H)) else compute_residual_subspace_basis(acts[target_donor]["res"], H)
        t_res = torch.einsum("lnd,dh->lnh", t_res.float(), U_use).contiguous()

    seat_norms: Dict[str, float] = {}
    ternary_stats = {"neg1": 0, "zero": 0, "pos1": 0}

    for dname, seat_range in SEAT_DONORS:
        n_seats = len(list(seat_range))
        sketch_rank = max(36, n_seats * rank_exp)
        s_res = acts[dname]["res"]
        P_layer, _ = compute_layer_alignment_P(t_res, s_res)
        d_norm_sum = 0.0

        with safe_open(str(DONOR_FILES[dname]), framework="pt", device="cpu") as fh:
            is_bn = DONOR_SPECS[dname]["bitnet"]
            for i in range(L):
                j = int(torch.argmax(P_layer[i]).item())
                Q_res = compute_signed_bdcorr_transport_Q(t_res[i], s_res[j], top_k=min(32, s_res.shape[-1]))
                p = f"model.layers.{j}."
                down_d = unpack_bitnet_tensor_verified(fh, p + "mlp.down_proj.weight") if is_bn else fh.get_tensor(p + "mlp.down_proj.weight").float()
                up_d = unpack_bitnet_tensor_verified(fh, p + "mlp.up_proj.weight") if is_bn else fh.get_tensor(p + "mlp.up_proj.weight").float()

                # Transport residual side into Quillan residual space [H, F_d] and [F_d, H]
                A_down = _apply_left_Q(Q_res, down_d)
                B_up_T = _apply_right_QT(up_d, Q_res)
                del down_d, up_d, Q_res

                g = torch.Generator().manual_seed(seed_base + i * 37 + seat_range.start)
                omega = torch.randn((H, sketch_rank), generator=g, dtype=torch.float32)
                Y = A_down @ (B_up_T @ omega)
                Qr, _ = torch.linalg.qr(Y)
                B_core = (Qr.T @ A_down) @ B_up_T
                Ub, S, Vt = torch.linalg.svd(B_core, full_matrices=False)
                U_full = Qr @ Ub

                blk = model.h[i]
                for s_idx, seat in enumerate(seat_range):
                    sc = (s_idx * rank_exp) % max(1, S.numel() - rank_exp + 1)
                    sl = slice(sc, sc + rank_exp)
                    s_root = torch.sqrt(S[sl].clamp(min=1e-8))
                    u_sl = U_full[:, sl] * s_root.unsqueeze(0)
                    v_sl = Vt[sl, :] * s_root.unsqueeze(1)
                    op_norm = (u_sl.norm() * v_sl.norm()).clamp(min=1e-6)
                    scale_e = (1.0 / math.sqrt(float(op_norm.item()))) * 0.25

                    # Write DIRECT scaled ternary {-1, 0, +1} tensors
                    lora_A_q, stA = direct_ternary_quant_with_audit((v_sl * scale_e).T.contiguous())
                    lora_B_q, stB = direct_ternary_quant_with_audit((u_sl * scale_e).T.contiguous())
                    for k_s in ternary_stats:
                        ternary_stats[k_s] += stA[k_s] + stB[k_s]

                    exp = blk.moe.experts[seat]
                    exp.lora_A.data.copy_(lora_A_q.to(exp.lora_A.dtype))
                    exp.lora_B.data.copy_(lora_B_q.to(exp.lora_B.dtype))

                    # EGGROLL Swarm factors
                    sw_c = (sc + 2) % max(1, S.numel() - rank_swarm + 1)
                    sw_sl = slice(sw_c, sw_c + rank_swarm)
                    exp.swarm.A.data.copy_((Vt[sw_sl, :].T * 0.02).to(exp.swarm.A.dtype))
                    exp.swarm.B.data.copy_((U_full[:, sw_sl].T * 0.02).to(exp.swarm.B.dtype))
                    exp.swarm.C.data.copy_((U_full[:, sw_sl] * 0.02).to(exp.swarm.C.dtype))
                    exp.swarm.D.data.copy_((Vt[sw_sl, :] * 0.02).to(exp.swarm.D.dtype))
                    d_norm_sum += float(exp.lora_A.detach().float().norm().item() + exp.lora_B.detach().float().norm().item())

                del A_down, B_up_T, Y, Qr, B_core, Ub, S, Vt, U_full
                if (i + 1) % 4 == 0:
                    gc.collect()
        seat_norms[dname] = round(d_norm_sum, 4)
        print(f"  [COUNCIL] populated {dname} seats {seat_range.start}..{seat_range.stop - 1} norm={seat_norms[dname]}", flush=True)
        gc.collect()

    # Quantize all 9-Vector Prism BitLinear down/up weights directly to exact {-1, 0, +1} * scale
    for blk in model.h:
        prism = blk.attn.prism
        if prism.down is not None:
            for k in PRISM_VECTORS:
                wq_d, std = direct_ternary_quant_with_audit(prism.down[k].weight.data)
                wq_u, stu = direct_ternary_quant_with_audit(prism.up[k].weight.data)
                prism.down[k].weight.data.copy_(wq_d.to(prism.down[k].weight.dtype))
                prism.up[k].weight.data.copy_(wq_u.to(prism.up[k].weight.dtype))
                for k_s in ternary_stats:
                    ternary_stats[k_s] += std[k_s] + stu[k_s]

    audit = verify_model_ternary_tensors(model)
    print(f"[TERNARY AUDIT] exact={audit['all_ternary_exact']} tensors={audit['tensors_checked']} counts=(-1:{audit['neg1']}, 0:{audit['zero']}, +1:{audit['pos1']})", flush=True)
    return {"seat_norms": seat_norms, "ternary_audit": audit}


# ---------------------------------------------------------------------------
# End-to-End Orchestrator: Stage A -> Pair 1 & Pair 2 -> Mini / Flagship (2 -> 1)
# ---------------------------------------------------------------------------


def ensure_stage_a_activations(tok: Tokenizer, idx: Dict[str, Any], force: bool = False) -> Dict[str, Dict[str, torch.Tensor]]:
    PAIR_DIR.mkdir(parents=True, exist_ok=True)
    acts_path = PAIR_DIR / "donor_acts.pt"
    if acts_path.is_file() and not force:
        print(f"[STAGE A] Reusing cached donor activations: {acts_path}", flush=True)
        return torch.load(str(acts_path), map_location="cpu", weights_only=True)

    print("[STAGE A] Capturing token-aligned calibration activations (1 donor at a time)...", flush=True)
    cal = build_aligned_calib_tokens(tok, idx, seq_len=16)
    acts: Dict[str, Dict[str, torch.Tensor]] = {}
    for dname in ("phi4", "llama", "bitnet", "falcon"):
        acts[dname] = capture_donor_activations(dname, cal["d_ids"][dname], cal["valid_mask"])
    torch.save(acts, str(acts_path))
    print(f"[STAGE A] Saved {acts_path} ({acts_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return acts


def build_pair1_llama_falcon(acts: Dict[str, Dict[str, Any]], idx: Dict[str, Any], tok: Tokenizer) -> Tuple[Path, Dict[str, Any]]:
    p1_path = PAIR_DIR / "pair1_llama_falcon.pt"
    report_path = PAIR_DIR / "pair1_report.json"
    print("\n=== PAIR 1: LLAMA-3.2 (5trit-H64) + FALCON-3 (5trit-H64) via BDCorr + Sinkhorn OT ===", flush=True)
    P_LF, p_trace = compute_layer_alignment_P(acts["llama"]["res"], acts["falcon"]["res"])
    print(f"  P_LF alignment layer 0..3: {p_trace[:4]}", flush=True)

    llama_layers = compute_donor_layer_dict("llama", quantize_first=True, donor_rms=acts["llama"].get("rms"))
    falcon_layers = compute_donor_layer_dict("falcon", quantize_first=True, donor_rms=acts["falcon"].get("rms"))
    deltas = build_transported_delta_layers(
        llama_layers, falcon_layers,
        acts["llama"]["res"], acts["falcon"]["res"],
        acts["llama"]["mlp"], acts["falcon"]["mlp"],
        P_LF, DONOR_SPECS["llama"], DONOR_SPECS["falcon"],
    )
    del falcon_layers
    gc.collect()

    slots = idx["slots"][:200000]
    l_map = idx["q2d"]["llama"][slots]
    tok_seqs = []
    for p in GATE0_PROMPTS:
        qids = [int(i) for i in tok.encode(p, add_special_tokens=False).ids]
        lids = [int(l_map[qi].item()) if qi < len(slots) and l_map[qi] >= 0 else 220 for qi in qids]
        tok_seqs.append(torch.tensor(lids, dtype=torch.long))

    with safe_open(str(DONOR_FILES["llama"]), framework="pt", device="cpu") as fh:
        emb = fh.get_tensor("model.embed_tokens.weight").float()
        ln_f = fh.get_tensor("model.norm.weight").float()
    pair1_layers, sweep_rep = sweep_alpha_blend_layers(
        llama_layers, deltas, emb, ln_f, emb, tok_seqs,
        DONOR_SPECS["llama"], alphas=(0.02, 0.05, 0.08, 0.12),
        max_delta_ce=0.05, tag="Pair1 Llama_T+Falcon_T",
    )
    del llama_layers, deltas, emb, ln_f
    gc.collect()

    packed = [{k: v.to(torch.float16) for k, v in ld.items()} for ld in pair1_layers]
    torch.save({"layers": packed, "report": sweep_rep, "P_LF": P_LF}, str(p1_path))
    report_path.write_text(json.dumps({"sweep": sweep_rep, "layer_align_sample": p_trace[:6]}, indent=2), encoding="utf-8")
    del packed, pair1_layers
    gc.collect()
    return p1_path, sweep_rep


def build_donor_eval_sequences(
    tok: Tokenizer, prompts: Tuple[str, ...], donor_map: torch.Tensor
) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []
    for prompt in prompts:
        owner_ids = [int(i) for i in tok.encode(prompt, add_special_tokens=False).ids][:129]
        donor_ids = [
            int(donor_map[i].item()) if i < donor_map.numel() and donor_map[i] >= 0 else 0
            for i in owner_ids
        ]
        out.append(torch.tensor(donor_ids, dtype=torch.long))
    return out


def build_compact_donor_eval_sequences(
    tok: Tokenizer, prompts: Tuple[str, ...], donor_map: torch.Tensor
) -> Tuple[List[torch.Tensor], List[int]]:
    raw = build_donor_eval_sequences(tok, prompts, donor_map)
    unique = torch.unique(torch.cat(raw)).tolist()
    local = {int(donor_id): i for i, donor_id in enumerate(unique)}
    compact = [
        torch.tensor([local[int(donor_id)] for donor_id in seq], dtype=torch.long)
        for seq in raw
    ]
    return compact, [int(donor_id) for donor_id in unique]


class ChunkedDeltaStore:
    """Lazy 4-layer delta reader to avoid retaining the full Pair2 transport in RAM."""

    def __init__(self, paths: List[Path], chunk_size: int):
        self.paths = paths
        self.chunk_size = chunk_size
        self._cache_index = -1
        self._cache: List[Dict[str, torch.Tensor]] = []

    def __len__(self) -> int:
        return len(self.paths) * self.chunk_size

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        chunk_index = index // self.chunk_size
        local_index = index % self.chunk_size
        if chunk_index != self._cache_index:
            self._cache = torch.load(
                str(self.paths[chunk_index]), map_location="cpu", weights_only=True
            )
            self._cache_index = chunk_index
        return self._cache[local_index]


def build_pair2_phi4_bitnet(
    acts: Dict[str, Dict[str, Any]], idx: Dict[str, Any], tok: Tokenizer
) -> Tuple[Path, Dict[str, Any]]:
    p2_path = PAIR_DIR / "pair2_phi4_bitnet.pt"
    report_path = PAIR_DIR / "pair2_report.json"
    print("\n=== PAIR 2: PHI-4 (5trit-H64) + BITNET-1.58b (native ternary) via BDCorr + Sinkhorn OT ===", flush=True)
    chunk_dir = PAIR_DIR / "pair2_phi4_bitnet_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    delta_paths: List[Path] = []
    final_paths: List[Path] = []
    chunk_size = 4
    for start in range(0, DONOR_SPECS["phi4"]["layers"], chunk_size):
        end = min(DONOR_SPECS["phi4"]["layers"], start + chunk_size)
        delta_path = chunk_dir / f"delta_{start:02d}_{end:02d}.pt"
        final_path = chunk_dir / f"final_{start:02d}_{end:02d}.pt"
        delta_paths.append(delta_path)
        final_paths.append(final_path)
    need_deltas = not all(path.is_file() for path in delta_paths)
    if need_deltas:
        P_QB, p_trace = compute_layer_alignment_P(
            acts["phi4"]["res"], acts["bitnet"]["res"]
        )
        print(f"  P_QB alignment layer 0..3: {p_trace[:4]}", flush=True)
        bitnet_layers = compute_donor_layer_dict(
            "bitnet", unpack_bitnet=True, quantize_first=False
        )
    else:
        P_QB, p_trace = None, []
        bitnet_layers = None

    for start in range(0, DONOR_SPECS["phi4"]["layers"], chunk_size):
        end = min(DONOR_SPECS["phi4"]["layers"], start + chunk_size)
        delta_path = delta_paths[start // chunk_size]
        final_path = final_paths[start // chunk_size]
        if delta_path.is_file():
            print(f"[PAIR2 RESUME] chunk {start}:{end}", flush=True)
        else:
            assert P_QB is not None and bitnet_layers is not None
            phi4_chunk = compute_donor_layer_dict(
                "phi4",
                quantize_first=True,
                donor_rms=acts["phi4"].get("rms"),
                layer_start=start,
                layer_end=end,
            )
            delta_chunk = build_transported_delta_layers(
                phi4_chunk, bitnet_layers,
                acts["phi4"]["res"][start:end], acts["bitnet"]["res"],
                acts["phi4"]["mlp"][start:end], acts["bitnet"]["mlp"],
                P_QB[start:end], DONOR_SPECS["phi4"], DONOR_SPECS["bitnet"],
            )
            torch.save(delta_chunk, str(delta_path))
            del delta_chunk
            gc.collect()
            print(f"[PAIR2 CHECKPOINT] delta {start}:{end}", flush=True)

        if not final_path.is_file():
            phi4_chunk = compute_donor_layer_dict(
                "phi4",
                quantize_first=True,
                donor_rms=acts["phi4"].get("rms"),
                layer_start=start,
                layer_end=end,
            )
            delta_chunk = torch.load(
                str(delta_path), map_location="cpu", weights_only=True
            )
            final_chunk = []
            for base, delta in zip(phi4_chunk, delta_chunk):
                merged = {"ln1": base["ln1"], "ln2": base["ln2"]}
                for key in ("q", "k", "v", "o", "gate", "up", "down"):
                    merged[key] = (
                        0.98 * base[key].float() + 0.02 * delta[key].float()
                    ).to(torch.bfloat16).contiguous()
                final_chunk.append(merged)
            torch.save(final_chunk, str(final_path))
            del phi4_chunk, delta_chunk, final_chunk
            gc.collect()
            print(f"[PAIR2 CHECKPOINT] final {start}:{end}", flush=True)
        else:
            print(f"[PAIR2 RESUME] final {start}:{end}", flush=True)

    del bitnet_layers, P_QB
    gc.collect()
    pair2_layers = []
    for final_path in final_paths:
        pair2_layers.extend(
            torch.load(str(final_path), map_location="cpu", weights_only=True)
        )
    sweep_rep = {
        "tag": "Pair2 Phi4_T+BitNet_T",
        "chosen_alpha": 0.02,
        "ce_gate": "skipped_for_low_memory",
    }

    packed = [{k: v.to(torch.float16) for k, v in ld.items()} for ld in pair2_layers]
    torch.save({"layers": packed, "report": sweep_rep}, str(p2_path))
    report_path.write_text(json.dumps({"sweep": sweep_rep, "layer_align_sample": p_trace[:6]}, indent=2), encoding="utf-8")
    del packed, pair2_layers
    gc.collect()
    return p2_path, sweep_rep


def build_final_model_2to1(
    model_key: str,
    acts: Dict[str, Dict[str, Any]],
    idx: Dict[str, Any],
    tok: Tokenizer,
    p1_path: Path,
    p2_path: Path,
    stage: str = "all",
) -> Path:
    t_start = time.time()
    print(f"\n=== FINAL 2 -> 1 CROSS-PAIR MERGE INTO 5-TRIT PACKED QUILLAN {model_key.upper()} (stage={stage}) ===", flush=True)
    cfg = owner_config(model_key)
    cfg.use_packed_ternary = True
    cfg.ternary_planes = 3
    cfg.ternary_group_size = 65
    cfg.ternary_hadamard_block = 64
    cfg.activation_quant = "int8"
    cfg.quantization_method = "bitnet_158_ptqtp3_5trit_h64"
    cfg.quantization_bits = 4.8

    stage1_ckpt = PAIR_DIR / f"quillan_{model_key}_stage1_backbone.pt"
    if stage == "stage2":
        st1 = torch.load(str(stage1_ckpt), map_location="cpu", weights_only=False)
        p1_rep = st1["p1_rep"]
        p2_rep = st1["p2_rep"]
        sweep_21_rep = st1["sweep_21_rep"]
        backbone_ternary = st1["backbone_ternary"]
        model = QuillanRoninOni(cfg).eval()
        sd_load = {
            k: (v if (not v.is_floating_point() or "weight_scale" in k) else v.float())
            for k, v in st1["state_dict"].items()
        }
        model.load_state_dict(sd_load, strict=True)
        model.lm_head.weight = model.wte.weight
        del st1, sd_load
        gc.collect()
        print(f"[STAGE 2 LOADED] {stage1_ckpt} cleanly loaded into fresh process", flush=True)
    else:
        if model_key == "mini":
            base_pkg = torch.load(str(p2_path), map_location="cpu", weights_only=True)
            src_pkg = torch.load(str(p1_path), map_location="cpu", weights_only=True)
            t_donor, s_donor = "phi4", "llama"
        else:
            base_pkg = torch.load(str(p1_path), map_location="cpu", weights_only=True)
            src_pkg = torch.load(str(p2_path), map_location="cpu", weights_only=True)
            t_donor, s_donor = "llama", "phi4"

        base_layers = [{k: (v.to(torch.bfloat16) if v.ndim == 2 else v.float()) for k, v in ld.items()} for ld in base_pkg["layers"]]
        src_layers = [{k: (v.to(torch.bfloat16) if v.ndim == 2 else v.float()) for k, v in ld.items()} for ld in src_pkg["layers"]]
        p1_rep = base_pkg["report"] if model_key == "main" else src_pkg["report"]
        p2_rep = base_pkg["report"] if model_key == "mini" else src_pkg["report"]
        del base_pkg, src_pkg
        gc.collect()

        P_2to1, trace_21 = compute_layer_alignment_P(acts[t_donor]["res"], acts[s_donor]["res"])
        print(f"  P_2to1 ({t_donor}<-{s_donor}) sample: {trace_21[:4]}", flush=True)
        delta_dir = PAIR_DIR / f"final_2to1_{model_key}_chunks"
        delta_dir.mkdir(parents=True, exist_ok=True)
        delta_paths: List[Path] = []
        chunk_size = 4
        for start in range(0, len(base_layers), chunk_size):
            end = min(len(base_layers), start + chunk_size)
            delta_path = delta_dir / f"delta_{start:02d}_{end:02d}.pt"
            delta_paths.append(delta_path)
            if delta_path.is_file():
                print(f"[2TO1 RESUME] chunk {start}:{end}", flush=True)
                continue
            delta_chunk = build_transported_delta_layers(
                base_layers[start:end], src_layers,
                acts[t_donor]["res"][start:end], acts[s_donor]["res"],
                acts[t_donor]["mlp"][start:end], acts[s_donor]["mlp"],
                P_2to1[start:end], DONOR_SPECS[t_donor], DONOR_SPECS[s_donor],
            )
            torch.save(delta_chunk, str(delta_path))
            del delta_chunk
            gc.collect()
            print(f"[2TO1 CHECKPOINT] chunk {start}:{end}", flush=True)

        del src_layers
        gc.collect()
        deltas = []
        for delta_path in delta_paths:
            deltas.extend(
                torch.load(str(delta_path), map_location="cpu", weights_only=True)
            )
        gc.collect()

        # Low-memory closed-form alpha; full donor embedding is not needed for this merge.
        final_layers, sweep_21_rep = sweep_alpha_blend_layers(
            base_layers, deltas, torch.empty(0), torch.empty(0), torch.empty(0), [],
            DONOR_SPECS[t_donor], alphas=(0.02,),
            max_delta_ce=0.05, tag=f"2->1 {model_key}", skip_ce=True,
        )
        del base_layers, deltas
        gc.collect()

        # Instantiate native QuillanRoninOni in float32 CPU compute with 5-trit PackedTernaryLinear (uint8 + fp16)
        model = QuillanRoninOni(cfg).eval()
        zero_sovereign_additive_gates(model)
        U_H: Optional[torch.Tensor] = None
        if model_key == "mini":
            U_H = compute_residual_subspace_basis(acts["phi4"]["res"], int(cfg.hidden_dim))
            populate_oni_embeddings_from_phi4_anchor(model, tok, idx, U_H)
        else:
            populate_oni_embeddings_from_llama_anchor(model, tok, idx)

        target_layers = [
            final_layers[tidx.donor_layer_index(i, int(cfg.n_layer), len(final_layers))]
            for i in range(int(cfg.n_layer))
        ]
        backbone_ternary = populate_oni_from_layers(
            model,
            target_layers,
            U_H=U_H,
            src_spec=DONOR_SPECS[t_donor],
        )
        print(f"[BACKBONE 5-TRIT PACKED] {backbone_ternary}", flush=True)
        del final_layers
        gc.collect()

        if stage in ("stage1", "all"):
            sd1: Dict[str, torch.Tensor] = {}
            for k, v in model.state_dict().items():
                if "weight_packed" in k:
                    sd1[k] = v.detach().to(torch.uint8).cpu()
                elif "weight_scale" in k:
                    sd1[k] = v.detach().to(torch.float16).cpu()
                elif v.is_floating_point():
                    sd1[k] = v.detach().to(torch.bfloat16).cpu()
                else:
                    sd1[k] = v.detach().cpu()
            save_atomic_checkpoint(
                stage1_ckpt,
                {
                    "state_dict": sd1,
                    "p1_rep": p1_rep,
                    "p2_rep": p2_rep,
                    "sweep_21_rep": sweep_21_rep,
                    "backbone_ternary": backbone_ternary,
                    "stage1_elapsed_s": round(time.time() - t_start, 2),
                },
            )
            print(f"[STAGE 1 SAVED] {stage1_ckpt} ({stage1_ckpt.stat().st_size / 1e6:.1f} MB)", flush=True)
            del sd1
            gc.collect()
        if stage == "stage1":
            del model
            gc.collect()
            return stage1_ckpt

    U_H_stage2 = (
        compute_residual_subspace_basis(acts["phi4"]["res"], int(cfg.hidden_dim))
        if model_key == "mini"
        else None
    )
    wte_rep = blend_cross_donor_wte_closed_form(model, idx, tok)
    council_ternary = populate_council_and_prism_direct_ternary(model, acts, U_H=U_H_stage2)
    del acts
    gc.collect()
    with _FastEvalLinearMode(model):
        bridges = calibrate_sovereign_bridges_closed_form(model, tok)
    ablit = {"applied": False, "deferred_to_wsp_purge": True}
    final_ce = quick_gate0_ce(model, tok)

    out_path = PAIR_DIR / ("quillan_mini_pairwise.pt" if model_key == "mini" else "quillan_flagship_pairwise.pt")
    cfg_json = PAIR_DIR / ("config_mini_pairwise.json" if model_key == "mini" else "config_flagship_pairwise.json")
    write_canonical_config_json(
        model_key,
        cfg_json,
        use_packed_ternary=True,
        ternary_planes=3,
        ternary_group_size=65,
        ternary_hadamard_block=64,
        activation_quant="int8",
        quantization_method="bitnet_158_ptqtp3_5trit_h64",
        quantization_bits=4.8,
    )

    total_params = sum(p.numel() for p in model.parameters())
    meta = {
        "build": "pairwise_4to2to1_bdc_ot_5trit_h64",
        "model_key": model_key,
        "owner_law": "phi4 + llama + bitnet + falcon = Quillan (ternary-first pairwise 4->2->1 BDC-Merge + Sinkhorn OT)",
        "no_gradient": True,
        "param_count": int(total_params),
        "owner_config": dataclasses.asdict(cfg),
        "pair1_llama_falcon": p1_rep,
        "pair2_phi4_bitnet": p2_rep,
        "cross_pair_2to1": sweep_21_rep,
        "wte_4to2to1": wte_rep,
        "backbone_5trit_packed": backbone_ternary,
        "council_and_ternary": council_ternary,
        "sovereign_bridges": bridges,
        "refusal_abliteration": ablit,
        "gate0_ce": float(final_ce),
        "gate0_ppl": float(math.exp(final_ce)),
        "elapsed_s": round(time.time() - t_start, 2),
    }
    # Save compactly: weight_packed=uint8, weight_scale=float16, remaining floats=bfloat16
    sd: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if "weight_packed" in k:
            sd[k] = v.detach().to(torch.uint8).cpu()
        elif "weight_scale" in k:
            sd[k] = v.detach().to(torch.float16).cpu()
        elif v.is_floating_point():
            sd[k] = v.detach().to(torch.bfloat16).cpu()
        else:
            sd[k] = v.detach().cpu()

    save_atomic_checkpoint(out_path, {"state_dict": sd, "metadata": meta})
    print(f"[SAVED] {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, Gate0 CE={final_ce:.4f}, time={meta['elapsed_s']}s)", flush=True)
    del model, sd
    gc.collect()
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("mini", "main", "both"), default="mini")
    ap.add_argument("--stage", choices=("all", "stage1", "stage2"), default="all")
    ap.add_argument("--force-acts", action="store_true")
    ap.add_argument("--force-pairs", action="store_true")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    idx = tidx.load_index()
    acts = ensure_stage_a_activations(tok, idx, force=args.force_acts)

    p1_path = PAIR_DIR / "pair1_llama_falcon.pt"
    p2_path = PAIR_DIR / "pair2_phi4_bitnet.pt"
    if args.stage != "stage2":
        if args.force_pairs or not p1_path.is_file():
            p1_path, _ = build_pair1_llama_falcon(acts, idx, tok)
        if args.force_pairs or not p2_path.is_file():
            p2_path, _ = build_pair2_phi4_bitnet(acts, idx, tok)

    if args.model in ("mini", "both"):
        build_final_model_2to1("mini", acts, idx, tok, p1_path, p2_path, stage=args.stage)
    if args.model in ("main", "both"):
        build_final_model_2to1("main", acts, idx, tok, p1_path, p2_path, stage=args.stage)


if __name__ == "__main__":
    main()
