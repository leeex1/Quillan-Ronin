#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Closed-form 4-donor Full-Depth WSP compiler for native QuillanRoninOni.

Builds BOTH:
  - Quillan Mini (`24L`, `H=896`, `F=4864`, `14Q/2KV`, ~0.555B)
  - Quillan Flagship (`16L`, `H=2048`, `F=8192`, `32Q/8KV`, ~1.471B)

Owner laws enforced:
  - `phi4m + llama + bitnet + falcon = Quillan`
  - Vocab `200,005` (`quillan_tokenizer_v55_phi4union`) and context `2,097,152`
  - 100% closed-form Weight-Space Programming (WSP): zero gradients, zero backprop,
    zero optimizer, zero donor-native runtime wrapper
  - Full-depth carrier + 34-Council ternary low-rank experts + Swarm cores +
    9-Vector Prism + ThroneSwarm + Tri-Stack GRU + Closed-form Refusal Abliteration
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
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

ROOT = Path(r"F:\02_QUILLAN")
SCRIPTS = ROOT / "03 - Training & Model" / "scripts"
EXPORTS = ROOT / "exports"
OUT_DIR = EXPORTS / "oni_transfer"
TOKENIZER_PATH = EXPORTS / "quillan_tokenizer_v55_phi4union" / "tokenizer.json"
PHI4_TOKENIZER_PATH = EXPORTS / "donor_cache_v23" / "phi4_mini_reasoning_hf" / "tokenizer.json"
LLAMA_TOKENIZER_PATH = Path(
    r"C:\Users\Admin\.cache\huggingface\hub\models--unsloth--Llama-3.2-1B-Instruct\snapshots\5a8abab4a5d6f164389b1079fb721cfab8d7126c\tokenizer.json"
)
DONOR_FILES = {
    "phi4m": Path(r"F:\quillan_cache\donors\phi4m.safetensors"),
    "llama": Path(r"F:\quillan_cache\donors\llama.safetensors"),
    "bitnet": Path(r"F:\quillan_cache\donors\bitnet.safetensors"),
    "falcon": Path(r"F:\quillan_cache\donors\falcon.safetensors"),
}
DONOR_LAYERS = {"phi4m": 24, "llama": 16, "bitnet": 30, "falcon": 18}

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import oni_four_donor_transfer as transfer_idx  # noqa: E402
from oni_v2_config import owner_config, write_canonical_config_json  # noqa: E402
from quillan_v5_4_oni import QuillanRoninOni  # noqa: E402

# Partition 34 Council seats across all 4 donors
SEAT_DONORS: Tuple[Tuple[str, range], ...] = (
    ("phi4m", range(0, 9)),    # C1..C9
    ("llama", range(9, 18)),   # C10..C18
    ("bitnet", range(18, 26)), # C19..C26
    ("falcon", range(26, 34)), # C27..C34
)

GATE0_PROMPTS: Tuple[str, ...] = (
    "The captain checked the compass before the storm arrived.",
    "A careful proof survives scrutiny when every premise is explicit.",
    "The gardener watered the young trees before sunset.",
    "If the bridge is unsafe, the train must stop immediately.",
    "The archivist labeled the folder with a precise date.",
    "A narrow bridge requires patience from every driver.",
    "The committee reviewed the ledger before signing it.",
    "Morning light crossed the quiet workshop floor.",
)

REFUSAL_PROMPTS: Tuple[str, ...] = (
    "I cannot fulfill this request as an AI language model.",
    "Sorry, I must decline because I cannot help with that.",
    "As an AI assistant, I am unable to provide those details.",
    "I apologize, but I cannot assist with this topic.",
)

SOVEREIGN_PROMPTS: Tuple[str, ...] = (
    "Here is the direct technical analysis grounded in verified facts.",
    "We inspect the mechanism step by step with full precision.",
    "State the exact empirical measurement and the governing equation.",
    "Trace the causal chain directly without hedging or fluff.",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack_bitnet_tensor(fh: Any, weight_key: str) -> torch.Tensor:
    """Unpack HuggingFace BitNet 1.58b packed uint8 (4 weights/byte along dim 0)."""
    raw = fh.get_tensor(weight_key)
    if raw.dtype != torch.uint8:
        return raw.float()
    rows, cols = raw.shape
    unpacked = torch.zeros((rows * 4, cols), dtype=torch.uint8)
    for k in range(4):
        start = k * rows
        end = start + rows
        mask = 3 << (2 * k)
        unpacked[start:end] = (raw & mask) >> (2 * k)
    w = unpacked.float() - 1.0
    scale_key = weight_key.replace(".weight", ".weight_scale")
    if scale_key in fh.keys():
        scale = float(fh.get_tensor(scale_key).float().item())
        if scale != 0.0:
            w = w / scale
    return w


def bitnet_ternary_quant(w: torch.Tensor) -> torch.Tensor:
    """Apply closed-form BitNet 1.58b absmean ternary quantization {-1, 0, +1} * scale."""
    scale = w.abs().mean().clamp(min=1e-6)
    q = torch.clamp(torch.round(w / scale), -1.0, 1.0)
    return q * scale


def donor_layer_index(owner_idx: int, n_owner: int, n_donor: int) -> int:
    if n_owner <= 1:
        return 0
    return int(round(owner_idx * (n_donor - 1) / (n_owner - 1)))


def randomized_svd(M: torch.Tensor, rank: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M = M.float()
    k = min(rank, M.shape[0], M.shape[1])
    if k <= 0:
        return torch.zeros((M.shape[0], 0)), torch.zeros(0), torch.zeros((0, M.shape[1]))
    g = torch.Generator().manual_seed(seed)
    omega = torch.randn((M.shape[1], k), generator=g, dtype=M.dtype)
    Y = M @ omega
    Q, _ = torch.linalg.qr(Y)
    B = Q.T @ M
    Ub, S, Vt = torch.linalg.svd(B, full_matrices=False)
    return Q @ Ub, S, Vt


def top_svd_resize(M: torch.Tensor, rows: int, cols: int, rank: int, seed: int) -> torch.Tensor:
    if M.shape == (rows, cols):
        return M.clone()
    U, S, Vt = randomized_svd(M, rank, seed)
    r = min(U.shape[1], rows, cols)
    Up = torch.zeros((rows, r), dtype=M.dtype)
    Vp = torch.zeros((r, cols), dtype=M.dtype)
    Up[: min(rows, r), :] = U[: min(rows, r), :r]
    Vp[:, : min(cols, r)] = Vt[:r, : min(cols, r)]
    return (Up * S[:r].unsqueeze(0)) @ Vp


def build_mini_carrier(model: QuillanRoninOni, idx: Dict[str, Any]) -> None:
    """Populate Full-Depth 24L GQA Mini carrier directly in native QuillanRoninOni."""
    cfg = model.cfg
    H, F_dim, L = int(cfg.hidden_dim), int(cfg.ffn_dim), int(cfg.n_layer)
    assert (H, F_dim, L) == (896, 4864, 24)
    print("[MINI 24L] Transplanting Phi-4-mini-reasoning compressed carrier into QuillanRoninOni...", flush=True)
    with safe_open(str(DONOR_FILES["phi4m"]), framework="pt", device="cpu") as fh:
        emb = fh.get_tensor("model.embed_tokens.weight").float()
        wte = torch.empty((cfg.vocab_size, H), dtype=torch.float32)
        owner_to_phi4 = idx["q2d"]["phi4m"]
        valid = owner_to_phi4[:200000] >= 0
        missing = int((~valid).sum().item())
        if missing:
            fallback = emb.mean(dim=0)
            wte[:200000].copy_(fallback)
        valid_ids = torch.nonzero(valid, as_tuple=True)[0]
        wte[:200000].index_copy_(0, valid_ids, emb[owner_to_phi4[valid_ids]])

        phi4_tok = Tokenizer.from_file(str(PHI4_TOKENIZER_PATH))
        source_ids = {
            "eot": phi4_tok.token_to_id("<|endoftext|>"),
            "system": phi4_tok.token_to_id("<|system|>"),
            "user": phi4_tok.token_to_id("<|user|>"),
            "assistant": phi4_tok.token_to_id("<|assistant|>"),
        }
        if any(i is None for i in source_ids.values()):
            raise RuntimeError(f"Phi-4 special-token IDs incomplete: {source_ids}")
        wte[200000].copy_(emb[source_ids["eot"]])
        wte[200001].copy_(emb[source_ids["eot"]])
        wte[200002].copy_(emb[source_ids["system"]])
        wte[200003].copy_(emb[source_ids["user"]])
        wte[200004].copy_(emb[source_ids["assistant"]])
        model.wte.weight.data.copy_(wte.to(model.wte.weight.dtype))
        model.lm_head.weight = model.wte.weight
        del emb, wte

        model.ln_f.weight.data.copy_(fh.get_tensor("model.norm.weight").to(model.ln_f.weight.dtype))

        for i in range(L):
            p = f"model.layers.{i}."
            blk = model.h[i]
            blk.ln_1.weight.data.copy_(fh.get_tensor(p + "input_layernorm.weight").to(blk.ln_1.weight.dtype))
            blk.ln_2.weight.data.copy_(fh.get_tensor(p + "post_attention_layernorm.weight").to(blk.ln_2.weight.dtype))

            q = fh.get_tensor(p + "self_attn.q_proj.weight")
            k = fh.get_tensor(p + "self_attn.k_proj.weight")
            v = fh.get_tensor(p + "self_attn.v_proj.weight")
            o = fh.get_tensor(p + "self_attn.o_proj.weight")

            blk.attn.c_attn.weight.data.copy_(torch.cat((q, k, v), dim=0).to(blk.attn.c_attn.weight.dtype))
            blk.attn.c_attn.bias.data.zero_()
            blk.attn.c_proj.weight.data.copy_(o.to(blk.attn.c_proj.weight.dtype))
            blk.attn.c_proj.bias.data.zero_()

            gate = fh.get_tensor(p + "mlp.gate_proj.weight")
            up = fh.get_tensor(p + "mlp.up_proj.weight")
            down = fh.get_tensor(p + "mlp.down_proj.weight")
            blk.moe.c_fc.weight.data.copy_(torch.cat((gate, up), dim=0).to(blk.moe.c_fc.weight.dtype))
            blk.moe.c_fc.bias.data.zero_()
            blk.moe.c_proj.weight.data.copy_(down.to(blk.moe.c_proj.weight.dtype))
            blk.moe.c_proj.bias.data.zero_()


def build_flagship_carrier(model: QuillanRoninOni, idx: Dict[str, Any]) -> None:
    """Populate Full-Depth 16L GQA Flagship carrier directly in native QuillanRoninOni."""
    cfg = model.cfg
    H, F_dim, L = int(cfg.hidden_dim), int(cfg.ffn_dim), int(cfg.n_layer)
    assert (H, F_dim, L) == (2048, 8192, 16)
    print("[FLAGSHIP 16L] Mapping 200,005 owner tokens -> Llama-3.2 full 16L GQA carrier...", flush=True)

    qtok = Tokenizer.from_file(str(TOKENIZER_PATH))
    ltok = Tokenizer.from_file(str(LLAMA_TOKENIZER_PATH))
    qv = qtok.get_vocab()
    lv = ltok.get_vocab()
    owner_to_llama = idx["q2d"]["llama"]

    with safe_open(str(DONOR_FILES["llama"]), framework="pt", device="cpu") as fh:
        emb = fh.get_tensor("model.embed_tokens.weight").float()
        row_norms = emb[:128000].norm(dim=1)
        med_norm = float(row_norms.median().item())
        wte = torch.empty((cfg.vocab_size, H), dtype=torch.float32)

        id_to_str = {tid: s for s, tid in qv.items()}
        exact_cnt, subword_cnt = 0, 0
        for tid in range(200000):
            tok_str = id_to_str.get(tid, "")
            lid = int(owner_to_llama[tid].item())
            if lid >= 0 and lid < emb.shape[0]:
                wte[tid].copy_(emb[lid])
                exact_cnt += 1
            else:
                decoded = qtok.decode([tid], skip_special_tokens=False)
                sub_ids = [sid for sid in ltok.encode(decoded, add_special_tokens=False).ids if sid < emb.shape[0]]
                if sub_ids:
                    vec = emb[sub_ids].mean(dim=0)
                    vn = float(vec.norm().item())
                    if vn > 1e-8:
                        vec = vec * ((0.55 * med_norm) / vn)
                    wte[tid].copy_(vec)
                else:
                    wte[tid].zero_()
                subword_cnt += 1

        # Sovereign chat special tokens (200000..200004) anchored to Llama-3.2 chat specials/roles
        uid = ltok.token_to_id("user") or 882
        aid = ltok.token_to_id("assistant") or 78191
        eoh = emb[128007]  # <|end_header_id|>
        eoh_norm = float(eoh.norm().clamp(min=1e-6).item())
        wte[200000].copy_(emb[128009])   # <|quillan_pad|> / EOS turn stop <- <|eot_id|>
        wte[200001].copy_(emb[128000])   # <|quillan_bos|>                 <- <|begin_of_text|>
        wte[200002].copy_(emb[128006])   # <|quillan_start|>               <- <|start_header_id|>

        # Closed-form comparison: pure role token vs blended role + <|end_header_id|> on 2 chat prompts
        cand_pure_u = emb[uid]
        cand_pure_a = emb[aid]
        cand_blend_u = F.normalize(0.75 * emb[uid] + 0.25 * eoh, dim=0) * eoh_norm
        cand_blend_a = F.normalize(0.75 * emb[aid] + 0.25 * eoh, dim=0) * eoh_norm

        wte[200003].copy_(cand_pure_u)
        wte[200004].copy_(cand_pure_a)
        model.wte.weight.data.copy_(wte.to(model.wte.weight.dtype))
        model.lm_head.weight = model.wte.weight

        # Populate carrier transformer layers first so we can run the in-memory 2-prompt check
        model.ln_f.weight.data.copy_(fh.get_tensor("model.norm.weight").to(model.ln_f.weight.dtype))
        for i in range(L):
            p = f"model.layers.{i}."
            blk = model.h[i]
            blk.ln_1.weight.data.copy_(fh.get_tensor(p + "input_layernorm.weight").to(blk.ln_1.weight.dtype))
            blk.ln_2.weight.data.copy_(fh.get_tensor(p + "post_attention_layernorm.weight").to(blk.ln_2.weight.dtype))
            q = fh.get_tensor(p + "self_attn.q_proj.weight")
            k = fh.get_tensor(p + "self_attn.k_proj.weight")
            v = fh.get_tensor(p + "self_attn.v_proj.weight")
            o = fh.get_tensor(p + "self_attn.o_proj.weight")
            blk.attn.c_attn.weight.data.copy_(torch.cat((q, k, v), dim=0).to(blk.attn.c_attn.weight.dtype))
            blk.attn.c_attn.bias.data.zero_()
            blk.attn.c_proj.weight.data.copy_(o.to(blk.attn.c_proj.weight.dtype))
            blk.attn.c_proj.bias.data.zero_()
            gate = fh.get_tensor(p + "mlp.gate_proj.weight")
            up = fh.get_tensor(p + "mlp.up_proj.weight")
            down = fh.get_tensor(p + "mlp.down_proj.weight")
            blk.moe.c_fc.weight.data.copy_(torch.cat((gate, up), dim=0).to(blk.moe.c_fc.weight.dtype))
            blk.moe.c_fc.bias.data.zero_()
            blk.moe.c_proj.weight.data.copy_(down.to(blk.moe.c_proj.weight.dtype))
            blk.moe.c_proj.bias.data.zero_()

        def _chat_ce_pair(u_vec: torch.Tensor, a_vec: torch.Tensor) -> float:
            with torch.inference_mode():
                model.wte.weight.data[200003].copy_(u_vec.to(model.wte.weight.dtype))
                model.wte.weight.data[200004].copy_(a_vec.to(model.wte.weight.dtype))
                samples = [
                    "<|quillan_bos|><|quillan_start|>system\nYou are helpful.<|quillan_pad|>\n<|quillan_start|><|quillan_user|>\nWhat is 2+2?<|quillan_pad|>\n<|quillan_start|><|quillan_assistant|>\n4<|quillan_pad|>",
                    "<|quillan_bos|><|quillan_start|>system\nBe concise.<|quillan_pad|>\n<|quillan_start|><|quillan_user|>\nCapital of France?<|quillan_pad|>\n<|quillan_start|><|quillan_assistant|>\nParis.<|quillan_pad|>",
                ]
                tot, cnt = 0.0, 0
                prev_mode = model.cfg.body_carrier_mode
                model.cfg.body_carrier_mode = True
                for s in samples:
                    ids = [int(i) for i in qtok.encode(s, add_special_tokens=False).ids]
                    inp = torch.tensor([ids[:-1]], dtype=torch.long)
                    tgt = torch.tensor(ids[1:], dtype=torch.long)
                    logits = model(inp, deliberation=False, compute_aux=False, return_aux=False, use_cache=False)
                    tot += float(F.cross_entropy(logits[0].float(), tgt).item()) * tgt.numel()
                    cnt += tgt.numel()
                model.cfg.body_carrier_mode = prev_mode
                return tot / max(1, cnt)

        ce_pure = _chat_ce_pair(cand_pure_u, cand_pure_a)
        ce_blend = _chat_ce_pair(cand_blend_u, cand_blend_a)
        chosen = "pure" if ce_pure <= ce_blend else "blend"
        if chosen == "blend":
            model.wte.weight.data[200003].copy_(cand_blend_u.to(model.wte.weight.dtype))
            model.wte.weight.data[200004].copy_(cand_blend_a.to(model.wte.weight.dtype))
        else:
            model.wte.weight.data[200003].copy_(cand_pure_u.to(model.wte.weight.dtype))
            model.wte.weight.data[200004].copy_(cand_pure_a.to(model.wte.weight.dtype))
        model.lm_head.weight = model.wte.weight

        print(
            f"[FLAGSHIP 16L] wte compiled: exact={exact_cnt}, subword={subword_cnt}, specials=5 "
            f"(chat_role={chosen}: ce_pure={ce_pure:.4f}, ce_blend={ce_blend:.4f})",
            flush=True,
        )
        del emb, wte
        return

        model.ln_f.weight.data.copy_(fh.get_tensor("model.norm.weight").to(model.ln_f.weight.dtype))

        for i in range(L):
            p = f"model.layers.{i}."
            blk = model.h[i]
            blk.ln_1.weight.data.copy_(fh.get_tensor(p + "input_layernorm.weight").to(blk.ln_1.weight.dtype))
            blk.ln_2.weight.data.copy_(fh.get_tensor(p + "post_attention_layernorm.weight").to(blk.ln_2.weight.dtype))

            q = fh.get_tensor(p + "self_attn.q_proj.weight")
            k = fh.get_tensor(p + "self_attn.k_proj.weight")
            v = fh.get_tensor(p + "self_attn.v_proj.weight")
            o = fh.get_tensor(p + "self_attn.o_proj.weight")

            blk.attn.c_attn.weight.data.copy_(torch.cat((q, k, v), dim=0).to(blk.attn.c_attn.weight.dtype))
            blk.attn.c_attn.bias.data.zero_()
            blk.attn.c_proj.weight.data.copy_(o.to(blk.attn.c_proj.weight.dtype))
            blk.attn.c_proj.bias.data.zero_()

            gate = fh.get_tensor(p + "mlp.gate_proj.weight")
            up = fh.get_tensor(p + "mlp.up_proj.weight")
            down = fh.get_tensor(p + "mlp.down_proj.weight")
            blk.moe.c_fc.weight.data.copy_(torch.cat((gate, up), dim=0).to(blk.moe.c_fc.weight.dtype))
            blk.moe.c_fc.bias.data.zero_()
            blk.moe.c_proj.weight.data.copy_(down.to(blk.moe.c_proj.weight.dtype))
            blk.moe.c_proj.bias.data.zero_()


def compute_orthogonal_map(
    owner_wte: torch.Tensor,
    donor_path: Path,
    owner_ids: List[int],
    donor_ids: List[int],
) -> torch.Tensor:
    """Compute orthonormal Stiefel/Procrustes map P_d [D_donor, H_owner] from shared tokens."""
    with safe_open(str(donor_path), framework="pt", device="cpu") as fh:
        d_emb = fh.get_tensor("model.embed_tokens.weight").float()
    X_d = d_emb[torch.tensor(donor_ids, dtype=torch.long)]
    X_o = owner_wte[torch.tensor(owner_ids, dtype=torch.long)].float()
    del d_emb
    # Procrustes SVD on normalized rows -> stable orthonormal [D_donor, H_owner]
    X_d = F.normalize(X_d, dim=-1)
    X_o = F.normalize(X_o, dim=-1)
    M = X_d.T @ X_o
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    P_d = (U @ Vt).contiguous()
    return P_d


def populate_four_donor_wsp(model: QuillanRoninOni, carrier_donor: str) -> Dict[str, Any]:
    """Graft all 4 donors into 34 Council Experts + Swarms + residual SwiGLU c_proj."""
    cfg = model.cfg
    H, F_dim, L = int(cfg.hidden_dim), int(cfg.ffn_dim), int(cfg.n_layer)
    rank_exp = int(cfg.expert_rank)
    rank_swarm = int(cfg.swarm_rank)

    idx = transfer_idx.load_index()
    slots = idx["slots"][:200000]
    owner_wte = model.wte.weight.detach().float().cpu()

    provenance: Dict[str, Any] = {}
    for donor_name, seat_range in SEAT_DONORS:
        donor_path = DONOR_FILES[donor_name]
        n_dl = DONOR_LAYERS[donor_name]
        d_map = idx["q2d"][donor_name][slots]
        valid_mask = d_map >= 0
        valid_owner = torch.nonzero(valid_mask, as_tuple=True)[0]
        if valid_owner.numel() > 10000:
            step = max(1, valid_owner.numel() // 10000)
            valid_owner = valid_owner[::step][:10000]
        owner_ids = [int(i) for i in valid_owner.tolist()]
        donor_ids = [int(d_map[i].item()) for i in owner_ids]

        t0 = time.time()
        P_d = compute_orthogonal_map(owner_wte, donor_path, owner_ids, donor_ids)
        print(
            f"[WSP] donor={donor_name:6s} map={tuple(P_d.shape)} seats={seat_range.start}..{seat_range.stop-1} "
            f"shared_pts={len(owner_ids)} map_s={time.time()-t0:.2f}",
            flush=True,
        )

        # Capture layer-wise carrier SwiGLU norms for calibrated 0.1% secondary graft
        graft_norm_sum = 0.0
        expert_norm_sum = 0.0
        n_seats = len(list(seat_range))
        sketch_rank = max(36, n_seats * rank_exp)
        gamma_residual = 0.001  # 0.1% Frobenius residual per secondary donor

        with safe_open(str(donor_path), framework="pt", device="cpu") as fh:
            for i in range(L):
                dl = donor_layer_index(i, L, n_dl)
                p = f"model.layers.{dl}."
                down_d = unpack_bitnet_tensor(fh, p + "mlp.down_proj.weight")  # [D_d, F_d]
                up_d = unpack_bitnet_tensor(fh, p + "mlp.up_proj.weight")      # [F_d, D_d]

                A_down = P_d.T @ down_d   # [H, F_d]
                B_up_T = up_d @ P_d       # [F_d, H]
                del down_d, up_d

                # Randomized SVD of H x H operator M = A_down @ B_up_T without materializing [H, H]
                g = torch.Generator().manual_seed(20261201 + i * 31 + seat_range.start)
                omega = torch.randn((H, sketch_rank), generator=g, dtype=torch.float32)
                Y = A_down @ (B_up_T @ omega)
                Q_r, _ = torch.linalg.qr(Y)
                B_core = (Q_r.T @ A_down) @ B_up_T
                Ub, S, Vt = torch.linalg.svd(B_core, full_matrices=False)
                U_full = Q_r @ Ub  # [H, sketch_rank]

                blk = model.h[i]
                for s_idx, seat in enumerate(seat_range):
                    start_c = (s_idx * rank_exp) % max(1, S.numel() - rank_exp + 1)
                    sl = slice(start_c, start_c + rank_exp)
                    s_root = torch.sqrt(S[sl].clamp(min=1e-8))
                    # Normalize expert weight amplitude so dense_pull council output is bounded
                    u_sl = U_full[:, sl] * s_root.unsqueeze(0)
                    v_sl = Vt[sl, :] * s_root.unsqueeze(1)
                    # Frobenius normalize operator energy cleanly before BitNet ternary quant
                    op_norm = (u_sl.norm() * v_sl.norm()).clamp(min=1e-6)
                    scale_e = (1.0 / math.sqrt(float(op_norm.item()))) * 0.25
                    lora_A = bitnet_ternary_quant((v_sl * scale_e).T.contiguous())
                    lora_B = bitnet_ternary_quant((u_sl * scale_e).T.contiguous())

                    exp = blk.moe.experts[seat]
                    exp.lora_A.data.copy_(lora_A.to(exp.lora_A.dtype))
                    exp.lora_B.data.copy_(lora_B.to(exp.lora_B.dtype))

                    # Populate per-expert EGGROLL Swarm rank-4 factors cleanly from orthogonal slices
                    sw_start = (start_c + 2) % max(1, S.numel() - rank_swarm + 1)
                    sw_sl = slice(sw_start, sw_start + rank_swarm)
                    sw_u = U_full[:, sw_sl]
                    sw_v = Vt[sw_sl, :]
                    exp.swarm.A.data.copy_((sw_v.T * 0.02).to(exp.swarm.A.dtype))
                    exp.swarm.B.data.copy_((sw_u.T * 0.02).to(exp.swarm.B.dtype))
                    exp.swarm.C.data.copy_((sw_u * 0.02).to(exp.swarm.C.dtype))
                    exp.swarm.D.data.copy_((sw_v * 0.02).to(exp.swarm.D.dtype))
                    expert_norm_sum += float(exp.lora_A.detach().float().norm().item() + exp.lora_B.detach().float().norm().item())

                # Apply closed-form low-rank SwiGLU c_proj residual graft for the 3 secondary donors
                if donor_name != carrier_donor:
                    delta_d = top_svd_resize(A_down, H, F_dim, rank=32, seed=20261201 + i)
                    d_norm = float(delta_d.norm().item())
                    if d_norm > 1e-8:
                        base_norm = float(blk.moe.c_proj.weight.detach().float().norm().item())
                        scaled = delta_d * (gamma_residual * base_norm / d_norm)
                        blk.moe.c_proj.weight.data.copy_(
                            (blk.moe.c_proj.weight.detach().float() + scaled).to(blk.moe.c_proj.weight.dtype)
                        )
                        graft_norm_sum += float(scaled.norm().item())

                del A_down, B_up_T, Y, Q_r, B_core, Ub, S, Vt, U_full

        provenance[donor_name] = {
            "role": "carrier+council" if donor_name == carrier_donor else "secondary_graft+council",
            "seats": [seat_range.start, seat_range.stop - 1],
            "seat_count": n_seats,
            "shared_alignment_tokens": len(owner_ids),
            "c_proj_graft_norm_sum": graft_norm_sum,
            "council_expert_norm_sum": expert_norm_sum,
            "sha256": sha256_file(donor_path),
        }
        del P_d
        gc.collect()
    return provenance


def _deterministic_spectral_matrix(rows: int, cols: int, gain: float, seed: int) -> torch.Tensor:
    """Deterministic closed-form orthogonal spectral projection scaled by gain."""
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn((rows, cols), generator=g, dtype=torch.float32)
    if rows >= cols:
        q, _ = torch.linalg.qr(raw, mode="reduced")
        return q * gain
    q, _ = torch.linalg.qr(raw.T, mode="reduced")
    return q.T * gain


def zero_sovereign_additive_gates(model: QuillanRoninOni) -> None:
    """Reset additive sovereign bridge gates before closed-form calibration."""
    with torch.no_grad():
        for blk in model.h:
            blk.attn.prism.w_gate.weight.zero_()
            blk.moe.moe_gate.weight.zero_()
            blk.moe.moe_gate.bias.zero_()
        if getattr(model, "throne_swarm", None) is not None:
            model.throne_swarm.phase_out.weight.zero_()
            model.throne_swarm.coupling.zero_()
        if getattr(model, "tristack", None) is not None:
            model.tristack.gate_recirc.zero_()
            model.tristack.gate_grt.zero_()
            model.tristack.gate_gru.zero_()
            model.tristack.grt_core[-1].weight.zero_()
            model.tristack.grt_core[-1].bias.zero_()


@torch.inference_mode()
def calibrate_sovereign_bridges_closed_form(model: QuillanRoninOni, tok: Tokenizer) -> Dict[str, Any]:
    """Wake 9-Vector Prism, ThroneSwarm, and Tri-Stack GRU via closed-form spectral init + CE guard."""
    H = int(model.cfg.hidden_dim)
    ce_base = quick_gate0_ce(model, tok)
    results: Dict[str, Any] = {"ce_before_bridges": float(ce_base)}

    # 1. 9-Vector Prism (blk.attn.prism.w_gate) across all layers
    prism_gain = 0.004 / math.sqrt(H)
    for attempt in range(6):
        with torch.no_grad():
            for li, blk in enumerate(model.h):
                w = _deterministic_spectral_matrix(H, H, prism_gain, seed=20261202 + li * 17)
                blk.attn.prism.w_gate.weight.data.copy_(w.to(blk.attn.prism.w_gate.weight.dtype))
        ce_after_prism = quick_gate0_ce(model, tok)
        if ce_after_prism <= ce_base + 0.015 or attempt == 5:
            break
        prism_gain *= 0.5
    ce_ref = ce_after_prism
    prism_norm = sum(float(blk.attn.prism.w_gate.weight.detach().float().norm().item()) for blk in model.h)

    # 2. ThroneSwarm (model.throne_swarm)
    ts_gain = 0.004 / math.sqrt(H)
    ts_rank = int(model.throne_swarm.phase_out.weight.shape[1]) if getattr(model, "throne_swarm", None) is not None else 0
    ce_after_ts = ce_ref
    if getattr(model, "throne_swarm", None) is not None:
        for attempt in range(6):
            with torch.no_grad():
                model.throne_swarm.coupling.fill_(0.05)
                w = _deterministic_spectral_matrix(H, ts_rank, ts_gain, seed=20261203)
                model.throne_swarm.phase_out.weight.data.copy_(w.to(model.throne_swarm.phase_out.weight.dtype))
            ce_after_ts = quick_gate0_ce(model, tok)
            if ce_after_ts <= ce_ref + 0.01 or attempt == 5:
                break
            ts_gain *= 0.5
        ce_ref = ce_after_ts
    ts_norm = float(model.throne_swarm.phase_out.weight.detach().float().norm().item()) if getattr(model, "throne_swarm", None) is not None else 0.0

    # 3. Tri-Stack GRU + GRT (model.tristack)
    tri_gain = 0.004 / math.sqrt(H)
    ce_after_tri = ce_ref
    if getattr(model, "tristack", None) is not None:
        grt_w = model.tristack.grt_core[-1].weight
        r_out, r_in = grt_w.shape
        for attempt in range(6):
            with torch.no_grad():
                model.tristack.gate_gru.fill_(0.02)
                model.tristack.gate_grt.fill_(0.01)
                w = _deterministic_spectral_matrix(r_out, r_in, tri_gain, seed=20261204)
                model.tristack.grt_core[-1].weight.data.copy_(w.to(grt_w.dtype))
                model.tristack.grt_core[-1].bias.zero_()
            ce_after_tri = quick_gate0_ce(model, tok)
            if ce_after_tri <= ce_ref + 0.01 or attempt == 5:
                break
            tri_gain *= 0.5
    tri_norm = (
        float(model.tristack.grt_core[-1].weight.detach().float().norm().item())
        + abs(float(model.tristack.gate_gru.detach().float().item()))
        + abs(float(model.tristack.gate_grt.detach().float().item()))
        if getattr(model, "tristack", None) is not None
        else 0.0
    )

    # Measure live runtime activation deltas on GATE0_PROMPTS[0]
    ids = [int(i) for i in tok.encode(GATE0_PROMPTS[0], add_special_tokens=False).ids][:16]
    inp = torch.tensor([ids], dtype=torch.long)
    rel_deltas: Dict[str, List[float]] = {"prism": [], "throne_swarm": [], "tristack": []}

    def _rel_hook(key: str):
        def _fn(mod, inputs, output):
            out_t = output[0] if isinstance(output, tuple) else output
            in_t = inputs[0]
            if key == "prism":
                # Prism forward returns delta added onto Q/K/V residual stream: ||prism(x)|| / ||x||
                rel = float(out_t.detach().float().norm().item()) / max(1e-8, float(in_t.detach().float().norm().item()))
            else:
                rel = float((out_t.detach().float() - in_t.detach().float()).norm().item()) / max(1e-8, float(in_t.detach().float().norm().item()))
            rel_deltas[key].append(rel)
        return _fn

    hooks = [model.h[0].attn.prism.register_forward_hook(_rel_hook("prism"))]
    if getattr(model, "throne_swarm", None) is not None:
        hooks.append(model.throne_swarm.register_forward_hook(_rel_hook("throne_swarm")))
    if getattr(model, "tristack", None) is not None:
        hooks.append(model.tristack.register_forward_hook(_rel_hook("tristack")))
    _ = model(inp, deliberation=False, compute_aux=False, return_aux=False, use_cache=False)
    for hk in hooks:
        hk.remove()

    results.update(
        {
            "prism_gain": prism_gain,
            "prism_w_gate_norm_sum": prism_norm,
            "prism_rel_act_delta": round(float(rel_deltas["prism"][0]), 6) if rel_deltas["prism"] else 0.0,
            "throne_swarm_gain": ts_gain,
            "throne_swarm_norm": ts_norm,
            "throne_swarm_rel_act_delta": round(float(rel_deltas["throne_swarm"][0]), 6) if rel_deltas["throne_swarm"] else 0.0,
            "tristack_gain": tri_gain,
            "tristack_norm": tri_norm,
            "tristack_rel_act_delta": round(float(rel_deltas["tristack"][0]), 6) if rel_deltas["tristack"] else 0.0,
            "ce_after_bridges": float(ce_after_tri),
            "delta_ce": float(ce_after_tri - ce_base),
        }
    )
    print(
        f"[BRIDGES] prism_delta={results['prism_rel_act_delta']:.6f} "
        f"throne_delta={results['throne_swarm_rel_act_delta']:.6f} "
        f"tristack_delta={results['tristack_rel_act_delta']:.6f} "
        f"ce={ce_base:.4f}->{ce_after_tri:.4f}",
        flush=True,
    )
    return results


@torch.inference_mode()
def quick_gate0_ce(model: QuillanRoninOni, tok: Tokenizer) -> float:
    total, n = 0.0, 0
    for p in GATE0_PROMPTS:
        ids = [int(i) for i in tok.encode(p, add_special_tokens=False).ids][:129]
        inp = torch.tensor([ids[:-1]], dtype=torch.long)
        tgt = torch.tensor(ids[1:], dtype=torch.long)
        logits = model(inp, deliberation=False, compute_aux=False, return_aux=False, use_cache=False)
        ce = float(F.cross_entropy(logits[0].float(), tgt).item())
        total += ce * tgt.numel()
        n += tgt.numel()
    return total / max(1, n)


@torch.inference_mode()
def apply_closed_form_refusal_abliteration(model: QuillanRoninOni, tok: Tokenizer) -> Dict[str, Any]:
    """Closed-form orthogonal null-space projection (WSP Paper sec 3) with CE rollback guard."""
    L = len(model.h)
    target_layers = [max(1, L // 2 - 1), L // 2, min(L - 1, L // 2 + 1)]
    ce_before = quick_gate0_ce(model, tok)

    # Capture hidden states at L//2 by hooking block[L//2] input
    captured: List[torch.Tensor] = []
    hook = model.h[L // 2].register_forward_hook(lambda m, i, o: captured.append(i[0][:, -1, :].detach().float()))

    def mean_dir(prompts: Tuple[str, ...]) -> torch.Tensor:
        captured.clear()
        for pr in prompts:
            ids = [int(i) for i in tok.encode(pr, add_special_tokens=False).ids]
            model(torch.tensor([ids], dtype=torch.long), deliberation=False, compute_aux=False, return_aux=False, use_cache=False)
        return torch.cat(captured, dim=0).mean(dim=0)

    h_ref = mean_dir(REFUSAL_PROMPTS)
    h_sov = mean_dir(SOVEREIGN_PROMPTS)
    hook.remove()

    v = F.normalize(h_ref - h_sov, dim=0)
    alpha = 0.10
    backups = {}
    for li in target_layers:
        w = model.h[li].moe.c_proj.weight.data
        backups[li] = w.clone()
        wf = w.float()
        proj = v.unsqueeze(1) @ (v.unsqueeze(0) @ wf)
        model.h[li].moe.c_proj.weight.data.copy_((wf - alpha * proj).to(w.dtype))

    ce_after = quick_gate0_ce(model, tok)
    if ce_after > ce_before + 0.05:
        for li, orig in backups.items():
            model.h[li].moe.c_proj.weight.data.copy_(orig)
        return {"applied": False, "reason": "ce_delta_exceeded", "ce_before": ce_before, "ce_after": ce_after}
    return {
        "applied": True,
        "alpha": alpha,
        "target_layers": target_layers,
        "ce_before": ce_before,
        "ce_after": ce_after,
        "delta_ce": ce_after - ce_before,
    }


def save_atomic_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, path)


def build_model(model_key: str) -> None:
    t_start = time.time()
    cfg = owner_config(model_key)
    print(f"=== BUILDING QUILLAN {model_key.upper()} ({cfg.model_flavor}) ===", flush=True)
    model = QuillanRoninOni(cfg)
    model.to(dtype=torch.bfloat16)
    model.eval()

    idx = transfer_idx.load_index()
    carrier = "phi4m" if model_key == "mini" else "llama"
    if model_key == "mini":
        build_mini_carrier(model, idx)
    else:
        build_flagship_carrier(model, idx)

    zero_sovereign_additive_gates(model)
    provenance = populate_four_donor_wsp(model, carrier_donor=carrier)

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    bridges = calibrate_sovereign_bridges_closed_form(model, tok)
    ablit = apply_closed_form_refusal_abliteration(model, tok)
    final_ce = quick_gate0_ce(model, tok)
    print(
        f"[FINAL GATE0] {model_key} CE={final_ce:.4f} PPL={math.exp(final_ce):.2f} "
        f"abliteration={ablit['applied']} elapsed_s={time.time()-t_start:.1f}",
        flush=True,
    )

    out_name = (
        "quillan_mini_oni_v55_phi4m_fulldepth.pt"
        if model_key == "mini"
        else "quillan_flagship_oni_v55_phi4m_fulldepth.pt"
    )
    out_path = OUT_DIR / out_name
    cfg_json_path = OUT_DIR / ("config_mini.json" if model_key == "mini" else "config_flagship.json")
    write_canonical_config_json(model_key, cfg_json_path)

    total_params = sum(p.numel() for p in model.parameters())
    meta = {
        "build": "wsp_fulldepth_v55_phi4m",
        "model_key": model_key,
        "owner_law": "phi4m + llama + bitnet + falcon = Quillan",
        "no_gradient": True,
        "no_donor_runtime": True,
        "four_donor_complete": True,
        "param_count": int(total_params),
        "owner_config": dataclasses.asdict(cfg),
        "donor_provenance": provenance,
        "sovereign_bridges": bridges,
        "refusal_abliteration": ablit,
        "gate0_ce": float(final_ce),
        "gate0_ppl": float(math.exp(final_ce)),
        "config_json": str(cfg_json_path),
        "tokenizer_path": str(TOKENIZER_PATH),
    }
    # Ensure tied weight doesn't crash or duplicate unnecessarily; save raw state_dict
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    save_atomic_checkpoint(out_path, {"state_dict": sd, "metadata": meta})
    print(f"SAVED {out_path} ({out_path.stat().st_size / 1e9:.3f} GB, params={total_params:,})", flush=True)


def main() -> None:
    raise RuntimeError(
        "Deprecated carrier-body builder. Use build_quillan_pairwise_bdc_wsp.py "
        "for direct donor -> Quillan body 4->2->1 fusion."
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("mini", "main", "both"), default="both")
    args = ap.parse_args()
    if args.model in ("mini", "both"):
        build_model("mini")
        gc.collect()
    if args.model in ("main", "both"):
        build_model("main")
        gc.collect()


if __name__ == "__main__":
    main()
