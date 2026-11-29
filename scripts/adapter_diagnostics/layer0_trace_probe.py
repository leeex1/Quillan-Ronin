#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare bounded C++ layer-0 trace against authoritative Python layer-0 ops."""

from __future__ import annotations

import argparse
import array
import json
import math
import struct
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

import qbin_logit_differential as qld
from quillan_sovereign_bitnet import _apply_rotary_pos_emb, _compute_ntk_rope_cos_sin

FIELDS = [
    "embed",
    "norm",
    "q",
    "k",
    "v",
    "q_rope",
    "k_rope",
    "scores",
    "weights",
    "context",
    "o_proj",
    "attn_residual",
    "post_norm",
    "gate",
    "up",
    "down",
    "ffn_residual",
]

TRACE_PATHS = {
    "mini": Path(
        r"F:\02_QUILLAN\exports\diagnostics\diag_mini_qwen_tok151648_vocab151648_source_qwen_run5_RHT_ACTQ_CTX_LAYER0TRACE_NOFMA_NONCANONICAL.trace"
    ),
    "main": Path(
        r"F:\02_QUILLAN\exports\diagnostics\diag_main_llama_tok151648_vocab151648_source_llama_run4_RHT_ACTQ_CTX_LAYER0TRACE_NOFMA_NONCANONICAL.trace"
    ),
}


def read_trace(path: Path):
    raw = path.read_bytes()
    hdr = struct.unpack_from("<11I", raw, 0)
    magic, version, ntok, h, qdim, kvdim, ffn, heads, kvheads, hd, fpt = hdr
    if magic != 0x30544C51 or version != 1:
        raise ValueError(f"bad layer0 trace header: {hdr[:2]}")
    vals = array.array("f")
    vals.frombytes(raw[44:])
    if sys.byteorder != "little":
        vals.byteswap()
    data = torch.tensor(vals, dtype=torch.float32)
    if data.numel() % fpt:
        raise ValueError(f"trace float count {data.numel()} not divisible by fpt {fpt}")
    slots = data.numel() // fpt
    if slots < ntok:
        raise ValueError(f"trace slots {slots} < prompt tokens {ntok}")
    data = data[: ntok * fpt].view(ntok, fpt)
    return {
        "ntok": ntok,
        "h": h,
        "qdim": qdim,
        "kvdim": kvdim,
        "ffn": ffn,
        "heads": heads,
        "kvheads": kvheads,
        "hd": hd,
        "fpt": fpt,
        "data": data.view(ntok, fpt),
    }


def field_slices(meta):
    h, qd, kvd, ffn = meta["h"], meta["qdim"], meta["kvdim"], meta["ffn"]
    score_slots = meta["heads"] * 64  # runtime ctx used for C++ trace
    offs = {}
    o = 0
    sizes = {}
    for name, n in [
        ("embed", h),
        ("norm", h),
        ("q", qd),
        ("k", kvd),
        ("v", kvd),
        ("q_rope", qd),
        ("k_rope", kvd),
        ("scores", score_slots),
        ("weights", score_slots),
        ("context", qd),
        ("o_proj", h),
        ("attn_residual", h),
        ("post_norm", h),
        ("gate", ffn),
        ("up", ffn),
        ("down", h),
        ("ffn_residual", h),
    ]:
        offs[name] = o
        sizes[name] = n
        o += n
    if o != meta["fpt"]:
        raise ValueError(f"field layout {o} != trace fpt {meta['fpt']}")
    return offs, sizes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", choices=sorted(TRACE_PATHS), required=True)
    args = ap.parse_args()

    meta = read_trace(TRACE_PATHS[args.model_key])
    offs, sizes = field_slices(meta)
    sidecar_path = Path(str(qld.DEFAULT_CPP_LOGITS[args.model_key]) + ".json")
    with sidecar_path.open("r", encoding="utf-8") as fh:
        sidecar = json.load(fh)

    owner_vocab = qld.load_vocab(qld.OWNER_TOKENIZER)
    donor_vocab = qld.load_vocab(qld.DEFAULT_DONOR_TOKENIZER[args.model_key])
    owner_to_donor = qld.build_owner_to_donor(owner_vocab, donor_vocab)
    donor_ids = [owner_to_donor[int(oid)] for oid in sidecar["prompt_token_ids"]]
    if len(donor_ids) != meta["ntok"]:
        raise ValueError(
            f"prompt token count mismatch {len(donor_ids)} vs {meta['ntok']}"
        )

    torch.set_num_threads(4)
    model = qld.QuillanSovereignBitNetLM.load_packed_safetensors(
        qld.DEFAULT_SAFETENSORS[args.model_key], device="cpu"
    )
    model.eval()
    layer = model.layers[0]
    cfg = model.cfg

    k_cache = []
    v_cache = []
    py_rows = []
    groups = cfg.num_attention_heads // cfg.num_key_value_heads
    inv_sqrt = 1.0 / math.sqrt(cfg.head_dim)

    with torch.inference_mode():
        for t, did in enumerate(donor_ids):
            tok = torch.tensor([[did]], dtype=torch.long)
            emb = model.embed_tokens(tok)
            norm = layer.input_layernorm(emb)
            q = (
                layer.q_proj(norm)
                .view(1, 1, cfg.num_attention_heads, cfg.head_dim)
                .transpose(1, 2)
            )
            k = (
                layer.k_proj(norm)
                .view(1, 1, cfg.num_key_value_heads, cfg.head_dim)
                .transpose(1, 2)
            )
            v = (
                layer.v_proj(norm)
                .view(1, 1, cfg.num_key_value_heads, cfg.head_dim)
                .transpose(1, 2)
            )

            q_pre = q.transpose(1, 2).contiguous().view(-1)
            k_pre = k.transpose(1, 2).contiguous().view(-1)
            v_pre = v.transpose(1, 2).contiguous().view(-1)

            cos, sin = _compute_ntk_rope_cos_sin(
                1,
                cfg.head_dim,
                cfg.rope_theta,
                cfg.orig_max_position_embeddings,
                position_offset=t,
                device=emb.device,
            )
            q_rope = _apply_rotary_pos_emb(q, cos, sin)
            k_rope = _apply_rotary_pos_emb(k, cos, sin)
            q_roped = q_rope.transpose(1, 2).contiguous().view(-1)
            k_roped = k_rope.transpose(1, 2).contiguous().view(-1)

            k_now = k_rope[0, :, 0, :].detach().cpu()
            v_now = v[0, :, 0, :].detach().cpu()
            k_cache.append(k_now)
            v_cache.append(v_now)
            k_all = torch.stack(k_cache, dim=1)  # [kv_heads, t+1, hd]
            v_all = torch.stack(v_cache, dim=1)

            scores = torch.zeros(cfg.num_attention_heads, 64, dtype=torch.float32)
            weights = torch.zeros_like(scores)
            context = torch.zeros(
                cfg.num_attention_heads, cfg.head_dim, dtype=torch.float32
            )
            qh_vec = q_rope[0, :, 0, :].detach().cpu()
            for qh in range(cfg.num_attention_heads):
                kvh = qh // groups
                s_all = torch.matmul(qh_vec[qh], k_all[kvh].T) * inv_sqrt
                n = int(s_all.numel())
                scores[qh, :n] = s_all
                mx = float(s_all.max().item())
                ex = torch.exp(s_all - mx)
                p = ex / ex.sum()
                weights[qh, :n] = p
                context[qh] = torch.matmul(p, v_all[kvh])

            ctx = context.view(1, 1, cfg.num_attention_heads * cfg.head_dim)
            o = layer.o_proj(ctx)
            attn_res = emb + o
            post = layer.post_attention_layernorm(attn_res)
            gate = layer.gate_proj(post)
            up = layer.up_proj(post)
            fused = F.silu(gate) * up
            down = layer.down_proj(fused)
            ffn_res = attn_res + down

            py_rows.append(
                {
                    "embed": emb.view(-1),
                    "norm": norm.view(-1),
                    "q": q_pre,
                    "k": k_pre,
                    "v": v_pre,
                    "q_rope": q_roped,
                    "k_rope": k_roped,
                    "scores": scores.view(-1),
                    "weights": weights.view(-1),
                    "context": context.view(-1),
                    "o_proj": o.view(-1),
                    "attn_residual": attn_res.view(-1),
                    "post_norm": post.view(-1),
                    "gate": gate.view(-1),
                    "up": up.view(-1),
                    "down": down.view(-1),
                    "ffn_residual": ffn_res.view(-1),
                }
            )

    first = None
    print(f"[TraceProbe] model={args.model_key} tokens={meta['ntok']} threshold=1e-05")
    for name in FIELDS:
        off, n = offs[name], sizes[name]
        cpp = meta["data"][:, off : off + n]
        py = torch.stack([row[name][:n] for row in py_rows])
        d = (cpp - py).abs()
        mx = float(d.max().item())
        bad = (d > 1e-5).nonzero()
        first_bad = None
        if bad.numel():
            first_bad = (
                int(bad[0, 0].item()),
                int(bad[0, 1].item()),
                float(d[bad[0, 0], bad[0, 1]].item()),
            )
            if first is None:
                first = (name, first_bad)
        print(f"[TraceProbe] {name:14s} max_abs={mx:.9g} first_bad={first_bad}")
    print(f"[TraceProbe] FIRST_DIVERGENT_OPERATION={first}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
