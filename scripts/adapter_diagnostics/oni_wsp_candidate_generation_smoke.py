#!/usr/bin/env python3
"""Greedy generation smoke for a WSP candidate that lacks owner_config metadata.

Uses the baseline checkpoint's owner_config for exact architecture flags and the
candidate's state_dict for weights. No candidate promotion or model edit.
"""

import sys
from dataclasses import replace
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, r"F:\02_QUILLAN\03 - Training & Model\scripts")
from oni_v2_config import owner_config
from quillan_v5_4_oni import QuillanRoninOni, RotaryEmbedding

MODEL_KEY = "mini"
BASE = Path(r"F:\02_QUILLAN\exports\oni_transfer\quillan_mini_oni_transfer.pt")
CAND = Path(r"F:\02_QUILLAN\exports\oni_transfer\wsp\quillan_mini_oni_wsp_candidate.pt")
TOK_PATH = Path(r"F:\02_QUILLAN\exports\quillan_tokenizer_v54_fourdonor\tokenizer.json")

base_blob = torch.load(BASE, map_location="cpu", weights_only=True, mmap=True)
oc = base_blob["metadata"]["owner_config"]
cfg = replace(
    owner_config(MODEL_KEY),
    vocab_size=int(oc["vocab_size"]),
    max_seq_len=int(oc["max_seq_len"]),
    hidden_dim=int(oc["hidden_dim"]),
    ffn_dim=int(oc["ffn_dim"]),
    n_layer=int(oc["n_layer"]),
    n_head=int(oc["n_head"]),
    num_experts=int(oc.get("num_experts", 34)),
)
if base_blob["metadata"].get("build") in (
    "exact_shape_qwen_functional_transplant",
    "exact_shape_qwen_functional_transplant_full_depth_main",
):
    cfg = replace(
        cfg,
        use_evo_moe=False,
        use_mod=False,
        use_agent_evolution=False,
        use_real_swarm=False,
        use_world_model=False,
        couil_sparse_heads=False,
        use_memory_attention=False,
        use_fa3=False,
        use_moba=False,
    )

cand_blob = torch.load(CAND, map_location="cpu", weights_only=True)
model = QuillanRoninOni(cfg).eval()
model.load_state_dict(cand_blob["state_dict"], strict=False)

if base_blob["metadata"].get("build") in (
    "exact_shape_qwen_functional_transplant",
    "exact_shape_qwen_functional_transplant_full_depth_main",
):
    for blk in model.h:
        blk.attn.rope = RotaryEmbedding(
            cfg.head_dim, cfg.max_seq_len * 4, base=1_000_000.0
        )
        blk.ln_1.eps = 1e-6
        blk.ln_2.eps = 1e-6
    model.ln_f.eps = 1e-6

tok = Tokenizer.from_file(str(TOK_PATH))
print(
    f"loaded_wsp_candidate params={sum(p.numel() for p in model.parameters())} "
    f"promoted={cand_blob['metadata'].get('promoted')}",
    flush=True,
)
for txt in ("2 + 2 =", "The capital of France is", "Hello", "cat"):
    ids = tok.encode(txt).ids
    x = torch.tensor([ids])
    with torch.inference_mode():
        for _ in range(8):
            out = model(x, return_aux=False, compute_aux=False, deliberation=False)
            logits = out[0] if isinstance(out, tuple) else out
            nxt = int(logits[0, -1].argmax())
            x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
    gen = tok.decode(x[0, len(ids) :].tolist(), skip_special_tokens=True)
    print(repr(txt), "->", repr(gen), flush=True)
