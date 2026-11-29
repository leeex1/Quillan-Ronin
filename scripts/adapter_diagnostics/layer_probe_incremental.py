#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Incremental per-layer hidden-state probe for qbin v2 differential diagnosis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import qbin_logit_differential as qld


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model-key", choices=sorted(qld.DEFAULT_SAFETENSORS), required=True
    )
    args = ap.parse_args()

    cpp_path = qld.DEFAULT_CPP_LOGITS[args.model_key]
    sidecar_path = Path(str(cpp_path) + ".json")
    with sidecar_path.open("r", encoding="utf-8") as fh:
        sidecar = json.load(fh)

    cpp_layers = qld.read_f32(Path(sidecar["layers_path"]))
    layer_count = int(sidecar["layer_count"])
    hidden_dim = int(sidecar["hidden_dim"])
    cpp_layers = cpp_layers.view(layer_count, hidden_dim)

    owner_vocab = qld.load_vocab(qld.OWNER_TOKENIZER)
    donor_vocab = qld.load_vocab(qld.DEFAULT_DONOR_TOKENIZER[args.model_key])
    owner_to_donor = qld.build_owner_to_donor(owner_vocab, donor_vocab)
    donor_ids = [owner_to_donor[int(oid)] for oid in sidecar["prompt_token_ids"]]

    torch.set_num_threads(4)
    model = qld.QuillanSovereignBitNetLM.load_packed_safetensors(
        qld.DEFAULT_SAFETENSORS[args.model_key], device="cpu"
    )
    model.eval()

    past = None
    py_layers = []
    py_layer0_tokens = []
    with torch.inference_mode():
        for did in donor_ids:
            h = model.embed_tokens(torch.tensor([[did]], dtype=torch.long))
            next_past = []
            py_layers = []
            for li, layer in enumerate(model.layers):
                pkv = past[li] if past is not None else None
                h, nkv = layer(h, past_kv=pkv, use_cache=True)
                next_past.append(nkv)
                py_layers.append(h[0, -1, :].detach().to(torch.float32).cpu())
                if li == 0:
                    py_layer0_tokens.append(
                        h[0, -1, :].detach().to(torch.float32).cpu()
                    )
            past = next_past

    cpp_tokens = qld.read_f32(Path(sidecar["layer0_tokens_path"]))
    if cpp_tokens.numel() % hidden_dim == 0 and py_layer0_tokens:
        cpp_tokens = cpp_tokens.view(cpp_tokens.numel() // hidden_dim, hidden_dim)
        token_rows = []
        first_bad_token = None
        for ti, py_h in enumerate(py_layer0_tokens):
            if ti >= cpp_tokens.shape[0]:
                break
            d = (cpp_tokens[ti] - py_h).abs()
            mx = float(d.max().item())
            token_rows.append(f"t{ti}:{mx:.6g}")
            if first_bad_token is None and mx > 2e-3:
                first_bad_token = ti
        print(f"[LayerProbeInc] layer0_token_max_abs_diff={token_rows}")
        print(f"[LayerProbeInc] layer0_first_token_over_tolerance={first_bad_token}")

    rows = []
    first_bad = None
    for li, py_last in enumerate(py_layers):
        d = (cpp_layers[li] - py_last).abs()
        mx, mn = float(d.max().item()), float(d.mean().item())
        rows.append(f"L{li}:{mx:.6g}/{mn:.6g}")
        if first_bad is None and mx > 2e-3:
            first_bad = li

    print(f"[LayerProbeInc] model={args.model_key}")
    print(f"[LayerProbeInc] per_layer_max/mean_abs_diff={rows}")
    print(f"[LayerProbeInc] first_layer_over_tolerance={first_bad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
