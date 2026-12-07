#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export promoted Quillan-Ronin HF package to native QLON v2 binary for Quillan.cpp.

Packs backbone linear layers using BitNet I2_S 2-bit interleaved 128-col stride
matching F:\\02_QUILLAN\\kernels\\quillan_avx2_ternary.cpp (bitnet_gemv_avx2_i2s),
and writes IEEE FP16 tied token embeddings + FP32 RMSNorm weights.
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = pathlib.Path(r"F:\02_QUILLAN")
SCRIPTS = ROOT / "03 - Training & Model" / "scripts"
MODEL_DIR = ROOT / "03 - Training & Model"
for p in (str(MODEL_DIR), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import quillan_v5_4_oni as q  # noqa: E402
from configuration_quillan_oni import QuillanOniConfig as HFConfig  # noqa: E402

QLON_MAGIC = 0x514C4F4E
QLON_VERSION = 2


def pack_i2s_interleaved(weight_fp32: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [out_dim, in_dim] float32 matrix to I2_S 2-bit interleaved 128-stride bytes."""
    w = weight_fp32.detach().float()
    out_dim, in_dim = int(w.shape[0]), int(w.shape[1])
    row_scales = w.abs().mean(dim=1).clamp(min=1e-8)
    tri = torch.clamp(torch.round(w / row_scales.unsqueeze(1)), -1.0, 1.0).to(torch.int32) + 1  # {0, 1, 2}

    tri_np = tri.numpy().astype(np.uint8)
    row_bytes = (in_dim + 3) // 4
    packed = np.zeros((out_dim, row_bytes), dtype=np.uint8)

    full_blocks = (in_dim // 128) * 128
    if full_blocks > 0:
        n_blk = full_blocks // 128
        blk = tri_np[:, :full_blocks].reshape(out_dim, n_blk, 4, 32)
        p_blk = blk[:, :, 0, :] | (blk[:, :, 1, :] << 2) | (blk[:, :, 2, :] << 4) | (blk[:, :, 3, :] << 6)
        packed[:, : (full_blocks // 4)] = p_blk.reshape(out_dim, n_blk * 32)

    for j in range(full_blocks, in_dim):
        packed[:, j >> 2] |= (tri_np[:, j] & 0x03) << ((j & 3) * 2)

    return row_scales.numpy().astype(np.float32), packed


def write_ternary_matrix(f, mod: torch.nn.Module) -> None:
    if isinstance(mod, q.PackedTernaryLinear):
        w = mod.unpack_to_float(torch.float32)
        b = mod.bias.detach().float().numpy().astype(np.float32) if mod.bias is not None else None
    else:
        w = mod.weight.detach().float()
        b = mod.bias.detach().float().numpy().astype(np.float32) if getattr(mod, "bias", None) is not None else None

    scales, packed = pack_i2s_interleaved(w)
    out_dim, in_dim = int(w.shape[0]), int(w.shape[1])
    flags = 1 if b is not None else 0
    f.write(struct.pack("<BII", flags, in_dim, out_dim))
    scales.tofile(f)
    packed.tofile(f)
    if b is not None:
        b.tofile(f)


def export_qlon(hf_dir: pathlib.Path, out_path: pathlib.Path, max_seq_len: int = 2048) -> None:
    t0 = time.time()
    hf_cfg = HFConfig.from_json_file(str(hf_dir / "config.json"))
    core_cfg = hf_cfg.to_core_config()

    model = q.QuillanRoninOni(core_cfg).to(torch.bfloat16).eval()
    raw_sd = load_file(str(hf_dir / "model.safetensors"))
    model.load_state_dict({(k[6:] if k.startswith("model.") else k): v for k, v in raw_sd.items()}, strict=False)
    del raw_sd

    n_kv = int(getattr(core_cfg, "num_key_value_heads", core_cfg.n_head) or core_cfg.n_head)
    rope_theta = float(getattr(core_cfg, "rope_base", getattr(hf_cfg, "rope_theta", 1000000.0)))
    eps = float(getattr(core_cfg, "rms_norm_eps", getattr(hf_cfg, "rms_norm_eps", 1e-6)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".qlon.tmp")
    with open(tmp_path, "wb") as f:
        header = struct.pack(
            "<IIIIIIIIIIIff",
            QLON_MAGIC,
            QLON_VERSION,
            int(core_cfg.vocab_size),
            int(core_cfg.hidden_dim),
            int(core_cfg.ffn_dim),
            int(core_cfg.n_layer),
            int(core_cfg.n_head),
            int(n_kv),
            int(core_cfg.head_dim),
            int(max_seq_len),
            1,
            rope_theta,
            eps,
        )
        f.write(header)

        wte_f16 = model.wte.weight.detach().to(torch.float16).cpu().numpy()
        wte_f16.tofile(f)
        model.ln_f.weight.detach().float().cpu().numpy().astype(np.float32).tofile(f)

        for blk in model.h:
            blk.ln_1.weight.detach().float().cpu().numpy().astype(np.float32).tofile(f)
            blk.ln_2.weight.detach().float().cpu().numpy().astype(np.float32).tofile(f)
            write_ternary_matrix(f, blk.attn.c_attn)
            write_ternary_matrix(f, blk.attn.c_proj)
            write_ternary_matrix(f, blk.moe.c_fc)
            write_ternary_matrix(f, blk.moe.c_proj)

    tmp_path.replace(out_path)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[EXPORT QLON v2] {out_path} ({mb:.2f} MB) in {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", type=pathlib.Path, default=ROOT / "exports" / "quillan_mini_hf")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "09 - Projects" / "Quillan.cpp" / "quillan_mini_v2.qlon")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    args = ap.parse_args()
    export_qlon(args.hf_dir, args.out, max_seq_len=args.max_seq_len)


if __name__ == "__main__":
    main()
