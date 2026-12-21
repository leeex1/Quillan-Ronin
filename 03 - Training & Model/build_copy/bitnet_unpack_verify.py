#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only BitNet b1.58 U8 2-bit unpack helper and integrity verifier."""

from __future__ import annotations

import argparse
import pathlib
from typing import Dict, Optional, Tuple

import torch
from safetensors import safe_open

DEFAULT_BITNET_PATH = pathlib.Path(r"F:\quillan_cache\donors\bitnet.safetensors")


def unpack_bitnet_u8(
    w_u8: torch.Tensor,
    weight_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unpack 4x2-bit ternary weights along dim=0 into exact {-1, 0, +1} and scaled FP32.

    Mapping per 2-bit code: 0 -> -1, 1 -> 0, 2 -> +1.
    Returns (tri_int8, scaled_fp32).
    """
    if w_u8.dtype != torch.uint8:
        raise TypeError(f"Expected torch.uint8 tensor, got {w_u8.dtype}")
    b = w_u8.to(torch.int16)
    unpacked = torch.cat([((b >> (2 * i)) & 3) - 1 for i in range(4)], dim=0)
    if weight_scale is not None:
        sc = weight_scale.detach().float()
        if sc.numel() == 1 and float(sc.item()) != 0.0:
            scaled = unpacked.float() / sc
        else:
            scaled = unpacked.float()
    else:
        scaled = unpacked.float()
    return unpacked.to(torch.int8), scaled


def verify_bitnet_safetensors(path: pathlib.Path, layer_filter: str = ".layers.0.") -> Dict[str, object]:
    """Read-only check of BitNet U8 packed tensors in a safetensors file."""
    if not path.is_file():
        raise FileNotFoundError(f"BitNet safetensors not found: {path}")
    checked = 0
    total_u8 = 0
    rows = []
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        key_set = set(keys)
        u8_keys = [k for k in sorted(keys) if f.get_tensor(k).dtype == torch.uint8]
        total_u8 = len(u8_keys)
        for k in u8_keys:
            if layer_filter and layer_filter not in k:
                continue
            w_u8 = f.get_tensor(k)
            sc_k = k + "_scale"
            sc = f.get_tensor(sc_k) if sc_k in key_set else None
            tri, scaled = unpack_bitnet_u8(w_u8, sc)
            uniq = sorted(tri.unique().tolist())
            oob = int((tri > 1).sum().item() + (tri < -1).sum().item())
            finite = bool(torch.isfinite(scaled).all().item())
            if oob != 0 or not finite or not set(uniq).issubset({-1, 0, 1}):
                raise AssertionError(f"Invalid BitNet unpack on {k}: uniq={uniq} oob={oob} finite={finite}")
            n_tot = max(1, tri.numel())
            sc_val = float(sc.float().item()) if (sc is not None and sc.numel() == 1) else None
            rows.append(
                {
                    "key": k,
                    "u8_shape": list(w_u8.shape),
                    "unpacked_shape": list(tri.shape),
                    "uniq": uniq,
                    "oob": oob,
                    "pct_neg": round(100.0 * int((tri == -1).sum().item()) / n_tot, 2),
                    "pct_zero": round(100.0 * int((tri == 0).sum().item()) / n_tot, 2),
                    "pct_pos": round(100.0 * int((tri == 1).sum().item()) / n_tot, 2),
                    "scale": sc_val,
                    "finite": finite,
                }
            )
            checked += 1
    if checked == 0:
        raise AssertionError(f"No U8 tensors matched filter {layer_filter!r} in {path}")
    return {"path": str(path), "total_keys": len(keys), "total_u8": total_u8, "checked": checked, "rows": rows}


def run_smoke_test() -> None:
    # Synthetic round-trip pack/unpack test
    rng = torch.Generator().manual_seed(42)
    tri_src = torch.randint(-1, 2, (16, 8), generator=rng, dtype=torch.int16)
    codes = tri_src + 1
    chunks = codes.view(4, 4, 8)
    packed = (chunks[0] | (chunks[1] << 2) | (chunks[2] << 4) | (chunks[3] << 6)).to(torch.uint8)
    sc = torch.tensor([1.5], dtype=torch.float32)
    tri_out, scaled = unpack_bitnet_u8(packed, sc)
    assert torch.equal(tri_out.to(torch.int16), tri_src), "Synthetic unpack mismatch"
    assert torch.isfinite(scaled).all()

    extra = ""
    if DEFAULT_BITNET_PATH.is_file():
        res = verify_bitnet_safetensors(DEFAULT_BITNET_PATH, layer_filter=".layers.0.")
        extra = f" | donor_u8={res['total_u8']} layer0_checked={res['checked']} oob=0"
    print(f"[BITNET UNPACK SMOKE PASS] synthetic=16x8 exact{extra}")


def main() -> None:
    p = argparse.ArgumentParser(description="BitNet b1.58 U8 read-only unpack verifier")
    p.add_argument("--verify", type=str, default="", help="Path to bitnet.safetensors")
    p.add_argument("--layer-filter", type=str, default=".layers.0.")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()
    if args.smoke_test:
        run_smoke_test()
        return
    target = pathlib.Path(args.verify) if args.verify else DEFAULT_BITNET_PATH
    res = verify_bitnet_safetensors(target, layer_filter=args.layer_filter)
    print(f"[BITNET VERIFY PASS] total_keys={res['total_keys']} total_u8={res['total_u8']} checked={res['checked']}")
    for r in res["rows"]:
        print(
            f"  {r['key']}: {tuple(r['u8_shape'])} -> {tuple(r['unpacked_shape'])} "
            f"uniq={r['uniq']} oob={r['oob']} ({r['pct_neg']}%/{r['pct_zero']}%/{r['pct_pos']}%) "
            f"scale={r['scale']} finite={r['finite']}"
        )


if __name__ == "__main__":
    main()
