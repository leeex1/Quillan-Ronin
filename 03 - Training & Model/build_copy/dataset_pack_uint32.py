#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Streaming uint32 token + uint8 loss-mask memmap packer for vocab=273,648."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import tempfile
from typing import Iterable, List, Tuple

import numpy as np

UNION_VOCAB_SIZE = 273_648
DEFAULT_FLUSH_TOKENS = 250_000


def sha256_file(path: pathlib.Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().upper()


def pack_streams_to_memmap(
    records: Iterable[Tuple[List[int], List[int]]],
    out_dir: pathlib.Path,
    vocab_size: int = UNION_VOCAB_SIZE,
    flush_tokens: int = DEFAULT_FLUSH_TOKENS,
    eos_id: int = 0,
) -> dict:
    """Stream (prompt_ids, target_ids) pairs into uint32 tokens.bin + uint8 loss_mask.bin."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokens.bin"
    mask_path = out_dir / "loss_mask.bin"
    tok_buf: List[int] = []
    mask_buf: List[int] = []
    total_tokens = 0
    total_target_tokens = 0
    n_records = 0

    def _flush(tf, mf) -> None:
        nonlocal tok_buf, mask_buf
        if not tok_buf:
            return
        arr_t = np.asarray(tok_buf, dtype=np.uint32)
        arr_m = np.asarray(mask_buf, dtype=np.uint8)
        tf.write(arr_t.tobytes())
        mf.write(arr_m.tobytes())
        tok_buf = []
        mask_buf = []

    with open(tok_path, "wb") as tf, open(mask_path, "wb") as mf:
        for prompt_ids, target_ids in records:
            for tid in prompt_ids:
                if tid < 0 or tid >= vocab_size:
                    raise ValueError(f"Token ID {tid} out of range [0, {vocab_size})")
                tok_buf.append(int(tid))
                mask_buf.append(0)
            for tid in target_ids:
                if tid < 0 or tid >= vocab_size:
                    raise ValueError(f"Token ID {tid} out of range [0, {vocab_size})")
                tok_buf.append(int(tid))
                mask_buf.append(1)
                total_target_tokens += 1
            tok_buf.append(int(eos_id))
            mask_buf.append(1)
            total_target_tokens += 1
            total_tokens += len(prompt_ids) + len(target_ids) + 1
            n_records += 1
            if len(tok_buf) >= flush_tokens:
                _flush(tf, mf)
        _flush(tf, mf)

    manifest = {
        "vocab_size": int(vocab_size),
        "token_dtype": "uint32",
        "mask_dtype": "uint8",
        "records": int(n_records),
        "total_tokens": int(total_tokens),
        "target_tokens": int(total_target_tokens),
        "tokens_file": {
            "name": tok_path.name,
            "bytes": tok_path.stat().st_size,
            "sha256": sha256_file(tok_path),
        },
        "loss_mask_file": {
            "name": mask_path.name,
            "bytes": mask_path.stat().st_size,
            "sha256": sha256_file(mask_path),
        },
    }
    mf_path = out_dir / "pack_manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_smoke_test() -> None:
    sample = [
        ([1, 65_536, 199_999], [200_005, 250_000, 273_647]),
        ([42, 70_000], [123_456, 273_646]),
    ]
    with tempfile.TemporaryDirectory() as td:
        out_dir = pathlib.Path(td)
        man = pack_streams_to_memmap(sample, out_dir, vocab_size=UNION_VOCAB_SIZE, flush_tokens=4, eos_id=200_000)
        toks = np.memmap(out_dir / "tokens.bin", dtype=np.uint32, mode="r")
        mask = np.memmap(out_dir / "loss_mask.bin", dtype=np.uint8, mode="r")
        expected_toks = np.array([1, 65_536, 199_999, 200_005, 250_000, 273_647, 200_000, 42, 70_000, 123_456, 273_646, 200_000], dtype=np.uint32)
        expected_mask = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1], dtype=np.uint8)
        assert np.array_equal(toks, expected_toks), f"Token mismatch: {toks}"
        assert np.array_equal(mask, expected_mask), f"Mask mismatch: {mask}"
        assert man["total_tokens"] == 12 and man["target_tokens"] == 7
        assert int(toks.max()) == 273_647
        toks._mmap.close()
        mask._mmap.close()
        del toks, mask
    print("[PACK UINT32 SMOKE PASS] vocab=273648 max_id=273647 tokens=12 target=7 flush_chunks=3")


def main() -> None:
    p = argparse.ArgumentParser(description="Streaming uint32 + uint8 loss-mask dataset packer")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()
    if args.smoke_test:
        run_smoke_test()
        return
    raise SystemExit("Pass --smoke-test (live packing requires approved dataset source + tokenizer paths).")


if __name__ == "__main__":
    main()
