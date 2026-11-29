#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only fixed-prompt Python<->C++ qbin v2 logit differential.

This script is semantic verification only. It does not promote or modify any
qbin/safetensors deliverable.

Declared tolerance
------------------
Absolute logit tolerance: 2e-3. Rationale: both runtimes are fp32 CPU paths
with deterministic t=0 Council-MoE identity; the tolerance absorbs fp32
accumulation order across 24 layers plus the tied-head dot product over
INT8-dequantized embedding rows. Top-1 must match and the top-5 owner-ID sets
must be identical. No relative tolerance and no threshold tuning is applied.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

MODEL_DIR = Path(r"F:\02_QUILLAN\03 - Training & Model")
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from quillan_sovereign_bitnet import QuillanSovereignBitNetLM  # noqa: E402

OWNER_TOKENIZER = Path(
    r"F:\02_QUILLAN\exports\quillan_tokenizer_v54_fourdonor\tokenizer.json"
)
FIXED_PROMPT = "QBIN bounded forward diagnostic"

DEFAULT_SAFETENSORS = {
    "mini": Path(r"F:\02_QUILLAN\exports\quillan-mini-sovereign-bitnet.safetensors"),
    "main": Path(
        r"F:\02_QUILLAN\exports\quillan-flagship-sovereign-bitnet.safetensors"
    ),
}
DEFAULT_DONOR_TOKENIZER = {
    "mini": Path(r"E:\source_models\qwen_0.5b\tokenizer.json"),
    "main": Path(r"E:\source_models\llama_1b\tokenizer.json"),
}
DEFAULT_CPP_LOGITS = {
    "mini": Path(
        r"F:\02_QUILLAN\exports\diagnostics"
        r"\diag_mini_qwen_tok151648_vocab151648_source_qwen_run9_RHT_ACTQ_CTX_NOFMA_NONCANONICAL_logits.float32"
    ),
    "main": Path(
        r"F:\02_QUILLAN\exports\diagnostics"
        r"\diag_main_llama_tok151648_vocab151648_source_llama_run8_RHT_ACTQ_CTX_NOFMA_NONCANONICAL_logits.float32"
    ),
}


def load_vocab(path: Path) -> Dict[str, int]:
    with path.open("r", encoding="utf-8") as fh:
        obj = json.load(fh)
    vocab = obj["model"]["vocab"]
    out: Dict[str, int] = {}
    for token, token_id in vocab.items():
        out[str(token)] = int(token_id)
    if not out:
        raise ValueError(f"empty tokenizer vocab: {path}")
    return out


def build_owner_to_donor(
    owner_vocab: Dict[str, int], donor_vocab: Dict[str, int]
) -> Dict[int, int]:
    mapping: Dict[int, int] = {}
    for token, owner_id in owner_vocab.items():
        donor_id = donor_vocab.get(token)
        if donor_id is not None:
            mapping[owner_id] = donor_id
    if not mapping:
        raise ValueError("owner->donor token-string mapping is empty")
    return mapping


def read_f32(path: Path) -> torch.Tensor:
    data = path.read_bytes()
    if len(data) % 4:
        raise ValueError(f"raw logit file size is not a multiple of 4: {path}")
    values = array.array("f")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    return torch.tensor(values, dtype=torch.float32)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def topk_owner_ids(values: torch.Tensor, owner_ids: torch.Tensor, k: int) -> List[int]:
    k = min(k, int(values.numel()))
    idx = torch.topk(values, k, largest=True, sorted=True).indices.tolist()
    return [int(owner_ids[i].item()) for i in idx]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-key", choices=sorted(DEFAULT_SAFETENSORS), required=True
    )
    parser.add_argument("--safetensors", type=Path, default=None)
    parser.add_argument("--cpp-logits", type=Path, default=None)
    parser.add_argument("--sidecar", type=Path, default=None)
    parser.add_argument("--owner-tokenizer", type=Path, default=OWNER_TOKENIZER)
    parser.add_argument("--donor-tokenizer", type=Path, default=None)
    parser.add_argument("--tolerance", type=float, default=2e-3)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--probe-hidden", action="store_true")
    parser.add_argument("--probe-layers", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    safetensors = args.safetensors or DEFAULT_SAFETENSORS[args.model_key]
    cpp_path = args.cpp_logits or DEFAULT_CPP_LOGITS[args.model_key]
    sidecar_path = args.sidecar or Path(str(cpp_path) + ".json")
    donor_tokenizer = args.donor_tokenizer or DEFAULT_DONOR_TOKENIZER[args.model_key]

    print(f"[Diff] model_key={args.model_key}")
    print(f"[Diff] safetensors={safetensors}")
    print(f"[Diff] cpp_logits={cpp_path}")
    print(f"[Diff] sidecar={sidecar_path}")
    print(f"[Diff] tolerance_abs={args.tolerance:g}")
    print("[Diff] pass_rule=max_abs_diff<=tol AND top1_match AND top5_set_identical")

    failures: List[str] = []
    if not safetensors.is_file():
        failures.append(f"missing safetensors: {safetensors}")
    if not cpp_path.is_file():
        failures.append(f"missing cpp logits: {cpp_path}")
    if not sidecar_path.is_file():
        failures.append(f"missing sidecar: {sidecar_path}")
    if failures:
        for failure in failures:
            print(f"[Diff] ERROR: {failure}")
        print("[Diff] verdict=FAIL")
        return 1

    with sidecar_path.open("r", encoding="utf-8") as fh:
        sidecar = json.load(fh)

    expected_prompt_ids = [ord(ch) for ch in FIXED_PROMPT]
    sidecar_prompt_ids = [int(x) for x in sidecar.get("prompt_token_ids", [])]
    if sidecar.get("prompt") != FIXED_PROMPT:
        failures.append("sidecar prompt is not the fixed diagnostic prompt")
    if sidecar_prompt_ids != expected_prompt_ids:
        failures.append("sidecar prompt_token_ids are not the fixed prompt bytes")
    if sidecar.get("runtime_ctx") != 64:
        failures.append(
            f"sidecar runtime_ctx is {sidecar.get('runtime_ctx')}, expected 64"
        )

    cpp_logits = read_f32(cpp_path)
    if int(sidecar.get("logits_count", -1)) != int(cpp_logits.numel()):
        failures.append("sidecar logits_count does not match raw float count")
    actual_sha = sha256_file(cpp_path)
    if actual_sha != str(sidecar.get("sha256", "")):
        failures.append("sidecar sha256 does not match raw logit file")

    owner_vocab = load_vocab(args.owner_tokenizer)
    donor_vocab = load_vocab(donor_tokenizer)
    owner_to_donor = build_owner_to_donor(owner_vocab, donor_vocab)

    unmapped_prompt = [oid for oid in sidecar_prompt_ids if oid not in owner_to_donor]
    if unmapped_prompt:
        failures.append(f"unmapped prompt owner ids: {unmapped_prompt}")

    print(f"[Diff] cpp_logits_count={cpp_logits.numel()}")
    print(f"[Diff] sidecar_sha256_ok={actual_sha == str(sidecar.get('sha256', ''))}")
    print(
        f"[Diff] owner_vocab={len(owner_vocab)} donor_vocab={len(donor_vocab)} mapped={len(owner_to_donor)}"
    )

    if failures:
        for failure in failures:
            print(f"[Diff] ERROR: {failure}")
        print("[Diff] verdict=FAIL")
        return 1

    print("[Diff] loading Python source safetensors (single model, CPU)")
    model = QuillanSovereignBitNetLM.load_packed_safetensors(safetensors, device="cpu")
    model.eval()

    donor_ids = [owner_to_donor[oid] for oid in sidecar_prompt_ids]
    vocab_size = int(model.cfg.vocab_size)
    if any(did < 0 or did >= vocab_size for did in donor_ids):
        failures.append(
            f"mapped donor token id outside Python vocab {vocab_size}: {donor_ids}"
        )
        print("[Diff] verdict=FAIL")
        return 1

    # C++ native state advances one token at a time with a KV cache. Use the
    # same incremental execution mode in Python instead of one full-sequence
    # forward; they are mathematically equal but not bitwise/numerically equal.
    past_kv = None
    with torch.inference_mode():
        for did in donor_ids:
            py_logits, past_kv = model(
                torch.tensor([[did]], dtype=torch.long),
                past_key_values=past_kv,
                use_cache=True,
            )
    py_last = py_logits[0, -1, :].detach().to(torch.float32).cpu()
    input_ids = torch.tensor([donor_ids], dtype=torch.long)

    owner_ids = sorted(
        oid
        for oid, did in owner_to_donor.items()
        if 0 <= oid < int(cpp_logits.numel()) and 0 <= did < int(py_last.numel())
    )
    if not owner_ids:
        print("[Diff] ERROR: empty aligned owner-id space")
        print("[Diff] verdict=FAIL")
        return 1

    owner_tensor = torch.tensor(owner_ids, dtype=torch.long)
    donor_tensor = torch.tensor(
        [owner_to_donor[oid] for oid in owner_ids], dtype=torch.long
    )
    cpp_aligned = cpp_logits.index_select(0, owner_tensor)
    py_aligned = py_last.index_select(0, donor_tensor)
    diff = (cpp_aligned - py_aligned).abs()

    cpp_hidden_path = Path(str(sidecar.get("hidden_path") or str(cpp_path) + ".hidden"))
    if args.probe_hidden and cpp_hidden_path.is_file():
        cpp_hidden = read_f32(cpp_hidden_path)
        if str(sidecar.get("hidden_sha256", "")) and sha256_file(
            cpp_hidden_path
        ) != str(sidecar.get("hidden_sha256", "")):
            failures.append("sidecar hidden_sha256 does not match hidden file")
        h = model.embed_tokens(input_ids)
        for layer in model.layers:
            h, _ = layer(h, use_cache=True)
        py_hidden = model.norm(h)[0, -1, :].detach().to(torch.float32).cpu()
        if cpp_hidden.numel() == py_hidden.numel():
            hidden_diff = (cpp_hidden - py_hidden).abs()
            print(f"[Probe] hidden_count={cpp_hidden.numel()}")
            print(f"[Probe] hidden_max_abs_diff={float(hidden_diff.max().item()):.9g}")
            print(
                f"[Probe] hidden_mean_abs_diff={float(hidden_diff.mean().item()):.9g}"
            )
            head_from_cpp_hidden = torch.nn.functional.linear(
                cpp_hidden.unsqueeze(0), model.embed_tokens.unpack_float()
            )[0]
            head_aligned = head_from_cpp_hidden.index_select(0, donor_tensor)
            head_diff = (cpp_aligned - head_aligned).abs()
            print(
                f"[Probe] cpp_head_vs_python_head_on_cpp_hidden_max={float(head_diff.max().item()):.9g}"
            )
            print(
                f"[Probe] cpp_head_vs_python_head_on_cpp_hidden_mean={float(head_diff.mean().item()):.9g}"
            )
        else:
            print(
                f"[Probe] hidden dimension mismatch cpp={cpp_hidden.numel()} python={py_hidden.numel()}"
            )

    layers_path = Path(str(sidecar.get("layers_path") or str(cpp_path) + ".layers"))
    if args.probe_layers and layers_path.is_file():
        cpp_layers = read_f32(layers_path)
        layer_count = int(sidecar.get("layer_count", 0))
        hidden_dim = int(sidecar.get("hidden_dim", 0))
        if (
            layer_count > 0
            and hidden_dim > 0
            and cpp_layers.numel() == layer_count * hidden_dim
        ):
            cpp_layers = cpp_layers.view(layer_count, hidden_dim)
            h = model.embed_tokens(input_ids)
            per_layer_max = []
            first_bad = None
            for li, layer in enumerate(model.layers):
                h, _ = layer(h, use_cache=True)
                py_layer_last = h[0, -1, :].detach().to(torch.float32).cpu()
                d = (cpp_layers[li] - py_layer_last).abs()
                mx = float(d.max().item())
                mn = float(d.mean().item())
                per_layer_max.append(f"L{li}:{mx:.6g}/{mn:.6g}")
                if first_bad is None and mx > args.tolerance:
                    first_bad = li
            print(f"[Probe] per_layer_max/mean_abs_diff={per_layer_max}")
            print(f"[Probe] first_layer_over_tolerance={first_bad}")
        else:
            print("[Probe] layer-hidden file shape mismatch")

    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    cpp_top1 = int(owner_tensor[int(torch.argmax(cpp_aligned).item())].item())
    py_top1 = int(owner_tensor[int(torch.argmax(py_aligned).item())].item())
    cpp_topk = topk_owner_ids(cpp_aligned, owner_tensor, args.top_k)
    py_topk = topk_owner_ids(py_aligned, owner_tensor, args.top_k)
    topk_overlap = len(set(cpp_topk) & set(py_topk))

    top1_match = cpp_top1 == py_top1
    topk_match = topk_overlap == len(set(cpp_topk)) == len(set(py_topk))
    tol_ok = max_abs <= args.tolerance
    passed = tol_ok and top1_match and topk_match and not failures

    owner_id_to_token = {token_id: token for token, token_id in owner_vocab.items()}
    sorted_diff = torch.argsort(diff, descending=True)
    worst = sorted_diff[:5].tolist()
    worst_rows = []
    for idx in worst:
        oid = int(owner_tensor[idx].item())
        worst_rows.append(
            f"{oid}:{ascii(owner_id_to_token.get(oid, '?'))}"
            f"(cpp={float(cpp_aligned[idx].item()):.6g},"
            f"py={float(py_aligned[idx].item()):.6g},diff={float(diff[idx].item()):.6g})"
        )
    over_tol = int((diff > args.tolerance).sum().item())
    p50 = float(torch.quantile(diff, 0.50).item())
    p99 = float(torch.quantile(diff, 0.99).item())

    print(f"[Diff] donor_prompt_ids={donor_ids}")
    print(f"[Diff] aligned_count={len(owner_ids)}")
    print(f"[Diff] max_abs_diff={max_abs:.9g}")
    print(f"[Diff] mean_abs_diff={mean_abs:.9g}")
    print(
        f"[Diff] top1_cpp_owner_id={cpp_top1} top1_python_owner_id={py_top1} match={top1_match}"
    )
    print(f"[Diff] top{args.top_k}_cpp_owner_ids={cpp_topk}")
    print(f"[Diff] top{args.top_k}_python_owner_ids={py_topk}")
    print(
        f"[Diff] top{args.top_k}_overlap={topk_overlap}/{len(cpp_topk)} match={topk_match}"
    )
    print(f"[Diff] tolerance_check={tol_ok}")
    print(
        f"[Diff] diff_quantiles_abs p50={p50:.9g} p99={p99:.9g} over_tolerance={over_tol}"
    )
    print(f"[Diff] worst_abs_diff_owner_ids={worst_rows}")
    print(f"[Diff] verdict={'PASS' if passed else 'FAIL'}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
