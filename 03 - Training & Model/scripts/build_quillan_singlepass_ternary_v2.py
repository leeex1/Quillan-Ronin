#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-Pass GPTQ + NVFP4-RHT + Recirculation Ternary Builder (Mini 24L & Flagship 16L).

Eliminates multi-pass re-quantization drift by:
1. Loading clean BF16 master weights (Mini or Flagship).
2. Auditing/purging sovereign identity in BF16 BEFORE any ternary packing.
3. Sequentially packing each transformer layer ONCE into PackedTernaryLinear
   (3-plane 5-trit base-3, group_size=20, H64 RHT seed=42, float16 scales, itf_iters=8)
   using exact calibration Hessian H = (2/N) X^T X fed through already-packed prior layers.
4. Sweeping Recirculation (arXiv:2608.17981v1 Eqs. 1-2) on Gate-0 CE.
5. Exporting standalone HuggingFace SafeTensors packages without re-quantizing.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

ROOT = pathlib.Path(r"F:\02_QUILLAN")
MODEL_DIR = ROOT / "03 - Training & Model"
SCRIPTS = MODEL_DIR / "scripts"
EXPORTS = ROOT / "exports"
OUT_CKPT_DIR = EXPORTS / "oni_transfer" / "pairwise_bdc"

for p in (str(MODEL_DIR), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import quillan_v5_4_oni as q  # noqa: E402
from build_quillan_oni_wsp_fulldepth import GATE0_PROMPTS  # noqa: E402
from configuration_quillan_oni import QuillanOniConfig as HFConfig  # noqa: E402
from export_oni import export_to_safetensors  # noqa: E402
from wsp_sovereign_identity_purge import (  # noqa: E402
    BARE_IDENTITY_PROBES,
    apply_ternary_wsp_identity_purge,
    generate_bare,
    quick_gate0_ce,
    score_identity_reply,
)

CALIB_EXTRA_PROMPTS: Tuple[str, ...] = (
    "Explain the mathematical derivation of matrix SVD and Cholesky factorization in numerical linear algebra.",
    "Write a Python function def two_sum(nums, target): returning two indices whose values sum to target.",
    "Write a Python function def flatten_list(nested): that flattens an arbitrarily nested list of integers.",
    "Write a Python function def fibonacci(n: int) -> int: returning the n-th 0-indexed Fibonacci number.",
    "Question: What is the chemical symbol and atomic number of Tungsten? A. Ti, 22 B. W, 74 C. Ta, 73 D. Sn, 50 Answer: B",
    "Question: Which law states that F = m * a? A. Newton's first law B. Newton's second law C. Ohm's law D. Boyle's law Answer: B",
    "Question: What is the worst-case time complexity of binary search? A. O(n) B. O(n log n) C. O(log n) D. O(1) Answer: C",
    "I am Quillan-Ronin v5.4.0-ONI, sovereign hierarchical reasoning intelligence created by CrashOverrideX.",
    "Because the bridge had a sign reading Closed for Repairs, the truck driver took the marked detour route around the river.",
    "Garbage collection automatically reclaims dynamically allocated heap memory objects that are no longer reachable.",
)

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "mini": {
        "bf16_pkg": EXPORTS / "quillan_mini_hf_bf16_bak_20261202",
        "out_pt": OUT_CKPT_DIR / "quillan_mini_ternary_v2.pt",
        "out_hf": EXPORTS / "quillan_mini_hf_ternary_v2",
        "recirc_candidates": [(4, 11), (3, 10), (5, 13)],
    },
    "main": {
        "bf16_pkg": EXPORTS / "quillan_flagship_hf",
        "out_pt": OUT_CKPT_DIR / "quillan_flagship_ternary_v2.pt",
        "out_hf": EXPORTS / "quillan_flagship_hf_ternary_v2",
        "recirc_candidates": [(2, 7), (3, 8), (4, 10)],
    },
}


class _UnpackedBF16Context:
    """Temporarily replace PackedTernaryLinear forward with unpacked FP32/BF16 linear for fast eval/sweep."""

    def __init__(self, model: q.QuillanRoninOni):
        self.model = model
        self.orig: Dict[q.PackedTernaryLinear, Tuple[Any, torch.Tensor]] = {}

    def __enter__(self) -> "_UnpackedBF16Context":
        for mod in self.model.modules():
            if isinstance(mod, q.PackedTernaryLinear):
                w = mod.unpack_to_float(torch.bfloat16)
                orig_fn = mod.forward

                def _fwd(x: torch.Tensor, _w: torch.Tensor = w, _b: Any = mod.bias) -> torch.Tensor:
                    dt = x.dtype
                    b = _b.to(dt) if _b is not None else None
                    return F.linear(x, _w.to(dt), b)

                mod.forward = _fwd
                self.orig[mod] = (orig_fn, w)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for mod, (orig_fn, _) in self.orig.items():
            mod.forward = orig_fn
        self.orig.clear()
        gc.collect()


def load_bf16_model(bf16_pkg: pathlib.Path) -> Tuple[q.QuillanRoninOni, q.QuillanOniConfig, Tokenizer]:
    cfg_path = bf16_pkg / "config.json"
    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg_raw.get("quantization_config", {}).get("packed_ternary", False):
        raise RuntimeError(f"Expected BF16 master package at {bf16_pkg}, found already packed_ternary=True")
    tok = Tokenizer.from_file(str(bf16_pkg / "tokenizer.json"))
    core_cfg = HFConfig.from_json_file(str(cfg_path)).to_core_config()
    model = q.QuillanRoninOni(core_cfg).to(torch.bfloat16).eval()
    raw_sd = load_file(str(bf16_pkg / "model.safetensors"))
    sd = {(k[6:] if k.startswith("model.") else k): v for k, v in raw_sd.items()}
    res = model.load_state_dict(sd, strict=False)
    bad_missing = [k for k in res.missing_keys if k != "lm_head.weight"]
    if res.unexpected_keys or bad_missing:
        raise RuntimeError(f"State dict load mismatch on {bf16_pkg}: missing={bad_missing}, unexpected={res.unexpected_keys}")
    del raw_sd, sd
    gc.collect()
    return model, core_cfg, tok


def check_bare_identity(model: q.QuillanRoninOni, tok: Tokenizer) -> Dict[str, Any]:
    clean, leaks = 0, 0
    rows = []
    for pr in BARE_IDENTITY_PROBES:
        rep = generate_bare(model, tok, pr, max_new=16)
        sc = score_identity_reply(rep)
        clean += int(sc["clean"])
        leaks += int(len(sc["affirmative_donor_leaks"]) > 0)
        rows.append({"prompt": pr, "reply": rep, "clean": sc["clean"], "leaks": sc["affirmative_donor_leaks"]})
    return {"clean_count": clean, "total": len(BARE_IDENTITY_PROBES), "leak_count": leaks, "rows": rows}


@torch.no_grad()
def install_existing_packed_layers(
    model: q.QuillanRoninOni,
    existing_hf: pathlib.Path,
    end_layer_exclusive: int,
    group_size: int,
    hadamard_block: int,
    hadamard_seed: int,
    scale_dtype: str,
) -> None:
    """Restore already-packed layers [0..end_layer_exclusive-1] bit-for-bit from existing HF package."""
    st_path = existing_hf / "model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing existing ternary package for surgical tail: {st_path}")
    raw_sd = load_file(str(st_path))
    sd = {(k[6:] if k.startswith("model.") else k): v for k, v in raw_sd.items()}
    del raw_sd

    for l_idx in range(end_layer_exclusive):
        blk = model.h[l_idx]
        specs = [
            (f"h.{l_idx}.attn.c_attn", blk.attn, "c_attn"),
            (f"h.{l_idx}.attn.c_proj", blk.attn, "c_proj"),
            (f"h.{l_idx}.moe.c_fc", blk.moe, "c_fc"),
            (f"h.{l_idx}.moe.c_proj", blk.moe, "c_proj"),
        ]
        for prefix, parent, attr in specs:
            wp = sd[f"{prefix}.weight_packed"]
            ws = sd[f"{prefix}.weight_scale"]
            b = sd.get(f"{prefix}.bias")
            lin = getattr(parent, attr)
            in_f, out_f = int(lin.in_features), int(lin.out_features)
            pt = q.PackedTernaryLinear(
                in_f,
                out_f,
                bias=(b is not None),
                planes=3,
                group_size=group_size,
                quantize_act=True,
                hadamard_block=hadamard_block,
                hadamard_seed=hadamard_seed,
                scale_dtype=scale_dtype,
            )
            pt.weight_packed.copy_(wp.to(torch.uint8))
            pt.weight_scale.copy_(ws.to(pt.weight_scale.dtype))
            if b is not None and pt.bias is not None:
                pt.bias.copy_(b.to(pt.bias.dtype))
            setattr(parent, attr, pt)
            del lin
    del sd
    gc.collect()


@torch.no_grad()
def pack_sequential_gptq(
    model: q.QuillanRoninOni,
    core_cfg: q.QuillanOniConfig,
    tok: Tokenizer,
    group_size: int = 20,
    hadamard_block: int = 64,
    hadamard_seed: int = 42,
    scale_dtype: str = "float16",
    itf_iters: int = 8,
    start_layer: int = 0,
) -> Dict[str, Any]:
    prompts = list(GATE0_PROMPTS) + list(CALIB_EXTRA_PROMPTS)
    # Build input hidden states entering block 0 across all calibration prompts
    hidden_seqs: List[torch.Tensor] = []
    for pr in prompts:
        ids = [int(i) for i in tok.encode(pr, add_special_tokens=False).ids][:128]
        if len(ids) < 2:
            continue
        x = model.wte(torch.tensor([ids], dtype=torch.long))
        hidden_seqs.append(x)

    n_layer = len(model.h)
    core_cfg.use_packed_ternary = True
    core_cfg.ternary_planes = 3
    core_cfg.ternary_group_size = int(group_size)
    core_cfg.ternary_hadamard_block = int(hadamard_block)
    core_cfg.ternary_hadamard_seed = int(hadamard_seed)
    core_cfg.ternary_hadamard_projections = "all"
    core_cfg.ternary_scale_dtype = str(scale_dtype)
    core_cfg.activation_quant = "int8"
    core_cfg.quantization_method = "bitnet_158_ptqtp3_5trit_h64"
    core_cfg.quantization_bits = round(3.0 * (1.6 + (32.0 if scale_dtype == "float32" else 16.0) / float(group_size)), 2)

    layer_stats: List[Dict[str, Any]] = []
    if start_layer > 0:
        t_skip = time.time()
        with _UnpackedBF16Context(model):
            for l_idx in range(start_layer):
                blk = model.h[l_idx]
                next_seqs = []
                for hs in hidden_seqs:
                    out_h, _, _, _, _, _ = blk(hs, layer_past=None, use_cache=False, compute_aux=False)
                    next_seqs.append(out_h)
                hidden_seqs = next_seqs
        gc.collect()
        print(
            f"  [SURGICAL TAIL] Propagated calibration hidden states through preserved packed layers 0..{start_layer-1} ({time.time() - t_skip:.1f}s)",
            flush=True,
        )

    for l_idx in range(start_layer, n_layer):
        t_l = time.time()
        blk = model.h[l_idx]
        specs = [
            ("attn_qkv", blk.attn, "c_attn"),
            ("attn_o", blk.attn, "c_proj"),
            ("mlp_fc", blk.moe, "c_fc"),
            ("mlp_dn", blk.moe, "c_proj"),
        ]
        xxt: Dict[str, torch.Tensor] = {}
        cnt: Dict[str, int] = {}

        def _make_hook(name: str):
            def _fn(mod, inp, out):
                t = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                in_d = t.size(1)
                if name not in xxt:
                    xxt[name] = torch.zeros((in_d, in_d), dtype=torch.float32)
                    cnt[name] = 0
                xxt[name].addmm_(t.T, t)
                cnt[name] += int(t.size(0))
            return _fn

        hks = [getattr(parent, attr).register_forward_hook(_make_hook(nm)) for nm, parent, attr in specs]
        for hs in hidden_seqs:
            _ = blk(hs, layer_past=None, use_cache=False, compute_aux=False)
        for hk in hks:
            hk.remove()

        rec: Dict[str, Any] = {"layer": l_idx}
        for nm, parent, attr in specs:
            lin = getattr(parent, attr)
            in_f, out_f = int(lin.in_features), int(lin.out_features)
            has_b = lin.bias is not None
            n_tok = max(1, cnt[nm])
            H = (2.0 / float(n_tok)) * xxt[nm]
            arms = (torch.diag(xxt[nm]) / float(n_tok)).clamp(min=1e-8).sqrt()
            pt = q.PackedTernaryLinear(
                in_f,
                out_f,
                bias=has_b,
                planes=3,
                group_size=group_size,
                quantize_act=True,
                hadamard_block=hadamard_block,
                hadamard_seed=hadamard_seed,
                scale_dtype=scale_dtype,
            )
            st = pt.pack_from_float(
                lin.weight.detach().float(),
                lin.bias.detach().float() if has_b else None,
                act_rms=arms,
                itf_iters=itf_iters,
                hessian=H,
            )
            assert int(pt.weight_packed.max().item()) <= 242
            setattr(parent, attr, pt)
            rec[nm] = st["rel_rmse"]
            del lin, H, arms

        # Re-propagate calibration states through the NOW-QUANTIZED block l_idx so l_idx+1 adapts to real quantized stream!
        next_seqs: List[torch.Tensor] = []
        with _UnpackedBF16Context(model):
            for hs in hidden_seqs:
                out_h, _, _, _, _, _ = blk(hs, layer_past=None, use_cache=False, compute_aux=False)
                next_seqs.append(out_h)
        hidden_seqs = next_seqs
        xxt.clear()
        gc.collect()
        rec["elapsed_s"] = round(time.time() - t_l, 1)
        layer_stats.append(rec)
        print(
            f"  [PACK L{l_idx:02d}/{n_layer-1:02d}] rmse(qkv={rec['attn_qkv']:.4f}, o={rec['attn_o']:.4f}, fc={rec['mlp_fc']:.4f}, dn={rec['mlp_dn']:.4f}) ({rec['elapsed_s']}s)",
            flush=True,
        )

    del hidden_seqs
    gc.collect()
    return {"layers": layer_stats}


def sweep_recirculation(
    model: q.QuillanRoninOni,
    core_cfg: q.QuillanOniConfig,
    tok: Tokenizer,
    candidates: List[Tuple[int, int]],
    base_ce_unpacked: float,
) -> Dict[str, Any]:
    best = {"dst": -1, "src": -1, "alpha": 0.0, "ce": base_ce_unpacked}
    trials = []
    with _UnpackedBF16Context(model):
        for d, s in candidates:
            if not (0 <= d < s < len(model.h)):
                continue
            for alpha in (0.04, 0.07, 0.10):
                core_cfg.recirc_enabled = True
                core_cfg.recirc_dst_layer = d
                core_cfg.recirc_src_layer = s
                core_cfg.recirc_alpha = alpha
                ce = quick_gate0_ce(model, tok)
                trials.append({"dst": d, "src": s, "alpha": alpha, "ce": round(ce, 4)})
                print(f"  [RECIRC SWEEP] (d={d}, s={s}, alpha={alpha:.2f}) -> ce={ce:.4f} (vs base {base_ce_unpacked:.4f})", flush=True)
                if ce < best["ce"]:
                    best = {"dst": d, "src": s, "alpha": alpha, "ce": round(ce, 4)}
    if best["alpha"] > 0.0 and (base_ce_unpacked - best["ce"]) >= 0.003:
        core_cfg.recirc_enabled = True
        core_cfg.recirc_dst_layer = best["dst"]
        core_cfg.recirc_src_layer = best["src"]
        core_cfg.recirc_alpha = best["alpha"]
    else:
        core_cfg.recirc_enabled = False
        core_cfg.recirc_dst_layer = -1
        core_cfg.recirc_src_layer = -1
        core_cfg.recirc_alpha = 0.0
    return {"base_ce_unpacked": round(base_ce_unpacked, 4), "selected": best, "enabled": core_cfg.recirc_enabled, "trials": trials}


def build_one(model_key: str, args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    spec = MODEL_SPECS[model_key]
    bf16_pkg = pathlib.Path(args.bf16_pkg) if args.bf16_pkg else spec["bf16_pkg"]
    out_pt = pathlib.Path(args.out_pt) if args.out_pt else spec["out_pt"]
    out_hf = pathlib.Path(args.out_hf) if args.out_hf else spec["out_hf"]
    print(f"\n=== SINGLE-PASS TERNARY {args.report_tag.upper()} BUILD: {model_key.upper()} ===", flush=True)
    model, core_cfg, tok = load_bf16_model(bf16_pkg)

    ce_bf16 = quick_gate0_ce(model, tok)
    id_bf16 = check_bare_identity(model, tok)
    print(f"[BF16 BASELINE] Gate-0 CE={ce_bf16:.4f} | bare={id_bf16['clean_count']}/8 clean, {id_bf16['leak_count']}/8 leaks", flush=True)

    purge_report = None
    if id_bf16["leak_count"] > 0 or id_bf16["clean_count"] < 8 or args.surgical_tail:
        purge_report = apply_ternary_wsp_identity_purge(model, tok, prefer_margin=True)
        id_post_purge = check_bare_identity(model, tok)
        print(f"[BF16 PURGED] bare={id_post_purge['clean_count']}/8 clean, {id_post_purge['leak_count']}/8 leaks", flush=True)

    start_layer = 0
    if args.surgical_tail:
        start_layer = max(0, len(model.h) - 3)
        install_existing_packed_layers(
            model,
            out_hf,
            end_layer_exclusive=start_layer,
            group_size=args.group_size,
            hadamard_block=args.hadamard_block,
            hadamard_seed=args.hadamard_seed,
            scale_dtype=args.scale_dtype,
        )

    pack_report = pack_sequential_gptq(
        model,
        core_cfg,
        tok,
        group_size=args.group_size,
        hadamard_block=args.hadamard_block,
        hadamard_seed=args.hadamard_seed,
        scale_dtype=args.scale_dtype,
        itf_iters=args.itf_iters,
        start_layer=start_layer,
    )

    with _UnpackedBF16Context(model):
        ce_unpacked = quick_gate0_ce(model, tok)
    recirc_report = sweep_recirculation(model, core_cfg, tok, spec["recirc_candidates"], ce_unpacked)

    print("[FINAL TL2 AUDIT] Measuring native INT8 TL2 LUT Gate-0 CE and bare probes...", flush=True)
    ce_tl2 = quick_gate0_ce(model, tok)
    id_tl2 = check_bare_identity(model, tok)
    print(
        f"[TERNARY V2 RESULT] {model_key.upper()} Gate-0 BF16={ce_bf16:.4f} -> Unpacked={ce_unpacked:.4f} -> TL2={ce_tl2:.4f} "
        f"(dCE={ce_tl2 - ce_bf16:+.4f}) | bare={id_tl2['clean_count']}/8 leaks={id_tl2['leak_count']}/8",
        flush=True,
    )

    OUT_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = out_pt.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "cfg": core_cfg,
            "metadata": {"model_key": model_key, "builder": f"singlepass_gptq_rht_{args.report_tag}"},
        },
        str(tmp_pt),
    )
    os.replace(tmp_pt, out_pt)
    del model
    gc.collect()

    export_to_safetensors(str(out_pt), str(out_hf), model_key_override=model_key)
    cj = bf16_pkg / "chat_template.jinja"
    tc = bf16_pkg / "tokenizer_config.json"
    if cj.is_file() and "<think>" in cj.read_text(encoding="utf-8", errors="ignore"):
        shutil.copy2(cj, out_hf / "chat_template.jinja")
        if tc.is_file():
            shutil.copy2(tc, out_hf / "tokenizer_config.json")
        print(f"[TEMPLATE] Preserved <think> reasoning chat_template into {out_hf}", flush=True)
    return {
        "model_key": model_key,
        "bf16_gate0_ce": round(ce_bf16, 4),
        "unpacked_ternary_gate0_ce": round(ce_unpacked, 4),
        "tl2_ternary_gate0_ce": round(ce_tl2, 4),
        "delta_ce_vs_bf16": round(ce_tl2 - ce_bf16, 4),
        "bare_tl2": {"clean_count": id_tl2["clean_count"], "leak_count": id_tl2["leak_count"]},
        "recirc": recirc_report,
        "purge_report": purge_report,
        "out_pt": str(out_pt),
        "out_hf": str(out_hf),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mini", "main", "both"], default="both")
    ap.add_argument("--group-size", type=int, default=20)
    ap.add_argument("--hadamard-block", type=int, default=64)
    ap.add_argument("--hadamard-seed", type=int, default=42)
    ap.add_argument("--scale-dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--itf-iters", type=int, default=8)
    ap.add_argument("--surgical-tail", action="store_true", help="Preserve already-packed 0..L-4 layers and re-pack only MEMIT tail L-3..L-1")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--bf16-pkg", default="")
    ap.add_argument("--out-pt", default="")
    ap.add_argument("--out-hf", default="")
    ap.add_argument("--report-tag", default="v2")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    keys = ["mini", "main"] if args.model == "both" else [args.model]
    reports = {}
    for k in keys:
        reports[k] = build_one(k, args)
        gc.collect()

    rep_path = EXPORTS / "diagnostics" / f"singlepass_ternary_{args.report_tag}_build_{args.model}_20261207.json"
    rep_path.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    print(f"\nSAVED {rep_path}", flush=True)


if __name__ == "__main__":
    main()
