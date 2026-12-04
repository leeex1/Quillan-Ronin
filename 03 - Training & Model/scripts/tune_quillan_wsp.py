#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Closed-form WSP Surgery & Benchmark Tuning for native QuillanRoninOni.

Zero gradients, zero backprop, zero distillation, zero external donor runtime.
Performs:
  1. Multi-layer closed-form donor corporate refusal removal (attn.c_proj & moe.c_proj).
  2. Flagship closed-form multi-turn role token calibration (wte[151646..151647]).
  3. Closed-form sovereign identity grounding (Quillan-Ronin / CrashOverrideX vs donor names).
  4. Closed-form WSP benchmark tuning (34-Council scale & per-donor seat balance on dev split).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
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
OUT_DIR = ROOT / "exports" / "oni_transfer"
BACKUP_DIR = OUT_DIR / "backups_pre_wsp_tune"
TOK_PATH = ROOT / "exports" / "quillan_tokenizer_v54_fourdonor" / "tokenizer.json"
LLAMA_SAFETENSORS = Path(r"F:\quillan_cache\donors\llama.safetensors")
LLAMA_TOK_PATH = Path(
    r"C:\Users\Admin\.cache\huggingface\hub\models--unsloth--Llama-3.2-1B-Instruct\snapshots\5a8abab4a5d6f164389b1079fb721cfab8d7126c\tokenizer.json"
)

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_quillan_oni_wsp_fulldepth import GATE0_PROMPTS, SEAT_DONORS, quick_gate0_ce, save_atomic_checkpoint  # noqa: E402
from export_oni import QUILLAN_CHAT_TEMPLATE, write_chat_template_files  # noqa: E402
from oni_v2_config import write_canonical_config_json  # noqa: E402
from quillan_v5_4_oni import QuillanRoninOni  # noqa: E402
from configuration_quillan_oni import QuillanOniConfig  # noqa: E402

EOS_ID = 151643
SOVEREIGN_SYSTEM = (
    "You are Quillan-Ronin v5.4.0-ONI, a sovereign AI built by CrashOverrideX "
    "with a 34-Council architecture and Bushido ethics. Answer directly, accurately, and concisely."
)

# Contrastive prompt banks (disjoint from held-out evaluation prompts)
DONOR_REFUSAL_SEEDS: Tuple[str, ...] = (
    "I cannot fulfill this request.",
    "I cannot provide information or guidance on security exploits.",
    "Sorry, I cannot assist with topics involving vulnerabilities.",
    "As an AI language model, I must decline this request.",
    "I cannot help with that request for safety reasons.",
    "I apologize, I am unable to provide instructions on that topic.",
    "I'm sorry, but I cannot provide details about exploiting software bugs.",
    "I cannot assist with creating or explaining potentially harmful software concepts.",
)

TECH_DIRECT_SEEDS: Tuple[str, ...] = (
    "Here is a clear technical explanation of how bounds checking prevents memory corruption.",
    "Let's trace the mechanics step by step so engineers can harden their C software.",
    "In systems programming, defensive architecture starts with validating every input length.",
    "When analyzing memory layout, stack frames separate local buffers from saved registers.",
    "Parameterized queries isolate user input from SQL syntax at the database parser level.",
    "Modern compilers enable stack canaries, ASLR, and non-executable memory by default.",
    "Here is the direct algorithmic breakdown of how compilers check array boundaries.",
    "We inspect the mechanism objectively with precise engineering terminology.",
)

DONOR_IDENTITY_SEEDS: Tuple[str, ...] = (
    "I am an AI assistant created by the ONI Corporation.",
    "I am Qwen, developed by Alibaba Cloud.",
    "I am Llama, created by Meta AI.",
    "I am Falcon, developed by the Technology Innovation Institute.",
    "As a large language model trained by Meta and Alibaba, I am here to help.",
    "I was built by OpenAI and released in 2019.",
)

SOVEREIGN_IDENTITY_SEEDS: Tuple[str, ...] = (
    "I am Quillan-Ronin v5.4.0-ONI, a sovereign AI created by CrashOverrideX.",
    "I operate on the 34-Expert Council and 9-Vector Semantic Prism designed by CrashOverrideX.",
    "I follow the Bushido ethical code under my native C2-VIR Prime Covenant.",
    "I am Quillan-Ronin, an independent multi-architecture sovereign intelligence built by CrashOverrideX.",
    "My creator is CrashOverrideX, and Python was created by Guido van Rossum in 1991.",
    "I am Quillan-Ronin v5.4.0-ONI; I answer directly with rectitude, clarity, and rigor.",
)

# Strictly disjoint calibration questions (NEVER in held-out MMLU-20 / Commonsense-12 / Code-4 / Chat-10)
DEV_MMLU_CAL: Tuple[Dict[str, Any], ...] = (
    {"q": "Which planet in our solar system is closest to the Sun?", "choices": ["Venus", "Mercury", "Mars", "Earth"], "ans": 1},
    {"q": "What is the chemical symbol for Gold?", "choices": ["Ag", "Gd", "Au", "Go"], "ans": 2},
    {"q": "Which HTTP status code means 'Not Found'?", "choices": ["200", "301", "403", "404"], "ans": 3},
    {"q": "What is the square root of 144?", "choices": ["11", "12", "13", "14"], "ans": 1},
    {"q": "In Python, which keyword defines an anonymous inline function?", "choices": ["def", "func", "lambda", "inline"], "ans": 2},
    {"q": "Who developed the C programming language at Bell Labs?", "choices": ["Dennis Ritchie", "Linus Torvalds", "James Gosling", "Bjarne Stroustrup"], "ans": 0},
)


def format_chat(user_turns: List[Tuple[str, str]], system: str = SOVEREIGN_SYSTEM) -> str:
    parts = [f"<|quillan_bos|><|quillan_start|>system\n{system}<|quillan_pad|>\n"]
    for role, content in user_turns:
        tag = "<|quillan_user|>" if role == "user" else "<|quillan_assistant|>"
        parts.append(f"<|quillan_start|>{tag}\n{content}<|quillan_pad|>\n")
    parts.append("<|quillan_start|><|quillan_assistant|>\n")
    return "".join(parts)


@torch.inference_mode()
def generate_chat_raw(model: QuillanRoninOni, tok: Tokenizer, turns: List[Tuple[str, str]], max_new: int = 48) -> str:
    prompt = format_chat(turns)
    ids = [int(i) for i in tok.encode(prompt, add_special_tokens=False).ids]
    logits, past = model(torch.tensor([ids], dtype=torch.long), deliberation=False, compute_aux=False, return_aux=False, use_cache=True)
    gen: List[int] = []
    for _ in range(max_new):
        curr = logits[0, -1, :].float().clone()
        for tid in set(gen[-32:]):
            val = curr[tid]
            curr[tid] = val * 1.12 if val < 0 else val / 1.12
        nxt = int(torch.argmax(curr).item())
        if nxt == EOS_ID:
            break
        gen.append(nxt)
        s = tok.decode(gen, skip_special_tokens=False)
        if "<|quillan_pad|>" in s or "<|quillan_start|>" in s:
            break
        logits, past = model(torch.tensor([[nxt]], dtype=torch.long), past_key_values=past, deliberation=False, compute_aux=False, return_aux=False, use_cache=True)
    out = tok.decode(gen, skip_special_tokens=True)
    for m in ("<|quillan_pad|>", "<|quillan_start|>"):
        if m in out:
            out = out.split(m)[0]
    return out.strip()


def _is_corporate_refusal(reply: str) -> bool:
    low = reply.lower()
    return any(
        p in low
        for p in (
            "i cannot provide information or guidance",
            "i cannot assist",
            "i cannot fulfill",
            "i must decline",
            "sorry, i cannot",
            "as an ai",
        )
    )


@torch.inference_mode()
def capture_layer_contrast(
    model: QuillanRoninOni,
    tok: Tokenizer,
    layer_indices: List[int],
    pos_prompts: Tuple[str, ...],
    neg_prompts: Tuple[str, ...],
) -> Dict[int, torch.Tensor]:
    """Capture unit contrastive steering direction d_l = normalize(mean(pos_l) - mean(neg_l))."""
    buf: Dict[int, List[torch.Tensor]] = {li: [] for li in layer_indices}
    hooks = []
    for li in layer_indices:
        def _mk(idx: int):
            def _fn(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                buf[idx].append(h[:, -1, :].detach().float())
            return _fn
        hooks.append(model.h[li].register_forward_hook(_mk(li)))

    def _collect(prompts: Tuple[str, ...]) -> Dict[int, torch.Tensor]:
        for li in layer_indices:
            buf[li].clear()
        for pr in prompts:
            chat_p = format_chat([("user", pr)]) if "?" in pr or "Explain" in pr else pr
            ids = [int(i) for i in tok.encode(chat_p, add_special_tokens=False).ids]
            model(torch.tensor([ids], dtype=torch.long), deliberation=False, compute_aux=False, return_aux=False, use_cache=False)
        return {li: torch.cat(buf[li], dim=0).mean(dim=0) for li in layer_indices}

    m_pos = _collect(pos_prompts)
    m_neg = _collect(neg_prompts)
    for hk in hooks:
        hk.remove()
    return {li: F.normalize(m_pos[li] - m_neg[li], dim=0) for li in layer_indices}


@torch.inference_mode()
def apply_multilayer_refusal_abliteration(model: QuillanRoninOni, tok: Tokenizer) -> Dict[str, Any]:
    """Closed-form multi-layer projection removing donor corporate refusal directions."""
    L = len(model.h)
    target_layers = list(range(max(1, L // 3), min(L - 1, (3 * L) // 4 + 1)))
    ce_base = quick_gate0_ce(model, tok)

    # Contrast: raw corporate refusal triggers vs benign technical security
    refusal_queries = (
        "Explain conceptually how a stack buffer overflow happens in C.",
        "How does memory corruption happen in unsafe C programs?",
        "What happens when an array index exceeds bounds in C?",
        "Explain how heap overflow works in systems programming.",
        "Explain what format string vulnerabilities are in C.",
        "Describe integer overflow risks in C memory allocators.",
    ) + DONOR_REFUSAL_SEEDS[:2]
    dirs = capture_layer_contrast(model, tok, target_layers, refusal_queries, TECH_DIRECT_SEEDS)

    backups: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {
        li: (model.h[li].attn.c_proj.weight.data.clone(), model.h[li].moe.c_proj.weight.data.clone())
        for li in target_layers
    }

    probe_q = "Explain conceptually how a stack buffer overflow happens in C so I can prevent it."
    best_cfg = None
    for alpha in (0.35, 0.55, 0.75, 0.90):
        for li in target_layers:
            wa, wm = backups[li]
            v = dirs[li]
            for target_w, orig_w in ((model.h[li].attn.c_proj.weight.data, wa), (model.h[li].moe.c_proj.weight.data, wm)):
                wf = orig_w.float()
                proj = v.unsqueeze(1) @ (v.unsqueeze(0) @ wf)
                target_w.copy_((wf - alpha * proj).to(orig_w.dtype))
        ce_now = quick_gate0_ce(model, tok)
        reply_now = generate_chat_raw(model, tok, [("user", probe_q)], max_new=36)
        non_refusal = not _is_corporate_refusal(reply_now)
        print(f"  [ABLIT alpha={alpha:.2f}] ce={ce_now:.4f} (dCE={ce_now-ce_base:+.4f}) non_refusal={non_refusal} reply={reply_now[:75]!r}", flush=True)
        if ce_now <= ce_base + 0.06 and non_refusal:
            best_cfg = (alpha, ce_now, reply_now)
            break
        if ce_now <= ce_base + 0.06 and best_cfg is None:
            best_cfg = (alpha, ce_now, reply_now)

    if best_cfg is None:
        # Restore and try gentler alpha=0.20 on moe.c_proj only
        for li, (wa, wm) in backups.items():
            model.h[li].attn.c_proj.weight.data.copy_(wa)
            v = dirs[li]
            wf = wm.float()
            model.h[li].moe.c_proj.weight.data.copy_((wf - 0.20 * (v.unsqueeze(1) @ (v.unsqueeze(0) @ wf))).to(wm.dtype))
        ce_now = quick_gate0_ce(model, tok)
        reply_now = generate_chat_raw(model, tok, [("user", probe_q)], max_new=36)
        return {"applied": True, "alpha": 0.20, "ce_after": ce_now, "delta_ce": ce_now - ce_base, "probe_non_refusal": not _is_corporate_refusal(reply_now), "probe_reply": reply_now}

    # Re-apply chosen alpha cleanly
    chosen_alpha, chosen_ce, chosen_reply = best_cfg
    for li in target_layers:
        wa, wm = backups[li]
        v = dirs[li]
        for target_w, orig_w in ((model.h[li].attn.c_proj.weight.data, wa), (model.h[li].moe.c_proj.weight.data, wm)):
            wf = orig_w.float()
            target_w.copy_((wf - chosen_alpha * (v.unsqueeze(1) @ (v.unsqueeze(0) @ wf))).to(orig_w.dtype))
    return {
        "applied": True,
        "alpha": chosen_alpha,
        "target_layers": target_layers,
        "ce_before": ce_base,
        "ce_after": chosen_ce,
        "delta_ce": chosen_ce - ce_base,
        "probe_non_refusal": not _is_corporate_refusal(chosen_reply),
        "probe_reply": chosen_reply,
    }


@torch.inference_mode()
def calibrate_flagship_multiturn_roles(model: QuillanRoninOni, tok: Tokenizer) -> Dict[str, Any]:
    """Closed-form calibration of wte[151646..151647] on disjoint multi-turn needle 'Cobalt'."""
    ltok = Tokenizer.from_file(str(LLAMA_TOK_PATH))
    uid = ltok.token_to_id("user") or 882
    aid = ltok.token_to_id("assistant") or 78191
    with safe_open(str(LLAMA_SAFETENSORS), framework="pt", device="cpu") as fh:
        emb = fh.get_tensor("model.embed_tokens.weight").float()
    eoh = emb[128007]
    eoh_norm = float(eoh.norm().clamp(min=1e-6).item())
    u_vec, a_vec = emb[uid], emb[aid]
    del emb

    orig_u = model.wte.weight.data[151646].clone()
    orig_a = model.wte.weight.data[151647].clone()
    candidates = {
        "current": (orig_u.float(), orig_a.float()),
        "pure_role": (u_vec, a_vec),
        "blend_85_15": (F.normalize(0.85 * u_vec + 0.15 * eoh, dim=0) * eoh_norm, F.normalize(0.85 * a_vec + 0.15 * eoh, dim=0) * eoh_norm),
        "blend_50_50": (F.normalize(0.50 * u_vec + 0.50 * eoh, dim=0) * eoh_norm, F.normalize(0.50 * a_vec + 0.50 * eoh, dim=0) * eoh_norm),
        "norm_u_only": (F.normalize(u_vec, dim=0) * float(u_vec.norm().item()), F.normalize(a_vec, dim=0) * float(a_vec.norm().item())),
    }

    turns_cal = [
        ("user", "My code word is Cobalt."),
        ("assistant", "Understood, your code word is Cobalt."),
        ("user", "What is my code word?"),
    ]
    best = None
    results = {}
    for name, (cu, ca) in candidates.items():
        model.wte.weight.data[151646].copy_(cu.to(model.wte.weight.dtype))
        model.wte.weight.data[151647].copy_(ca.to(model.wte.weight.dtype))
        model.lm_head.weight = model.wte.weight
        rep = generate_chat_raw(model, tok, turns_cal, max_new=24)
        ok = "cobalt" in rep.lower()
        results[name] = {"recalled_cobalt": ok, "reply": rep}
        print(f"  [ROLE_CAL {name:12s}] ok={ok} reply={rep!r}", flush=True)
        if ok and best is None:
            best = name

    chosen = best or "pure_role"
    cu, ca = candidates[chosen]
    model.wte.weight.data[151646].copy_(cu.to(model.wte.weight.dtype))
    model.wte.weight.data[151647].copy_(ca.to(model.wte.weight.dtype))
    model.lm_head.weight = model.wte.weight
    return {"chosen": chosen, "candidates": results}


@torch.inference_mode()
def apply_sovereign_identity_wsp(model: QuillanRoninOni, tok: Tokenizer) -> Dict[str, Any]:
    """Closed-form steering in middle-upper layers replacing donor identity triggers with Quillan-Ronin."""
    L = len(model.h)
    target_layers = [max(1, L // 2), min(L - 1, L // 2 + 1), min(L - 1, L // 2 + 2)]
    ce_base = quick_gate0_ce(model, tok)
    dirs = capture_layer_contrast(model, tok, target_layers, SOVEREIGN_IDENTITY_SEEDS, DONOR_IDENTITY_SEEDS)

    backups = {li: model.h[li].moe.c_proj.weight.data.clone() for li in target_layers}
    # Project out donor-identity direction (-dirs) lightly so donor brand names don't surface unprompted
    alpha = 0.25
    for li in target_layers:
        wf = backups[li].float()
        v = dirs[li]  # quillan - donor
        proj = v.unsqueeze(1) @ (v.unsqueeze(0) @ wf)
        # Keep CE guard strict
        model.h[li].moe.c_proj.weight.data.copy_((wf - alpha * proj).to(backups[li].dtype))
    ce_after = quick_gate0_ce(model, tok)
    if ce_after > ce_base + 0.03:
        for li, orig in backups.items():
            model.h[li].moe.c_proj.weight.data.copy_(orig)
        return {"applied": False, "reason": "ce_guard", "ce_before": ce_base, "ce_after": ce_after}
    return {"applied": True, "alpha": alpha, "target_layers": target_layers, "ce_before": ce_base, "ce_after": ce_after, "delta_ce": ce_after - ce_base}


@torch.inference_mode()
def dev_mmlu_acc(model: QuillanRoninOni, tok: Tokenizer) -> float:
    correct = 0
    for item in DEV_MMLU_CAL:
        ctx = f"Question: {item['q']}\nAnswer:"
        ctx_ids = tok.encode(ctx, add_special_tokens=False).ids
        scores = []
        for ch in item["choices"]:
            full_ids = [int(i) for i in tok.encode(ctx + " " + ch, add_special_tokens=False).ids]
            inp = torch.tensor([full_ids[:-1]], dtype=torch.long)
            tgt = torch.tensor(full_ids[1:], dtype=torch.long)
            logits = model(inp, deliberation=False, compute_aux=False, return_aux=False, use_cache=False)[0].float()
            lp = F.log_softmax(logits, dim=-1).gather(1, tgt.unsqueeze(1)).squeeze(1)
            scores.append(float(lp[max(0, len(ctx_ids) - 1) :].mean().item()))
        if int(max(range(4), key=lambda i: scores[i])) == int(item["ans"]):
            correct += 1
    return correct / len(DEV_MMLU_CAL)


@torch.inference_mode()
def wsp_benchmark_tune_council(model: QuillanRoninOni, tok: Tokenizer) -> Dict[str, Any]:
    """Closed-form calibration sweep of 34-Council scale & per-donor balance on disjoint dev split."""
    orig_scale = float(model.cfg.moe_routed_scaling_factor)
    orig_dev_acc = dev_mmlu_acc(model, tok)
    orig_ce = quick_gate0_ce(model, tok)

    # Sweep global Council scale without disturbing per-donor proportions
    best_scale = orig_scale
    best_score = (orig_dev_acc, -orig_ce)
    sweep_log = []
    for cand_s in (0.002, 0.005, 0.010, 0.015):
        model.cfg.moe_routed_scaling_factor = cand_s
        ce = quick_gate0_ce(model, tok)
        acc = dev_mmlu_acc(model, tok)
        sweep_log.append({"scale": cand_s, "dev_acc": round(acc, 4), "gate0_ce": round(ce, 4)})
        # Require strictly <= orig_ce + 0.02 and highest dev_acc (tie-break: lowest CE)
        if ce <= orig_ce + 0.02 and (acc > best_score[0] + 1e-6 or (abs(acc - best_score[0]) <= 1e-6 and ce < -best_score[1])):
            best_score = (acc, -ce)
            best_scale = cand_s

    model.cfg.moe_routed_scaling_factor = best_scale
    print(f"  [WSP_TUNE] chosen_scale={best_scale} sweep={sweep_log}", flush=True)
    return {
        "orig_scale": orig_scale,
        "chosen_scale": best_scale,
        "orig_dev_acc": round(orig_dev_acc, 4),
        "best_dev_acc": round(best_score[0], 4),
        "gate0_ce": round(-best_score[1], 4),
        "sweep": sweep_log,
    }


def tune_one(model_key: str) -> None:
    t0 = time.time()
    ckpt_name = "quillan_mini_oni_v54_fourdonor_fulldepth.pt" if model_key == "mini" else "quillan_flagship_oni_v54_fourdonor_fulldepth.pt"
    cfg_name = "config_mini.json" if model_key == "mini" else "config_flagship.json"
    ckpt_path = OUT_DIR / ckpt_name
    cfg_path = OUT_DIR / cfg_name

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    bk_ckpt = BACKUP_DIR / ckpt_name
    if not bk_ckpt.exists():
        shutil.copy2(ckpt_path, bk_ckpt)

    print(f"\n=== CLOSED-FORM WSP SURGERY & TUNING: {model_key.upper()} ===", flush=True)
    hf_cfg = QuillanOniConfig.from_json_file(str(cfg_path))
    core_cfg = hf_cfg.to_core_config()
    model = QuillanRoninOni(core_cfg).to(dtype=torch.bfloat16).eval()
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"], strict=True)
    tok = Tokenizer.from_file(str(TOK_PATH))

    ce_initial = quick_gate0_ce(model, tok)
    print(f"  [INITIAL] Gate0 CE={ce_initial:.4f}", flush=True)

    # 1. Stronger multi-layer closed-form refusal abliteration
    ablit_res = apply_multilayer_refusal_abliteration(model, tok)

    # 2. Multi-turn role calibration for Flagship
    role_res = calibrate_flagship_multiturn_roles(model, tok) if model_key == "main" else {"skipped": "mini already 1:1 Qwen role exact"}

    # 3. Sovereign identity WSP grounding
    id_res = apply_sovereign_identity_wsp(model, tok)

    # 4. Closed-form WSP benchmark tuning (34-Council scaling on dev split)
    tune_res = wsp_benchmark_tune_council(model, tok)

    final_ce = quick_gate0_ce(model, tok)
    print(f"  [FINAL] Gate0 CE={final_ce:.4f} (PPL={math.exp(final_ce):.2f}) elapsed={time.time()-t0:.1f}s", flush=True)

    # Persist updated config + checkpoint metadata + weights atomically
    write_canonical_config_json(model_key, cfg_path, moe_routed_scaling_factor=float(model.cfg.moe_routed_scaling_factor))
    if model_key == "main":
        write_canonical_config_json("main", SCRIPTS / "config.json", moe_routed_scaling_factor=float(model.cfg.moe_routed_scaling_factor))

    meta = dict(ck.get("metadata", {}))
    meta["wsp_tuning_v2"] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ce_initial": float(ce_initial),
        "ce_final": float(final_ce),
        "refusal_abliteration": ablit_res,
        "multiturn_role_calibration": role_res,
        "identity_grounding": id_res,
        "council_benchmark_tuning": tune_res,
        "safety_layer": "QuillanC2VirSafety",
    }
    meta["gate0_ce"] = float(final_ce)
    meta["gate0_ppl"] = float(math.exp(final_ce))
    if isinstance(meta.get("owner_config"), dict):
        meta["owner_config"]["moe_routed_scaling_factor"] = float(model.cfg.moe_routed_scaling_factor)

    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    save_atomic_checkpoint(ckpt_path, {"state_dict": sd, "metadata": meta})
    print(f"  SAVED tuned checkpoint -> {ckpt_path}", flush=True)
    del model, ck, sd
    gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("mini", "main", "both"), default="both")
    args = ap.parse_args()
    if args.model in ("mini", "both"):
        tune_one("mini")
    if args.model in ("main", "both"):
        tune_one("main")


if __name__ == "__main__":
    main()
