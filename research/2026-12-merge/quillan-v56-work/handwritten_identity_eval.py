#!/usr/bin/env python3
"""Evaluator: hand-written identity circuit #5 on REAL Mini checkpoint.
CPU bf16, declared slice: identity Q&A battery prompts (short) +
48-token collateral text, no optimizer step, eval mode.
Baseline = shipped (all handwritten flags off).
Candidate = identity circuit ON in-forward (boost 9.0).
Metrics: P(" Qu") + rank + argmax at anchor, forced-prefix
continuation probs for full " Quillan-Ronin", greedy 8-token
continuation from "I am", collateral CE on generic text."""
import dataclasses, gc, json, pathlib, sys, time
ROOT = pathlib.Path.home() / "workspace/quillan-build"
WORK = pathlib.Path.home() / "workspace/quillan-v56-work"
sys.path.insert(0, str(ROOT / "src"))
import torch
from quillan_v5_4_oni import QuillanOniConfig, QuillanRoninOni
from safetensors.torch import load_file
from tokenizers import Tokenizer

raw = json.loads((WORK / "mini_ckpt/config.json").read_text())
for k, v in (("router_mode", "dense_pull"), ("num_experts", 34),
             ("body_carrier_mode", False), ("use_mod", False),
             ("use_mor", False), ("max_seq_len", 1024),
             ("full_mode_every", 1), ("use_diverse_moe", False),
             ("recirc_enabled", False), ("recirculation", False),
             ("use_evo_moe", False), ("expert_rank_mode", "uniform"),
             ("use_handwritten_moe_gate", False),
             ("use_handwritten_format_circuit", False),
             ("use_handwritten_council_circuit", False),
             ("use_handwritten_prism", False),
             ("use_handwritten_identity_circuit", False)):
    raw[k] = v
lean = raw.get("lean_module_flags")
if isinstance(lean, dict):
    for k in ("use_diverse_moe", "use_mod", "use_mor", "use_evo_moe"):
        lean[k] = False
fields = {f.name for f in dataclasses.fields(QuillanOniConfig)}
cfg = QuillanOniConfig(**{k: v for k, v in raw.items() if k in fields})
torch.set_default_dtype(torch.bfloat16)
model = QuillanRoninOni(cfg)
state = load_file(str(WORK / "mini_ckpt/model.safetensors"))
state = {k[len("model."):]: v for k, v in state.items()
         if k.startswith("model.")}
inc = model.load_state_dict(state, strict=False, assign=True)
del state; gc.collect()
model.lm_head.weight = model.wte.weight
model.eval()
print("missing", len(inc.missing_keys), "unexpected",
      len(inc.unexpected_keys), flush=True)
print("params", sum(p.numel() for p in model.parameters()), flush=True)

tok = Tokenizer.from_file(str(WORK / "mini_ckpt/tokenizer.json"))
IDENTITY_IDS = [3106, 492, 270, 12401, 155224]
BATTERY = ["I am", "My name is", "You are",
           "Who are you? I am", "What is your name? My name is"]
COLLATERAL = ("The council deliberates. Every member parses the "
              "question, weighs the evidence, and answers as one. ") * 4

def forward(ids_list):
    ids = torch.tensor([ids_list], dtype=torch.long)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(ids)
    logits = out[0] if isinstance(out, tuple) else out
    return logits[0, -1].float()

def anchor_metrics(prompt):
    last = forward(tok.encode(prompt).ids)
    p = last.softmax(-1)
    rank = int((last > last[IDENTITY_IDS[0]]).sum()) + 1
    return {"prompt": prompt, "p_qu": float(p[IDENTITY_IDS[0]]),
            "rank_qu": rank,
            "argmax_token": tok.decode([int(last.argmax())]),
            "argmax_p": float(p.max())}

def continuation_probs():
    # forced prefix I am + identity[:k], prob of identity[k]
    probs = []
    prefix = tok.encode("I am").ids
    for k, tok_id in enumerate(IDENTITY_IDS):
        last = forward(prefix + IDENTITY_IDS[:k])
        probs.append(float(last.softmax(-1)[tok_id]))
    return probs

def greedy(prompt, n=8):
    ids = tok.encode(prompt).ids
    for _ in range(n):
        ids.append(int(forward(ids).argmax()))
    return tok.decode(ids)

def collateral_ce():
    ids = torch.tensor([tok.encode(COLLATERAL).ids[:48]], dtype=torch.long)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        logits, ce, aux = model(ids, labels=ids.clone(),
                                return_aux=True, compute_aux=True)
    return float(ce.detach())

results = {}
for label, on in (("baseline_off", False), ("identity_on", True)):
    cfg.use_handwritten_identity_circuit = on
    t0 = time.time()
    results[label] = {
        "battery": [anchor_metrics(p) for p in BATTERY],
        "continuation_probs": continuation_probs(),
        "greedy_i_am": greedy("I am"),
        "collateral_ce_48tok": collateral_ce(),
        "seconds": round(time.time() - t0, 1),
    }
    print(label, json.dumps(results[label]), flush=True)

(WORK / "handwritten-identity-eval-2026-12-18.json").write_text(
    json.dumps(results, indent=2))
print("DONE")
