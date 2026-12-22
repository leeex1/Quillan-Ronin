#!/usr/bin/env python3
"""Evaluator: oscillator #7 post-merge arm on REAL Mini. CPU 1x48 declared deviation. Baseline gate+council, candidate +oscillator."""
import dataclasses, gc, json, math, pathlib, sys, time
ROOT = pathlib.Path.home() / "workspace/quillan-build"
WORK = pathlib.Path.home() / "workspace/quillan-v56-work"
sys.path.insert(0, str(ROOT / "src"))
import torch
from quillan_handwritten_gate import apply_handwritten_moe_gate
from quillan_handwritten_council import (ROSTER,
    apply_handwritten_council_circuit)
from quillan_v5_4_oni import QuillanOniConfig, QuillanRoninOni, PERSONA_PRIOR
from safetensors.torch import load_file

raw = json.loads((WORK / "mini_ckpt/config.json").read_text())
for k, v in (("router_mode", "dense_pull"), ("num_experts", 34),
             ("body_carrier_mode", False), ("use_mod", False),
             ("use_mor", False), ("max_seq_len", 1024),
             ("full_mode_every", 1), ("use_diverse_moe", False),
             ("recirc_enabled", False), ("recirculation", False),
             ("use_evo_moe", False), ("expert_rank_mode", "uniform"),
             ("use_handwritten_moe_gate", False),
             ("use_handwritten_council_circuit", False)):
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
print("missing", len(inc.missing_keys), inc.missing_keys[:8], flush=True)
print("unexpected", len(inc.unexpected_keys), inc.unexpected_keys[:8],
      flush=True)
print("params", sum(p.numel() for p in model.parameters()), flush=True)
# shipped prior check vs roster confidences
prior_dev = max(float((b.moe.pull_gate.prior.float() - PERSONA_PRIOR)
                      .abs().max()) for b in model.h)
print("shipped prior max dev from roster", prior_dev,
      "layers", len(model.h), flush=True)

from tokenizers import Tokenizer
tok = Tokenizer.from_file(str(WORK / "mini_ckpt/tokenizer.json"))
text = ("The council deliberates. Every member parses the question, "
        "weighs the evidence, and answers as one. ") * 4
ids = torch.tensor([tok.encode(text).ids[:48]], dtype=torch.long)
labels = ids.clone()
print("batch", list(ids.shape), flush=True)

pulls = []
handles = [blk.moe.register_forward_hook(
    lambda m, i, o: pulls.append(o[1].detach().float()))
    for blk in model.h]

def cluster_shares(mean_pull):
    return [round(float(mean_pull[[i for i, (c, _) in enumerate(ROSTER)
                                    if c == k]].sum()), 4)
            for k in range(4)]

def run(label):
    pulls.clear()
    model.eval()
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        logits, ce, aux = model(ids, labels=labels, return_aux=True,
                                compute_aux=True)
    per_layer = pulls[-len(model.h):]
    P = torch.cat([p.reshape(-1, p.shape[-1]) for p in per_layer])
    H = -(P.clamp_min(1e-9).log() * P).sum(-1)
    out = {"label": label, "ce": float(ce.detach()),
           "pull_entropy_mean": float(H.mean()),
           "pull_entropy_min_layer": float(min(
               float((-(p.clamp_min(1e-9).log() * p).sum(-1)).mean())
               for p in per_layer)),
           "effective_experts": float(H.mean().exp()),
           "max_pull_share_mean": float(P.max(-1).values.mean()),
           "max_mean_pull": float(P.mean(0).max()),
           "pull_min": float(P.min()),
           "frac_pull_below_floor": float((P < 0.10 / 34).float().mean()),
           "cluster_shares_pooled": cluster_shares(P.mean(0)),
           "cluster_shares_layer0": cluster_shares(
               per_layer[0].reshape(-1, 34).mean(0)),
           "cluster_shares_layer_last": cluster_shares(
               per_layer[-1].reshape(-1, 34).mean(0)),
           "logits_abs_mean": float(logits.detach().float().abs().mean()),
           "seconds": round(time.time() - t0, 1)}
    print(json.dumps(out), flush=True)
    return out

apply_handwritten_moe_gate(model.h, target=0.05, modulation=0.5)
results = []
stats = apply_handwritten_council_circuit(model.h, amplitude=0.5)
cfg.use_handwritten_council_circuit = True  # floor half, forward-time
print("council applied layers", len(stats), "first", stats[0],
      "last", stats[-1], flush=True)
results.append(run("gate_council_osc_off_baseline"))
def reset_delta():
    for b in model.h: b.moe.pull_gate._osc_delta_state = None
cfg.use_handwritten_oscillator = True
reset_delta(); results.append(run("gate_council_osc_on_default_gains"))
reset_delta(); results.append(run("gate_council_osc_on_second_pass_delta_warm"))
for k in ("theta","gamma","alpha","beta","delta_amp"):
    setattr(cfg, f"handwritten_oscillator_{k}",
            getattr(cfg, f"handwritten_oscillator_{k}")/2)
reset_delta(); results.append(run("gate_council_osc_on_half_gains"))
for h in handles:
    h.remove()
(WORK / "oscillator-eval-2026-12-19.json").write_text(
    json.dumps(results, indent=2))
print("DONE")
