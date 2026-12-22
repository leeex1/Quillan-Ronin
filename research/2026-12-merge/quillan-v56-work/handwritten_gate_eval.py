#!/usr/bin/env python3
"""Evaluator: hand-written moe_gate program on REAL Mini checkpoint.
CPU, batch1 x seq48 (declared deviation: small batch for CPU), no
optimizer step, no weight updates persist. Off = shipped zero gate;
On = program applied in memory only."""
import dataclasses, gc, json, math, pathlib, sys, time
ROOT = pathlib.Path.home() / "workspace/quillan-build"
WORK = pathlib.Path.home() / "workspace/quillan-v56-work"
sys.path.insert(0, str(ROOT / "src"))
import torch
from quillan_handwritten_gate import apply_handwritten_moe_gate
from quillan_v5_4_oni import QuillanOniConfig, QuillanRoninOni
from safetensors.torch import load_file

raw = json.loads((WORK / "mini_ckpt/config.json").read_text())
for k, v in (("router_mode", "dense_pull"), ("num_experts", 34),
             ("body_carrier_mode", False), ("use_mod", False),
             ("use_mor", False), ("max_seq_len", 1024),
             ("full_mode_every", 1), ("use_diverse_moe", False),
             ("recirc_enabled", False), ("recirculation", False),
             ("use_evo_moe", False), ("expert_rank_mode", "uniform"),
             ("use_handwritten_moe_gate", False)):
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
print("unexpected", len(inc.unexpected_keys), inc.unexpected_keys[:8], flush=True)
print("params", sum(p.numel() for p in model.parameters()), flush=True)
gate_max = max(float(b.moe.moe_gate.weight.abs().max()) for b in model.h)
bias_max = max(float(b.moe.moe_gate.bias.abs().max()) for b in model.h)
print("shipped moe_gate max|w|", gate_max, "max|b|", bias_max,
      "layers", len(model.h), flush=True)

from tokenizers import Tokenizer
tok = Tokenizer.from_file(str(WORK / "mini_ckpt/tokenizer.json"))
text = ("The council deliberates. Every member parses the question, "
        "weighs the evidence, and answers as one. ") * 4
ids = torch.tensor([tok.encode(text).ids[:48]], dtype=torch.long)
labels = ids.clone()
print("batch", list(ids.shape), flush=True)

pulls, gates = [], []
handles = []
for blk in model.h:
    handles.append(blk.moe.register_forward_hook(
        lambda m, i, o: pulls.append(o[1].detach().float())))
    handles.append(blk.moe.moe_gate.register_forward_hook(
        lambda m, i, o: gates.append(torch.tanh(o.detach().float()))))

def run(label):
    pulls.clear(); gates.clear()
    for p in model.parameters():
        p.requires_grad_(False)
    exp_params, gate_params = [], []
    for blk in model.h:
        for e in blk.moe.experts:
            exp_params += list(e.parameters())
        gate_params += list(blk.moe.moe_gate.parameters())
    for p in exp_params + gate_params:
        p.requires_grad_(True)
    model.eval()
    t0 = time.time()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, ce, aux = model(ids, labels=labels, return_aux=True,
                                compute_aux=True)
    grads = torch.autograd.grad(ce, exp_params + gate_params,
                                allow_unused=True)
    eg = math.sqrt(sum(float((g.float() ** 2).sum())
                       for g in grads[:len(exp_params)] if g is not None))
    gg = math.sqrt(sum(float((g.float() ** 2).sum())
                       for g in grads[len(exp_params):] if g is not None))
    # pull stats pooled over layers/tokens (last occurrence per layer set)
    P = torch.cat([p.reshape(-1, p.shape[-1]) for p in pulls[-len(model.h):]])
    H = -(P.clamp_min(1e-9).log() * P).sum(-1)
    G = torch.cat([g.flatten() for g in gates[-len(model.h):]])
    out = {"label": label, "ce": float(ce.detach()),
           "expert_grad_norm": eg, "gate_grad_norm": gg,
           "pull_entropy_mean": float(H.mean()),
           "effective_experts": float(H.mean().exp()),
           "max_pull_share_mean": float(P.max(-1).values.mean()),
           "max_mean_pull": float(P.mean(0).max()),
           "pull_min": float(P.min()),
           "gate_mean": float(G.mean()), "gate_min": float(G.min()),
           "gate_max": float(G.max()),
           "gate_frac_nonpos": float((G <= 0).float().mean()),
           "logits_abs_mean": float(logits.detach().float().abs().mean()),
           "seconds": round(time.time() - t0, 1)}
    print(json.dumps(out), flush=True)
    return out

results = [run("off_shipped_zero_gate")]
stats = apply_handwritten_moe_gate(model.h, target=0.05, modulation=0.5)
print("applied layers", len(stats), "first", stats[0], "last", stats[-1],
      flush=True)
results.append(run("on_handwritten_program"))
for h in handles:
    h.remove()
(WORK / "handwritten-gate-eval-2026-12-18.json").write_text(
    json.dumps(results, indent=2))
print("DONE")
