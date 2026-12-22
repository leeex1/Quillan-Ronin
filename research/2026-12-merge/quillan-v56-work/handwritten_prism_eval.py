#!/usr/bin/env python3
"""Evaluator: hand-written prism program #4 on REAL Mini checkpoint.
CPU, batch1 x seq32 (declared deviation), no optimizer step.
Baseline = programs #1 gate + #3 council ON, prism off.
Candidate = baseline + prism shard priors (amplitude 0.5)."""
import dataclasses, gc, json, math, pathlib, sys, time
ROOT = pathlib.Path.home() / "workspace/quillan-build"
WORK = pathlib.Path.home() / "workspace/quillan-v56-work"
sys.path.insert(0, str(ROOT / "src"))
import torch
from quillan_handwritten_gate import apply_handwritten_moe_gate
from quillan_handwritten_council import apply_handwritten_council_circuit
from quillan_handwritten_prism import (VECTORS, apply_handwritten_prism,
    handwritten_prism_shares)
from quillan_v5_4_oni import QuillanOniConfig, QuillanRoninOni
from safetensors.torch import load_file

raw = json.loads((WORK / "mini_ckpt/config.json").read_text())
for k, v in (("router_mode", "dense_pull"), ("num_experts", 34),
             ("body_carrier_mode", False), ("use_mod", False),
             ("use_mor", False), ("max_seq_len", 1024),
             ("full_mode_every", 1), ("use_diverse_moe", False),
             ("recirc_enabled", False), ("recirculation", False),
             ("use_evo_moe", False), ("expert_rank_mode", "uniform"),
             ("use_handwritten_moe_gate", False),
             ("use_handwritten_council_circuit", False),
             ("use_handwritten_prism", False)):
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
print("prism_rank", model.h[0].attn.prism.rank, "layers", len(model.h),
      flush=True)
# shipped shard RMS dispersion (before any program)
for L in (0, 11, 23):
    pr = model.h[L].attn.prism
    mods = pr.vectors if pr.vectors is not None else pr.up
    rms = [float(mods[n].weight.float().pow(2).mean().sqrt())
           for n, _, _ in VECTORS]
    print("shipped prism RMS layer", L, [round(r, 5) for r in rms],
          "max/min", round(max(rms) / min(rms), 3), flush=True)

from tokenizers import Tokenizer
tok = Tokenizer.from_file(str(WORK / "mini_ckpt/tokenizer.json"))
text = ("The council deliberates. Every member parses the question, "
        "weighs the evidence, and answers as one. ") * 4
ids = torch.tensor([tok.encode(text).ids[:32]], dtype=torch.long)
labels = ids.clone()
print("batch", list(ids.shape), flush=True)

pulls, prism_inputs = [], []
handles = [blk.moe.register_forward_hook(
    lambda m, i, o: pulls.append(o[1].detach().float()))
    for blk in model.h]
handles += [blk.attn.prism.register_forward_hook(
    lambda m, i, o: prism_inputs.append(i[0].detach()))
    for blk in model.h]

def shard_stats():
    """Per-vector output-norm shares from captured prism inputs."""
    per_layer = prism_inputs[-len(model.h):]
    subset = [0, len(model.h)//2, len(model.h)-1]
    shares_all = []
    with torch.no_grad():
        for li in subset:
            blk, x = model.h[li], per_layer[li]
            pr = blk.attn.prism
            def proj(n):
                if pr.vectors is not None:
                    return pr.vectors[n](x)
                return pr.up[n](pr.down[n](x))
            norms = torch.tensor([
                float(proj(n).float().pow(2).mean().sqrt())
                for n, _, _ in VECTORS])
            shares_all.append(norms / norms.sum())
    S = torch.stack(shares_all)  # [layers, 9]
    H = -(S.clamp_min(1e-9).log() * S).sum(-1)
    written = torch.stack([handwritten_prism_shares(L, len(model.h))
                           for L in subset])
    return {
        "shard_share_mean": [round(float(v), 4) for v in S.mean(0)],
        "shard_share_layer0": [round(float(v), 4) for v in S[0]],
        "shard_share_layer_last": [round(float(v), 4) for v in S[-1]],
        "shard_entropy_mean": float(H.mean()),
        "shard_entropy_min_layer": float(H.min()),
        "shard_max_share_mean": float(S.max(-1).values.mean()),
        "shard_share_max_overall": float(S.max()),
        "written_share_mean": [round(float(v), 4)
                               for v in written.mean(0)],
        "share_vs_written_l1_mean": float((S - written).abs().sum(-1).mean()),
    }

def run(label):
    pulls.clear(); prism_inputs.clear()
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
           "effective_experts": float(H.mean().exp()),
           "max_mean_pull": float(P.mean(0).max()),
           "logits_abs_mean": float(logits.detach().float().abs().mean()),
           "seconds": round(time.time() - t0, 1)}
    out.update(shard_stats())
    print(json.dumps(out), flush=True)
    return out

apply_handwritten_moe_gate(model.h, target=0.05, modulation=0.5)
apply_handwritten_council_circuit(model.h, amplitude=0.5)
cfg.use_handwritten_council_circuit = True
results = [run("gate_council_on_prism_off_baseline")]
stats = apply_handwritten_prism(model.h, amplitude=0.5)
cfg.use_handwritten_prism = True
print("prism applied layers", len(stats), "first", stats[0],
      "last", stats[-1], flush=True)
results.append(run("gate_council_prism_on"))
for h in handles:
    h.remove()
(WORK / "handwritten-prism-eval-2026-12-18.json").write_text(
    json.dumps(results, indent=2))
print("DONE")
