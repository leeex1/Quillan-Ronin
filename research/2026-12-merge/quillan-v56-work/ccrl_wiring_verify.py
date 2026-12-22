#!/usr/bin/env python3
"""CCRL wiring-fix verification. Measurement only: no optimizer, no updates.

Checks: wrapper.cfg passthrough, attach_paper_hooks delegation, train loss
= ce + total_aux single-counted, identity at ccrl weight 0, per-expert cost
source, new gradient ratio on real Mini + real batches, checkpoint param
accounting, all-flags hooks attach.
"""
import json, math, pathlib, random, sys, time, statistics, gc
ROOT = pathlib.Path.home() / "workspace/quillan-build"
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "training"))
import torch
import colab_runner as R

WORK = pathlib.Path.home() / "workspace/quillan-v56-work"
cfg = R.default_config("mini", "wsp+gradient", "L4")
cfg.update(gradient_scope="backbone_no_wte", gradient_lr_peak=1e-5,
           micro_batch=2, grad_accum=16, ccrl_reward_weight=0.01,
           checkpoint_every_steps=25, run_id="v56-mini-probe-allpapers")
print("probe_hash_repro", R.config_hash(cfg) ==
      "78c12b4c526d010e13d129b05650e7cc1d4191ed14cd0a6f71cdfe29348e50a3", flush=True)

records, audit = R.load_records(WORK / "samurai_clean_reasoning_v1.jsonl")
splits = R.split_records(records, cfg)
from tokenizers import Tokenizer as _Tok
_raw = _Tok.from_file(str(WORK / "mini_ckpt/tokenizer.json"))
class _Wrap:
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": _raw.encode(text, add_special_tokens=add_special_tokens).ids}
tok = _Wrap()

raw = json.loads((WORK / "mini_ckpt/config.json").read_text())
for k, v in (("router_mode", "dense_pull"), ("num_experts", 34),
             ("body_carrier_mode", False), ("use_mod", False),
             ("use_mor", False), ("max_seq_len", 1024),
             ("full_mode_every", 1), ("use_diverse_moe", False),
             ("recirc_enabled", False), ("recirculation", False),
             ("use_evo_moe", False), ("expert_rank_mode", "uniform")):
    raw[k] = v
lean = raw.get("lean_module_flags")
if isinstance(lean, dict):
    for k in ("use_diverse_moe", "use_mod", "use_mor", "use_evo_moe"):
        lean[k] = False
from configuration_quillan_oni import QuillanOniConfig
from modeling_quillan_oni import QuillanOniForCausalLM
from safetensors.torch import load_file
torch.set_default_dtype(torch.bfloat16)
model = QuillanOniForCausalLM(QuillanOniConfig(
    **{k: v for k, v in raw.items()
       if k not in ("architectures", "auto_map", "torch_dtype")}))
state = load_file(str(WORK / "mini_ckpt/model.safetensors"))
ckpt_total = sum(v.numel() for v in state.values())
ckpt_keys = set(state)
for k in list(state):
    if k in R.MIGRATION_DROPS:
        del state[k]
inc = model.load_state_dict(state, strict=False, assign=True)
unexpected_sizes = {k: int(state[k].numel()) for k in inc.unexpected_keys}
del state; gc.collect()
core = model.model
core.lm_head.weight = core.wte.weight
missing_sizes = {k: int(dict(model.named_parameters())[k].numel())
                 if k in dict(model.named_parameters()) else None
                 for k in inc.missing_keys}
# named_parameters dedupes tied lm_head; get missing sizes from state_dict shapes
sd_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
missing_sizes = {}
for k in inc.missing_keys:
    s = sd_shapes.get(k)
    missing_sizes[k] = int(math.prod(s)) if s else None
n_unique = sum(p.numel() for p in model.parameters())
print("ckpt_total_params", ckpt_total, "model_unique_params", n_unique,
      "canonical", 599064677, flush=True)
print("missing", missing_sizes, flush=True)
print("unexpected_total", sum(unexpected_sizes.values()),
      "unexpected_n", len(unexpected_sizes), flush=True)

checks = {}
checks["wrapper_has_cfg"] = hasattr(model, "cfg")
checks["wrapper_cfg_is_core_cfg"] = model.cfg is core.cfg
checks["wrapper_has_attach"] = hasattr(model, "attach_paper_hooks")
# set CCRL fields THROUGH the wrapper (the old silent-failure path)
for f in ("ccrl_reward_weight", "grpo_weight", "dapo_weight", "dgpo_weight",
          "proxy_kd_weight", "ccrl_beta", "ccrl_lambda_vir", "ccrl_lambda_ice"):
    setattr(model.cfg, f, cfg[f])
checks["core_ccrl_weight_after_wrapper_set"] = float(core.cfg.ccrl_reward_weight)
enabled0 = model.attach_paper_hooks(dict(cfg["paper_flags"], gradient_lane=True))
checks["hooks_enabled_all_flags_off"] = enabled0
print("checks_stage1", json.dumps(checks), flush=True)

grad_params = R.scoped_params(model, "backbone_no_wte")
for _, p in model.named_parameters():
    p.requires_grad_(False)
for _, p in grad_params:
    p.requires_grad_(True)
names = [n for n, _ in grad_params]; params = [p for _, p in grad_params]
print("grad_scope_params", sum(p.numel() for p in params), flush=True)

rng = random.Random(cfg["seed"]); train = splits["train"]
_chunks = [[train[rng.randrange(len(train))]] for _ in range(8)]
del records, splits, train; gc.collect()

model.train()

def batch_ids(i):
    r = random.Random(1000 + i)
    return R.make_batch(_chunks[i], tok, 256, "cpu", r)

# ---- identity + single-count on batch 0, same seed both forwards
ids, labels = batch_ids(0)
def wrapper_loss(weight, seed=7):
    core.cfg.ccrl_reward_weight = weight
    torch.manual_seed(seed)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(input_ids=ids, labels=labels)
    return out
out0 = wrapper_loss(0.0)
aux0 = out0.aux_loss
checks["weight0_ccrl_absent_from_aux"] = "ccrl_value" not in aux0
checks["weight0_cost_source"] = getattr(core, "_last_ccrl", {}).get("cost_source")
loss0 = float(out0.loss.detach())
del out0; gc.collect()
out1 = wrapper_loss(0.01)
aux1 = out1.aux_loss
checks["weight001_ccrl_in_aux"] = "ccrl_value" in aux1
checks["weight001_cost_source"] = getattr(core, "_last_ccrl", {}).get("cost_source")
checks["last_ccrl"] = getattr(core, "_last_ccrl", None)
ccrl_val = float(aux1["ccrl_value"].detach())
loss1 = float(out1.loss.detach())
# single-count: total_aux(aux1) - total_aux(aux1 minus ccrl) == 0.01*ccrl
aux_noccrl = {k: v for k, v in aux1.items() if k != "ccrl_value"}
ta_full = float(core.total_aux_loss(aux1).detach())
ta_noccrl = float(core.total_aux_loss(aux_noccrl).detach())
checks["total_aux_ccrl_contrib"] = ta_full - ta_noccrl
checks["expected_single_count"] = 0.01 * ccrl_val
checks["loss_diff_weight001_minus_weight0"] = loss1 - loss0
checks["ccrl_value"] = ccrl_val
del out1, aux0, aux1, aux_noccrl; gc.collect()
print("checks_stage2", json.dumps(checks, default=str), flush=True)

# ---- gradient measurement, 8 batches, core forward (ce, aux separate)
core.cfg.ccrl_reward_weight = 0.01
rows = []
for b in range(8):
    t0 = time.time()
    ids, labels = batch_ids(b)
    torch.manual_seed(2000 + b)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, ce, aux = core(ids, labels=labels, return_aux=True,
                               compute_aux=True)
    ccrl = aux.get("ccrl_value")
    assert ccrl is not None, f"no ccrl_value aux keys={sorted(aux)}"
    g_ce = torch.autograd.grad(ce, params, retain_graph=True, allow_unused=True)
    g_ce = [torch.zeros_like(p) if x is None else x.detach()
            for x, p in zip(g_ce, params)]
    g_cc = torch.autograd.grad(ccrl, params, retain_graph=False,
                               allow_unused=True)
    def ss(gs):
        return sum(float((g.float() ** 2).sum()) for g in gs if g is not None)
    n_ce, n_cc = math.sqrt(ss(g_ce)), math.sqrt(ss(g_cc))
    dotv = sum(float((a.float() * b.float()).sum())
               for a, b in zip(g_ce, g_cc) if b is not None)
    # router-only grad norm for ccrl (pull path visibility)
    ridx = [i for i, n in enumerate(names) if "pull_gate" in n]
    n_cc_router = math.sqrt(sum(float((g_cc[i].float() ** 2).sum())
                                for i in ridx if g_cc[i] is not None))
    eidx = [i for i, n in enumerate(names) if "e_ice" in n]
    n_cc_eice = math.sqrt(sum(float((g_cc[i].float() ** 2).sum())
                              for i in eidx if g_cc[i] is not None))
    row = dict(batch=b, width=int(ids.shape[1]),
               ce=float(ce.detach()), ccrl_raw=float(ccrl.detach()),
               cost_source=getattr(core, "_last_ccrl", {}).get("cost_source"),
               grad_ce=n_ce, grad_ccrl_raw=n_cc,
               ratio_at_001=0.01 * n_cc / n_ce if n_ce else None,
               weight_for_ratio_001=0.01 * n_ce / n_cc if n_cc else None,
               weight_for_ratio_01=0.1 * n_ce / n_cc if n_cc else None,
               cosine=dotv / (n_ce * n_cc) if n_ce and n_cc else None,
               grad_ccrl_router=n_cc_router, grad_ccrl_eice=n_cc_eice,
               seconds=round(time.time() - t0, 1))
    rows.append(row); print(json.dumps(row), flush=True)
    del logits, ce, aux, ccrl, g_ce, g_cc; gc.collect()

def agg(k):
    v = [r[k] for r in rows if r[k] is not None]
    return dict(mean=statistics.mean(v), std=statistics.pstdev(v),
                min=min(v), max=max(v))
aggs = {k: agg(k) for k in ["ce", "ccrl_raw", "grad_ce", "grad_ccrl_raw",
                            "ratio_at_001", "weight_for_ratio_001",
                            "weight_for_ratio_01", "cosine",
                            "grad_ccrl_router", "grad_ccrl_eice"]}
print("AGG", json.dumps(aggs, indent=2), flush=True)

# ---- all-flags hooks attach test (after measurement; adds modules)
hooks_test = {}
try:
    all_on = {k: True for k in cfg["paper_flags"]}
    all_on["gradient_lane"] = True
    enabled_all = model.attach_paper_hooks(all_on)
    hooks_test["enabled_count"] = len(enabled_all)
    hooks_test["enabled_sample"] = [str(x) for x in enabled_all[:20]]
    hooks_test["paper_hooks_modules"] = len(core.paper_hooks)
    hooks_test["params_with_hooks"] = sum(p.numel() for p in model.parameters())
    hooks_test["added_params_vs_no_hooks"] = hooks_test["params_with_hooks"] - n_unique
    enabled_back = model.attach_paper_hooks(dict(cfg["paper_flags"], gradient_lane=True))
    hooks_test["reattach_all_off"] = enabled_back
    hooks_test["params_after_detach"] = sum(p.numel() for p in model.parameters())
except Exception as e:
    hooks_test["error"] = f"{type(e).__name__}: {e}"
print("hooks_test", json.dumps(hooks_test, default=str), flush=True)

out = dict(checks=checks, aggregates=aggs, rows=rows,
           ckpt_total_params=ckpt_total, model_unique_params=n_unique,
           canonical_params=599064677, missing_sizes=missing_sizes,
           unexpected_sizes=unexpected_sizes, hooks_test=hooks_test,
           seq_len=256, micro_batch=1, batches=8, device="cpu",
           autocast="bf16", grad_scope_params=sum(p.numel() for p in params))
(WORK / "ccrl-wiring-verify-2026-12-17.json").write_text(
    json.dumps(out, indent=2, default=str))
print("WROTE ccrl-wiring-verify-2026-12-17.json", flush=True)
