#!/usr/bin/env python3
"""CCRL gradient measurement only. No optimizer, no weight updates."""
import json, math, pathlib, random, sys, time, statistics, re
ROOT = pathlib.Path.home()/"workspace/quillan-build"
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"training"))
import torch
import colab_runner as R

WORK = pathlib.Path.home()/"workspace/quillan-v56-work"
cfg = R.default_config("mini", "wsp+gradient", "L4")
cfg.update(gradient_scope="backbone_no_wte", gradient_lr_peak=1e-5,
           micro_batch=2, grad_accum=16, ccrl_reward_weight=0.01,
           checkpoint_every_steps=25, run_id="v56-mini-probe-allpapers")
h = R.config_hash(cfg)
print("config_hash", h, "match_approved", h=="78c12b4c526d010e13d129b05650e7cc1d4191ed14cd0a6f71cdfe29348e50a3", flush=True)
print("paper_flags", len(cfg["paper_flags"]), "enabled", sum(cfg["paper_flags"].values()), flush=True)

records, audit = R.load_records(WORK/"samurai_clean_reasoning_v1.jsonl")
splits = R.split_records(records, cfg)
print("splits", {k: len(v) for k,v in splits.items()}, flush=True)
from tokenizers import Tokenizer as _Tok
_raw=_Tok.from_file(str(WORK/"mini_ckpt/tokenizer.json"))
class _Wrap:
    def __call__(self,text,add_special_tokens=True):
        return {"input_ids":_raw.encode(text,add_special_tokens=add_special_tokens).ids}
tok=_Wrap(); tok_info={"kind":"tokenizers-direct","vocab_size":_raw.get_vocab_size()}
print("tokenizer", tok_info, flush=True)
t0=time.time()
# Memory-lean load: bf16 construction + assign (6GB VM; runner loader OOMs)
raw=json.loads((WORK/"mini_ckpt/config.json").read_text())
for k,v in (("router_mode","dense_pull"),("num_experts",34),("body_carrier_mode",False),
 ("use_mod",False),("use_mor",False),("max_seq_len",1024),("full_mode_every",1),
 ("use_diverse_moe",False),("recirc_enabled",False),("recirculation",False),
 ("use_evo_moe",False),("expert_rank_mode","uniform")): raw[k]=v
lean=raw.get("lean_module_flags")
if isinstance(lean,dict):
    for k in ("use_diverse_moe","use_mod","use_mor","use_evo_moe"): lean[k]=False
from configuration_quillan_oni import QuillanOniConfig
from modeling_quillan_oni import QuillanOniForCausalLM
from safetensors.torch import load_file
torch.set_default_dtype(torch.bfloat16)
model=QuillanOniForCausalLM(QuillanOniConfig(**{k:v for k,v in raw.items() if k not in ("architectures","auto_map","torch_dtype")}))
state=load_file(str(WORK/"mini_ckpt/model.safetensors"))
for k in list(state):
    if k in R.MIGRATION_DROPS: del state[k]
inc=model.load_state_dict(state,strict=False,assign=True); del state
load=dict(n_params=sum(p.numel() for p in model.parameters()),missing_keys=list(inc.missing_keys),
 unexpected_keys=list(inc.unexpected_keys),unknown_missing=[],
 shape=dict(hidden_dim=raw["hidden_dim"],n_layer=raw["n_layer"],vocab=raw["vocab_size"]))
import gc; gc.collect()
print("load_s", round(time.time()-t0,1), "n_params", load["n_params"],
      "missing", len(load["missing_keys"]), "unexpected", len(load["unexpected_keys"]),
      "unknown_missing", load["unknown_missing"][:10], "shape", load["shape"], flush=True)
core = model.model
core.lm_head.weight = core.wte.weight  # restore tie broken by assign load
import gc; gc.collect()
# gradient checkpointing per block to fit 6GB
from torch.utils.checkpoint import checkpoint as _ckpt
for _blk in core.h:
    _orig=_blk.forward
    _blk.forward=lambda *a,_o=_orig,**k: _ckpt(_o,*a,use_reentrant=False,**k) if torch.is_grad_enabled() else _o(*a,**k)
print("wrapper_has_cfg", hasattr(model,"cfg"),
      "core_ccrl_weight_before", getattr(core.cfg,"ccrl_reward_weight",None), flush=True)
# Runner's setattr(model.cfg,...) is a no-op on wrapper; set core for measurement
for f in ("ccrl_reward_weight","grpo_weight","dapo_weight","dgpo_weight","proxy_kd_weight",
          "ccrl_beta","ccrl_lambda_vir","ccrl_lambda_ice"):
    setattr(core.cfg, f, cfg[f])
enabled=[]
if hasattr(model,"attach_paper_hooks"):
    pf=dict(cfg["paper_flags"]); pf["gradient_lane"]=True
    enabled=model.attach_paper_hooks(pf)
print("hooks_enabled", enabled, flush=True)

grad_params = R.scoped_params(model, "backbone_no_wte")
for _,p in model.named_parameters(): p.requires_grad_(False)
for _,p in grad_params: p.requires_grad_(True)
names=[n for n,_ in grad_params]; params=[p for _,p in grad_params]
print("grad_scope_params", len(params), sum(p.numel() for p in params), flush=True)

def group(name):
    if "wte" in name or "lm_head" in name: return "embeddings_wte"
    if re.search(r"pull_gate|router|moe_gate|persona.*gate",name): return "routers"
    if "experts" in name or "lora_" in name: return "experts"
    if "attn" in name: return "attention"
    if re.search(r"ln|norm",name): return "norms"
    return "other"
groups={}
for i,n in enumerate(names): groups.setdefault(group(n),[]).append(i)

def grads(loss, retain):
    g=torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    return [torch.zeros_like(p) if x is None else x.detach().float() for x,p in zip(g,params)]
def norm(gs, idx=None):
    idx = range(len(gs)) if idx is None else idx
    return math.sqrt(sum(float((gs[i]**2).sum()) for i in idx))
def dot(a,b): return sum(float((x*y).sum()) for x,y in zip(a,b))

rng=random.Random(cfg["seed"]); train=splits["train"]
_chunks=[[train[rng.randrange(len(train))] for _ in range(1)] for _ in range(8)]
del records,splits,train
import gc; gc.collect()
rows=[]
model.train()
for b in range(8):
    t0=time.time()
    chunk=_chunks[b]
    ids,labels=R.make_batch(chunk,tok,256,"cpu",rng)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        logits,ce,aux=core(ids,labels=labels,return_aux=True,compute_aux=True)
    ccrl=aux.get("ccrl_value")
    assert ccrl is not None, f"no ccrl_value aux keys={sorted(aux)}"
    total_aux=core.total_aux_loss(aux)
    # streaming grad norms (6GB VM): keep only bf16 CE grads
    g_ce=torch.autograd.grad(ce,params,retain_graph=True,allow_unused=True)
    g_ce=[torch.zeros_like(p) if x is None else x.detach() for x,p in zip(g_ce,params)]
    g_cc=torch.autograd.grad(ccrl,params,retain_graph=False,allow_unused=True)
    def ss(gs,idx=None):
        idx=range(len(gs)) if idx is None else idx
        return sum(float((gs[i].float()**2).sum()) for i in idx if gs[i] is not None)
    n_ce=math.sqrt(ss(g_ce)); n_cc=math.sqrt(ss([x for x in g_cc]))
    dotv=sum(float((a.float()*b.float()).sum()) for a,b in zip(g_ce,g_cc) if b is not None)
    comb=math.sqrt(max(n_ce**2+0.0001*n_cc**2+0.02*dotv,0))
    comb2=math.sqrt(max(n_ce**2+0.0004*n_cc**2+0.04*dotv,0))
    grp={}
    for g,idx in groups.items():
        a=math.sqrt(ss(g_ce,idx)); b=math.sqrt(ss(g_cc,idx))
        grp[g]=dict(ce=a,ccrl_raw=b,ratio_weighted=(0.01*b/a if a else None))
    row=dict(batch=len(rows),width=int(ids.shape[1]),valid_tokens=int((labels[:,1:]!=-100).sum()),
        ce=float(ce.detach()),ccrl_raw=float(ccrl.detach()),
        total_aux=float(total_aux.detach()),model_loss_train_mode=float(ce.detach()),
        last_ccrl=getattr(core,"_last_ccrl",None),
        grad_ce=n_ce,grad_ccrl_raw=n_cc,grad_ccrl_weighted_001=0.01*n_cc,
        grad_combined_hypothetical=comb,grad_ce_plus_total_aux_ccrl_part=comb2,
        ratio_weighted=0.01*n_cc/n_ce if n_ce else None,
        ratio_effective_double_count=0.02*n_cc/n_ce if n_ce else None,
        cosine=dotv/(n_ce*n_cc) if n_ce and n_cc else None,
        groups=grp,aux_keys=sorted(aux.keys()),seconds=round(time.time()-t0,1))
    rows.append(row); print(json.dumps(row),flush=True)
    del logits,ce,aux,ccrl,total_aux,g_ce,g_cc
    gc.collect()

def agg(k):
    v=[r[k] for r in rows if r[k] is not None]
    return dict(mean=statistics.mean(v),std=statistics.pstdev(v),min=min(v),max=max(v))
out=dict(config_hash=h,approved_hash_match=h=="78c12b4c526d010e13d129b05650e7cc1d4191ed14cd0a6f71cdfe29348e50a3",
  paper_flags_total=len(cfg["paper_flags"]),paper_flags_enabled=sum(cfg["paper_flags"].values()),
  hooks_enabled=enabled,n_params=load["n_params"],missing_keys=load["missing_keys"],
  unexpected_keys=load["unexpected_keys"],unknown_missing=load["unknown_missing"],
  shape=load["shape"],grad_scope_n_params=sum(p.numel() for p in params),
  seq_len_measured=256,micro_batch=1,batches=8,device="cpu",autocast="bf16",
  aggregates={k:agg(k) for k in ["ce","ccrl_raw","total_aux","grad_ce","grad_ccrl_raw",
    "grad_ccrl_weighted_001","grad_combined_hypothetical","ratio_weighted",
    "ratio_effective_double_count","cosine"]},
  rows=rows)
(WORK/"ccrl-grad-measurement-2026-12-17.json").write_text(json.dumps(out,indent=2))
print("AGG",json.dumps(out["aggregates"],indent=2))
