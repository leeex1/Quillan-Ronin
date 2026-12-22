#!/usr/bin/env python3
"""Diagnosis measurement only. No optimizer step, no weight updates persist."""
import json, math, pathlib, random, re, sys, time, gc, statistics
ROOT = pathlib.Path.home()/"workspace/quillan-build"
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"training"))
import torch
import colab_runner as R
WORK = pathlib.Path.home()/"workspace/quillan-v56-work"
cfg = R.default_config("mini","gradient","L4")
cfg.update(gradient_scope="backbone_no_wte", gradient_lr_peak=2e-6,
           micro_batch=2, grad_accum=16, ccrl_reward_weight=0.0,
           probe_every_steps=5, checkpoint_every_steps=20, max_steps=20,
           run_id="v56-mini-ccrl-ab-a-off")
records, audit = R.load_records(WORK/"samurai_clean_reasoning_v2.jsonl")
splits = R.split_records(records, cfg)
print("audit_fields", audit["field_schema"], "splits", {k:len(v) for k,v in splits.items()}, flush=True)
# What fraction of chars did record_text keep?
tot={k:0 for k in ("system","user","think","answer")}; kept=0
for r in records:
    for k in tot: tot[k]+=len(str(r.get(k) or ""))
    kept+=len(r["_text"])
print("char_totals", tot, "record_text_chars", kept,
      "kept_frac_of_suta", kept/max(1,sum(tot.values())), flush=True)
from tokenizers import Tokenizer as _Tok
_raw=_Tok.from_file(str(WORK/"mini_ckpt/tokenizer.json"))
class _Wrap:
    def __call__(self,text,add_special_tokens=True):
        return {"input_ids":_raw.encode(text,add_special_tokens=add_special_tokens).ids}
tok=_Wrap()
# token length sample
rng0=random.Random(0); samp=[records[rng0.randrange(len(records))] for _ in range(300)]
la=[len(tok(r["answer"])["input_ids"]) for r in samp]
lf=[len(tok("\n".join(str(r.get(k) or "") for k in ("system","user","think","answer") if r.get(k)))["input_ids"]) for r in samp]
print("tok_len_answer mean",round(statistics.mean(la),1),"p90",sorted(la)[270],
      "frac_gt1024",round(sum(x>1024 for x in la)/len(la),3),
      "| full mean",round(statistics.mean(lf),1),"p90",sorted(lf)[270],
      "frac_gt1024",round(sum(x>1024 for x in lf)/len(lf),3), flush=True)
train=splits["train"]
rng=random.Random(cfg["seed"])
# replicate runner batch selection: micro2 x accum16, first step chunks
chunks=[[train[rng.randrange(len(train))] for _ in range(2)] for _ in range(16)]
del records,splits,train; gc.collect()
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
inc=model.load_state_dict(state,strict=False,assign=True); del state; gc.collect()
core=model.model; core.lm_head.weight=core.wte.weight; gc.collect()
from torch.utils.checkpoint import checkpoint as _ckpt
for _blk in core.h:
    _orig=_blk.forward
    _blk.forward=lambda *a,_o=_orig,**k: _ckpt(_o,*a,use_reentrant=False,**k) if torch.is_grad_enabled() else _o(*a,**k)
for f in ("ccrl_reward_weight","ccrl_beta","ccrl_lambda_vir","ccrl_lambda_ice"):
    setattr(core.cfg,f,cfg[f])
grad_params=R.scoped_params(model,"backbone_no_wte")
for _,p in model.named_parameters(): p.requires_grad_(False)
for _,p in grad_params: p.requires_grad_(True)
names=[n for n,_ in grad_params]; params=[p for _,p in grad_params]
print("grad_params",len(params),sum(p.numel() for p in params), flush=True)
print("sample_names",[n for n in names if "gate" in n or "router" in n][:20], flush=True)
def group(n):
    if re.search(r"pull|router|gate",n): return "gates_routers"
    if "experts" in n or "lora_" in n: return "experts_lora"
    if "attn" in n: return "attention"
    if re.search(r"ln_|_norm|norm\.|bias",n): return "norms_biases"
    if "moe" in n: return "moe_other"
    return "other"
groups={}
for i,n in enumerate(names): groups.setdefault(group(n),[]).append(i)
for g,idx in groups.items():
    ss=sum(float((params[i].float()**2).sum()) for i in idx); nn=sum(params[i].numel() for i in idx)
    print("group",g,"tensors",len(idx),"params",nn,"weight_rms",round(math.sqrt(ss/nn),6), flush=True)
def ss(gs,idx=None):
    idx=range(len(gs)) if idx is None else idx
    return sum(float((gs[i].float()**2).sum()) for i in idx if gs[i] is not None)
model.train()
rows=[]
for b in range(4):
    t0=time.time(); chunk=chunks[b]
    ids,labels=R.make_batch(chunk,tok,1024,"cpu",rng)
    ids,labels=ids[:,:256],labels[:,:256]  # CPU bound; declared deviation
    with torch.autocast("cpu",dtype=torch.bfloat16):
        logits,ce,aux=core(ids,labels=labels,return_aux=True,compute_aux=True)
    taux=core.total_aux_loss(aux)
    g_ce=torch.autograd.grad(ce,params,retain_graph=True,allow_unused=True)
    g_aux=torch.autograd.grad(taux,params,retain_graph=False,allow_unused=True)
    n_ce=math.sqrt(ss(g_ce)); n_aux=math.sqrt(ss(g_aux))
    dot=sum(float((a.float()*b.float()).sum()) for a,b in zip(g_ce,g_aux) if a is not None and b is not None)
    grp={}
    for g,idx in groups.items():
        a=math.sqrt(ss(g_ce,idx)); bb=math.sqrt(ss(g_aux,idx))
        nn=sum(params[i].numel() for i in idx)
        grp[g]=dict(ce_norm=round(a,3),aux_norm=round(bb,3),
                    ce_grad_rms_per_param=a/math.sqrt(nn))
    row=dict(batch=b,width=int(ids.shape[1]),valid=int((labels[:,1:]!=-100).sum()),
             ce=float(ce.detach()),total_aux=float(taux.detach()),
             aux_terms={k:round(float(v.detach()),4) for k,v in aux.items() if hasattr(v,"detach") and v.numel()==1},
             grad_ce=n_ce,grad_aux=n_aux,aux_over_ce=n_aux/n_ce,
             cosine=dot/(n_ce*n_aux) if n_aux else None,groups=grp,
             seconds=round(time.time()-t0,1))
    rows.append(row); print(json.dumps(row),flush=True)
    del logits,ce,aux,taux,g_ce,g_aux; gc.collect()
print("SUMMARY ce_mean",statistics.mean(r["ce"] for r in rows),
      "aux_mean",statistics.mean(r["total_aux"] for r in rows),
      "grad_ce_mean",statistics.mean(r["grad_ce"] for r in rows),
      "grad_aux_mean",statistics.mean(r["grad_aux"] for r in rows),
      "aux_over_ce_mean",statistics.mean(r["aux_over_ce"] for r in rows))
(WORK/"training-regression-measure-2026-12-18.json").write_text(json.dumps(rows,indent=2))
