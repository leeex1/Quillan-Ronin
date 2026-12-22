#!/usr/bin/env python3
"""Mini ternary core v3 ed42b82c: KD OFF, core LR1e-5, shadow5e-6, LoRA5e-6. JD approved 2026-12-21.
EXEC COPY deviations declared 2026-12-21 to align runner with approved config/task: fail branch gate0 arm B only shock<=0.15; pass branch bound-artifact load path; resume p0/CE-guard/flip persistence from env+ledger. Config/gates/LRs/mix unchanged. Original runner untouched."""
import dataclasses,gc,hashlib,json,math,os,pathlib,random,sys,time
ROOT=pathlib.Path.home()/"workspace/quillan-build";W=pathlib.Path.home()/"workspace/quillan-v56-work"
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"training"));sys.path.insert(0,str(ROOT))
import torch,torch.nn.functional as F
from safetensors.torch import load_file,save_file
from tokenizers import Tokenizer
torch.manual_seed(1234);random.seed(1234);torch.set_num_threads(4)
DEV="cuda" if torch.cuda.is_available() else "cpu"
GATE0_ONLY=os.environ.get("GATE0_ONLY","")=="1"
START_BRANCH=os.environ.get("START_BRANCH","fail_fresh")  # fail_fresh | pass_bound, decided by fa4c0edf final gate
assert START_BRANCH in ("fail_fresh","pass_bound"),START_BRANCH
BOUND_CKPT=os.environ.get("BOUND_CKPT","");BOUND_SHA256=os.environ.get("BOUND_SHA256","")
print("device",DEV,torch.cuda.get_device_name(0) if DEV=="cuda" else "",flush=True)
CONFIG_SHA256="ed42b82cbd149e22ff1fb81f049d561ccde7077bec40b9f4c6a0b8e0470ffca1"
CFG=W/"union-mini-ternary-core-v3-config-2026-12-21.json"
h=hashlib.sha256(CFG.read_bytes()).hexdigest()
assert h==CONFIG_SHA256,h
print("config hash verified",h,flush=True)
OUT=W/"union-mini-ternary-core-v3.jsonl"
RESUME_CKPT=os.environ.get("RESUME_CKPT","");RESUME_STAGE=os.environ.get("RESUME_STAGE","");RESUME_STEP=int(os.environ.get("RESUME_STEP","0"))
if not RESUME_CKPT: open(OUT,"w").close()
def log(r):
 with open(OUT,"a") as f:f.write(json.dumps(r)+"\n")
 print(json.dumps(r)[:900],flush=True)
t0=time.time();NEW0=200005;VOCAB=273648
union_trans=W/"donors/quillan_mini_union273648_modular4donor.safetensors"
sha=hashlib.sha256(union_trans.read_bytes()).hexdigest()
assert sha=="487e3db43d3eaeadb9fb9945a99368651fec325056263d7a4d3f8ec31b99dc92",sha
step90=W/"union-longer-anneal-loopfix-amended-trainable-stage1-step90.safetensors"
sha90=hashlib.sha256(step90.read_bytes()).hexdigest()
assert sha90=="29d4f36ae016b931f1761e21be6b5e2af122bf2ec6aa1a5e7936ac943a4d14a2",sha90
if START_BRANCH=="pass_bound":
 assert BOUND_CKPT and BOUND_SHA256,"pass_bound requires BOUND_CKPT+BOUND_SHA256"
 union_trans=pathlib.Path(BOUND_CKPT)
 _bsha=hashlib.sha256(union_trans.read_bytes()).hexdigest()
 assert _bsha==BOUND_SHA256,(_bsha,BOUND_SHA256)
 sha=_bsha
LOOP_IDS=[8,9,11,13,15,16,17,25,77,87,90,92,261,290,314,316,326,328,350,354,357,382,392,410,413,425,484,548,623,625,672,679,885,976,1243,1374,1655,1682,1890,1899,2006,2316,2381,2543,2608,2684,3204,4061,4435,4745,9186,10958,35280,63757]
assert len(LOOP_IDS)==54 and len(set(LOOP_IDS))==54 and all(i<200005 and not (200000<=i<=200004) for i in LOOP_IDS)
maps=json.loads((W/"union-tokenizer-id-maps.json").read_text())
assert maps["union_vocab"]==VOCAB and all(v["coverage"]==1.0 for v in maps["coverage"].values())
utok=Tokenizer.from_file(str(W/"union-tokenizer.json"));mtok=Tokenizer.from_file(str(W/"mini_ckpt/tokenizer.json"))
for tok in (utok,mtok):
 for s in ["The council decides","The capital of France is Paris.","def fibonacci(n):\n    return n"]:
  ids=tok.encode(s).ids;assert tok.decode(ids).strip()==s.strip(),(s,tok.decode(ids))
log({"phase":"stage0_verify","config_sha256":h,"base_sha256":sha,"step90_sha256":sha90,"coverage":maps["coverage"],"roundtrip":"pass both tokenizers","resume_ckpt":RESUME_CKPT or None,"resume_stage":RESUME_STAGE or None,"resume_step":RESUME_STEP,"start_branch":START_BRANCH,"bound_ckpt":BOUND_CKPT or None,"bound_sha256":BOUND_SHA256 or None,"gate0_only":GATE0_ONLY})
sys.path.insert(0,str(W))
from union_mini_core_sft_v2_lib import pooled_pull_stats,attach_core_deltas,core_delta_stats,merge_core_deltas
from bitlinear_ternary_v2_lib import BitLinearSTE,classify
import colab_runner as R
import quillan_v5_4_oni as QV
QV.VOCAB_SIZE=VOCAB;R.VOCAB_SIZE=VOCAB
from quillan_v5_4_oni import QuillanOniConfig,QuillanRoninOni
ckpt=W/"mini_ckpt";splits=json.loads((W/"donor-geometry-eval-records.json").read_text())
class Tok:
 def __init__(self,t):self.t=t
 def __call__(self,text,add_special_tokens=True):return {"input_ids":self.t.encode(text).ids}
 def encode(self,text):return self.t.encode(text).ids
 def decode(self,ids):return self.t.decode(ids)
utokw,mtokw=Tok(utok),Tok(mtok)
ov={"direct_new":0,"runner_new":0,"direct_200000":0,"runner_200000":0,"mismatches":0,"records":0}
for split in ("heldout","anchor"):
 for rec in splits[split][:2]:
  direct=utok.encode(rec["_text"]).ids[:512];runner=R.encode_text(utokw,rec["_text"])[:512]
  ov["records"]+=1;ov["direct_new"]+=sum(x>=NEW0 for x in direct);ov["runner_new"]+=sum(x>=NEW0 for x in runner)
  ov["direct_200000"]+=sum(x==200000 for x in direct);ov["runner_200000"]+=sum(x==200000 for x in runner)
  ov["mismatches"]+=int(direct!=runner)
log({"phase":"overflow_assertions",**ov,"runner_vocab":R.VOCAB_SIZE})
assert ov["mismatches"]==0 and ov["direct_new"]==ov["runner_new"] and ov["direct_new"]>0 and ov["direct_200000"]==ov["runner_200000"],ov
# stage-2 corpora (stage0 counts): code + general pools, memorization exclusions both pools
eval_texts={r["_text"][:200] for s in splits.values() for r in s}
GATE_PROMPTS=["The council decides","The capital of France is","def fibonacci(n):","def factorial(n):","def quicksort(arr):","class Stack:","The history of Rome is","In a small village,","Water is made of"]
CONT_SUBS=["the reader is not a good thing","I want to be a good","*The *The* (1980)",'{ "string":','{ "description":',r"\frac{1} = \frac{1}",'"string": "string":','"description": "description":']
code_recs=[];gen_recs=[];seen=set();sft_pool=[];text_pool=[];ood_recs=[json.loads(l) for l in open(W/"ood-50-2026-12-20.jsonl")];ood_prompts=[r["prompt"] for r in ood_recs];assert hashlib.sha256((W/"ood-50-2026-12-20.jsonl").read_bytes()).hexdigest()=="bf6bbef75e443e490b26fa07520d13d5e1615a4d40e31a6566d7a7edb1260c16" and len(ood_recs)==50
code_stats={"sft_def":0,"text_def":0,"excluded_fibonacci":0,"excluded_gate_prompt":0,"excluded_continuation":0,"excluded_filter":0,"dedup":0}
gen_stats={"sft_noncode":0,"text_noncode":0,"excluded_fibonacci":0,"excluded_gate_prompt":0,"excluded_continuation":0,"excluded_filter":0,"dedup":0}
def exclusion(text):
 if "fibonacci" in text.lower():return "excluded_fibonacci"
 if any(g in text for g in GATE_PROMPTS):return "excluded_gate_prompt"
 if any(c in text for c in CONT_SUBS):return "excluded_continuation"
 return None
def consider(text,src,mask_chars=0):
 is_code="def " in text
 stats=code_stats if is_code else gen_stats
 stats[src+("_def" if is_code else "_noncode")]+=1
 ex=exclusion(text)
 if ex:stats[ex]+=1;return
 if any(p in text for p in ood_prompts):stats["excluded_filter"]+=1;return
 if len(text)<100 or (is_code and "return" not in text and ":\n" not in text):stats["excluded_filter"]+=1;return
 if text[:200] in eval_texts:stats["excluded_filter"]+=1;return
 hh=hashlib.sha256(text.encode()).hexdigest()
 if hh in seen:stats["dedup"]+=1;return
 seen.add(hh)
 rec={"_text":text,"_src":src,"_mask_chars":mask_chars};(code_recs if is_code else gen_recs).append(rec);(sft_pool if src=="sft" else text_pool).append(rec)
with open(W/"dataset-merge/sft_clean.jsonl") as f:
 for line in f:
  r=json.loads(line)
  parts=[str(r.get(k,"")) for k in ("system","user","think","answer") if r.get(k)]
  text="\n".join(parts)
  ans=str(r.get("answer",""))
  mask_chars=len(text)-len(ans) if ans and text.endswith(ans) else 0
  consider(text,"sft",mask_chars)
with open(W/"dataset-merge/text_clean.jsonl") as f:
 for line in f:
  r=json.loads(line);consider(str(r.get("text","")),"text")
log({"phase":"code_corpus",**code_stats,"surviving":len(code_recs)})
log({"phase":"general_corpus",**gen_stats,"surviving":len(gen_recs),
     "filter_declared":"general=non-code (no 'def '); len>=100 chars; dedup sha256; eval-record exclusion; SFT completion mask = system/user/think prefix, answer trained; text full CE"})
_all_train=[r["_text"] for r in sft_pool+text_pool]
_ood_overlap=sum(1 for p in ood_prompts if any(p in t for t in _all_train))
_gate_overlap=sum(1 for p in ood_prompts if any(g in p or p in g for g in GATE_PROMPTS))
log({"phase":"ood_overlap_verify","ood_count":len(ood_prompts),"overlap_training":_ood_overlap,"overlap_gate":_gate_overlap,"sft_pool":len(sft_pool),"text_pool":len(text_pool)})
assert _ood_overlap==0 and _gate_overlap==0
raw=json.loads((ckpt/"config.json").read_text())
for k,v in (("vocab_size",VOCAB),("router_mode","dense_pull"),("num_experts",34),("body_carrier_mode",False),("use_mod",False),("use_mor",False),("max_seq_len",1024),("full_mode_every",1),("use_diverse_moe",False),("recirc_enabled",False),("recirculation",False),("use_evo_moe",False),("expert_rank_mode","uniform"),("use_ste_scaling",False),("use_handwritten_moe_gate",True),("handwritten_moe_gate_target",0.05),("use_handwritten_prism",False),("use_handwritten_oscillator",False),("use_handwritten_council_circuit",False)):raw[k]=v
fields={f.name for f in dataclasses.fields(QuillanOniConfig)}
cfg=QuillanOniConfig(**{k:v for k,v in raw.items() if k in fields})
torch.set_default_dtype(torch.bfloat16);m=QuillanRoninOni(cfg)
sd_all=load_file(str(union_trans))
total=sum(v.numel() for v in sd_all.values());assert total==665048805 and total<=700000000,total
specials0=sd_all["model.wte.weight"][200000:200005].clone()
existing_norm0=float(sd_all["model.wte.weight"][:NEW0].float().norm())
state={k[6:]:v for k,v in sd_all.items() if k.startswith("model.")}
inc=m.load_state_dict(state,strict=False,assign=True);del state,sd_all;gc.collect()
m.lm_head.weight=m.wte.weight
from quillan_handwritten_gate import apply_handwritten_moe_gate
apply_handwritten_moe_gate(m.h,target=0.05)
# deterministic step90 merge (or resume checkpoint)
merge_src=pathlib.Path(RESUME_CKPT) if RESUME_CKPT else (None if START_BRANCH=="pass_bound" else step90)
if merge_src is not None:
 ck=load_file(str(merge_src))
 with torch.no_grad():
  m.wte.weight[NEW0:].copy_(ck["wte_new_rows"].to(m.wte.weight.dtype))
  for n,pp in m.named_parameters():
   if n in ck:pp.copy_(ck[n].to(pp.dtype))
 del ck;gc.collect()

# --- TERNARY CONVERSION: backbone linears -> BitLinearSTE, shadow=fp32 copy ---
ACT_COUNT=[0]
ternary_mods={}
for li,blk in enumerate(m.h):
 for parent_name,parent,attr in (("attn",blk.attn,"c_attn"),("attn",blk.attn,"c_proj"),("moe",blk.moe,"c_fc"),("moe",blk.moe,"c_proj")):
  old=getattr(parent,attr)
  new=BitLinearSTE.from_bf16(old.weight.detach(), old.bias.detach() if getattr(old,"bias",None) is not None else None,gamma_mode="per_row",gamma_scale=1.35,quantize_act=True,ste_leak=0.1)
  setattr(parent,attr,new);ternary_mods[f"h.{li}.{parent_name}.{attr}"]=new
  new.register_forward_hook(lambda mod,inp,out:ACT_COUNT.__setitem__(0,ACT_COUNT[0]+(1 if mod.quantize_act else 0)))
def ternary_audit():
 bad=[];tot=0;zero=0.
 for n,mod in ternary_mods.items():
  a=mod.audit_ternary();tot+=a["numel"];zero+=a["zero_frac"]*a["numel"]
  if not a["ok"]:bad.append(n)
 return {"ternary_ok":not bad,"ternary_bad":bad[:5],"ternary_tensors":len(ternary_mods),"ternary_params":tot,"ternary_zero_frac":round(zero/max(tot,1),4),"act_int8_forwards":ACT_COUNT[0]}
def trit_snapshot():
 return {n:torch.round(mod.effective_weight().detach()/mod._last_gamma).to(torch.int8).cpu() for n,mod in ternary_mods.items()}
TRIT0=[None]
def flip_stats():
 if TRIT0[0] is None:return {"trit_flip_frac":None}
 cur=trit_snapshot();fl=sum(int((cur[n]!=TRIT0[0][n]).sum()) for n in cur);tot=sum(v.numel() for v in cur.values())
 return {"trit_flip_frac":round(fl/tot,6),"trit_flips":fl}
log({"phase":"ternary_conversion",**ternary_audit(),"exempt_declared":"embed/head245188608 prism25460736 expert17565681 router1554480 bias317067 norm43904 aux_off17091769","honest_label":"53.8% ternary stage1 backbone100%","kd_pin":"KD OFF teacher not loaded additive CE only; ste_leak0.1; per-row gamma1.35 INT8"})
log({"phase":"merged","source":str(merge_src),"start_branch":START_BRANCH,"params_artifact":total,"missing":len(inc.missing_keys),"unexpected":len(inc.unexpected_keys),
     "deviation":f"venue {DEV}; eval 2+2 seq512 slice, batch1 seq256 train (gate definitions identical to CPU slice); runner-only vocab unfreeze; delta-parameter new-row training (Adam wd=0, identical updates)"})
m.to(DEV)
new_delta=torch.nn.Parameter(torch.zeros(VOCAB-NEW0,m.wte.weight.shape[1],dtype=torch.bfloat16,device=DEV))
loop_delta=torch.nn.Parameter(torch.zeros(54,m.wte.weight.shape[1],dtype=torch.bfloat16,device=DEV))
assert bool((loop_delta==0).all())
loop_idx=torch.tensor(LOOP_IDS,device=DEV)
loop_pos={tid:i for i,tid in enumerate(LOOP_IDS)}
loop_start_rows=m.wte.weight.detach()[loop_idx].float().clone()
existing_start=m.wte.weight.detach()[:NEW0].clone()
log({"phase":"loop_set_assertion","count":54,"cap":64,"ids":LOOP_IDS,"delta_zero_at_start":True,"all_lt_200005":True,"none_special":True})
delta_active=[False]
def _wte_hook(mod,args,out):
 if not delta_active[0]:return out
 ids=args[0];add=torch.zeros_like(out);used=False
 mask=ids>=NEW0
 if bool(mask.any()):add[mask]=new_delta[ids[mask]-NEW0];used=True
 for tid,pos in loop_pos.items():
  lm=ids==tid
  if bool(lm.any()):add[lm]=add[lm]+loop_delta[pos];used=True
 return out+add if used else out
def _head_hook(mod,args,out):
 if not delta_active[0]:return out
 fused=args[0];corr=fused@new_delta.T
 out=torch.cat([out[...,:NEW0],out[...,NEW0:]+corr],dim=-1)
 out=out.clone();out[...,loop_idx]=out[...,loop_idx]+fused@loop_delta.T
 return out
m.wte.register_forward_hook(_wte_hook);m.lm_head.register_forward_hook(_head_hook)
pulls=[]
for blk in m.h:
 blk.moe.register_forward_hook(lambda mod,inp,out:pulls.append(out[1].detach().float()) if isinstance(out,tuple) and len(out)>1 else None)
def logits_of(out):return out[0] if isinstance(out,tuple) else (out.logits if hasattr(out,"logits") else out)
def eval_ce(recs,tokw,bias,n=2,seq=512):
 tot=0.;ntok=0;fin=True;new_in=0;new_lab=0
 with torch.no_grad():
  for i in range(min(len(recs),n)):
   ids,labels=R.make_batch(recs[i:i+1],tokw,seq,DEV,random.Random(0))
   new_in+=int((ids>=NEW0).sum());new_lab+=int((labels>=NEW0).sum())
   logits=logits_of(m(ids));fin=fin and bool(torch.isfinite(logits).all())
   lp=logits[0,:-1];lab=labels[0,1:]
   for s in range(0,lp.shape[0],64):
    cl=lab[s:s+64];mask=cl!=-100
    if mask.any():
     chunk=lp[s:s+64].float().clone()
     if bias!=0:chunk[:,NEW0:]+=bias
     tot+=float(F.cross_entropy(chunk[mask],cl[mask],reduction="sum"));ntok+=int(mask.sum());del chunk
   del logits,ids,labels;gc.collect()
 return tot/ntok,ntok,fin,new_in,new_lab
def loop_info(g):
 # onset token index + cycle period for the first detected loop pattern
 for p in range(1,5):
  run=1
  for i in range(p,len(g)):
   if g[i]==g[i-p]:run+=1
   else:run=1
   if run>=4*p:return {"loop_onset":i-run+1,"cycle_period":p,"pattern":"period_cycle"}
 seen6={}
 for i in range(len(g)-5):
  t=tuple(g[i:i+6])
  if t in seen6:return {"loop_onset":seen6[t],"cycle_period":i-seen6[t],"pattern":"6gram_repeat"}
  seen6[t]=i
 run=1
 for i in range(1,len(g)):
  run=run+1 if g[i]==g[i-1] else 1
  if run>=8:return {"loop_onset":i-run+1,"cycle_period":1,"pattern":"same_token"}
 return {"loop_onset":None,"cycle_period":None,"pattern":None}
def is_looping(g):
 # period<=4 cycle >=4 consecutive repeats
 for p in range(1,5):
  run=1
  for i in range(p,len(g)):
   if g[i]==g[i-p]:run+=1
   else:run=1
   if run>=4*p:return True
 grams=[tuple(g[i:i+6]) for i in range(len(g)-5)]
 if any(grams.count(x)>=2 for x in set(grams)):return True
 run=1
 for i in range(1,len(g)):
  run=run+1 if g[i]==g[i-1] else 1
  if run>=8:return True
 return False
USE_CACHE=[False]
def gen(prompt,tok,ntok=48):
 ids=tok.encode(prompt).ids;out=list(ids)
 with torch.no_grad():
  if USE_CACHE[0]:
   res=m(torch.tensor([ids],device=DEV),use_cache=True)
   logits=logits_of(res);past=res[1] if isinstance(res,tuple) and len(res)>1 else getattr(res,"past_key_values",None)
   nxt=int(torch.argmax(logits[0,-1].float()));out.append(nxt);del logits,res
   for _ in range(ntok-1):
    res=m(torch.tensor([[nxt]],device=DEV),past_key_values=past,use_cache=True)
    logits=logits_of(res);past=res[1] if isinstance(res,tuple) and len(res)>1 else getattr(res,"past_key_values",past)
    nxt=int(torch.argmax(logits[0,-1].float()));out.append(nxt);del logits,res
  else:
   for _ in range(ntok):
    logits=logits_of(m(torch.tensor([out[-512:]],device=DEV)))
    out.append(int(torch.argmax(logits[0,-1].float())));del logits
 g=out[len(ids):]
 return tok.decode(g),is_looping(g),g
def pull_stats():
 return pooled_pull_stats(pulls)  # ALL rows/forwards; never pulls[-24:]
def newrow_stats():
 nr=(m.wte.weight.detach()[NEW0:]+new_delta.detach()).float();norms=nr.norm(dim=1)
 return {"newrow_norm_mean":round(float(norms.mean()),4),"newrow_norm_median":round(float(norms.median()),4),"newrow_norm_max":round(float(norms.max()),4)}
PRIMARY=["The council decides","The capital of France is","def fibonacci(n):"]
REPORTED=["The history of Rome is","In a small village,","Water is made of"]
SECONDARY=["def factorial(n):","def quicksort(arr):","class Stack:"]
BASE_ENTROPY=[None]  # CE pooled baseline locked at gate0 (re-baseline; old 3.3174 was single-token ruler)
GEN_BASE=[None]  # gen pooled baseline locked at gate0; floor=baseline-0.05, never adjusted mid-run
def loop_drift_stats():
 cur=m.wte.weight.detach()[loop_idx].float()+loop_delta.detach().float()
 d=cur-loop_start_rows;l2=d.norm(dim=1)
 cos=F.cosine_similarity(cur,loop_start_rows,dim=1)
 return {"loop_drift_l2_max":round(float(l2.max()),5),"loop_drift_l2_mean":round(float(l2.mean()),5),
         "loop_cos_min":round(float(cos.min()),6),
         "loop_drift_worst_id":LOOP_IDS[int(l2.argmax())]}
def merge_delta():
 with torch.no_grad():
  if bool((new_delta!=0).any()):m.wte.weight[NEW0:]+=new_delta.detach();new_delta.zero_()
  if bool((loop_delta!=0).any()):m.wte.weight[loop_idx]+=loop_delta.detach();loop_delta.zero_()
 delta_active[0]=False
def probe(stage,step,label,gens="primary",ce=True,union_gens=False):
 merge_delta();m.eval();[mod.cache_eval_weight() for mod in ternary_mods.values()];pulls.clear();t=time.time();r={"phase":"probe","stage":stage,"step":step,"label":label}
 if ce:
  pulls.clear()
  lh,_,lf1,_,_=eval_ce(splits["heldout"],mtokw,-30.0)
  la,_,lf2,_,_=eval_ce(splits["anchor"],mtokw,-30.0);ps=pull_stats()  # pooled heldout+anchor, all tokens
  uh,_,uf1,uh_in,uh_lab=eval_ce(splits["heldout"],utokw,0.0)
  ua,_,uf2,ua_in,ua_lab=eval_ce(splits["anchor"],utokw,0.0)
  r.update({"ce_pull_entropy":ps.get("pull_entropy"),"ce_max_mean_pull":ps.get("max_mean_pull"),"like_held_ce":round(lh,4),"like_anchor_ce":round(la,4),
   "like_d_held_vs_final":round(lh-5.8460,4),"like_d_anchor_vs_final":round(la-5.5228,4),
   "union_held_ce":round(uh,4),"union_anchor_ce":round(ua,4),
   "union_d_held_vs_final":round(uh-6.1568,4),"union_d_anchor_vs_final":round(ua-5.6150,4),
   "union_new_input_ids":uh_in+ua_in,"union_new_label_ids":uh_lab+ua_lab,
   "finite":bool(lf1 and lf2 and uf1 and uf2),**ps})
 prompts=PRIMARY+(SECONDARY if gens in ("all","reported") else [])+(REPORTED if gens=="reported" else [])
 g={};loop={}
 for pr in prompts:
  txt,lp,gids=gen(pr,mtok);g[pr]={"gen":txt,"looping":lp,"ids":gids,**loop_info(gids)};loop[pr]=lp
 r["gens_mini"]=g;r["looping_by_prompt"]=loop
 if union_gens:
  ug={};ul={}
  for pr in PRIMARY+SECONDARY:
   txt,lp,gids=gen(pr,utok);ug[pr]={"gen":txt,"looping":lp,"ids":gids,**loop_info(gids)};ul[pr]=lp
  r["gens_union"]=ug;r["looping_union_by_prompt"]=ul
 pulls.clear()
 for pr in prompts[:3]:
  gen(pr,mtok)
 gs=pull_stats();r.update({"gen_pull_entropy":gs.get("pull_entropy"),"gen_max_mean_pull":gs.get("max_mean_pull"),"gen_pull_rows":gs.get("pull_rows"),"gen_pull_forwards":gs.get("pull_forwards")})
 r.update({"params_artifact":total,"sec":round(time.time()-t,1),**newrow_stats(),**loop_drift_stats(),
  "ce_pull_drop":round(BASE_ENTROPY[0]-r["pull_entropy"],4) if BASE_ENTROPY[0] and "pull_entropy" in r else None,
  "gen_pull_drop":round(GEN_BASE[0]-r["gen_pull_entropy"],4) if GEN_BASE[0] and r.get("gen_pull_entropy") else None,
  "pull_early_warning":bool((BASE_ENTROPY[0] and "pull_entropy" in r and BASE_ENTROPY[0]-r["pull_entropy"]>0.035) or (GEN_BASE[0] and r.get("gen_pull_entropy") and GEN_BASE[0]-r["gen_pull_entropy"]>0.035)),
  **core_drift_stats(),**ternary_audit(),**flip_stats()})
 [mod.clear_eval_cache() for mod in ternary_mods.values()];log(r);return r
OOD_BASE=[float(os.environ["OOD_BASE"])] if os.environ.get("OOD_BASE") else [None]
def ood_probe(step):
 merge_delta();m.eval();[mod.cache_eval_weight() for mod in ternary_mods.values()];res=[];correct=0;scored=0;nonloop=0
 for r in ood_recs:
  txt,lp,gids=gen(r["prompt"],utok)
  keys=[k.lower() for k in r.get("must_include_any",[])]
  hit=any(k in txt.lower() for k in keys) if keys else None
  if hit is not None:scored+=1;correct+=int(hit and not lp)
  nonloop+=int(not lp)
  res.append({"id":r["id"],"category":r["category"],"prompt":r["prompt"],"gen":txt,"looping":lp,"key_hit":hit})
 [mod.clear_eval_cache() for mod in ternary_mods.values()];acc=round(100*correct/max(scored,1),2)
 log({"phase":"ood_probe","step":step,"accuracy_pct":acc,"correct":correct,"scored":scored,"nonlooping":nonloop,"total":len(res),"results":res})
 return acc
def kill_reasons(p,stage):
 rs=[]
 if p.get("ternary_ok") is False:rs.append("ternary audit fail")
 if p.get("loop_drift_l2_max",0)>0.10:rs.append("loop-row L2 drift >0.10")
 if p.get("loop_cos_min",1)<0.998:rs.append("loop-row cosine <0.998")
 if p.get("finite") is False:rs.append("nonfinite")
 if p.get("max_mean_pull",0)>0.25:rs.append("max pull >0.25")
 if BASE_ENTROPY[0] and "pull_entropy" in p and BASE_ENTROPY[0]-p["pull_entropy"]>0.05:rs.append("CE pooled pull entropy drop >0.05 gate0 baseline")
 if GEN_BASE[0] and p.get("gen_pull_entropy") and GEN_BASE[0]-p["gen_pull_entropy"]>0.05:rs.append("gen pooled pull entropy drop >0.05 gate0 baseline")
 if p.get("gen_max_mean_pull",0)>0.25:rs.append("gen max pull >0.25")
 if p.get("core_ln_delta_max",0)>0.05:rs.append("core LN delta >0.05")
 if p.get("core_bias_delta_rms_max",0)>0.05:rs.append("core bias delta rms >0.05")
 if p.get("lora_fnorm_max",0)>2.0:rs.append("LoRA layer delta F-norm >2.0")
 return rs
experts=[]
for name,p in m.named_parameters():
 if "experts." in name and ("lora_A" in name or "lora_B" in name):
  p.requires_grad_(True);experts.append(p)
 else:p.requires_grad_(False)
shadow_params=[mod.weight_shadow for mod in ternary_mods.values()]
for _p in shadow_params:_p.requires_grad_(True)
log({"phase":"shadow_scope","shadow_params":sum(p.numel() for p in shadow_params),"shadow_tensors":len(shadow_params)})
log({"phase":"trainable_scope","expert_params":sum(p.numel() for p in experts),"new_row_params":73643*896,"loop_row_params":54*896,"total_trainable":sum(p.numel() for p in experts)+73643*896+54*896})
# --- core-complete unfreeze: backbone LoRA layers16-23 + LN/bias/moe_gate ---
# fp32 master core deltas; bf16 base frozen (audit: direct bf16 core LR rounded away)
core_deltas,core_params=attach_core_deltas(m)
core_start={}  # drift measured on fp32 deltas directly
lora={}  # name -> (A,B,module)
torch.manual_seed(20261220)
for li in range(16,24):
 blk=m.h[li]
 for tname,mod in (("attn.c_attn",blk.attn.c_attn),("attn.c_proj",blk.attn.c_proj),("moe.c_proj",blk.moe.c_proj)):
  out_f,in_f=(mod.weight_shadow.shape if hasattr(mod,"weight_shadow") else mod.weight.shape)
  A=torch.nn.Parameter(torch.randn(4,in_f,dtype=torch.bfloat16,device=DEV)*0.01)
  B=torch.nn.Parameter(torch.zeros(out_f,4,dtype=torch.bfloat16,device=DEV))
  lora[f"h.{li}.{tname}"]=(A,B,mod)
  def mk(A=A,B=B):
   def hook(mod,args,out):
    return out + 2.0*((args[0]@A.T)@B.T)
   return hook
  mod.register_forward_hook(mk())
lora_params=[p for A,B,_ in lora.values() for p in (A,B)]
def core_drift_stats():
 _cs=core_delta_stats(core_deltas);ln_max=_cs["core_ln_delta_max"];bias_rms_max=_cs["core_bias_delta_rms_max"]
 lf={}
 for name,(A,B,_) in lora.items():
  li=name.split(".")[1];lf[li]=lf.get(li,0.)+float((2.0*(B.float()@A.float())).norm())**2
 lf={k:round(v**0.5,5) for k,v in lf.items()}
 return {"core_ln_delta_max":ln_max,"core_bias_delta_rms_max":bias_rms_max,
         "core_gate_delta_max":_cs["core_gate_delta_max"],"core_delta_norm":_cs["core_delta_norm"],
         "core_delta_nonzero":_cs["core_delta_nonzero"],"core_delta_total":_cs["core_delta_total"],
         "lora_layer_fnorm":lf,"lora_fnorm_max":max(lf.values()) if lf else 0}
log({"phase":"core_unfreeze_scope","core_params":sum(p.numel() for p in core_params),"core_tensors":len(core_params),
     "lora_params":sum(p.numel() for p in lora_params),"lora_targets":list(lora.keys()),
     "total_trainable_all":sum(p.numel() for p in experts)+73643*896+54*896+sum(p.numel() for p in core_params)+sum(p.numel() for p in lora_params)})

ckpt_keep=[]
def save_trainable(tag,keep=False):
 merge_delta()
 sd={"wte_new_rows":m.wte.weight.detach()[NEW0:].clone().cpu(),"new_delta":new_delta.detach().clone().cpu(),"wte_loop_rows":m.wte.weight.detach()[loop_idx].clone().cpu(),"loop_delta":loop_delta.detach().clone().cpu(),"loop_ids":loop_idx.clone().cpu()}
 for n,p in m.named_parameters():
  if p.requires_grad:sd[n]=p.detach().to(torch.bfloat16).cpu()
 for n,(A,B,_) in lora.items():sd[f"lora.{n}.A"]=A.detach().clone().cpu();sd[f"lora.{n}.B"]=B.detach().clone().cpu()
 for n,d in core_deltas.items():sd[f"core_delta.{n}"]=d.detach().clone().cpu()
 path=W/f"union-mini-ternary-core-v3-trainable-{tag}.safetensors"
 save_file(sd,str(path),metadata={"config":CONFIG_SHA256[:8],"tag":tag})
 log({"phase":"trainable_checkpoint","tag":tag,"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
 if not keep:
  ckpt_keep.append(path)
  while len(ckpt_keep)>2:
   old=ckpt_keep.pop(0)
   try:old.unlink()
   except FileNotFoundError:pass
 return path
# data stage1 (same pool selection as prior run)
recs=[];scanned=0;new_freq=[]
with open(W/"dataset-merge/sft_clean.jsonl") as f:
 for line in f:
  scanned+=1;r=json.loads(line)
  if len(str(r.get("answer","")))<20:continue
  r["_text"]="\n".join(str(r.get(k,"")) for k in ("system","user","think","answer") if r.get(k))
  ids=utok.encode(r["_text"]).ids[:256];nf=sum(1 for x in ids if x>=NEW0)
  if nf==0:continue
  recs.append(r);new_freq.append(nf)
  if len(recs)>=300:break
assert len(recs)>=90
log({"phase":"data_ready","records":len(recs),"scanned":scanned,"new_tokens_mean":round(sum(new_freq)/len(new_freq),2)})
TEACHER=[None]
def train_batch(recs_in,tokw,seq=512):
 if isinstance(recs_in,dict):recs_in=[recs_in]
 ids,labels=R.make_batch(recs_in,tokw,seq,DEV,random.Random(0))
 for i,rec in enumerate(recs_in):
  if rec.get("_mask_chars"):
   plen=len(tokw.encode(rec["_text"][:rec["_mask_chars"]]))
   labels[i,:min(plen,labels.shape[1])]=-100
 targets=labels[:,1:].clone();ntok=int((targets!=-100).sum())
 if ntok==0:return None
 logits=logits_of(m(ids));lp=logits[:,:-1];mask=targets!=-100
 ce=F.cross_entropy(lp[mask].float(),targets[mask]);loss=ce;kd_val=0.
 if TEACHER[0] is not None:
  with torch.no_grad():tl=logits_of(TEACHER[0](ids))[:,:-1]
  sf=lp[mask];tf=tl[mask];kd=0.
  for i in range(0,sf.shape[0],64):
   kd=kd+F.kl_div(F.log_softmax(sf[i:i+64].float()/2.0,-1),F.softmax(tf[i:i+64].float()/2.0,-1),reduction="sum")
  kd=kd/sf.shape[0];kd_val=float((4.0*kd).detach());loss=ce+0.5*4.0*kd
  del tl,sf,tf
 return loss,ntok,int((ids>=NEW0).sum()),int((labels>=NEW0).sum()),round(float(ce.detach()),4),round(kd_val,4)
def cosine(step,total_steps,hi,lo):
 return lo+0.5*(hi-lo)*(1+math.cos(math.pi*min(step,total_steps)/total_steps))
if RESUME_CKPT:
 _bl=json.loads(os.environ["POOLED_BASELINES_JSON"])  # {"ce":..,"gen":..} from gate0 ledger; resume without ruler baselines forbidden
 BASE_ENTROPY[0]=_bl["ce"];GEN_BASE[0]=_bl["gen"]
 p0=json.loads(os.environ["GATE0_CE_JSON"])  # gate0 CE baselines; CE guard + final gate on resume
 globals()["_prev_ce_bad"]=os.environ.get("PREV_CE_BAD","")=="1"
 log({"phase":"gate0_baselines_resume","p0":p0,"pooled":_bl,"prev_ce_bad":globals()["_prev_ce_bad"]})
 _ck=load_file(str(RESUME_CKPT))
 with torch.no_grad():
  for n,d in core_deltas.items():
   if f"core_delta.{n}" in _ck:d.copy_(_ck[f"core_delta.{n}"].float().to(d.device))
 with torch.no_grad():
  for n,(A,B,_) in lora.items():
   if f"lora.{n}.A" in _ck:A.copy_(_ck[f"lora.{n}.A"].to(A.dtype).to(A.device));B.copy_(_ck[f"lora.{n}.B"].to(B.dtype).to(B.device))
 del _ck;log({"phase":"core_delta_resume","norm":core_delta_stats(core_deltas)["core_delta_norm"],"resume_step":RESUME_STEP})
# KV-cache equivalence check (exact greedy ID match required to enable)
merge_delta();m.eval()
_t=time.time();_,_,_unc=gen("def fibonacci(n):",mtok);_unc_sec=round(time.time()-_t,1)
USE_CACHE[0]=True;_t=time.time()
try:
 _,_,_cac=gen("def fibonacci(n):",mtok);_cac_sec=round(time.time()-_t,1)
except Exception as e:
 _cac=None;_cac_sec=round(time.time()-_t,1);log({"phase":"kv_cache_error","error":str(e)[:300]})
if _cac!=_unc:
 USE_CACHE[0]=False
log({"phase":"kv_cache_equivalence","match":_cac==_unc,"uncached_sec":_unc_sec,"cached_sec":_cac_sec,"use_cache":USE_CACHE[0],
     "deviation":"KV-cache greedy generation only if ID-for-ID identical to uncached at gate0; otherwise uncached"})
# GATE0 (skip only on declared resume past gate0)
if not RESUME_CKPT:
 ARMS={"B_perrow_opt135_int8":(1.35,True)}  # approved config: arm B only both branches
 arm_res={}
 for arm,(gs,qi) in ARMS.items():
  for mod in ternary_mods.values():mod.gamma_mode="per_row";mod.gamma_scale=gs;mod.quantize_act=qi;mod.ste_leak=0.1
  ACT_COUNT[0]=0
  pa=probe("stage0",0,"gate0_"+arm,gens="reported",ce=True,union_gens=True)
  sh=max(pa["like_held_ce"]-5.8431,pa["union_held_ce"]-6.1559)
  arm_res[arm]=(sh,pa,gs,qi,ACT_COUNT[0])
  log({"phase":"gate0_arm","arm":arm,"gamma_scale":gs,"int8":qi,"like_held_ce":pa["like_held_ce"],"union_held_ce":pa["union_held_ce"],"shock_nat":round(sh,4),"bound":0.15 if START_BRANCH=="fail_fresh" else None,"start_branch":START_BRANCH,"act_int8_forwards":ACT_COUNT[0],**ternary_audit()})
 win=min(arm_res,key=lambda k:arm_res[k][0]);_shock,p0,_gs,_qi,_act=arm_res[win]
 for mod in ternary_mods.values():mod.gamma_mode="per_row";mod.gamma_scale=_gs;mod.quantize_act=_qi;mod.ste_leak=0.1
 ACT_COUNT[0]=_act
 log({"phase":"gate0_winner","arm":win,"gamma_scale":_gs,"int8":_qi,"shock_nat":round(_shock,4),"all_shocks":{k:round(v[0],4) for k,v in arm_res.items()}})
 rs=[]
 if START_BRANCH=="fail_fresh" and _shock>0.15:rs.append(f"gate0 arm B ternary shock {_shock:.4f} >0.15 nat stop-report")
 if not ternary_audit()["ternary_ok"]:rs.append("gate0 ternary audit fail")
 if _qi and ACT_COUNT[0]==0:rs.append("gate0 int8 activation forwards zero")
 _measured_gen=p0.get("gen_pull_entropy");_measured_ce=p0.get("ce_pull_entropy")
 BASE_ENTROPY[0]=_measured_ce;GEN_BASE[0]=_measured_gen
 log({"phase":"pooled_baselines_locked","gen_pull_entropy":_measured_gen,"gen_floor":round(_measured_gen-0.05,4) if _measured_gen else None,"ce_pull_entropy":_measured_ce,"ce_floor":round(_measured_ce-0.05,4) if _measured_ce else None,"gen_pull_rows":p0.get("gen_pull_rows"),"ce_pull_rows":p0.get("pull_rows"),"note":"re-baselined pooled ruler; old single-token 3.3057/3.2557 retired"})
 if not _measured_gen or not (2.5<_measured_gen<=3.526):rs.append(f"gate0 gen pooled baseline {_measured_gen} outside sanity 2.5-3.526 stop-report")
 if not _measured_ce or not (2.5<_measured_ce<=3.526):rs.append(f"gate0 CE pooled baseline {_measured_ce} outside sanity 2.5-3.526 stop-report")
 if (p0.get("gen_pull_rows") or 0)<1000:rs.append(f"gate0 gen pull rows {p0.get('gen_pull_rows')} <1000 pooled assertion fail")
 if (p0.get("pull_rows") or 0)<1000:rs.append(f"gate0 CE pull rows {p0.get('pull_rows')} <1000 pooled assertion fail")
 rs+=kill_reasons(p0,"stage0")
 specials_ok=bool(torch.equal(m.wte.weight.detach()[200000:200005].cpu(),specials0))
 if not specials_ok:rs.append("specials changed")
 log({"phase":"gate0","pass":not rs,"reasons":rs,"specials_exact":specials_ok,"code_surviving":len(code_recs),"general_surviving":len(gen_recs),"baseline_looping_mini":p0["looping_by_prompt"],"baseline_looping_union":p0.get("looping_union_by_prompt")})
 if rs:print("KILL gate0",rs);sys.exit(0)
 OOD_BASE[0]=ood_probe(0)
 if GATE0_ONLY:
  log({"phase":"gate0_only_done","pass":True,"device":DEV,"ood_baseline_pct":OOD_BASE[0]});print("GATE0_ONLY PASS");sys.exit(0)
 if len(sft_pool)<1000 or len(text_pool)<1000:
  log({"phase":"KILL","reason":"pool surviving-count failure","sft":len(sft_pool),"text":len(text_pool)});print("KILL corpus");sys.exit(0)
# KD OFF (v3 ed42b82c): teacher was broken looping model; not loaded. TEACHER[0]=None => loss=additive CE only.
log({"phase":"kd_off","teacher":None,"kd_weight":0,"reason":"fa4c0edf teacher CE5.8431 looping9/9 anchored student, CE worsened +0.094@350"})
gc.collect()
# STAGE A Mini core SFT 500 steps seq512 batch2 accum4 mix60/20/20 no unlikelihood
rng=random.Random(20261220)
orders={}
for name,pool in (("sft",sft_pool),("text",text_pool),("union",recs)):
 o=list(range(len(pool)));rng.shuffle(o);orders[name]=[o,0,pool]
def next_recs(kind,n=2):
 o,idx,pool=orders[kind];out=[]
 for _ in range(n):
  if idx>=len(o):rng.shuffle(o);idx=0
  out.append(pool[o[idx]]);idx+=1
 orders[kind][1]=idx;return out
opt2=torch.optim.AdamW([{"params":[new_delta],"lr":5e-6,"weight_decay":0.0},{"params":experts,"lr":5e-6,"weight_decay":0.01},{"params":[loop_delta],"lr":1e-5,"weight_decay":0.0},{"params":lora_params,"lr":5e-6,"weight_decay":0.0},{"params":core_params,"lr":1e-5,"weight_decay":0.0},{"params":shadow_params,"lr":5e-6,"weight_decay":0.0}])
TRIT0[0]=trit_snapshot();m.train();step=RESUME_STEP;ood_hist=[OOD_BASE[0]] if OOD_BASE[0] is not None else []
while step<500:
 step+=1;t=time.time()
 opt2.param_groups[0]["lr"]=5e-6;opt2.param_groups[1]["lr"]=cosine(step-1,500,5e-6,2e-6);opt2.param_groups[2]["lr"]=cosine(step-1,500,1e-5,5e-6)
 opt2.param_groups[3]["lr"]=(5e-6*step/25 if step<=25 else cosine(step-25,475,5e-6,2.5e-6))
 opt2.param_groups[4]["lr"]=(1e-5*step/25 if step<=25 else cosine(step-25,475,1e-5,5e-6))
 opt2.param_groups[5]["lr"]=cosine(step-1,500,5e-6,1e-6)
 delta_active[0]=True;opt2.zero_grad();parts={};tot_ntok=0;tot_new=0;lv=0.
 for micro in range(8):
  slot=((step-1)*8+micro)%10
  kind="sft" if slot<6 else ("text" if slot<8 else "union")
  out=None
  while out is None:
   out=train_batch(next_recs(kind,1),utokw,seq=512)
   if kind=="union" and out is not None and out[2]==0:out=None
  loss,ntok,nnew,_,ce_v,kd_v=out;(loss/8).backward();lv+=float(loss.detach())/8;tot_ntok+=ntok;tot_new+=nnew
  parts[kind+"_ce"]=ce_v;parts[kind+"_kdT2"]=kd_v
 gn=torch.nn.utils.clip_grad_norm_(experts+[new_delta,loop_delta]+lora_params+core_params+shadow_params,1.0);opt2.step()
 if step==1:
  _cs=core_delta_stats(core_deltas);log({"phase":"core_movement_assertion","step":1,**_cs})
  assert _cs["core_delta_norm"]>0 and _cs["core_delta_nonzero"]>0,"core fp32 delta did not move step1"
 if step%5==0 or step<=3:
  pulls.clear();log({"phase":"train","stage":"A","step":step,"loss":round(lv,4),**parts,"grad_norm":round(float(gn),4),"ntok":tot_ntok,"new_input_ids":tot_new,"lr_core":opt2.param_groups[4]["lr"],"sec":round(time.time()-t,1)})
 gc.collect()
 if step%25==0:
  p=probe("ternaryA",step,f"stageA_step{step}",gens="reported",ce=True,union_gens=(step%100==0))  # CE pull EVERY probe (audit fix)
  save_trainable(f"stageA-step{step}",keep=(step==500))
  rs=kill_reasons(p,"stageA")
  if step>=50 and p["like_held_ce"]>p0["like_held_ce"]+0.15 and globals().get("_prev_ce_bad"):rs.append("CE like-held >gate0+0.15 two consecutive probes")
  globals()["_prev_ce_bad"]=(p["like_held_ce"]>p0["like_held_ce"]+0.15)
  if step==100 and os.environ.get("FLIPS_ALREADY_POSITIVE","")!="1" and flip_stats().get("trit_flips",0)==0:rs.append("trit flip-rate zero over 100 steps fake training")
  if step%100==0:
   acc=ood_probe(step);ood_hist.append(acc)
   if OOD_BASE[0] is not None and len(ood_hist)>=2 and ood_hist[-1]<OOD_BASE[0]-10 and ood_hist[-2]<OOD_BASE[0]-10:rs.append("OOD regress >10pts two consecutive probes")
  if rs:
   log({"phase":"KILL","reason":f"stageA probe {step}","reasons":rs,"rollback":"step90 floor retained"});print("KILL stageA",step,rs);sys.exit(0)
  m.train()
# FINAL GATE
pf=probe("final",500,"final_gate",gens="reported",ce=True,union_gens=True)
rs=[];ood_final=ood_probe(500)
if pf["like_held_ce"]>7.0:rs.append(f"CE plateau {pf['like_held_ce']} >7.0 @500")
prim_ok=sum(1 for pr in PRIMARY if not pf["looping_by_prompt"][pr] and not pf["looping_union_by_prompt"][pr])
if prim_ok<2:rs.append(f"final primary non-looping {prim_ok}/3 <2")
if OOD_BASE[0] is not None and ood_final<=OOD_BASE[0]:rs.append(f"OOD no improvement {ood_final} vs gate0 {OOD_BASE[0]}")
sec_ok=sum(1 for pr in SECONDARY if not pf["looping_by_prompt"][pr] and not pf["looping_union_by_prompt"][pr])
if sec_ok<2:rs.append(f"secondary non-looping {sec_ok}/3 <2")
if pf["like_held_ce"]>p0["like_held_ce"]+0.05 or pf["like_anchor_ce"]>p0["like_anchor_ce"]+0.05:rs.append("final like dCE>+0.05 vs ternary gate0")
if pf["union_held_ce"]>p0["union_held_ce"]+0.05 or pf["union_anchor_ce"]>p0["union_anchor_ce"]+0.05:rs.append("final union CE regression vs ternary gate0")
rs+=kill_reasons(pf,"final")
specials_ok=bool(torch.equal(m.wte.weight.detach()[200000:200005].cpu(),specials0))
existing_norm1=float(m.wte.weight.detach()[:NEW0].float().norm())
if not specials_ok:rs.append("specials changed")
_mask=torch.ones(NEW0,dtype=torch.bool);_mask[loop_idx.cpu()]=False
other_untouched=bool(torch.equal(m.wte.weight.detach()[:NEW0].cpu()[_mask],existing_start.cpu()[_mask]))
if not other_untouched:rs.append("non-loop existing rows changed")
log({"phase":"final_gate","pass":not rs,"reasons":rs,"secondary_nonlooping":sec_ok,"specials_exact":specials_ok,"other_existing_rows_untouched":other_untouched,
     "existing_norm_delta":existing_norm1-existing_norm0,"union_held_improvement":round(-pf["union_d_held_vs_final"],4),"ood_final_pct":ood_final,"ood_baseline_pct":OOD_BASE[0],"primary_nonlooping":prim_ok,
     "total_sec":round(time.time()-t0,1)})
if rs:print("KILL final",rs);sys.exit(0)
merge_core_deltas(m,core_deltas)
orig=load_file(str(union_trans));msd=m.state_dict();out_sd={}
for k,v in orig.items():
 mk=k[6:] if k.startswith("model.") else k
 _tm=mk[:-7] if mk.endswith(".weight") else None
 if _tm in ternary_mods:out_sd[k]=ternary_mods[_tm].effective_weight().detach().cpu().to(v.dtype)
 elif mk in msd and msd[mk].shape==v.shape:out_sd[k]=msd[mk].detach().cpu().to(v.dtype)
 else:out_sd[k]=v
with torch.no_grad():
 for n,(A,B,mod) in lora.items():
  key="model."+n+".weight"
  out_sd[key]=(out_sd[key].float().to(DEV)+2.0*(B.float()@A.float())).cpu().to(out_sd[key].dtype)
assert sum(v.numel() for v in out_sd.values())==665048805
bound=W/"donors/quillan_mini_union273648_mini_ternary_core_v3_bound.safetensors"
save_file(out_sd,str(bound),metadata={"build":"mini_ternary_core_v3_bound","config":CONFIG_SHA256})
log({"phase":"saved_bound","path":str(bound),"sha256":hashlib.sha256(bound.read_bytes()).hexdigest(),"params":665048805})
print("DONE PASS")
