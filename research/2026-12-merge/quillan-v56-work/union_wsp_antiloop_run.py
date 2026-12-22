#!/usr/bin/env python3
"""JD approved WSP anti-loop 4dd15c0f (2026-12-20), GPU venue per JD direction. Zero backprop."""
import dataclasses,gc,hashlib,json,math,os,pathlib,random,sys,time
ROOT=pathlib.Path.home()/"workspace/quillan-build";W=pathlib.Path.home()/"workspace/quillan-v56-work"
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"training"));sys.path.insert(0,str(ROOT))
import torch,torch.nn.functional as F
from safetensors.torch import load_file,save_file
from tokenizers import Tokenizer
torch.manual_seed(1234);random.seed(1234);torch.set_num_threads(4)
DEV="cuda" if torch.cuda.is_available() else "cpu"
GATE0_ONLY=os.environ.get("GATE0_ONLY","")=="1"
print("device",DEV,torch.cuda.get_device_name(0) if DEV=="cuda" else "",flush=True)
CFG=W/"union-wsp-antiloop-vm-config-2026-12-20.json"
h=hashlib.sha256(CFG.read_bytes()).hexdigest()
assert h=="4dd15c0fed89206e3b345210852bdd3f3acd802d243dbe750d0f6ed6c1ce9ffd",h
print("config hash verified",h,flush=True)
OUT=W/"union-wsp-antiloop-gpu.jsonl"
RESUME_CKPT="";RESUME_STAGE="";RESUME_STEP=0
open(OUT,"w").close()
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
LOOP_IDS=[8,9,11,13,15,16,17,25,77,87,90,92,261,290,314,316,326,328,350,354,357,382,392,410,413,425,484,548,623,625,672,679,885,976,1243,1374,1655,1682,1890,1899,2006,2316,2381,2543,2608,2684,3204,4061,4435,4745,9186,10958,35280,63757]
assert len(LOOP_IDS)==54 and len(set(LOOP_IDS))==54 and all(i<200005 and not (200000<=i<=200004) for i in LOOP_IDS)
maps=json.loads((W/"union-tokenizer-id-maps.json").read_text())
assert maps["union_vocab"]==VOCAB and all(v["coverage"]==1.0 for v in maps["coverage"].values())
utok=Tokenizer.from_file(str(W/"union-tokenizer.json"));mtok=Tokenizer.from_file(str(W/"mini_ckpt/tokenizer.json"))
for tok in (utok,mtok):
 for s in ["The council decides","The capital of France is Paris.","def fibonacci(n):\n    return n"]:
  ids=tok.encode(s).ids;assert tok.decode(ids).strip()==s.strip(),(s,tok.decode(ids))
log({"phase":"stage0_verify","config_sha256":h,"base_sha256":sha,"step90_sha256":sha90,"coverage":maps["coverage"],"roundtrip":"pass both tokenizers","resume_ckpt":RESUME_CKPT or None,"resume_stage":RESUME_STAGE or None,"resume_step":RESUME_STEP})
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
merge_src=pathlib.Path(RESUME_CKPT) if RESUME_CKPT else step90
ck=load_file(str(merge_src))
with torch.no_grad():
 m.wte.weight[NEW0:].copy_(ck["wte_new_rows"].to(m.wte.weight.dtype))
 for n,pp in m.named_parameters():
  if n in ck:pp.copy_(ck[n].to(pp.dtype))
del ck;gc.collect()
log({"phase":"merged","source":str(merge_src),"params_artifact":total,"missing":len(inc.missing_keys),"unexpected":len(inc.unexpected_keys),
     "deviation":f"venue {DEV} Colab T4 per JD direction 2026-12-20 (credits first, VM after); design/grid/kills unchanged from VM config; zero backprop; eval 2+2 seq512 slice"})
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
 if not pulls:return {}
 P=torch.stack([p.reshape(-1,p.shape[-1]).mean(0) for p in pulls[-24:]])
 Pn=P/P.sum(-1,keepdim=True);H=-(Pn.clamp_min(1e-9).log()*Pn).sum(-1)
 return {"pull_entropy":round(float(H.mean()),4),"max_mean_pull":round(float(Pn.mean(0).max()),4)}
def newrow_stats():
 nr=(m.wte.weight.detach()[NEW0:]+new_delta.detach()).float();norms=nr.norm(dim=1)
 return {"newrow_norm_mean":round(float(norms.mean()),4),"newrow_norm_median":round(float(norms.median()),4),"newrow_norm_max":round(float(norms.max()),4)}
PRIMARY=["The council decides","The capital of France is","def fibonacci(n):"]
REPORTED=["The history of Rome is","In a small village,","Water is made of"]
SECONDARY=["def factorial(n):","def quicksort(arr):","class Stack:"]
BASE_ENTROPY=3.3174
GEN_BASE=[3.3057]  # approved v2: floor locked 3.2557, never adjusted mid-run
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
 merge_delta();m.eval();pulls.clear();t=time.time();r={"phase":"probe","stage":stage,"step":step,"label":label}
 if ce:
  lh,_,lf1,_,_=eval_ce(splits["heldout"],mtokw,-30.0);ps=pull_stats()
  la,_,lf2,_,_=eval_ce(splits["anchor"],mtokw,-30.0)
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
 gs=pull_stats();r.update({"gen_pull_entropy":gs.get("pull_entropy"),"gen_max_mean_pull":gs.get("max_mean_pull")})
 r.update({"params_artifact":total,"sec":round(time.time()-t,1),**newrow_stats(),**loop_drift_stats(),
  "ce_pull_drop":round(BASE_ENTROPY-r["pull_entropy"],4) if "pull_entropy" in r else None,
  "gen_pull_drop":round(GEN_BASE[0]-r["gen_pull_entropy"],4) if GEN_BASE[0] and r.get("gen_pull_entropy") else None,
  "pull_early_warning":bool(("pull_entropy" in r and BASE_ENTROPY-r["pull_entropy"]>0.035) or (GEN_BASE[0] and r.get("gen_pull_entropy") and GEN_BASE[0]-r["gen_pull_entropy"]>0.035)),
  **core_drift_stats()})
 log(r);return r
def kill_reasons(p,stage):
 rs=[]
 if p.get("loop_drift_l2_max",0)>0.10:rs.append("loop-row L2 drift >0.10")
 if p.get("loop_cos_min",1)<0.998:rs.append("loop-row cosine <0.998")
 if p.get("finite") is False:rs.append("nonfinite")
 if p.get("max_mean_pull",0)>0.25:rs.append("max pull >0.25")
 if "pull_entropy" in p and BASE_ENTROPY-p["pull_entropy"]>0.05:rs.append("CE pull entropy drop >0.05 own baseline")
 if GEN_BASE[0] and p.get("gen_pull_entropy") and GEN_BASE[0]-p["gen_pull_entropy"]>0.05:rs.append("gen pull entropy drop >0.05 own baseline")
 if p.get("gen_max_mean_pull",0)>0.25:rs.append("gen max pull >0.25")
 if p.get("core_ln_delta_max",0)>0.05:rs.append("core LN delta >0.05")
 if p.get("core_bias_delta_rms_max",0)>0.05:rs.append("core bias delta rms >0.05")
 if p.get("lora_fnorm_max",0)>2.0:rs.append("LoRA layer delta F-norm >2.0")
 if stage.startswith("stage1") and "like_d_held_vs_final" in p:
  if p["like_d_held_vs_final"]>0.05 or p["like_d_anchor_vs_final"]>0.05:rs.append("stage1 like dCE>+0.05")
  if p["union_d_held_vs_final"]>0.05 or p["union_d_anchor_vs_final"]>0.05:rs.append("stage1 union regress >+0.05")
 if stage=="stage2" and "like_d_held_vs_final" in p:
  if p["like_d_held_vs_final"]>0.05 or p["like_d_anchor_vs_final"]>0.05:rs.append("stage2 like dCE>+0.05")
  if p["union_d_held_vs_final"]>0.05 or p["union_d_anchor_vs_final"]>0.05:rs.append("stage2 union regress >+0.05")
 return rs
experts=[]
for name,p in m.named_parameters():
 if "experts." in name and ("lora_A" in name or "lora_B" in name):
  p.requires_grad_(True);experts.append(p)
 else:p.requires_grad_(False)
log({"phase":"trainable_scope","expert_params":sum(p.numel() for p in experts),"new_row_params":73643*896,"loop_row_params":54*896,"total_trainable":sum(p.numel() for p in experts)+73643*896+54*896})
# --- core-complete unfreeze: backbone LoRA layers16-23 + LN/bias/moe_gate ---
core_params=[];core_start={}
for name,p in m.named_parameters():
 parts=name.split(".")
 is_ln = (len(parts)>=3 and parts[0]=="h" and parts[2] in ("ln_1","ln_2") and name.endswith(".weight")) or name=="ln_f.weight"
 is_bias = name.endswith(("attn.c_attn.bias","attn.c_proj.bias","moe.c_fc.bias","moe.c_proj.bias"))
 is_gate = ".moe.moe_gate." in name
 if is_ln or is_bias or is_gate:
  p.requires_grad_(True);core_params.append(p);core_start[name]=p.detach().float().clone()
lora={}  # name -> (A,B,module)
torch.manual_seed(20261220)
for li in range(16,24):
 blk=m.h[li]
 for tname,mod in (("attn.c_attn",blk.attn.c_attn),("attn.c_proj",blk.attn.c_proj),("moe.c_proj",blk.moe.c_proj)):
  out_f,in_f=mod.weight.shape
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
 ln_max=0.;bias_rms_max=0.
 for name,p in m.named_parameters():
  if name in core_start:
   d=p.detach().float()-core_start[name]
   if "ln_" in name or name=="ln_f.weight":ln_max=max(ln_max,float(d.abs().max()))
   elif name.endswith(".bias"):bias_rms_max=max(bias_rms_max,float(d.pow(2).mean().sqrt()))
 lf={}
 for name,(A,B,_) in lora.items():
  li=name.split(".")[1];lf[li]=lf.get(li,0.)+float((2.0*(B.float()@A.float())).norm())**2
 lf={k:round(v**0.5,5) for k,v in lf.items()}
 return {"core_ln_delta_max":round(ln_max,6),"core_bias_delta_rms_max":round(bias_rms_max,6),
         "lora_layer_fnorm":lf,"lora_fnorm_max":max(lf.values()) if lf else 0}
log({"phase":"core_unfreeze_scope","core_params":sum(p.numel() for p in core_params),"core_tensors":len(core_params),
     "lora_params":sum(p.numel() for p in lora_params),"lora_targets":list(lora.keys()),
     "total_trainable_all":sum(p.numel() for p in experts)+73643*896+54*896+sum(p.numel() for p in core_params)+sum(p.numel() for p in lora_params)})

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
 p0=probe("stage0",0,"gate0_reproduction",gens="reported",ce=True,union_gens=True)
 rs=[]
 for k,ref in (("like_held_ce",5.8431),("like_anchor_ce",5.5170),("union_held_ce",6.1559),("union_anchor_ce",5.6113)):
  if abs(p0[k]-ref)>0.005:rs.append(f"gate0 {k} {p0[k]} vs {ref} beyond +/-0.005")
 _measured_gen=p0.get("gen_pull_entropy")
 log({"phase":"gen_baseline_locked","gen_pull_entropy":_measured_gen,"expected":3.3057,"floor_locked":3.2557})
 if not _measured_gen or abs(_measured_gen-3.3057)>0.01:rs.append(f"gate0 gen baseline {_measured_gen} differs from 3.3057 by >0.01 stop-report")
 rs+=kill_reasons(p0,"stage0")
 specials_ok=bool(torch.equal(m.wte.weight.detach()[200000:200005].cpu(),specials0))
 if not specials_ok:rs.append("specials changed")
 log({"phase":"gate0","pass":not rs,"reasons":rs,"specials_exact":specials_ok,"baseline_looping_mini":p0["looping_by_prompt"],"baseline_looping_union":p0.get("looping_union_by_prompt")})
 if rs:print("KILL gate0",rs);sys.exit(0)
 if GATE0_ONLY:
  log({"phase":"gate0_only_done","pass":True,"device":DEV});print("GATE0_ONLY PASS");sys.exit(0)

# --- WSP anti-loop arms (zero backprop) ---
import copy
BIAS_NAMES=[f"h.{li}.{t}.bias" for li in range(18,24) for t in ("moe.c_fc","attn.c_attn")]
params=dict(m.named_parameters())
assert all(n in params for n in BIAS_NAMES), [n for n in BIAS_NAMES if n not in params]
orig_bias={n:params[n].detach().clone() for n in BIAS_NAMES}
orig_wte_rows=m.wte.weight.detach()[loop_idx].clone()
def tensor_hashes():
 hs={}
 for n,p in m.named_parameters():
  t=p.detach().cpu().contiguous(); t=t.view(torch.uint16) if t.dtype==torch.bfloat16 else t; hs[n]=hashlib.sha256(t.numpy().tobytes()).hexdigest()
 return hs
start_hashes=tensor_hashes()
log({"phase":"wsp_start","bias_tensors":BIAS_NAMES,"loop_rows":54,"params":total})
def restore():
 with torch.no_grad():
  for n in BIAS_NAMES: params[n].copy_(orig_bias[n])
  m.wte.weight[loop_idx]=orig_wte_rows
def apply_arm(alpha=None,beta=None):
 restore()
 with torch.no_grad():
  if alpha is not None:
   for li in range(18,24):
    f=1-alpha*(li-17)/6
    for t in ("moe.c_fc","attn.c_attn"):
     n=f"h.{li}.{t}.bias"; params[n].mul_(f)
  if beta is not None:
   m.wte.weight[loop_idx]=orig_wte_rows*(1-beta)
def scope_audit(alpha,beta):
 hs=tensor_hashes(); changed=[n for n in hs if hs[n]!=start_hashes[n]]
 allowed=set(BIAS_NAMES if alpha is not None else []) | ({"wte.weight"} if beta is not None else set())
 bad=[n for n in changed if n not in allowed]
 # wte: verify only loop rows differ
 wte_bad=None
 if "wte.weight" in changed:
  mask=torch.ones(m.wte.weight.shape[0],dtype=torch.bool,device=DEV); mask[loop_idx]=False
  # compare vs start via orig rows only for loop; other rows checked against hash of slices not stored -> use specials+existing check below
  wte_bad=False
 return {"changed_tensors":changed,"out_of_scope":bad,"wte_changed":("wte.weight" in changed)}
# store full wte start hash slices for exact row audit
wte_start=m.wte.weight.detach().clone()
def scope_audit2(alpha,beta):
 r=scope_audit(alpha,beta)
 with torch.no_grad():
  diff_rows=torch.where((m.wte.weight.detach()!=wte_start).any(dim=1))[0].tolist()
 r["wte_diff_rows"]=diff_rows
 r["wte_out_of_scope_rows"]=[i for i in diff_rows if i not in set(LOOP_IDS)]
 return r
def arm_verdict(p,audit):
 rs=[]
 if audit["out_of_scope"] or audit["wte_out_of_scope_rows"]: rs.append("out-of-scope tensor diff: whole run dead")
 if p.get("gen_pull_entropy") is None or p["gen_pull_entropy"]<3.2557: rs.append(f"gen pull {p.get('gen_pull_entropy')} <3.2557 floor")
 if p.get("ce_pull_entropy") is None or p["ce_pull_entropy"]<3.2674: rs.append(f"CE pull {p.get('ce_pull_entropy')} <3.2674")
 if p.get("max_mean_pull",0)>0.25 or p.get("gen_max_mean_pull",0)>0.25: rs.append("max pull >0.25")
 if p.get("finite") is False: rs.append("nonfinite")
 if p["like_held_ce"]-5.8460>0.05 or p["like_anchor_ce"]-5.5228>0.05: rs.append("like CE regression >+0.05")
 if p["union_held_ce"]-6.1568>0.05 or p["union_anchor_ce"]-5.6150>0.05: rs.append("union CE regression >+0.05")
 loop_total=sum(p["looping_by_prompt"].values())+sum(p["looping_union_by_prompt"].values())
 return rs,loop_total
def final_pass(p):
 if any(p["looping_by_prompt"][pr] or p["looping_union_by_prompt"][pr] for pr in PRIMARY): return False
 sec=sum(1 for pr in SECONDARY if not p["looping_by_prompt"][pr] and not p["looping_union_by_prompt"][pr])
 if sec<2: return False
 if p["like_held_ce"]>5.8660 or p["like_anchor_ce"]>5.5428: return False
 if p["union_held_ce"]>6.1568 or p["union_anchor_ce"]>5.6150: return False
 if p["gen_pull_entropy"]<3.2557 or p["ce_pull_entropy"]<3.2674: return False
 if p.get("max_mean_pull",0)>0.25 or p.get("gen_max_mean_pull",0)>0.25: return False
 return True
gate_loop_total=sum(p0["looping_by_prompt"].values())+sum(p0["looping_union_by_prompt"].values())
results={}
def run_arm(name,alpha=None,beta=None):
 apply_arm(alpha,beta)
 audit=scope_audit2(alpha,beta)
 p=probe("wsp",0,name,gens="reported",ce=True,union_gens=True)
 rs,loop_total=arm_verdict(p,audit)
 rec={"phase":"arm_result","arm":name,"alpha":alpha,"beta":beta,"loop_total":loop_total,"gate_loop_total":gate_loop_total,
      "loop_reduced":loop_total<gate_loop_total,"kill_reasons":rs,"final_pass":final_pass(p) and not rs,"scope_audit":audit,
      "ce":{"like_held":p["like_held_ce"],"like_anchor":p["like_anchor_ce"],"union_held":p["union_held_ce"],"union_anchor":p["union_anchor_ce"]},
      "gen_pull":p["gen_pull_entropy"],"ce_pull":p["ce_pull_entropy"],"max_pull":p.get("max_mean_pull"),"gen_max_pull":p.get("gen_max_mean_pull")}
 log(rec); results[name]={**rec,"probe":p}
 return rec
for name,alpha in [("A1",0.02),("A2",0.05),("A3",0.10),("A4",0.20)]:
 r=run_arm(name,alpha=alpha)
 if any("whole run dead" in x for x in r["kill_reasons"]): log({"phase":"KILL","reason":"scope audit","arm":name}); print("KILL scope"); sys.exit(0)
for name,beta in [("B1",0.01),("B2",0.02),("B3",0.05)]:
 r=run_arm(name,beta=beta)
 if any("whole run dead" in x for x in r["kill_reasons"]): log({"phase":"KILL","reason":"scope audit","arm":name}); print("KILL scope"); sys.exit(0)
def passing(prefix):
 out=[]
 for n,r in results.items():
  if n.startswith(prefix) and not r["kill_reasons"] and r["loop_reduced"]: out.append(n)
 return out
pa,pb=passing("A"),passing("B")
log({"phase":"c1_decision","passing_A":pa,"passing_B":pb})
winner=None
for n,r in results.items():
 if r["final_pass"]: winner=n; break
if pa and pb:
 a_alpha=results[pa[0]]["alpha"]; b_beta=results[pb[0]]["beta"]
 r=run_arm("C1",alpha=a_alpha,beta=b_beta)
 if r["final_pass"]: winner="C1"
if winner:
 # re-apply winner and save bound artifact
 wr=results[winner]; apply_arm(wr["alpha"],wr["beta"])
 orig=load_file(str(union_trans)); msd=m.state_dict(); out_sd={}
 for k,v in orig.items():
  mk=k[6:] if k.startswith("model.") else k
  out_sd[k]=msd[mk].detach().cpu().to(v.dtype) if mk in msd and msd[mk].shape==v.shape else v
 assert sum(v.numel() for v in out_sd.values())==665048805
 bound=W/"donors/quillan_mini_union273648_wsp_antiloop_bound.safetensors"
 save_file(out_sd,str(bound),metadata={"build":"wsp_antiloop_4dd15c0f_bound","arm":winner})
 log({"phase":"saved_bound","arm":winner,"path":str(bound),"sha256":hashlib.sha256(bound.read_bytes()).hexdigest(),"params":665048805})
 print("DONE PASS",winner)
else:
 restore()
 log({"phase":"final_verdict","pass":False,"winner":None,"arms":{n:{"loop_total":r["loop_total"],"kill_reasons":r["kill_reasons"],"final_pass":r["final_pass"]} for n,r in results.items()},"total_sec":round(time.time()-t0,1)})
 print("DONE NO PASS")
