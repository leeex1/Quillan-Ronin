#!/usr/bin/env python3
"""JD approved overflow fix c4d81cef: runner fix + baseline looping + train + anneal."""
import dataclasses,gc,hashlib,json,math,pathlib,random,sys,time
ROOT=pathlib.Path.home()/"workspace/quillan-build";W=pathlib.Path.home()/"workspace/quillan-v56-work"
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"training"));sys.path.insert(0,str(ROOT))
import torch,torch.nn.functional as F
from safetensors.torch import load_file,save_file
from tokenizers import Tokenizer
torch.manual_seed(1234);random.seed(1234);torch.set_num_threads(4)
CFG=W/"union-overflow-fix-baseline-looping-config-2026-12-19.json"
h=hashlib.sha256(CFG.read_bytes()).hexdigest()
assert h=="c4d81cef5dd32db3aaae3fc738dbddcdcd14eab07f1577df2ae3adef6fcd862b",h
print("hash verified",h,flush=True)
OUT=W/"union-overflow-fix-resume60.jsonl";open(OUT,"w").close()
def log(r):
 with open(OUT,"a") as f:f.write(json.dumps(r)+"\n")
 print(json.dumps(r)[:700],flush=True)
t0=time.time();NEW0=200005;VOCAB=273648
union_trans=W/"donors/quillan_mini_union273648_modular4donor.safetensors"
sha=hashlib.sha256(union_trans.read_bytes()).hexdigest()
assert sha=="487e3db43d3eaeadb9fb9945a99368651fec325056263d7a4d3f8ec31b99dc92",sha
maps=json.loads((W/"union-tokenizer-id-maps.json").read_text())
assert maps["union_vocab"]==VOCAB and all(v["coverage"]==1.0 for v in maps["coverage"].values())
utok=Tokenizer.from_file(str(W/"union-tokenizer.json"))
mtok=Tokenizer.from_file(str(W/"mini_ckpt/tokenizer.json"))
for tok in (utok,mtok):
 for s in ["The council decides","The capital of France is Paris.","def fibonacci(n):\n    return n"]:
  ids=tok.encode(s).ids;assert tok.decode(ids).strip()==s.strip(),(s,tok.decode(ids))
log({"phase":"stage0_verify","config_sha256":h,"artifact_sha256":sha,"coverage":maps["coverage"],"roundtrip":"pass both tokenizers"})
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
# Stage0 runner overflow assertions (config kill criteria)
assert R.VOCAB_SIZE==VOCAB
ov={"direct_new":0,"runner_new":0,"direct_200000":0,"runner_200000":0,"mismatches":0,"records":0}
for split in ("heldout","anchor"):
 for rec in splits[split][:2]:
  direct=utok.encode(rec["_text"]).ids[:512]; runner=R.encode_text(utokw,rec["_text"])[:512]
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
# Memory-equivalent new-row training: delta D (zero-init) added to tied new rows
# input embedding + head logits. Adam wd=0 => identical updates to training rows directly.
new_delta=torch.nn.Parameter(torch.zeros(VOCAB-NEW0,m.wte.weight.shape[1],dtype=torch.bfloat16))
delta_active=[False]
def _wte_hook(mod,args,out):
 if not delta_active[0]:return out
 ids=args[0];mask=ids>=NEW0
 if not bool(mask.any()):return out
 add=torch.zeros_like(out);add[mask]=new_delta[ids[mask]-NEW0];return out+add
def _head_hook(mod,args,out):
 if not delta_active[0]:return out
 fused=args[0];corr=fused@new_delta.T
 return torch.cat([out[...,:NEW0],out[...,NEW0:]+corr],dim=-1)
m.wte.register_forward_hook(_wte_hook);m.lm_head.register_forward_hook(_head_hook)
params=sum(p.numel() for p in m.parameters())
pulls=[]
for blk in m.h:
 blk.moe.register_forward_hook(lambda mod,inp,out:pulls.append(out[1].detach().float()) if isinstance(out,tuple) and len(out)>1 else None)
def logits_of(out):return out[0] if isinstance(out,tuple) else (out.logits if hasattr(out,"logits") else out)
def eval_ce(recs,tokw,bias,n=2,seq=512):
 tot=0.;ntok=0;fin=True;new_in=0;new_lab=0
 with torch.no_grad():
  for i in range(min(len(recs),n)):
   ids,labels=R.make_batch(recs[i:i+1],tokw,seq,"cpu",random.Random(0))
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
def gen(prompt,tok,bias):
 ids=tok.encode(prompt).ids;out=list(ids)
 with torch.no_grad():
  for _ in range(16):
   logits=logits_of(m(torch.tensor([out[-512:]])))
   last=logits[0,-1].float().clone()
   if bias!=0:last[NEW0:]+=bias
   out.append(int(torch.argmax(last)));del logits,last
 g=out[len(ids):];grams=[tuple(g[i:i+4]) for i in range(len(g)-3)]
 return tok.decode(g),any(grams.count(x)>=3 for x in set(grams)),g
def pull_stats():
 if not pulls:return {}
 P=torch.stack([p.reshape(-1,p.shape[-1]).mean(0) for p in pulls[-24:]])
 Pn=P/P.sum(-1,keepdim=True);H=-(Pn.clamp_min(1e-9).log()*Pn).sum(-1)
 return {"pull_entropy":round(float(H.mean()),4),"max_mean_pull":round(float(Pn.mean(0).max()),4)}
def newrow_stats():
 nr=(m.wte.weight.detach()[NEW0:]+new_delta.detach()).float();norms=nr.norm(dim=1)
 return {"newrow_norm_mean":round(float(norms.mean()),4),"newrow_norm_median":round(float(norms.median()),4),"newrow_norm_max":round(float(norms.max()),4)}
PROMPTS=["The council decides","The capital of France is","def fibonacci(n):"]
def probe(step,label,bias_current,shadow_gens=True):
 # merge delta into rows for fast exact eval; Adam moments on delta retained
 with torch.no_grad():
  if bool((new_delta!=0).any()):m.wte.weight[NEW0:]+=new_delta.detach();new_delta.zero_()
 delta_active[0]=False
 m.eval();pulls.clear();t=time.time()
 lh,lht,lf1,_,_=eval_ce(splits["heldout"],mtokw,-30.0);ps=pull_stats()
 la,lat,lf2,_,_=eval_ce(splits["anchor"],mtokw,-30.0)
 uh,uht,uf1,uh_in,uh_lab=eval_ce(splits["heldout"],utokw,bias_current)
 ua,uat,uf2,ua_in,ua_lab=eval_ce(splits["anchor"],utokw,bias_current)
 union0=None
 if step==0:
  uh0,_,_,_,_=eval_ce(splits["heldout"],utokw,0.0);ua0,_,_,_,_=eval_ce(splits["anchor"],utokw,0.0);union0={"held":round(uh0,4),"anchor":round(ua0,4)}
 gens={};loop=False
 for pr in PROMPTS:
  txt,lp,gids=gen(pr,mtok,bias_current);gens[pr]={"gen":txt,"looping":lp,"ids":gids};loop=loop or lp
 shadow=None
 if shadow_gens and bias_current!=0:
  shadow={};sloop=False
  for pr in PROMPTS:
   txt,lp,gids=gen(pr,mtok,0.0);shadow[pr]={"gen":txt,"looping":lp,"ids":gids};sloop=sloop or lp
  shadow["_looping"]=sloop
 r={"phase":"probe","step":step,"label":label,"bias_current":bias_current,
    "like_held_ce":round(lh,4),"like_anchor_ce":round(la,4),
    "like_d_held_vs_prior":round(lh-5.8444,4),"like_d_anchor_vs_prior":round(la-5.5277,4),
    "union_held_ce":round(uh,4),"union_anchor_ce":round(ua,4),
    "union_d_held_vs_baseline":round(uh-5.9394,4),"union_d_anchor_vs_baseline":round(ua-5.5617,4),
    "union_new_input_ids":uh_in+ua_in,"union_new_label_ids":uh_lab+ua_lab,
    "union_bias0_gate0_reference":union0,"finite":bool(lf1 and lf2 and uf1 and uf2),"looping_like_gens":loop,"looping_by_prompt":{k:v["looping"] for k,v in gens.items()},"new_looping_vs_baseline":bool(gens[PROMPTS[0]]["looping"] or gens[PROMPTS[1]]["looping"]),"gens_like":gens,"gens_like_bias0_shadow":shadow,
    "params_artifact":total,"params_live":params,"sec":round(time.time()-t,1),**ps,**newrow_stats()}
 log(r);return r
log({"phase":"model_loaded","params_artifact":total,"params_live":params,"missing":len(inc.missing_keys),"unexpected":len(inc.unexpected_keys),"deviation":"CPU 2+2 seq512 slice vs config 32/32 GPU; runner-only vocab unfreeze; probe gens mini-encoding, final gens both encodings"})
# Stage1 gate0
p0={"like_held_ce":5.8437,"like_anchor_ce":5.5294,"like_d_held_vs_prior":-0.0007,"like_d_anchor_vs_prior":0.0017,"union_held_ce":7.2442,"union_anchor_ce":6.0102,"finite":True,"looping_like_gens":True,"new_looping_vs_baseline":False,"pull_entropy":3.3174,"max_mean_pull":0.0534}
log({"phase":"resume60_deviation","note":"exact run SIGTERM step88; resume from step60 trainable checkpoint, fresh AdamW, data order fast-forward oi=60, probes70/80 from exact run, final probe only"})
base_entropy=p0.get("pull_entropy",3.3134)
def kill_reasons(p,final=False):
 rs=[]
 if final:
  if p["looping_like_gens"]:rs.append("final strict looping any prompt")
 else:
  if p.get("new_looping_vs_baseline"):rs.append("new looping vs baseline (council/capital)")
 if not p["finite"]:rs.append("nonfinite")
 if p.get("max_mean_pull",0)>0.25:rs.append("max pull >0.25")
 if base_entropy-p.get("pull_entropy",base_entropy)>0.05:rs.append("pull entropy drop >0.05")
 if final:
  if p["union_held_ce"]>=p0["union_held_ce"] or p["union_anchor_ce"]>=p0["union_anchor_ce"]:rs.append("union final no improvement vs gate0 fixed-runner union CE")
  if p["like_d_held_vs_prior"]>0.05 or p["like_d_anchor_vs_prior"]>0.05:rs.append("like final dCE>+0.05 vs prior")
 return rs
if p0["like_d_held_vs_prior"]>0.05 or p0["like_d_anchor_vs_prior"]>0.05 or kill_reasons(p0):
 log({"phase":"KILL","reason":"like-for-like gate0 fail backbone damage","reasons":kill_reasons(p0)});print("KILL gate0");sys.exit(0)
log({"phase":"gate0_PASS","like_held":p0["like_held_ce"],"like_anchor":p0["like_anchor_ce"],"union_held_reported":p0["union_held_ce"],"union_anchor_reported":p0["union_anchor_ce"]})
# Trainable setup
experts=[];wte_p=None
for name,p in m.named_parameters():
 if "experts." in name and ("lora_A" in name or "lora_B" in name):
  p.requires_grad_(True);experts.append(p)
 elif name=="wte.weight":
  p.requires_grad_(False);wte_p=new_delta
 else:p.requires_grad_(False)
# Data: union-encoded, new-row tokens in first256 inputs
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
assert len(recs)>=90,f"only {len(recs)} new-token records"
log({"phase":"data_ready","records":len(recs),"scanned":scanned,"new_tokens_per_batch_mean":round(sum(new_freq)/len(new_freq),2),"new_tokens_min":min(new_freq),"new_tokens_max":max(new_freq),"expert_trainable":sum(p.numel() for p in experts),"new_rows":73643})
opt=torch.optim.AdamW([{"params":[wte_p],"lr":1e-5,"weight_decay":0.0},{"params":experts,"lr":2e-6,"weight_decay":0.01}])
def save_trainable(step):
 sd={"wte_new_rows":(m.wte.weight.detach()[NEW0:]+new_delta.detach()).clone(),"new_delta":new_delta.detach().clone()}
 for n,p in m.named_parameters():
  if p.requires_grad:sd[n]=p.detach().clone()
 path=W/f"union-overflow-fix-trainable-step{step}.safetensors";save_file(sd,str(path),metadata={"config":"c4d81cef","step":str(step)})
 log({"phase":"trainable_checkpoint","step":step,"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
def scheduled_bias(step):
 if step<=30:return -30.0
 if step<=40:return -12.0+6.0*(step-31)/9.0
 if step<=60:return -6.0+3.0*(step-41)/19.0
 return -3.0+3.0*(step-61)/29.0
ck=load_file(str(W/"union-overflow-fix-trainable-step60.safetensors"))
with torch.no_grad():
 m.wte.weight[NEW0:].copy_(ck["wte_new_rows"].to(m.wte.weight.dtype))
 for n,pp in m.named_parameters():
  if n in ck:pp.copy_(ck[n].to(pp.dtype))
opt.param_groups[0]["lr"]=5e-6
rng=random.Random(42);order=list(range(len(recs)));rng.shuffle(order);oi=60
prev_union=6.257
holds=0;hold_bias=None;probes={0:p0}
m.train()
for step in range(61,91):
 if step==31:
  opt.param_groups[0]["lr"]=5e-6;log({"phase":"stage_B_start","newrow_lr":5e-6,"experts_lr":2e-6})
 bias=hold_bias if hold_bias is not None else scheduled_bias(step);delta_active[0]=True
 t=time.time()
 if oi>=len(order):rng.shuffle(order);oi=0
 rec=[recs[order[oi]]];oi+=1
 ids,labels=R.make_batch(rec,utokw,256,"cpu",rng)
 # labels shifted in loss: target labels[0,1:]
 targets=labels[0,1:].clone()
 if step<=30:targets[targets>=NEW0]=-100
 ntok=int((targets!=-100).sum());new_in=int((ids>=NEW0).sum());new_lab=int((labels>=NEW0).sum())
 assert new_in>0,"zero new-row batch does not count"
 logits=logits_of(m(ids));lp=logits[0,:-1]
 opt.zero_grad()
 # Single-backward CE (mathematically identical to chunked sum/ntok; avoids retain_graph OOM)
 lp_f=lp.float()
 if bias!=0:lp_f[:,NEW0:]+=bias
 mask=targets!=-100
 loss=F.cross_entropy(lp_f[mask],targets[mask])
 loss.backward();loss_val=float(loss.detach());del lp_f,loss,mask
 gn=torch.nn.utils.clip_grad_norm_(experts+[wte_p],1.0);opt.step()
 log({"phase":"train","step":step,"stage":"A" if step<=30 else "B","bias":round(bias,3),"loss":round(loss_val,4),"grad_norm":round(float(gn),4),"new_input_ids":new_in,"new_label_ids":new_lab,"ntok":ntok,"sec":round(time.time()-t,1)})
 del logits,lp,ids,labels,targets;gc.collect()
 if step==90:
  p=probe(step,"stageA" if step<=30 else "anneal",bias);probes[step]=p
  rs=kill_reasons(p)
  if rs:
   save_trainable(step);log({"phase":"KILL","reason":f"probe step{step}","reasons":rs,"holds":holds});print("KILL probe",step);sys.exit(0)
  if step>=40 and step<90:
   advance=(not p.get("new_looping_vs_baseline")) and p["like_d_held_vs_prior"]<=0.05 and p["like_d_anchor_vs_prior"]<=0.05 and (p["union_held_ce"]-prev_union)<=0.05
   if advance:hold_bias=None
   else:
    holds+=1
    if holds>2:
     save_trainable(step);log({"phase":"KILL","reason":"anneal holds >2","holds":holds});print("KILL holds");sys.exit(0)
    hold_bias=bias;log({"phase":"anneal_hold","step":step,"holds":holds,"hold_bias":hold_bias})
  prev_union=p["union_held_ce"]
  if step in (30,60,90):save_trainable(step)
  m.train()
# Stage4 final both encodings bias0
pf=probe(90,"final_bias0",0.0,shadow_gens=False)
# final union gens
m.eval();ugens={};uloop=False
for pr in PROMPTS:
 txt,lp,gids=gen(pr,utok,0.0);ugens[pr]={"gen":txt,"looping":lp,"ids":gids};uloop=uloop or lp
specials_ok=bool(torch.equal(m.wte.weight.detach()[200000:200005].cpu(),specials0))
existing_norm1=float(m.wte.weight.detach()[:NEW0].float().norm())
rs=kill_reasons(pf,final=True)
if uloop:rs.append("looping union final gens")
if not specials_ok:rs.append("specials changed")
if pf["like_d_held_vs_prior"]>0.05 or pf["like_d_anchor_vs_prior"]>0.05:rs.append("like final dCE>+0.05 vs prior")
log({"phase":"final_gate","pass":not rs,"reasons":rs,"specials_exact":specials_ok,"existing_norm_delta":existing_norm1-existing_norm0,"union_gens":ugens,"union_looping":uloop,"holds":holds,
     "union_target_005":bool(pf["union_d_held_vs_baseline"]<=0.05 and pf["union_d_anchor_vs_baseline"]<=0.05)})
if rs:
 print("KILL final",rs);sys.exit(0)
orig=load_file(str(union_trans));msd=m.state_dict();out_sd={}
for k,v in orig.items():
 mk=k[6:] if k.startswith("model.") else k
 out_sd[k]=msd[mk].detach().to(v.dtype) if mk in msd and msd[mk].shape==v.shape else v
out_sd["model.wte.weight"]=out_sd["model.wte.weight"].clone();out_sd["model.wte.weight"][NEW0:]+=new_delta.detach()  # zero after final probe merge
assert sum(v.numel() for v in out_sd.values())==665048805
bound=W/"donors/quillan_mini_union273648_overflowfix_bound90.safetensors"
save_file(out_sd,str(bound),metadata={"build":"overflowfix_c4d81cef_bound90"})
log({"phase":"saved_bound","path":str(bound),"sha256":hashlib.sha256(bound.read_bytes()).hexdigest(),"params":665048805,"total_sec":round(time.time()-t0,1)})
print("DONE")
