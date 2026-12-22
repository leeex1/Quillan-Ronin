#!/usr/bin/env python3
"""JD approved fix-b aecdcab7: logit mask anneal bind from union transplant."""
import dataclasses,gc,hashlib,json,math,pathlib,random,sys,time
ROOT=pathlib.Path.home()/"workspace/quillan-build";W=pathlib.Path.home()/"workspace/quillan-v56-work"
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"training"));sys.path.insert(0,str(ROOT))
import torch,torch.nn.functional as F
from safetensors.torch import load_file,save_file
from tokenizers import Tokenizer
torch.manual_seed(1234);random.seed(1234);torch.set_num_threads(4)
CFG=W/"union-logit-mask-anneal-config-2026-12-19.json"
h=hashlib.sha256(CFG.read_bytes()).hexdigest()
assert h=="aecdcab753871e4880cba0269e37e0251a1d45e9487f7c29a69dd337ce8293c4",h
print("hash verified",h,flush=True)
OUT=W/"union-logit-mask-anneal.jsonl";open(OUT,"w").close()
def log(r):
 with open(OUT,"a") as f:f.write(json.dumps(r)+"\n")
 print(json.dumps(r)[:600],flush=True)
t0=time.time()
union_trans=W/"donors/quillan_mini_union273648_modular4donor.safetensors"
sha=hashlib.sha256(union_trans.read_bytes()).hexdigest()
assert sha.startswith("487e3db4"),sha
maps=json.loads((W/"union-tokenizer-id-maps.json").read_text())
assert maps["union_vocab"]==273648 and all(v["coverage"]==1.0 for v in maps["coverage"].values())
tok=Tokenizer.from_file(str(W/"union-tokenizer.json"))
for s in ["The council decides","The capital of France is Paris.","def fibonacci(n):\n    return n"]:
 ids=tok.encode(s).ids;assert s.strip() in tok.decode(ids) or tok.decode(ids).strip()==s.strip()
log({"phase":"stage0_verify","config_sha256":h,"artifact_sha256":sha,"coverage":maps["coverage"],"roundtrip":"pass"})
import colab_runner as R
import quillan_v5_4_oni as QV
QV.VOCAB_SIZE=273648
from quillan_v5_4_oni import QuillanOniConfig,QuillanRoninOni
ckpt=W/"mini_ckpt";splits=json.loads((W/"donor-geometry-eval-records.json").read_text())
class Tok:
 def __call__(self,t,add_special_tokens=True):return {"input_ids":tok.encode(t).ids}
 def encode(self,t):return tok.encode(t).ids
 def decode(self,ids):return tok.decode(ids)
tokw=Tok();raw=json.loads((ckpt/"config.json").read_text())
for k,v in (("vocab_size",273648),("router_mode","dense_pull"),("num_experts",34),("body_carrier_mode",False),("use_mod",False),("use_mor",False),("max_seq_len",1024),("full_mode_every",1),("use_diverse_moe",False),("recirc_enabled",False),("recirculation",False),("use_evo_moe",False),("expert_rank_mode","uniform"),("use_ste_scaling",False),("use_handwritten_moe_gate",True),("handwritten_moe_gate_target",0.05),("use_handwritten_prism",False),("use_handwritten_oscillator",False),("use_handwritten_council_circuit",False)):raw[k]=v
fields={f.name for f in dataclasses.fields(QuillanOniConfig)}
cfg=QuillanOniConfig(**{k:v for k,v in raw.items() if k in fields})
torch.set_default_dtype(torch.bfloat16);m=QuillanRoninOni(cfg)
sd_all=load_file(str(union_trans))
total=sum(v.numel() for v in sd_all.values());assert total==665048805 and total<=700000000,total
specials0=sd_all["model.wte.weight"][200000:200005].clone()
state={k[6:]:v for k,v in sd_all.items() if k.startswith("model.")}
inc=m.load_state_dict(state,strict=False,assign=True);del state,sd_all;gc.collect()
m.lm_head.weight=m.wte.weight
from quillan_handwritten_gate import apply_handwritten_moe_gate
apply_handwritten_moe_gate(m.h,target=0.05)
params=sum(p.numel() for p in m.parameters())
pulls=[];hooks=[]
for blk in m.h:
 hooks.append(blk.moe.register_forward_hook(lambda mod,inp,out:pulls.append(out[1].detach().float()) if isinstance(out,tuple) and len(out)>1 else None))
BIAS={"v":-30.0}
def apply_bias(logits):
 if BIAS["v"]!=0.0:
  logits[:,:,200005:]+=BIAS["v"]
 return logits
def eval_ce(recs,n=2,seq=512):
 total=0.;ntok=0;fin=True
 with torch.no_grad():
  for i in range(min(len(recs),n)):
   ids,labels=R.make_batch(recs[i:i+1],tokw,seq,"cpu",random.Random(0))
   out=m(ids);logits=out[0] if isinstance(out,tuple) else (out.logits if hasattr(out,"logits") else out)
   apply_bias(logits);fin=fin and bool(torch.isfinite(logits).all())
   lp=logits[0,:-1];lab=labels[0,1:]
   for s in range(0,lp.shape[0],64):
    cl=lab[s:s+64];mask=cl!=-100
    if mask.any():total+=float(F.cross_entropy(lp[s:s+64].float()[mask],cl[mask],reduction="sum"));ntok+=int(mask.sum())
   del logits,out;gc.collect()
 return total/ntok,ntok,fin
def gen(prompt):
 ids=tok.encode(prompt).ids;out=list(ids)
 with torch.no_grad():
  for _ in range(16):
   o=m(torch.tensor([out[-512:]]));logits=o[0] if isinstance(o,tuple) else (o.logits if hasattr(o,"logits") else o)
   apply_bias(logits);out.append(int(torch.argmax(logits[0,-1])));del logits,o
 g=out[len(ids):];grams=[tuple(g[i:i+4]) for i in range(len(g)-3)]
 return tok.decode(g),any(grams.count(x)>=3 for x in set(grams)),g
def probe(step,label=""):
 m.eval();pulls.clear();t=time.time()
 held,ht,f1=eval_ce(splits["heldout"]);ps={}
 if pulls:
  P=torch.stack([p.reshape(-1,p.shape[-1]).mean(0) for p in pulls[-24:]])
  Pn=P/P.sum(-1,keepdim=True);H=-(Pn.clamp_min(1e-9).log()*Pn).sum(-1)
  ps={"pull_entropy":round(float(H.mean()),4),"max_mean_pull":round(float(Pn.mean(0).max()),4)}
 anch,at,f2=eval_ce(splits["anchor"]);gens={};loop=False
 for pr in ["The council decides","The capital of France is","def fibonacci(n):"]:
  txt,lp,gids=gen(pr);gens[pr]={"gen":txt,"looping":lp,"ids":gids};loop=loop or lp
 r={"phase":"probe","step":step,"label":label,"bias":BIAS["v"],"held_ce":round(held,4),"held_ppl":round(math.exp(min(held,20)),1),"anchor_ce":round(anch,4),
    "d_held":round(held-5.9394,4),"d_anchor":round(anch-5.5617,4),"finite":f1 and f2,"looping":loop,
    "gens":gens,"params_artifact":total,"params_live":params,"sec":round(time.time()-t,1),**ps}
 log(r);return r
log({"phase":"model_loaded","params_artifact":total,"params_live":params,"missing":len(inc.missing_keys),"unexpected":len(inc.unexpected_keys),"deviation":"CPU 2+2 seq512 slice vs config 32/32; runner-only vocab unfreeze"})
def kill_check(p):
 return p["looping"] or p["d_held"]>0.10 or p["d_anchor"]>0.10 or not p["finite"] or p.get("max_mean_pull",0)>0.25
def advance_ok(p):
 return (not p["looping"]) and p["d_held"]<=0.05 and p["d_anchor"]<=0.05 and p["finite"]
# gate0 bias -30 must reproduce prior bind within +0.05
BIAS["v"]=-30.0;p0=probe(0,"gate0_masked")
if kill_check(p0) or p0["held_ce"]>5.8444+0.05 or p0["anchor_ce"]>5.5277+0.05:
 log({"phase":"KILL","reason":"masked gate0 fail reproduce prior bind"});print("KILL gate0");sys.exit(0)
# bias0 shadow at start (declared, not kill - known fail)
BIAS["v"]=0.0;pshadow=probe(0,"bias0_shadow_start");BIAS["v"]=-12.0
# trainable experts + new rows
experts=[];wte_p=None
for name,p in m.named_parameters():
 if "experts." in name and ("lora_A" in name or "lora_B" in name):
  p.requires_grad_(True);experts.append(p)
 elif name=="wte.weight":
  p.requires_grad_(True);wte_p=p
 else:p.requires_grad_(False)
wte_p.register_hook(lambda g: torch.cat([torch.zeros(200005,896,dtype=g.dtype),g[200005:]],0))
log({"phase":"bind_start","expert_trainable":sum(p.numel() for p in experts),"new_rows":73643,"lr":2e-6,"steps":60,"seq":256,"schedule":"-12->-6 s1-10,-6->-3 s11-30,-3->0 s31-60"})
opt=torch.optim.AdamW(experts+[wte_p],lr=2e-6,weight_decay=0.01)
recs=[]
with open(W/"dataset-merge/sft_clean.jsonl") as f:
 for line in f:
  r=json.loads(line)
  if len(str(r.get("answer","")))<20:continue
  r["_text"]="\n".join(str(r.get(k,"")) for k in ("system","user","think","answer") if r.get(k));recs.append(r)
  if len(recs)>=400:break
def scheduled_bias(step):
 if step<=10:return -12.0+6.0*(step-1)/9.0
 if step<=30:return -6.0+3.0*(step-11)/19.0
 return -3.0+3.0*(step-31)/29.0
rng=random.Random(42);holds=0;hold_bias=None;probes={}
m.train()
for step in range(1,61):
 BIAS["v"]=hold_bias if hold_bias is not None else scheduled_bias(step)
 t=time.time();rec=[recs[rng.randrange(len(recs))]]
 ids,labels=R.make_batch(rec,tokw,256,"cpu",rng)
 out=m(ids);logits=out[0] if isinstance(out,tuple) else (out.logits if hasattr(out,"logits") else out)
 bv=torch.zeros(273648,dtype=logits.dtype);bv[200005:]=BIAS["v"]
 logits=logits+bv
 loss=F.cross_entropy(logits[0,:-1].float(),labels[0,1:],ignore_index=-100)
 opt.zero_grad();loss.backward()
 gn=torch.nn.utils.clip_grad_norm_(experts+[wte_p],1.0);opt.step()
 log({"phase":"train","step":step,"bias":round(BIAS["v"],3),"loss":round(float(loss),4),"grad_norm":round(float(gn),4),"sec":round(time.time()-t,1)})
 del logits,out,loss,bv;gc.collect()
 if step in (5,10,15,20,25,30,40,50,60):
  p=probe(step,"anneal");probes[step]=p
  if kill_check(p):
   log({"phase":"KILL","reason":f"anneal step{step}","holds":holds});print("KILL anneal");sys.exit(0)
  if step<60:
   if advance_ok(p):
    hold_bias=None
   else:
    holds+=1
    if holds>2:
     log({"phase":"KILL","reason":"anneal holds >2"});print("KILL holds");sys.exit(0)
    hold_bias=BIAS["v"];log({"phase":"anneal_hold","step":step,"holds":holds,"hold_bias":hold_bias})
  m.train()
# final unmasked gate
BIAS["v"]=0.0;pf=probe(60,"final_bias0")
specials_ok=bool(torch.equal(m.wte.weight.detach()[200000:200005].cpu(),specials0))
log({"phase":"final_gate","pass":bool(advance_ok(pf) and specials_ok),"specials_exact":specials_ok,"holds":holds})
if kill_check(pf) or not specials_ok:
 log({"phase":"KILL","reason":"final bias0 gate"});print("KILL final");sys.exit(0)
orig=load_file(str(union_trans));msd=m.state_dict();out_sd={}
for k,v in orig.items():
 mk=k[6:] if k.startswith("model.") else k
 out_sd[k]=msd[mk].detach().to(v.dtype) if mk in msd and msd[mk].shape==v.shape else v
assert sum(v.numel() for v in out_sd.values())==665048805
bound=W/"donors/quillan_mini_union273648_maskanneal_bound60.safetensors"
save_file(out_sd,str(bound),metadata={"build":"fixb_aecdcab7_maskanneal_bound60"})
log({"phase":"saved_bound","path":str(bound),"sha256":hashlib.sha256(bound.read_bytes()).hexdigest(),"params":665048805,"total_sec":round(time.time()-t0,1)})
print("DONE")
