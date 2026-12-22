#!/usr/bin/env python3
"""JD approved longer anneal + loop fix a8aafa78 (2026-12-20). Execute exactly per config."""
import dataclasses,gc,hashlib,json,math,os,pathlib,random,sys,time
ROOT=pathlib.Path.home()/"workspace/quillan-build";W=pathlib.Path.home()/"workspace/quillan-v56-work"
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"training"));sys.path.insert(0,str(ROOT))
import torch,torch.nn.functional as F
from safetensors.torch import load_file,save_file
from tokenizers import Tokenizer
torch.manual_seed(1234);random.seed(1234);torch.set_num_threads(4)
CFG=W/"union-longer-anneal-loopfix-config-2026-12-20.json"
h=hashlib.sha256(CFG.read_bytes()).hexdigest()
assert h=="a8aafa789a2ba7310b4178076eff9bee424511cd77ca916c017a55e4cc649080",h
print("config hash verified",h,flush=True)
OUT=W/"union-longer-anneal-loopfix.jsonl"
RESUME_CKPT=os.environ.get("RESUME_CKPT","");RESUME_STAGE=os.environ.get("RESUME_STAGE","");RESUME_STEP=int(os.environ.get("RESUME_STEP","0"))
if not RESUME_CKPT: open(OUT,"w").close()
def log(r):
 with open(OUT,"a") as f:f.write(json.dumps(r)+"\n")
 print(json.dumps(r)[:900],flush=True)
t0=time.time();NEW0=200005;VOCAB=273648
union_trans=W/"donors/quillan_mini_union273648_modular4donor.safetensors"
sha=hashlib.sha256(union_trans.read_bytes()).hexdigest()
assert sha=="487e3db43d3eaeadb9fb9945a99368651fec325056263d7a4d3f8ec31b99dc92",sha
step90=W/"union-overflow-fix-trainable-step90.safetensors"
sha90=hashlib.sha256(step90.read_bytes()).hexdigest()
assert sha90=="1ba1a5607083d2f75b1592b54e14c2b84672a9485ef249b7dae7126b178214e8",sha90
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
# code corpus (stage0 count)
eval_texts={r["_text"][:200] for s in splits.values() for r in s}
code_recs=[];seen=set();code_stats={"sft_def":0,"text_def":0,"excluded_fibonacci":0,"excluded_filter":0,"dedup":0}
def consider(text,src):
 if "def " not in text:return
 code_stats[src+"_def"]+=1
 if "fibonacci" in text.lower():code_stats["excluded_fibonacci"]+=1;return
 if len(text)<100 or ("return" not in text and ":\n" not in text):code_stats["excluded_filter"]+=1;return
 if text[:200] in eval_texts:code_stats["excluded_filter"]+=1;return
 hh=hashlib.sha256(text.encode()).hexdigest()
 if hh in seen:code_stats["dedup"]+=1;return
 seen.add(hh);code_recs.append({"_text":text,"_src":src})
with open(W/"dataset-merge/sft_clean.jsonl") as f:
 for line in f:
  r=json.loads(line);consider("\n".join(str(r.get(k,"")) for k in ("system","user","think","answer") if r.get(k)),"sft")
with open(W/"dataset-merge/text_clean.jsonl") as f:
 for line in f:
  r=json.loads(line);consider(str(r.get("text","")),"text")
log({"phase":"code_corpus",**code_stats,"surviving":len(code_recs)})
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
     "deviation":"CPU 2+2 seq512 eval slice, batch1 seq256 train; runner-only vocab unfreeze; delta-parameter new-row training (Adam wd=0, identical updates)"})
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
   res=m(torch.tensor([ids]),use_cache=True)
   logits=logits_of(res);past=res[1] if isinstance(res,tuple) and len(res)>1 else getattr(res,"past_key_values",None)
   nxt=int(torch.argmax(logits[0,-1].float()));out.append(nxt);del logits,res
   for _ in range(ntok-1):
    res=m(torch.tensor([[nxt]]),past_key_values=past,use_cache=True)
    logits=logits_of(res);past=res[1] if isinstance(res,tuple) and len(res)>1 else getattr(res,"past_key_values",past)
    nxt=int(torch.argmax(logits[0,-1].float()));out.append(nxt);del logits,res
  else:
   for _ in range(ntok):
    logits=logits_of(m(torch.tensor([out[-512:]])))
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
SECONDARY=["def factorial(n):","def quicksort(arr):","class Stack:"]
BASE_ENTROPY=3.3174
def merge_delta():
 with torch.no_grad():
  if bool((new_delta!=0).any()):m.wte.weight[NEW0:]+=new_delta.detach();new_delta.zero_()
 delta_active[0]=False
def probe(stage,step,label,gens="primary",ce=True,union_gens=False):
 merge_delta();m.eval();pulls.clear();t=time.time();r={"phase":"probe","stage":stage,"step":step,"label":label}
 if ce:
  lh,_,lf1,_,_=eval_ce(splits["heldout"],mtokw,-30.0);ps=pull_stats()
  la,_,lf2,_,_=eval_ce(splits["anchor"],mtokw,-30.0)
  uh,_,uf1,uh_in,uh_lab=eval_ce(splits["heldout"],utokw,0.0)
  ua,_,uf2,ua_in,ua_lab=eval_ce(splits["anchor"],utokw,0.0)
  r.update({"like_held_ce":round(lh,4),"like_anchor_ce":round(la,4),
   "like_d_held_vs_final":round(lh-5.8460,4),"like_d_anchor_vs_final":round(la-5.5228,4),
   "union_held_ce":round(uh,4),"union_anchor_ce":round(ua,4),
   "union_d_held_vs_final":round(uh-6.1568,4),"union_d_anchor_vs_final":round(ua-5.6150,4),
   "union_new_input_ids":uh_in+ua_in,"union_new_label_ids":uh_lab+ua_lab,
   "finite":bool(lf1 and lf2 and uf1 and uf2),**ps})
 prompts=PRIMARY+(SECONDARY if gens=="all" else [])
 g={};loop={}
 for pr in prompts:
  txt,lp,gids=gen(pr,mtok);g[pr]={"gen":txt,"looping":lp,"ids":gids};loop[pr]=lp
 r["gens_mini"]=g;r["looping_by_prompt"]=loop
 r["new_looping"]=bool(loop[PRIMARY[0]] or loop[PRIMARY[1]])
 if union_gens:
  ug={};ul={}
  for pr in prompts:
   txt,lp,gids=gen(pr,utok);ug[pr]={"gen":txt,"looping":lp,"ids":gids};ul[pr]=lp
  r["gens_union"]=ug;r["looping_union_by_prompt"]=ul
 r.update({"params_artifact":total,"sec":round(time.time()-t,1),**newrow_stats()})
 log(r);return r
def kill_reasons(p,stage):
 rs=[]
 if p.get("new_looping"):rs.append("new looping council/capital")
 if p.get("finite") is False:rs.append("nonfinite")
 if p.get("max_mean_pull",0)>0.25:rs.append("max pull >0.25")
 if "pull_entropy" in p and BASE_ENTROPY-p["pull_entropy"]>0.05:rs.append("pull entropy drop >0.05")
 if stage=="stage1_final":
  if p["like_d_held_vs_final"]>0.05 or p["like_d_anchor_vs_final"]>0.05:rs.append("stage1 like dCE>+0.05")
  if p["union_d_held_vs_final"]>0.05 or p["union_d_anchor_vs_final"]>0.05:rs.append("stage1 union regress >+0.05")
 return rs
experts=[]
for name,p in m.named_parameters():
 if "experts." in name and ("lora_A" in name or "lora_B" in name):
  p.requires_grad_(True);experts.append(p)
 else:p.requires_grad_(False)
log({"phase":"trainable_scope","expert_params":sum(p.numel() for p in experts),"new_row_params":73643*896})
ckpt_keep=[]
def save_trainable(tag,keep=False):
 merge_delta()
 sd={"wte_new_rows":m.wte.weight.detach()[NEW0:].clone(),"new_delta":new_delta.detach().clone()}
 for n,p in m.named_parameters():
  if p.requires_grad:sd[n]=p.detach().clone()
 path=W/f"union-longer-anneal-loopfix-trainable-{tag}.safetensors"
 save_file(sd,str(path),metadata={"config":"a8aafa78","tag":tag})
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
def train_batch(rec,tokw,seq=256,mask_before_def=False):
 ids,labels=R.make_batch([rec],tokw,seq,"cpu",random.Random(0))
 if mask_before_def:
  txt=rec["_text"];pos=txt.find("def ")
  if pos>0:
   plen=len(tokw.encode(txt[:pos]));labels[0,:min(plen,labels.shape[1])]=-100
 targets=labels[0,1:].clone();ntok=int((targets!=-100).sum())
 if ntok==0:return None
 logits=logits_of(m(ids));lp=logits[0,:-1].float();mask=targets!=-100
 loss=F.cross_entropy(lp[mask],targets[mask])
 return loss,ntok,int((ids>=NEW0).sum()),int((labels>=NEW0).sum())
def cosine(step,total_steps,hi,lo):
 return lo+0.5*(hi-lo)*(1+math.cos(math.pi*min(step,total_steps)/total_steps))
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
 p0=probe("stage0",0,"gate0_reproduction",gens="all",ce=True,union_gens=True)
 rs=[]
 for k,ref in (("like_held_ce",5.8460),("like_anchor_ce",5.5228),("union_held_ce",6.1568),("union_anchor_ce",5.6150)):
  if abs(p0[k]-ref)>0.005:rs.append(f"gate0 {k} {p0[k]} vs {ref} beyond +/-0.005")
 if p0["new_looping"]:rs.append("gate0 council/capital looping")
 if not p0["looping_by_prompt"]["def fibonacci(n):"]:rs.append("gate0 fibonacci loop absent (reproduction mismatch)")
 rs+=kill_reasons(p0,"stage0")
 specials_ok=bool(torch.equal(m.wte.weight.detach()[200000:200005].cpu(),specials0))
 if not specials_ok:rs.append("specials changed")
 log({"phase":"gate0","pass":not rs,"reasons":rs,"specials_exact":specials_ok,"code_surviving":len(code_recs)})
 if rs:print("KILL gate0",rs);sys.exit(0)
 if len(code_recs)<500:
  log({"phase":"KILL","reason":"code corpus <500"});print("KILL code corpus");sys.exit(0)
# STAGE 1
start1=RESUME_STEP if RESUME_STAGE=="stage1" else 0
if RESUME_STAGE!="stage2":
 opt=torch.optim.AdamW([{"params":[new_delta],"lr":1e-5,"weight_decay":0.0},{"params":experts,"lr":2e-6,"weight_decay":0.01}])
 rng=random.Random(20261220);order=list(range(len(recs)));rng.shuffle(order);oi=start1%len(order)
 m.train();step=start1
 while step<90:
  step+=1;t=time.time()
  opt.param_groups[0]["lr"]=cosine(step-1,90,1e-5,5e-6);opt.param_groups[1]["lr"]=2e-6
  while True:
   if oi>=len(order):rng.shuffle(order);oi=0
   rec=recs[order[oi]];oi+=1
   delta_active[0]=True
   out=train_batch(rec,utokw)
   if out is None:continue
   loss,ntok,new_in,new_lab=out
   if new_in==0:del loss;continue
   break
  opt.zero_grad();loss.backward();lv=float(loss.detach());del loss
  gn=torch.nn.utils.clip_grad_norm_(experts+[new_delta],1.0);opt.step()
  log({"phase":"train","stage":1,"step":step,"loss":round(lv,4),"grad_norm":round(float(gn),4),"new_input_ids":new_in,"new_label_ids":new_lab,"ntok":ntok,"lr_new":opt.param_groups[0]["lr"],"sec":round(time.time()-t,1)})
  gc.collect()
  if step%10==0:
   p=probe("stage1",step,f"stage1_step{step}",gens="primary",ce=True,union_gens=(step==90))
   save_trainable(f"stage1-step{step}",keep=(step==90))
   rs=kill_reasons(p,"stage1_final" if step==90 else "stage1")
   if rs:
    log({"phase":"KILL","reason":f"stage1 probe {step}","reasons":rs});print("KILL stage1",step,rs);sys.exit(0)
   if step==90:
    adv=(p["like_d_held_vs_final"]<=0.02 and p["like_d_anchor_vs_final"]<=0.02 and p["union_d_held_vs_final"]<=0.02 and p["union_d_anchor_vs_final"]<=0.02 and not p["new_looping"])
    log({"phase":"stage1_advance","advance":adv,"union_held_improvement":round(-p["union_d_held_vs_final"],4)})
    if not adv:
     log({"phase":"KILL","reason":"stage1 advance rule not met"});print("KILL advance");sys.exit(0)
   m.train()
# STAGE 2
merge_delta();m.eval()
code_prompts=["def fibonacci(n):"]+SECONDARY
rollouts={}
for pr in code_prompts:
 txt,lp,gids=gen(pr,mtok);rollouts[pr]={"gen":txt,"looping":lp,"ids":gids}
log({"phase":"stage2_rollouts_frozen","rollouts":rollouts})
# unlikelihood targets: 3rd+ occurrence positions in continuation
ul_seqs=[]
for pr in code_prompts:
 pids=mtok.encode(pr).ids;g=rollouts[pr]["ids"];full=pids+g
 counts={};targets=[]
 for i,tok_id in enumerate(g):
  counts[tok_id]=counts.get(tok_id,0)+1
  if counts[tok_id]>=3:targets.append((len(pids)+i,tok_id))
 ul_seqs.append((full,targets))
log({"phase":"unlikelihood_targets","counts":{pr:len(ul_seqs[i][1]) for i,pr in enumerate(code_prompts)}})
def unlikelihood_loss():
 maxlen=max(len(s) for s,_ in ul_seqs)
 ids=torch.zeros(len(ul_seqs),maxlen,dtype=torch.long)
 for i,(s,_) in enumerate(ul_seqs):ids[i,:len(s)]=torch.tensor(s)
 logits=logits_of(m(ids)).float()
 losses=[]
 for i,(_,targets) in enumerate(ul_seqs):
  for pos,tok_id in targets:
   p=torch.softmax(logits[i,pos-1],dim=-1)[tok_id]
   losses.append(torch.clamp(-torch.log(1-p.clamp(max=0.999999)),max=5.0))
 del ids
 if not losses:return None
 return torch.stack(losses).mean()
rng2=random.Random(20261221);corder=list(range(len(code_recs)));rng2.shuffle(corder);ci=0
rng3=random.Random(20261222);uorder=list(range(len(recs)));rng3.shuffle(uorder);ui=0
opt2=torch.optim.AdamW([{"params":[new_delta],"lr":5e-6,"weight_decay":0.0},{"params":experts,"lr":5e-6,"weight_decay":0.01}])
start2=RESUME_STEP if RESUME_STAGE=="stage2" else 0
# fast-forward data order on resume
ci=start2%len(corder);ui=(start2//2)%len(uorder)
m.train();step=start2
while step<60:
 step+=1;t=time.time()
 opt2.param_groups[0]["lr"]=5e-6;opt2.param_groups[1]["lr"]=cosine(step-1,60,5e-6,2e-6)
 delta_active[0]=True
 while True:
  if ci>=len(corder):rng2.shuffle(corder);ci=0
  crec=code_recs[corder[ci]];ci+=1
  out=train_batch(crec,utokw,mask_before_def=True)
  if out is not None:break
 closs,cntok,_,_=out
 total_loss=closs;parts={"code_ce":round(float(closs.detach()),4)}
 if step%2==0:  # union replay 25% of batches: 1 union per 2 code steps, weight 0.5 declared
  while True:
   if ui>=len(uorder):rng3.shuffle(uorder);ui=0
   urec=recs[uorder[ui]];ui+=1
   uout=train_batch(urec,utokw)
   if uout is not None and uout[2]>0:break
  total_loss=total_loss+0.5*uout[0];parts["union_replay_ce"]=round(float(uout[0].detach()),4)
 ul=unlikelihood_loss()
 if ul is not None:
  total_loss=total_loss+0.5*ul;parts["unlikelihood"]=round(float(ul.detach()),4)
 opt2.zero_grad();total_loss.backward();lv=float(total_loss.detach());del total_loss,closs
 gn=torch.nn.utils.clip_grad_norm_(experts+[new_delta],1.0);opt2.step()
 log({"phase":"train","stage":2,"step":step,"loss":round(lv,4),**parts,"grad_norm":round(float(gn),4),"lr_experts":opt2.param_groups[1]["lr"],"sec":round(time.time()-t,1)})
 gc.collect()
 if step%5==0:
  full=(step%10==0)
  p=probe("stage2",step,f"stage2_step{step}",gens="all",ce=full,union_gens=False)
  save_trainable(f"stage2-step{step}",keep=(step==60))
  rs=kill_reasons(p,"stage2")
  if rs:
   log({"phase":"KILL","reason":f"stage2 probe {step}","reasons":rs,"rollback":"stage1-step90 checkpoint retained"});print("KILL stage2",step,rs);sys.exit(0)
  m.train()
# FINAL GATE
pf=probe("final",60,"final_gate",gens="all",ce=True,union_gens=True)
rs=[]
for pr in PRIMARY:
 if pf["looping_by_prompt"][pr]:rs.append(f"final primary looping: {pr}")
 if pf["looping_union_by_prompt"][pr]:rs.append(f"final primary looping union encoding: {pr}")
sec_ok=sum(1 for pr in SECONDARY if not pf["looping_by_prompt"][pr])
if sec_ok<2:rs.append(f"secondary non-looping {sec_ok}/3 <2")
if pf["like_held_ce"]>5.8660 or pf["like_anchor_ce"]>5.5428:rs.append("final like dCE>+0.02")
if pf["union_held_ce"]>6.1568 or pf["union_anchor_ce"]>5.6150:rs.append("final union CE regression")
rs+=kill_reasons(pf,"final")
specials_ok=bool(torch.equal(m.wte.weight.detach()[200000:200005].cpu(),specials0))
existing_norm1=float(m.wte.weight.detach()[:NEW0].float().norm())
if not specials_ok:rs.append("specials changed")
log({"phase":"final_gate","pass":not rs,"reasons":rs,"secondary_nonlooping":sec_ok,"specials_exact":specials_ok,
     "existing_norm_delta":existing_norm1-existing_norm0,"union_held_improvement":round(-pf["union_d_held_vs_final"],4),
     "total_sec":round(time.time()-t0,1)})
if rs:print("KILL final",rs);sys.exit(0)
orig=load_file(str(union_trans));msd=m.state_dict();out_sd={}
for k,v in orig.items():
 mk=k[6:] if k.startswith("model.") else k
 out_sd[k]=msd[mk].detach().to(v.dtype) if mk in msd and msd[mk].shape==v.shape else v
assert sum(v.numel() for v in out_sd.values())==665048805
bound=W/"donors/quillan_mini_union273648_longeranneal_loopfix_bound.safetensors"
save_file(out_sd,str(bound),metadata={"build":"longeranneal_loopfix_a8aafa78_bound"})
log({"phase":"saved_bound","path":str(bound),"sha256":hashlib.sha256(bound.read_bytes()).hexdigest(),"params":665048805})
print("DONE PASS")
