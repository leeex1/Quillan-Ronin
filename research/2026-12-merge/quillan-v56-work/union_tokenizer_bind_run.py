#!/usr/bin/env python3
"""JD approved union bind 74a59c4a. Union tokenizer 273648, params 665048805.
Start from approved 7501b604 modular transplant artifact (same recipe weights),
resize embed, init new rows donor-projected, gate slice, experts+new-row bind."""
import dataclasses,gc,hashlib,json,math,pathlib,random,sys,time
ROOT=pathlib.Path.home()/"workspace/quillan-build";W=pathlib.Path.home()/"workspace/quillan-v56-work"
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"training"));sys.path.insert(0,str(ROOT))
import torch,torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from tokenizers import Tokenizer
from donor_projection_fixed import fit_alignment,unpack_bitnet
torch.manual_seed(1234);random.seed(1234);torch.set_num_threads(4)
CFG=W/"union-tokenizer-modular-bind-config-2026-12-19.json"
h=hashlib.sha256(CFG.read_bytes()).hexdigest()
assert h=="74a59c4aa441afe5d55fffc657584bf422bc9a8a7d8367a78de839f8a9c9cbfb",h
print("hash verified",h,flush=True)
OUT=W/"union-tokenizer-bind.jsonl";open(OUT,"w").close()
def log(r):
 with open(OUT,"a") as f:f.write(json.dumps(r)+"\n")
 print(json.dumps(r)[:500],flush=True)
t0=time.time();DONORS=["phi4","llama","bitnet","falcon"]
def tokjson(p):return json.load(open(p))
def vocab_of(t):
 v=dict(t["model"]["vocab"])
 for a in t.get("added_tokens",[]):v[a["content"]]=a["id"]
 return v
mini_t=tokjson(W/"mini_ckpt/tokenizer.json");mini_v=vocab_of(mini_t)
# model specials 200000-200004 may not all be in tokenizer vocab; preserve IDs
union=dict(mini_v)  # ids 0..200028 (200019 vocab + added to 200028, gaps are model specials)
donor_v={n:vocab_of(tokjson(W/f"donors/{n}/tokenizer.json")) for n in DONORS}
new_tokens=[]
for n in DONORS:
 for s,i in sorted(donor_v[n].items(),key=lambda kv:kv[1]):
  if s not in union:
   union[s]=len(union) if False else None;new_tokens.append((n,i,s))
# assign IDs 200029.. in donor-priority/donor-id order (new_tokens already that order)
for idx,(n,i,s) in enumerate(new_tokens):union[s]=200029+idx
assert len(union)==273648,len(union)
assert max(union.values())==273647
maps={n:{str(i):union[s] for s,i in donor_v[n].items()} for n in DONORS}
coverage={n:{"donor_vocab":len(donor_v[n]),"mapped":len(maps[n]),"coverage":1.0} for n in DONORS}
assert all(len(maps[n])==len(donor_v[n]) for n in DONORS)
# merges union: mini first, then llama, bitnet, falcon donor rank, dedup pairs
def merges_of(t):
 out=[]
 for m in t["model"].get("merges",[]):
  if isinstance(m,(list,tuple)):out.append((m[0],m[1]))
  else:
   p=m.split(" ")
   if len(p)==2:out.append((p[0],p[1]))
 return out
seen=set();merges=[]
for t in [mini_t]+[tokjson(W/f"donors/{n}/tokenizer.json") for n in ("llama","bitnet","falcon")]:
 for a,b in merges_of(t):
  if (a,b) not in seen and a in union and b in union and (a+b) in union:
   seen.add((a,b));merges.append([a,b])
# build union tokenizer.json from mini template
ut=json.loads(json.dumps(mini_t))
ut["model"]["vocab"]={s:i for s,i in union.items() if i<200029 and s in mini_t["model"]["vocab"]}  # placeholder replaced below
# BPE vocab must contain all non-added tokens; added/special handled separately.
# Put every union token not in mini added_tokens into model vocab.
added_contents={a["content"] for a in mini_t.get("added_tokens",[])}
ut["model"]["vocab"]={s:i for s,i in union.items() if s not in added_contents}
ut["model"]["merges"]=merges
# added tokens: mini added preserved; donor added/special tokens not in mini become added with union IDs
added=list(mini_t.get("added_tokens",[]));added_set={a["content"] for a in added}
merge_tokens={x for pair in merges for x in pair}
for n in DONORS:
 for a in tokjson(W/f"donors/{n}/tokenizer.json").get("added_tokens",[]):
  if a["content"] not in added_set:
   na=dict(a);na["id"]=union[a["content"]];added.append(na);added_set.add(a["content"])
   # keep in BPE vocab if merges reference it (byte chars like Ċ); else added-only
   if a["content"] not in merge_tokens:
    ut["model"]["vocab"].pop(a["content"],None)
ut["added_tokens"]=sorted(added,key=lambda a:a["id"])
tok_path=W/"union-tokenizer.json";tok_path.write_text(json.dumps(ut,ensure_ascii=False))
maps_path=W/"union-tokenizer-id-maps.json";maps_path.write_text(json.dumps({"union_vocab":273648,"coverage":coverage,"donor_to_quillan":maps}))
log({"phase":"stage0_tokenizer","union_vocab":len(union),"new_tokens":len(new_tokens),"merges_union":len(merges),"coverage":coverage,"sec":round(time.time()-t0,1)})
tok=Tokenizer.from_file(str(tok_path))
# roundtrip: texts + donor-only samples
samples=["The council decides","The capital of France is Paris.","def fibonacci(n):\n    return n","Hello world! 12345"]
rt=[]
for s in samples:
 ids=tok.encode(s).ids;dec=tok.decode(ids);rt.append({"text":s[:30],"ids":ids[:20],"roundtrip":dec.strip()==s.strip() or s.strip() in dec})
donor_only=[s for n,i,s in new_tokens[::9973]][:12]
for s in donor_only:
 ids=tok.encode(s).ids;rt.append({"donor_only":s[:30],"ids":ids,"decode_eq":tok.decode(ids)==s})
log({"phase":"roundtrip","samples":rt})
assert all(r.get("roundtrip",r.get("decode_eq",False)) for r in rt),rt
# --- stage1 resize transplant ---
def files(n):return sorted((W/"donors"/n).glob("*.safetensors"))
def get(n,key):
 for fp in files(n):
  with safe_open(str(fp),framework="pt") as f:
   if key in f.keys():
    t=f.get_tensor(key)
    if t.dtype==torch.uint8:return unpack_bitnet(t,f.get_tensor(key+"_scale").float().item())
    return t
 raise KeyError((n,key))
trans=W/"donors/quillan_mini_modular4donor.safetensors"
sd=load_file(str(trans));assert sum(v.numel() for v in sd.values())==599064677
wte_old=sd["model.wte.weight"];specials=wte_old[200000:200005].clone()
median_norm=float(wte_old[:200000].float().norm(dim=1).median())
log({"phase":"transplant_loaded","sha256":hashlib.sha256(trans.read_bytes()).hexdigest(),"median_row_norm":round(median_norm,4)})
# alignment per donor on exact rows (<200000)
align={};cos={}
reach={s:i for s,i in mini_v.items() if i<200000}
for n in DONORS:
 pairs=sorted((i,donor_v[n][s]) for s,i in reach.items() if s in donor_v[n])
 emb=get(n,"model.embed_tokens.weight")
 rng=random.Random(7);sample=rng.sample(pairs,16000);test=rng.sample(pairs,2000)
 X=emb[[d for _,d in sample]].float();Y=wte_old[[q for q,_ in sample]].float()
 P,Q,md,mo=fit_alignment(X,Y,ridge_rel=1e-3);del X,Y
 proj=(emb[[d for _,d in test]].float()-md)@P+mo
 cos[n]=round(float(F.cosine_similarity(proj,wte_old[[q for q,_ in test]].float(),dim=1).mean()),4)
 align[n]=(P,md,mo);del emb,proj;gc.collect()
 log({"phase":"align","donor":n,"exact":len(pairs),"cos":cos[n],"sec":round(time.time()-t0,1)})
# token -> donor ids
owners={}
for n in DONORS:
 for s,i in donor_v[n].items():owners.setdefault(s,[]).append((n,i))
new_wte=torch.zeros(273648,896,dtype=torch.bfloat16);new_wte[:200005]=wte_old
# init rows 200005..273647 grouped by primary donor for efficiency
inv={i:s for s,i in union.items()}
rows_by_primary={n:[] for n in DONORS}
for qid in range(200005,273648):
 s=inv.get(qid)
 if s is None:continue
 own=owners.get(s,[])
 if own:rows_by_primary[own[0][0]].append(qid)
missing=[qid for qid in range(200005,273648) if inv.get(qid) is None or not owners.get(inv[qid])]
log({"phase":"new_rows","by_primary":{n:len(v) for n,v in rows_by_primary.items()},"missing_owner_rows":missing[:20],"missing_count":len(missing)})
def project(n,mat,donor_ids):
 P,md,mo=align[n];return (mat[donor_ids].float()-md)@P+mo
for n in DONORS:
 qids=rows_by_primary[n]
 if not qids:continue
 emb=get(n,"model.embed_tokens.weight")
 head=get(n,"lm_head.weight") if n=="falcon" else None
 for s0 in range(0,len(qids),4096):
  chunk=qids[s0:s0+4096]
  dids=[owners[inv[q]][0][1] for q in chunk]
  row=project(n,emb,dids)
  # falcon head separate capped delta alpha .05
  if head is not None:
   hp=project(n,head,dids);d=hp-row;cap=0.35*median_norm
   dn=d.norm(dim=1);sc=torch.where(dn>cap,cap/(dn+1e-8),torch.ones_like(dn))
   row=row+0.05*d*sc.unsqueeze(1);del hp,d
  # other donors capped alpha .05 deltas
  for q_idx,q in enumerate(chunk):
   for on,oi in owners[inv[q]][1:]:
    pass  # handled below batched per other donor would reload; do simple loop with cached embeds dict
  # norm-match median
  rn=row.norm(dim=1,keepdim=True);row=row*(median_norm/(rn+1e-8))
  new_wte[chunk]=row.to(torch.bfloat16);del row
 del emb,head;gc.collect()
 log({"phase":"init_rows","primary":n,"rows":len(qids),"sec":round(time.time()-t0,1)})
# other-donor deltas: reload each donor embed once, apply to rows it co-owns (not primary)
for on in DONORS:
 targets=[]
 for qid in range(200005,273648):
  s=inv.get(qid)
  if not s:continue
  own=owners.get(s,[])
  for idx,(n,i) in enumerate(own):
   if n==on and idx>0:targets.append((qid,i))
 if not targets:continue
 emb=get(on,"model.embed_tokens.weight")
 for s0 in range(0,len(targets),4096):
  chunk=targets[s0:s0+4096];qids=[q for q,_ in chunk]
  pr=project(on,emb,[i for _,i in chunk]);cur=new_wte[qids].float();d=pr-cur
  cap=0.35*median_norm;dn=d.norm(dim=1);sc=torch.where(dn>cap,cap/(dn+1e-8),torch.ones_like(dn))
  upd=cur+0.05*d*sc.unsqueeze(1)
  rn=upd.norm(dim=1,keepdim=True);upd=upd*(median_norm/(rn+1e-8))
  new_wte[qids]=upd.to(torch.bfloat16);del pr,cur,d,upd
 del emb;gc.collect();log({"phase":"other_donor_delta","donor":on,"rows":len(targets),"sec":round(time.time()-t0,1)})
# missing rows (model specials gaps etc): init median-norm random? declare; use mean row
if missing:
 mean_row=wte_old[:200000].float().mean(0);mean_row=mean_row*(median_norm/(mean_row.norm()+1e-8))
 for q in missing:new_wte[q]=mean_row.to(torch.bfloat16)
new_wte[200000:200005]=specials
sd["model.wte.weight"]=new_wte
total=sum(v.numel() for v in sd.values())
log({"phase":"resized","params":total,"limit":700000000,"pass":total==665048805})
assert total==665048805 and total<=700000000
union_trans=W/"donors/quillan_mini_union273648_modular4donor.safetensors"
save_file(sd,str(union_trans),metadata={"build":"union74a59c4a_transplant"})
log({"phase":"saved_union_transplant","path":str(union_trans),"sha256":hashlib.sha256(union_trans.read_bytes()).hexdigest(),"sec":round(time.time()-t0,1)})
del sd,new_wte;gc.collect()
# --- stage2/3 eval + bind ---
import colab_runner as R
import quillan_v5_4_oni as QV
QV.VOCAB_SIZE=273648  # runner-only: JD union geometry; originals untouched
from quillan_v5_4_oni import QuillanOniConfig,QuillanRoninOni
log({"phase":"vocab_unfreeze_runner_only","vocab_size":273648})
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
state={k[6:]:v for k,v in load_file(str(union_trans)).items() if k.startswith("model.")}
inc=m.load_state_dict(state,strict=False,assign=True);del state;gc.collect()
m.lm_head.weight=m.wte.weight
from quillan_handwritten_gate import apply_handwritten_moe_gate
apply_handwritten_moe_gate(m.h,target=0.05)
params=sum(p.numel() for p in m.parameters())
pulls=[];hooks=[]
for blk in m.h:
 hooks.append(blk.moe.register_forward_hook(lambda mod,inp,out:pulls.append(out[1].detach().float()) if isinstance(out,tuple) and len(out)>1 else None))
def eval_ce(recs,n=2,seq=512):
 total=0.;ntok=0;fin=True
 with torch.no_grad():
  for i in range(min(len(recs),n)):
   ids,labels=R.make_batch(recs[i:i+1],tokw,seq,"cpu",random.Random(0))
   out=m(ids);logits=out[0] if isinstance(out,tuple) else (out.logits if hasattr(out,"logits") else out)
   fin=fin and bool(torch.isfinite(logits).all())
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
   out.append(int(torch.argmax(logits[0,-1])))
 g=out[len(ids):];grams=[tuple(g[i:i+4]) for i in range(len(g)-3)]
 return tok.decode(g),any(grams.count(x)>=3 for x in set(grams)),g
def probe(step):
 m.eval();pulls.clear();t=time.time()
 held,ht,f1=eval_ce(splits["heldout"])
 ps={}
 if pulls:
  P=torch.stack([p.reshape(-1,p.shape[-1]).mean(0) for p in pulls[-24:]])
  Pn=P/P.sum(-1,keepdim=True);H=-(Pn.clamp_min(1e-9).log()*Pn).sum(-1)
  ps={"pull_entropy":round(float(H.mean()),4),"max_mean_pull":round(float(Pn.mean(0).max()),4)}
 anch,at,f2=eval_ce(splits["anchor"])
 gens={};loop=False
 for pr in ["The council decides","The capital of France is","def fibonacci(n):"]:
  txt,lp,gids=gen(pr);gens[pr]={"gen":txt,"looping":lp,"ids":gids};loop=loop or lp
 r={"phase":"probe","step":step,"held_ce":round(held,4),"held_ppl":round(math.exp(min(held,20)),1),"anchor_ce":round(anch,4),
    "d_held":round(held-5.9394,4),"d_anchor":round(anch-5.5617,4),"finite":f1 and f2,"looping":loop,
    "gens":gens,"params_live":params,"sec":round(time.time()-t,1),**ps}
 log(r);return r
log({"phase":"model_loaded","params_live":params,"missing":len(inc.missing_keys),"unexpected":len(inc.unexpected_keys)})
def kill_check(p):
 return p["looping"] or p["d_held"]>0.10 or p["d_anchor"]>0.10 or not p["finite"] or p.get("max_mean_pull",0)>0.25
p0=probe(0)
if kill_check(p0):
 log({"phase":"KILL","reason":"pre-bind gate","probe":p0});print("KILL");sys.exit(0)
# experts + new-row bind
experts=[];wte_p=None
for name,p in m.named_parameters():
 if "experts." in name and ("lora_A" in name or "lora_B" in name):
  p.requires_grad_(True);experts.append(p)
 elif name=="wte.weight":
  p.requires_grad_(True);wte_p=p
 else:p.requires_grad_(False)
# grad mask old rows
wte_p.register_hook(lambda g: torch.cat([torch.zeros(200005,896,dtype=g.dtype),g[200005:]],0))
log({"phase":"bind_start","expert_trainable":sum(p.numel() for p in experts),"new_rows":273648-200005,"lr":2e-6,"steps":10,"seq":256})
opt=torch.optim.AdamW(experts+[wte_p],lr=2e-6,weight_decay=0.01)
recs=[]
with open(W/"dataset-merge/sft_clean.jsonl") as f:
 for line in f:
  r=json.loads(line)
  if len(str(r.get("answer","")))<20:continue
  r["_text"]="\n".join(str(r.get(k,"")) for k in ("system","user","think","answer") if r.get(k));recs.append(r)
  if len(recs)>=400:break
rng=random.Random(42);m.train()
for step in range(1,11):
 t=time.time();rec=[recs[rng.randrange(len(recs))]]
 ids,labels=R.make_batch(rec,tokw,256,"cpu",rng)
 out=m(ids);logits=out[0] if isinstance(out,tuple) else (out.logits if hasattr(out,"logits") else out)
 loss=F.cross_entropy(logits[0,:-1].float(),labels[0,1:],ignore_index=-100)
 opt.zero_grad();loss.backward()
 gn=torch.nn.utils.clip_grad_norm_(experts+[wte_p],1.0);opt.step()
 log({"phase":"train","step":step,"loss":round(float(loss),4),"grad_norm":round(float(gn),4),"sec":round(time.time()-t,1)})
 del logits,out,loss;gc.collect()
 if step in (5,10):
  p=probe(step)
  if kill_check(p):
   log({"phase":"KILL","reason":f"bind step{step}"});print("KILL bind");sys.exit(0)
  m.train()
orig=load_file(str(union_trans));msd=m.state_dict();out_sd={}
for k,v in orig.items():
 mk=k[6:] if k.startswith("model.") else k
 out_sd[k]=msd[mk].detach().to(v.dtype) if mk in msd and msd[mk].shape==v.shape else v
assert sum(v.numel() for v in out_sd.values())==665048805
bound=W/"donors/quillan_mini_union273648_bound10.safetensors"
save_file(out_sd,str(bound),metadata={"build":"union74a59c4a_bound10_experts_newrows_lr2e6"})
log({"phase":"saved_bound","path":str(bound),"sha256":hashlib.sha256(bound.read_bytes()).hexdigest(),"params":665048805,"total_sec":round(time.time()-t0,1)})
print("DONE")
