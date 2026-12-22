#!/usr/bin/env python3
"""JD approved 7501b604 modular 4-donor bind. Knowledge -> Quillan Mini geometry.
Phi4 embed(a.1)+FFN, Llama attn, backbone norm-matched a.02; Falcon embed/head
separate a.05 each exact rows; BitNet/Falcon/Phi4/Llama council seat lora_A
direction seed a.02 norm-matched (B owner). Gate slice, kill dCE>+.10/loop,
then experts-only bind lr2e-6 10 steps seq256 CPU, probes 0/5/10."""
import dataclasses, gc, hashlib, json, math, pathlib, random, sys, time
ROOT=pathlib.Path.home()/"workspace/quillan-build"; W=pathlib.Path.home()/"workspace/quillan-v56-work"
sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"training")); sys.path.insert(0,str(ROOT))
import torch, torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from donor_projection_fixed import fit_alignment, donor_layer_index, unpack_bitnet
torch.manual_seed(1234); random.seed(1234); torch.set_num_threads(4)
CFG=W/"modular-4donor-training-bind-config-2026-12-19.json"
h=hashlib.sha256(CFG.read_bytes()).hexdigest()
assert h=="7501b6045e332a019f26e239ce5fc6eb71367a0338c681601b4fa8812f2d4a99",h
print("hash verified",h,flush=True)
OUT=W/"modular-4donor-bind.jsonl"; open(OUT,"w").close()
def log(r):
    with open(OUT,"a") as f:f.write(json.dumps(r)+"\n")
    print(json.dumps(r)[:400],flush=True)
DON={"phi4":(32,128),"llama":(16,64),"bitnet":(30,128),"falcon":(18,256)}
SEATS={"phi4":range(0,9),"llama":range(9,18),"bitnet":range(18,26),"falcon":range(26,34)}
def files(n):return sorted((W/"donors"/n).glob("*.safetensors"))
def get(n,key):
    for fp in files(n):
        with safe_open(str(fp),framework="pt") as f:
            if key in f.keys():
                t=f.get_tensor(key)
                if t.dtype==torch.uint8:
                    return unpack_bitnet(t,f.get_tensor(key+"_scale").float().item())
                return t
    raise KeyError((n,key))
def vocab(p):
    t=json.load(open(p));v=dict(t["model"]["vocab"])
    for a in t.get("added_tokens",[]):v[a["content"]]=a["id"]
    return v
def layer_weights(n,dl):
    pre=f"model.layers.{dl}."
    try:
        return {r:get(n,pre+k) for r,k in {"q":"self_attn.q_proj.weight","k":"self_attn.k_proj.weight","v":"self_attn.v_proj.weight","o":"self_attn.o_proj.weight","gate":"mlp.gate_proj.weight","up":"mlp.up_proj.weight","down":"mlp.down_proj.weight"}.items()}
    except KeyError:
        qkv=get(n,pre+"self_attn.qkv_proj.weight");gu=get(n,pre+"mlp.gate_up_proj.weight")
        D=qkv.shape[1];kvd=(qkv.shape[0]-D)//2;Fd=gu.shape[0]//2
        return {"q":qkv[:D],"k":qkv[D:D+kvd],"v":qkv[D+kvd:],"o":get(n,pre+"self_attn.o_proj.weight"),"gate":gu[:Fd],"up":gu[Fd:],"down":get(n,pre+"mlp.down_proj.weight")}
def norm_match(proj,owner):
    return proj*(owner.float().norm()/(proj.norm()+1e-8))
def blend(owner,proj,a):
    return ((1-a)*owner.float()+a*norm_match(proj.float(),owner)).to(owner.dtype)

t0=time.time()
import os
if os.environ.get("RESUME") and (W/"donors/quillan_mini_modular4donor.safetensors").exists():
    trans=W/"donors/quillan_mini_modular4donor.safetensors"; cos={}
    log({"phase":"resume_transplant","path":str(trans)})
else:
  pass
with safe_open(str(W/"mini_ckpt/model.safetensors"),framework="pt") as f:
    sd={k:f.get_tensor(k) for k in f.keys()}
assert sum(v.numel() for v in sd.values())==599064677
owner_wte=sd["model.wte.weight"].clone(); specials=owner_wte[200000:].clone()
mini_tok=vocab(W/"mini_ckpt/tokenizer.json"); reach={s:i for s,i in mini_tok.items() if i<200000}
maps={}; exact={}; cos={}
for n in DON:
    dv=vocab(W/"donors"/n/"tokenizer.json")
    pairs=sorted((i,dv[s]) for s,i in reach.items() if s in dv); exact[n]=pairs
    emb=get(n,"model.embed_tokens.weight")
    rng=random.Random(7); sample=rng.sample(pairs,16000); test=rng.sample(pairs,2000)
    X=emb[[d for _,d in sample]].float();Y=owner_wte[[q for q,_ in sample]].float()
    P,Q,md,mo=fit_alignment(X,Y,ridge_rel=1e-3);del X,Y
    proj=(emb[[d for _,d in test]].float()-md)@P+mo
    cos[n]=round(float(F.cosine_similarity(proj,owner_wte[[q for q,_ in test]].float(),dim=1).mean()),4)
    maps[n]=(P,Q,md,mo);del emb,proj;gc.collect()
    log({"phase":"align","donor":n,"exact_rows":len(pairs),"cos_holdout":cos[n],"sec":round(time.time()-t0,1)})

# embed deltas capped
def embed_delta(n,key):
    P,Q,md,mo=maps[n];mat=get(n,key);delta=torch.zeros(200005,896,dtype=torch.bfloat16)
    for s0 in range(0,len(exact[n]),8192):
        chunk=exact[n][s0:s0+8192];qis=[q for q,_ in chunk]
        pr=(mat[[d for _,d in chunk]].float()-md)@P+mo;own=owner_wte[qis].float();d=pr-own
        cap=0.35*own.norm(dim=1);dn=d.norm(dim=1)
        sc=torch.where(dn>cap,cap/(dn+1e-8),torch.ones_like(dn))
        delta[qis]=(d*sc.unsqueeze(1)).to(torch.bfloat16)
    del mat;gc.collect();return delta
wte=owner_wte.float()
for n,key,a in (("phi4","model.embed_tokens.weight",0.1),("falcon","model.embed_tokens.weight",0.05),("falcon","lm_head.weight",0.05)):
    d=embed_delta(n,key);wte=wte+a*d.float();del d;gc.collect()
    log({"phase":"embed_delta","donor":n,"key":key,"alpha":a,"sec":round(time.time()-t0,1)})
wte[200000:]=specials.float();sd["model.wte.weight"]=wte.to(torch.bfloat16);del wte

# seat direction basis per donor: top4 right singular vecs of alignment P (donor->oni map)
basis={}
for n,(P,Q,md,mo) in maps.items():
    U,S,Vt=torch.linalg.svd(P.float(),full_matrices=False)
    basis[n]=Vt[:4].t().contiguous()  # 896x4
    log({"phase":"seat_basis","donor":n,"singvals":[round(float(x),3) for x in S[:4]]})

# backbone + seats per layer
for i in range(24):
    # Llama attn
    P,Q,md,mo=maps["llama"];Wd=layer_weights("llama",donor_layer_index(i,24,16))
    q=P.t()@Wd["q"].float()@Q.t();o=P.t()@Wd["o"].float()@Q.t()
    kv=[]
    for r in ("k","v"):
        M=Wd[r].float()@Q.t()  # 512x896, head_dim64, 8 kv heads -> select 2
        heads=M.view(-1,64,896);sel=torch.topk(heads.norm(dim=(1,2)),2).indices.sort().values
        kv.append(heads[sel].reshape(128,896))
    c_attn=torch.cat([q,kv[0],kv[1]],0);del Wd,q,o,kv
    k=f"model.h.{i}.attn.c_attn.weight";sd[k]=blend(sd[k],c_attn,0.02);del c_attn
    # Phi4 FFN
    P,Q,md,mo=maps["phi4"];Wd=layer_weights("phi4",donor_layer_index(i,24,32))
    G=Wd["gate"].float()@Q.t();U=Wd["up"].float()@Q.t();Dn=P.t()@Wd["down"].float();del Wd
    score=G.norm(dim=1)+U.norm(dim=1)+Dn.norm(dim=0)
    sel=torch.topk(score,4864).indices.sort().values
    c_fc=torch.cat([G[sel],U[sel]],0);down=Dn[:,sel];del G,U,Dn,score
    k=f"model.h.{i}.moe.c_fc.weight";sd[k]=blend(sd[k],c_fc,0.02);del c_fc
    k=f"model.h.{i}.moe.c_proj.weight";sd[k]=blend(sd[k],down,0.02);del down
    # seats lora_A seed a.02 norm-matched, seat rotation via sign pattern
    for n,seats in SEATS.items():
        for s in seats:
            kk=f"model.h.{i}.moe.experts.{s}.lora_A";own=sd[kk]
            rot=basis[n]*torch.tensor([1 if (s>>j)&1==0 else -1 for j in range(4)],dtype=torch.float32)
            sd[kk]=blend(own,rot,0.02)
    gc.collect()
    if i%6==5:log({"phase":"layer","i":i,"sec":round(time.time()-t0,1)})
assert torch.equal(sd["model.wte.weight"][200000:],specials)
assert sum(v.numel() for v in sd.values())==599064677
trans=W/"donors/quillan_mini_modular4donor.safetensors"
save_file(sd,str(trans),metadata={"build":"modular4donor_7501b604","align_cos":json.dumps(cos)})
log({"phase":"saved_transplant","path":str(trans),"sha256":hashlib.sha256(trans.read_bytes()).hexdigest(),"sec":round(time.time()-t0,1)})
del sd,owner_wte,maps,basis;gc.collect()

# --- eval + bind ---
import colab_runner as R
from quillan_v5_4_oni import QuillanOniConfig,QuillanRoninOni
ckpt=W/"mini_ckpt";splits=json.loads((W/"donor-geometry-eval-records.json").read_text())
tok=Tokenizer.from_file(str(ckpt/"tokenizer.json"))
class Tok:
    def __call__(self,t,add_special_tokens=True):return {"input_ids":tok.encode(t).ids}
    def encode(self,t):return tok.encode(t).ids
    def decode(self,ids):return tok.decode(ids)
tokw=Tok();raw=json.loads((ckpt/"config.json").read_text())
for k,v in (("router_mode","dense_pull"),("num_experts",34),("body_carrier_mode",False),("use_mod",False),("use_mor",False),("max_seq_len",1024),("full_mode_every",1),("use_diverse_moe",False),("recirc_enabled",False),("recirculation",False),("use_evo_moe",False),("expert_rank_mode","uniform"),("use_ste_scaling",False),("use_handwritten_moe_gate",True),("handwritten_moe_gate_target",0.05),("use_handwritten_prism",False),("use_handwritten_oscillator",False),("use_handwritten_council_circuit",False)):raw[k]=v
fields={f.name for f in dataclasses.fields(QuillanOniConfig)}
cfg=QuillanOniConfig(**{k:v for k,v in raw.items() if k in fields})
torch.set_default_dtype(torch.bfloat16);m=QuillanRoninOni(cfg)
state={k[6:]:v for k,v in load_file(str(trans)).items() if k.startswith("model.")}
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
def gen():
    ids=tok.encode("The council decides").ids;out=list(ids)
    with torch.no_grad():
        for _ in range(16):
            o=m(torch.tensor([out[-512:]]));logits=o[0] if isinstance(o,tuple) else (o.logits if hasattr(o,"logits") else o)
            out.append(int(torch.argmax(logits[0,-1])))
    g=out[len(ids):];grams=[tuple(g[i:i+4]) for i in range(len(g)-3)]
    return tok.decode(g),any(grams.count(x)>=3 for x in set(grams))
def probe(step):
    m.eval();pulls.clear();t=time.time()
    held,ht,f1=eval_ce(splits["heldout"])
    pull_stats={}
    if pulls:
        P=torch.stack([p.reshape(-1,p.shape[-1]).mean(0) for p in pulls[-24:]])
        Pn=P/P.sum(-1,keepdim=True);H=-(Pn.clamp_min(1e-9).log()*Pn).sum(-1)
        pull_stats={"pull_entropy":round(float(H.mean()),4),"max_mean_pull":round(float(Pn.mean(0).max()),4)}
    anch,at,f2=eval_ce(splits["anchor"]);txt,loop=gen()
    r={"phase":"probe","step":step,"held_ce":round(held,4),"held_ppl":round(math.exp(min(held,20)),1),"anchor_ce":round(anch,4),
       "d_held_vs_slice_baseline":round(held-5.9394,4),"d_anchor_vs_slice_baseline":round(anch-5.5617,4),
       "finite":f1 and f2,"looping":loop,"gen":txt,"params_live":params,"sec":round(time.time()-t,1),**pull_stats}
    log(r);return r
log({"phase":"model_loaded","params_live":params,"missing":len(inc.missing_keys),"unexpected":len(inc.unexpected_keys)})
p0=probe(0)
if p0["looping"] or p0["d_held_vs_slice_baseline"]>0.10 or p0["d_anchor_vs_slice_baseline"]>0.10 or not p0["finite"]:
    log({"phase":"KILL","reason":"pre-bind gate fail","probe":p0});print("KILL pre-bind");sys.exit(0)
# experts-only bind
trainable=[]
for name,p in m.named_parameters():
    p.requires_grad_("experts." in name and ("lora_A" in name or "lora_B" in name))
    if p.requires_grad:trainable.append(p)
log({"phase":"bind_start","trainable":sum(p.numel() for p in trainable),"lr":2e-6,"steps":10,"seq":256})
opt=torch.optim.AdamW(trainable,lr=2e-6,weight_decay=0.01)
recs=[]
with open(W/"dataset-merge/sft_clean.jsonl") as f:
    for line in f:
        r=json.loads(line);r["_text"]="\n".join(str(r.get(k,"")) for k in ("system","user","think","answer") if r.get(k));recs.append(r)
        if len(recs)>=400:break
        if len(str(r.get("answer","")))<20:recs.pop()
rng=random.Random(42);m.train()
for step in range(1,11):
    t=time.time();rec=[recs[rng.randrange(len(recs))]]
    ids,labels=R.make_batch(rec,tokw,256,"cpu",rng)
    out=m(ids);logits=out[0] if isinstance(out,tuple) else (out.logits if hasattr(out,"logits") else out)
    loss=F.cross_entropy(logits[0,:-1].float(),labels[0,1:],ignore_index=-100)
    opt.zero_grad();loss.backward()
    gn=torch.nn.utils.clip_grad_norm_(trainable,1.0);opt.step()
    log({"phase":"train","step":step,"loss":round(float(loss),4),"grad_norm":round(float(gn),4),"sec":round(time.time()-t,1)})
    del logits,out,loss;gc.collect()
    if step in (5,10):
        p=probe(step)
        if p["looping"] or p["d_held_vs_slice_baseline"]>0.10 or p["d_anchor_vs_slice_baseline"]>0.10:
            log({"phase":"KILL","reason":f"bind step{step} gate fail"});print("KILL bind");sys.exit(0)
        m.train()
orig=load_file(str(trans));msd=m.state_dict()
out_sd={}
for k,v in orig.items():
    mk=k[6:] if k.startswith("model.") else k
    out_sd[k]=msd[mk].detach().to(v.dtype) if mk in msd and msd[mk].shape==v.shape else v
assert sum(v.numel() for v in out_sd.values())==599064677,sum(v.numel() for v in out_sd.values())
bound=W/"donors/quillan_mini_modular4donor_bound10.safetensors"
save_file(out_sd,str(bound),metadata={"build":"modular4donor_7501b604_bound10_experts_lr2e6"})
log({"phase":"saved_bound","path":str(bound),"sha256":hashlib.sha256(bound.read_bytes()).hexdigest(),"total_sec":round(time.time()-t0,1)})
print("DONE")
