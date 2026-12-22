#!/usr/bin/env python3
"""Falcon knowledge -> Quillan Mini geometry (JD correction Dec19 18:54).
Donor shape NOT adopted. Falcon embed and lm_head are orthogonal
(cos~0.005): never averaged. Each is alignment-projected separately
into Mini wte space (896), delta norm-capped 0.35x owner row, alpha
gated on frozen slice. Tied head stays tied (no added params)."""
import dataclasses, gc, json, math, os, pathlib, random, sys, time
ROOT=pathlib.Path.home()/"workspace/quillan-build"; WORK=pathlib.Path.home()/"workspace/quillan-v56-work"
sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"training")); sys.path.insert(0,str(ROOT))
import torch, torch.nn.functional as F
import colab_runner as R
from quillan_v5_4_oni import QuillanOniConfig, QuillanRoninOni
from donor_projection_fixed import fit_alignment
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer
torch.manual_seed(1234); random.seed(1234); torch.set_num_threads(2)
ckpt=WORK/"mini_ckpt"
splits=json.loads((WORK/"donor-geometry-eval-records.json").read_text())
tok=Tokenizer.from_file(str(ckpt/"tokenizer.json"))
class Tok:
    def __call__(self,t,add_special_tokens=True): return {"input_ids":tok.encode(t).ids}
    def encode(self,t): return tok.encode(t).ids
    def decode(self,ids): return tok.decode(ids)
tokw=Tok()
raw=json.loads((ckpt/"config.json").read_text())
for k,v in (("router_mode","dense_pull"),("num_experts",34),("body_carrier_mode",False),
 ("use_mod",False),("use_mor",False),("max_seq_len",1024),("full_mode_every",1),
 ("use_diverse_moe",False),("recirc_enabled",False),("recirculation",False),("use_evo_moe",False),
 ("expert_rank_mode","uniform"),("use_ste_scaling",False),("use_handwritten_moe_gate",False),
 ("use_handwritten_prism",False),("use_handwritten_oscillator",False),
 ("use_handwritten_council_circuit",False)): raw[k]=v
fields={f.name for f in dataclasses.fields(QuillanOniConfig)}
cfg=QuillanOniConfig(**{k:v for k,v in raw.items() if k in fields})
torch.set_default_dtype(torch.bfloat16); m=QuillanRoninOni(cfg)
owner=load_file(str(ckpt/"model.safetensors"))
state={k[6:]:v.clone() for k,v in owner.items() if k.startswith("model.")}
inc=m.load_state_dict(state,strict=False,assign=True); del state; gc.collect()
m.lm_head.weight=m.wte.weight; m.eval()
for p in m.parameters(): p.requires_grad_(False)
params=sum(p.numel() for p in m.parameters())
print("params",params,"missing",len(inc.missing_keys),"unexpected",len(inc.unexpected_keys),flush=True)
owner_wte=owner["model.wte.weight"].clone(); del owner; gc.collect()

# --- Falcon mapping ---
qv=tok.get_vocab(); dt=Tokenizer.from_file(str(WORK/"donors/falcon/tokenizer.json")); dv=dt.get_vocab()
exact=[(qi,dv[t]) for t,qi in qv.items() if qi<200000 and t in dv]
unmatched=[qi for t,qi in qv.items() if qi<200000 and t not in dv]
print("exact",len(exact),"unmatched",len(unmatched),flush=True)
t0=time.time(); sub_ids=[]
for s0 in range(0,len(unmatched),4096):
    batch=unmatched[s0:s0+4096]
    sub_ids += [e.ids for e in dt.encode_batch([tok.decode([qi]) or " " for qi in batch])]
print("subword encoded",round(time.time()-t0,1),"empty",sum(1 for e in sub_ids if not e),flush=True)
del dt,qv,dv; gc.collect()

def build_delta(key):
    """Project Falcon matrix rows into Mini wte space; return capped bf16 delta + stats."""
    path=WORK/"donors/falcon/model.safetensors"; fd=os.open(str(path),os.O_RDONLY)
    with safe_open(str(path),framework="pt") as f:
        mat=f.get_tensor(key)  # bf16 131072x2048
    os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)
    rng=random.Random(7); sample=rng.sample(exact,24000)
    X=mat[[d for _,d in sample]].float(); Y=owner_wte[[q for q,_ in sample]].float()
    P,Q,md,mo=fit_alignment(X,Y,ridge_rel=1e-3); del X,Y,Q; gc.collect()
    # alignment quality on sample-excluded exact rows
    test=[p for p in exact[::37]][:2000]
    proj=(mat[[d for _,d in test]].float()-md)@P+mo; tgt=owner_wte[[q for q,_ in test]].float()
    cos=float(F.cosine_similarity(proj,tgt,dim=1).mean()); del proj,tgt
    delta=torch.zeros(200005,896,dtype=torch.bfloat16)
    def put(qis,rows_donor):
        pr=(rows_donor.float()-md)@P+mo
        own=owner_wte[qis].float(); d=pr-own
        cap=0.35*own.norm(dim=1); dn=d.norm(dim=1)
        scale=torch.where(dn>cap,cap/(dn+1e-8),torch.ones_like(dn))
        delta[qis]=(d*scale.unsqueeze(1)).to(torch.bfloat16)
    for s0 in range(0,len(exact),8192):
        chunk=exact[s0:s0+8192]; put([q for q,_ in chunk],mat[[d for _,d in chunk]])
    for s0 in range(0,len(unmatched),4096):
        qis=unmatched[s0:s0+4096]; encs=sub_ids[s0:s0+4096]
        flat=[i for e in encs for i in e]; seg=[j for j,e in enumerate(encs) for _ in e]
        acc=torch.zeros(len(qis),2048,dtype=torch.float32)
        if flat: acc.index_add_(0,torch.tensor(seg),mat[flat].float())
        cnt=torch.tensor([max(len(e),1) for e in encs],dtype=torch.float32).unsqueeze(1)
        put(qis,acc/cnt)
    dn=delta[:200000].float().norm(dim=1); on=owner_wte[:200000].float().norm(dim=1)
    stats={"align_cos_holdout":round(cos,4),"delta_norm_median":round(float(dn.median()),4),
           "owner_norm_median":round(float(on.median()),4),
           "delta_rel_median":round(float((dn/on).median()),4)}
    del mat,P; gc.collect()
    print(key,stats,flush=True)
    return delta,stats

delta_e,stats_e=build_delta("model.embed_tokens.weight")
delta_h,stats_h=build_delta("lm_head.weight")

def eval_ce(recs,n=2,seq=512):
    total=0.0;ntok=0;fin=True
    with torch.no_grad():
        for i in range(min(len(recs),n)):
            ids,labels=R.make_batch(recs[i:i+1],tokw,seq,"cpu",random.Random(0))
            out=m(ids); logits=out[0] if isinstance(out,tuple) else (out.logits if hasattr(out,"logits") else out)
            fin=fin and bool(torch.isfinite(logits).all())
            lp=logits[0,:-1]; lab=labels[0,1:]
            for s in range(0,lp.shape[0],64):
                cl=lab[s:s+64]; mask=cl!=-100
                if mask.any():
                    total+=float(F.cross_entropy(lp[s:s+64].float()[mask],cl[mask],reduction="sum")); ntok+=int(mask.sum())
            del logits,out; gc.collect()
    return total/ntok,ntok,fin
def gen():
    ids=tok.encode("The council decides").ids; out=list(ids)
    with torch.no_grad():
        for _ in range(16):
            o=m(torch.tensor([out[-512:]])); logits=o[0] if isinstance(o,tuple) else (o.logits if hasattr(o,"logits") else o)
            out.append(int(torch.argmax(logits[0,-1])))
    g=out[len(ids):]; grams=[tuple(g[i:i+4]) for i in range(len(g)-3)]
    return tok.decode(g),any(grams.count(x)>=3 for x in set(grams))
def set_wte(ae,ah):
    with torch.no_grad():
        for s0 in range(0,200005,16384):
            sl=slice(s0,min(s0+16384,200005))
            m.wte.weight[sl].copy_((owner_wte[sl].float()+ae*delta_e[sl].float()+ah*delta_h[sl].float()).to(torch.bfloat16))
ARMS=[("baseline_owner",0.0,0.0),("falcon_embed_a0.1",0.1,0.0),("falcon_embed_a0.25",0.25,0.0),
      ("falcon_head_a0.1",0.0,0.1),("falcon_embed_head_a0.05",0.05,0.05),("falcon_embed_head_a0.1",0.1,0.1)]
outp=WORK/"falcon-mini-geometry.jsonl"
for name,ae,ah in ARMS:
    t0=time.time(); set_wte(ae,ah)
    held,ht,f1=eval_ce(splits["heldout"]); anch,at,f2=eval_ce(splits["anchor"]); txt,loop=gen()
    r={"arm":name,"embed_alpha":ae,"head_alpha":ah,"held_ce":round(held,4),"held_ppl":round(math.exp(min(held,20)),1),
       "anchor_ce":round(anch,4),"held_tok":ht,"anchor_tok":at,"finite":f1 and f2,"looping":loop,"gen":txt,
       "seq":512,"nrec":2,"params":params,"sec":round(time.time()-t0,1),
       "embed_stats":stats_e,"head_stats":stats_h,"exact_rows":len(exact),"unmatched_rows":len(unmatched)}
    with open(outp,"a") as fh: fh.write(json.dumps(r)+"\n")
    print(json.dumps({k:r[k] for k in ("arm","held_ce","anchor_ce","looping","sec")}),txt[:70],flush=True)
print("DONE")
