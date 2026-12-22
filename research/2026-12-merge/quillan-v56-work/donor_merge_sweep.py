#!/usr/bin/env python3
"""Alpha sweep on donor substrate. CPU seq512, heldout8/anchor8 frozen split,
pure CE. Backbone sweep embed_a=0.04, then embed sweep at chosen backbone."""
import dataclasses, gc, json, math, pathlib, random, sys, time
ROOT=pathlib.Path.home()/"workspace/quillan-build"; WORK=pathlib.Path.home()/"workspace/quillan-v56-work"
sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"training"))
import torch, torch.nn.functional as F
import colab_runner as R
from quillan_v5_4_oni import QuillanOniConfig, QuillanRoninOni
from safetensors.torch import load_file
from tokenizers import Tokenizer
torch.manual_seed(1234); random.seed(1234); torch.set_num_threads(2)
ckpt=WORK/"mini_ckpt"
cfgd=R.default_config("mini","gradient","L4")
records,_=R.load_records(WORK/"samurai_clean_reasoning_v2.jsonl")
splits=R.split_records(records,cfgd); del records; splits.pop("train",None)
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
 ("expert_rank_mode","uniform")): raw[k]=v
fields={f.name for f in dataclasses.fields(QuillanOniConfig)}
cfg=QuillanOniConfig(**{k:v for k,v in raw.items() if k in fields})
torch.set_default_dtype(torch.bfloat16); m=QuillanRoninOni(cfg)
owner=load_file(str(ckpt/"model.safetensors"))
donor=load_file(str(WORK/"donors/quillan_mini_donor_substrate_a1.safetensors"))
state={k[6:]:v.clone() for k,v in owner.items() if k.startswith("model.")}
inc=m.load_state_dict(state,strict=False,assign=True); del state; gc.collect()
m.lm_head.weight=m.wte.weight; m.eval()
for p in m.parameters(): p.requires_grad_(False)
print("missing",len(inc.missing_keys),"unexpected",len(inc.unexpected_keys),flush=True)
# writable keys in model namespace
WK=["wte.weight"]
for i in range(24):
    p=f"h.{i}."
    WK += [p+"attn.c_attn.weight",p+"attn.c_attn.bias",p+"attn.c_proj.weight",p+"attn.c_proj.bias",
           p+"moe.c_fc.weight",p+"moe.c_fc.bias",p+"moe.c_proj.weight",p+"moe.c_proj.bias",
           p+"ln_1.weight",p+"ln_2.weight"]
params=dict(m.named_parameters()); bufs=dict(m.named_buffers())
def tensor(k): return params.get(k,bufs.get(k))
missing_wk=[k for k in WK if tensor(k) is None]
print("writable missing in model",missing_wk,flush=True)
WK=[k for k in WK if tensor(k) is not None]
own={k:owner["model."+k] for k in WK}
don={k:donor["model."+k] for k in WK}
owner={k:v for k,v in owner.items() if k[6:] in WK}; donor={k:v for k,v in donor.items() if k[6:] in WK}; gc.collect()
def set_alpha(backbone_a,embed_a):
    with torch.no_grad():
        for k in WK:
            a=embed_a if k=="wte.weight" else backbone_a
            t=tensor(k)
            tf=t.reshape(-1); of=own[k].reshape(-1); df=don[k].reshape(-1)
            for s0 in range(0,tf.numel(),2000000):
                sl=slice(s0,s0+2000000)
                tf[sl].copy_(((1-a)*of[sl].float()+a*df[sl].float()).to(t.dtype))
def eval_ce(recs,n=2,seq=512,batch=1):
    total=0.0; ntok=0; finite=True
    with torch.no_grad():
        for i in range(0,min(len(recs),n),batch):
            ids,labels=R.make_batch(recs[i:i+batch],tokw,seq,"cpu",random.Random(0))
            with torch.autocast("cpu",dtype=torch.bfloat16): out=m(ids)
            logits=out[0] if isinstance(out,tuple) else (out.logits if hasattr(out,"logits") else out)
            finite=finite and bool(torch.isfinite(logits).all())
            loss=F.cross_entropy(logits[:,:-1].float().reshape(-1,logits.size(-1)),labels[:,1:].reshape(-1),ignore_index=-100)
            k=int((labels[:,1:]!=-100).sum()); total+=float(loss)*k; ntok+=k
    return total/ntok,ntok,finite
def gen(prompt="The council decides",max_new=16):
    ids=tok.encode(prompt).ids; out=list(ids)
    with torch.no_grad():
        for _ in range(max_new):
            x=torch.tensor([out[-512:]],dtype=torch.long)
            with torch.autocast("cpu",dtype=torch.bfloat16): o=m(x)
            logits=o[0] if isinstance(o,tuple) else (o.logits if hasattr(o,"logits") else o)
            out.append(int(torch.argmax(logits[0,-1])))
    g=out[len(ids):]; grams=[tuple(g[i:i+4]) for i in range(len(g)-3)]
    return {"prompt":prompt,"generated_ids":g,"generated_text":tok.decode(g),
            "looping":any(grams.count(x)>=3 for x in set(grams))}
outp=WORK/"donor-merge-sweep.jsonl"
done=set()
if outp.exists():
    for line in outp.read_text().splitlines():
        if line.strip():
            r=json.loads(line); done.add((r["phase"],r["backbone_alpha"],r["embed_alpha"]))
def run(phase,ba,ea):
    if (phase,ba,ea) in done: print("skip",phase,ba,ea,flush=True); return None
    t0=time.time(); set_alpha(ba,ea)
    held,ht,fin=eval_ce(splits["heldout"]); anch,at,fin2=eval_ce(splits["anchor"]); g=gen()
    r={"phase":phase,"backbone_alpha":ba,"embed_alpha":ea,"heldout_ce":held,"heldout_ppl":math.exp(min(held,50)),
       "anchor_ce":anch,"anchor_ppl":math.exp(min(anch,50)),"heldout_tokens":ht,"anchor_tokens":at,
       "finite":fin and fin2,"gen":g,"seconds":round(time.time()-t0,1)}
    with open(outp,"a") as fh: fh.write(json.dumps(r)+"\n")
    print(json.dumps({k:r[k] for k in ("phase","backbone_alpha","embed_alpha","heldout_ce","anchor_ce","finite","seconds")}),g["generated_text"][:80],flush=True)
    return r
import argparse
ap=argparse.ArgumentParser(); ap.add_argument("--phase"); ap.add_argument("--ba",type=float); ap.add_argument("--ea",type=float)
a=ap.parse_args()
if a.phase: run(a.phase,a.ba,a.ea)
else:
    for ba in [0.0,0.02,0.05,0.1,0.2,0.35,0.5,1.0]: run("backbone",ba,0.04)
