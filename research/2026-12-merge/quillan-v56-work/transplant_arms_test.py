#!/usr/bin/env python3
import dataclasses,gc,json,math,pathlib,random,sys,time
ROOT=pathlib.Path.home()/"workspace/quillan-build";WORK=pathlib.Path.home()/"workspace/quillan-v56-work"
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"training"))
import torch,torch.nn.functional as F
import colab_runner as R
from quillan_v5_4_oni import QuillanOniConfig,QuillanRoninOni
from safetensors.torch import load_file
from tokenizers import Tokenizer
torch.manual_seed(1234);random.seed(1234);torch.set_num_threads(2)
ckpt=WORK/"mini_ckpt";cfgd=R.default_config("mini","gradient","L4")
records,_=R.load_records(WORK/"samurai_clean_reasoning_v2.jsonl");splits=R.split_records(records,cfgd);del records;splits.pop("train",None)
tok=Tokenizer.from_file(str(ckpt/"tokenizer.json"))
class Tok:
 def __call__(self,t,add_special_tokens=True): return {"input_ids":tok.encode(t).ids}
 def encode(self,t): return tok.encode(t).ids
 def decode(self,ids): return tok.decode(ids)
tokw=Tok();raw=json.loads((ckpt/"config.json").read_text())
for k,v in (("router_mode","dense_pull"),("num_experts",34),("body_carrier_mode",False),("use_mod",False),("use_mor",False),("max_seq_len",1024),("full_mode_every",1),("use_diverse_moe",False),("recirc_enabled",False),("recirculation",False),("use_evo_moe",False),("expert_rank_mode","uniform")): raw[k]=v
fields={f.name for f in dataclasses.fields(QuillanOniConfig)};cfg=QuillanOniConfig(**{k:v for k,v in raw.items() if k in fields})
torch.set_default_dtype(torch.bfloat16);m=QuillanRoninOni(cfg)
owner=load_file(str(ckpt/"model.safetensors"));donor=load_file(str(WORK/"donors/quillan_mini_donor_substrate_a1.safetensors"))
state={k[6:]:v.clone() for k,v in owner.items() if k.startswith("model.")}
m.load_state_dict(state,strict=False,assign=True);del state;gc.collect();m.lm_head.weight=m.wte.weight;m.eval()
for p in m.parameters(): p.requires_grad_(False)
WK=["wte.weight"]
for i in range(24):
 p=f"h.{i}.";WK+=[p+"attn.c_attn.weight",p+"attn.c_attn.bias",p+"attn.c_proj.weight",p+"attn.c_proj.bias",p+"moe.c_fc.weight",p+"moe.c_fc.bias",p+"moe.c_proj.weight",p+"moe.c_proj.bias",p+"ln_1.weight",p+"ln_2.weight"]
params=dict(m.named_parameters());bufs=dict(m.named_buffers())
def tensor(k): return params.get(k,bufs.get(k))
WK=[k for k in WK if tensor(k) is not None]
own={k:owner["model."+k] for k in WK};don={k:donor["model."+k] for k in WK};del owner,donor;gc.collect()
# geometry stats
stats={}
for k in WK:
 o=own[k].float().reshape(-1);d=don[k].float().reshape(-1)
 stats[k]={"cos":float((o@d)/(o.norm()*d.norm()+1e-9)),"norm_ratio":float(d.norm()/(o.norm()+1e-9)),"delta_rel":float((d-o).norm()/(o.norm()+1e-9))}
import statistics
for grp,ks in [("embed",["wte.weight"]),("attn",[k for k in WK if "attn" in k and "weight" in k]),("ffn",[k for k in WK if "moe.c_" in k and "weight" in k]),("norms",[k for k in WK if "ln_" in k])]:
 stats["GROUP_"+grp]={m:round(statistics.median([stats[k][m] for k in ks]),4) for m in ("cos","norm_ratio","delta_rel")}
print("STATS",json.dumps({k:v for k,v in stats.items() if k.startswith("GROUP")}),flush=True)
def set_arm(pred,a,rescale=False):
 with torch.no_grad():
  for k in WK:
   aa=a if pred(k) else 0.0
   t=tensor(k);tf=t.reshape(-1);of=own[k].reshape(-1);df=don[k].reshape(-1)
   for s0 in range(0,tf.numel(),2000000):
    sl=slice(s0,s0+2000000);dv=df[sl].float()*( (of.float().norm()/(df.float().norm()+1e-9)) if rescale else 1.0);tf[sl].copy_(((1-aa)*of[sl].float()+aa*dv).to(t.dtype))
def eval_ce(recs,n=1,seq=256):
 total=0.;ntok=0;fin=True
 with torch.no_grad():
  for i in range(min(len(recs),n)):
   ids,labels=R.make_batch(recs[i:i+1],tokw,seq,"cpu",random.Random(0))
   with torch.autocast("cpu",dtype=torch.bfloat16): out=m(ids)
   logits=out[0] if isinstance(out,tuple) else (out.logits if hasattr(out,"logits") else out)
   fin=fin and bool(torch.isfinite(logits).all())
   loss=F.cross_entropy(logits[:,:-1].float().reshape(-1,logits.size(-1)),labels[:,1:].reshape(-1),ignore_index=-100)
   k=int((labels[:,1:]!=-100).sum());total+=float(loss)*k;ntok+=k
 return total/ntok,ntok,fin
def gen():
 ids=tok.encode("The council decides").ids;out=list(ids)
 with torch.no_grad():
  for _ in range(16):
   x=torch.tensor([out[-512:]],dtype=torch.long)
   with torch.autocast("cpu",dtype=torch.bfloat16): o=m(x)
   logits=o[0] if isinstance(o,tuple) else (o.logits if hasattr(o,"logits") else o)
   out.append(int(torch.argmax(logits[0,-1])))
 g=out[len(ids):];grams=[tuple(g[i:i+4]) for i in range(len(g)-3)]
 return tok.decode(g),any(grams.count(x)>=3 for x in set(grams))
def layer(k):
 try: return int(k.split(".")[1])
 except: return -1
ARMS=[
 ("baseline",lambda k:False,0),
 ("embed_norms_a0.1",lambda k:k=="wte.weight" or "ln_" in k,0.1),
 ("norms_only_a1",lambda k:"ln_" in k,1.0),
 ("residual_delta_a0.001",lambda k:k!="wte.weight",0.001),
 ("residual_delta_a0.01",lambda k:k!="wte.weight",0.01),
 ("ffn_only_a0.02",lambda k:"moe.c_" in k,0.02),
 ("attn_only_a0.02",lambda k:"attn" in k,0.02),
 ("layers0-5_a0.02",lambda k:0<=layer(k)<=5,0.02),
 ("layers18-23_a0.02",lambda k:18<=layer(k)<=23,0.02),
 ("single_layer12_a1",lambda k:layer(k)==12,1.0),
 ("normrescale_backbone_a0.02",lambda k:k!="wte.weight",0.02),
 ("normrescale_backbone_a0.1",lambda k:k!="wte.weight",0.1),
 ("normrescale_backbone_a0.5",lambda k:k!="wte.weight",0.5),
 ("normrescale_backbone_a1",lambda k:k!="wte.weight",1.0),
]
outp=WORK/"transplant-arms-test.jsonl";outp.write_text("")
for name,pred,a in ARMS:
 t0=time.time();set_arm(pred,a,rescale=name.startswith('normrescale'));held,ht,f1=eval_ce(splits["heldout"]);anch,at,f2=eval_ce(splits["anchor"]);txt,loop=gen()
 r={"arm":name,"alpha":a,"held_ce":round(held,4),"anchor_ce":round(anch,4),"finite":f1 and f2,"looping":loop,"gen":txt,"sec":round(time.time()-t0,1)}
 print(json.dumps(r),flush=True)
 with open(outp,"a") as fh: fh.write(json.dumps(r)+"\n")
(WORK/"transplant-geometry-stats.json").write_text(json.dumps(stats,indent=1))
print("DONE")
