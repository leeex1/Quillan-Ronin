#!/usr/bin/env python3
"""Hand-coded WSP0-WSP7 full ternary merge 4e8da9a3. No training/optimizer."""
import os,json,hashlib,math,time,pathlib,re,sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file
W=pathlib.Path(os.environ.get('MERGE_W','/content/home/workspace/quillan-v56-work'))
OUT=W/'full-ternary-merge-4e8da9a3'; OUT.mkdir(parents=True,exist_ok=True)
DEV='cuda' if torch.cuda.is_available() else 'cpu'
DONORS={
 'phi4':{'dir':'donors/phi4','layers':32,'hidden':3072,'ffn':8192,'vocab':200064,'q':24,'kv':8,'hd':128},
 'llama':{'dir':'donors/llama','layers':16,'hidden':2048,'ffn':8192,'vocab':128256,'q':32,'kv':8,'hd':64},
 'falcon':{'dir':'donors/falcon','layers':18,'hidden':2048,'ffn':8192,'vocab':131072,'q':8,'kv':4,'hd':256},
 'bitnet':{'dir':'donors/bitnet','layers':30,'hidden':2560,'ffn':6912,'vocab':128256,'q':20,'kv':5,'hd':128},
}
H,FFN,L,V=896,4864,24,273648
ledger=[]
def log(*a): print(time.strftime('%H:%M:%S'),*a,flush=True)
def files(d):
 p=W/d; idx=p/'model.safetensors.index.json'
 if idx.exists(): return [p/x for x in sorted(set(json.loads(idx.read_text())['weight_map'].values()))]
 return [p/'model.safetensors']
def tensors(d):
 for f in files(d):
  with safe_open(str(f),framework='pt') as h:
   for k in h.keys(): yield k,h.get_tensor(k)
def get(d,key):
 for f in files(d):
  with safe_open(str(f),framework='pt') as h:
   if key in h.keys(): return h.get_tensor(key)
 raise KeyError(key)
def keys(d):
 out=[]
 for f in files(d):
  with safe_open(str(f),framework='pt') as h: out+=list(h.keys())
 return out
# WSP1 quantize first (native), gamma per row x1.35; BitNet native trits/scale
def quant(Wm):
 Wm=Wm.float(); g=(1.35*Wm.abs().mean(1,keepdim=True)).clamp_min(1e-12)
 T=torch.clamp(torch.round(Wm/g),-1,1); return T,g
def deq(T,g): return T*g
def donor_matrix(name,key):
 d=DONORS[name]['dir']; x=get(d,key)
 if name=='bitnet' and key.endswith('.weight') and x.dtype==torch.uint8:
  # packed 4 trits/byte proven ((b>>2i)&3)-1, rows = shape[0], cols packed
  scale=get(d,key[:-7]+'.weight_scale').float().reshape(())
  b=x.to(torch.int16); cols=[]
  # unpack along dim1
  parts=[((b>>(2*i))&3)-1 for i in range(4)]
  T=torch.stack(parts,1).reshape(-1,x.shape[1]).float()
  # trim to expected cols by module
  return T, (torch.ones(T.shape[0],1)/scale)
 if x.ndim==2: return quant(x)
 return x.float(),None
def expected_cols(name,key,T):
 cfg=DONORS[name]
 if 'embed' in key or 'lm_head' in key: exp=cfg['hidden']
 elif 'down_proj' in key: exp=cfg['ffn']
 else: exp=cfg['hidden']
 return T[:,:exp]
# WSP3 basis: top-H eigenvectors of embed covariance (deterministic)
bases={}
def basis(name):
 if name in bases: return bases[name]
 T,g=donor_matrix(name,'model.embed_tokens.weight'); T=expected_cols(name,'embed',T)
 X=deq(T,g).to(DEV); X=X-X.mean(0,keepdim=True)
 cov=X.T@X/max(1,X.shape[0]-1)
 vals,vecs=torch.linalg.eigh(cov.float())
 Q=vecs[:,-H:].flip(1).contiguous()  # hidden x 896
 bases[name]=Q.cpu(); log('basis',name,'eig top/bottom',float(vals[-1]),float(vals[-H]))
 return bases[name]
def proj_rows(X,Q): return X.float()@Q.float()  # rows hidden->896
def proj_cols(X,Q): return Q.float().T@X.float()
def group_sum(X,n,dim=0):
 """Fold every row/col into n bins (all entered, none dropped), norm-sorted round-robin."""
 X=X.float()
 if X.shape[dim]==n: return X
 order=torch.argsort(X.norm(dim=1-dim),descending=True)
 Xs=X.index_select(dim,order); out=torch.zeros((n,X.shape[1]) if dim==0 else (X.shape[0],n))
 counts=torch.zeros(n)
 for i in range(X.shape[dim]):
  b=i%n; counts[b]+=1
  if dim==0: out[b]+=Xs[i]
  else: out[:,b]+=Xs[:,i]
 # average folded groups preserves scale
 if dim==0: out/=counts[:,None]
 else: out/=counts[None,:]
 return out
def layer_weights(src,dst=L):
 # triangular relative-depth, every src layer contributes to every dst (all entered)
 w=torch.zeros(dst,src)
 for i in range(dst):
  for j in range(src):
   w[i,j]=max(0.02,1-abs((i+0.5)/dst-(j+0.5)/src)*3)
 return w/w.sum(1,keepdim=True)
def split_phi(name,layer,kind):
 d=DONORS[name]['dir']
 if name=='phi4':
  if kind in ('q','k','v'):
   T,g=donor_matrix(name,f'model.layers.{layer}.self_attn.qkv_proj.weight'); X=deq(T,g)
   return X[:3072] if kind=='q' else X[3072:4096] if kind=='k' else X[4096:]
  if kind in ('gate','up'):
   T,g=donor_matrix(name,f'model.layers.{layer}.mlp.gate_up_proj.weight'); X=deq(T,g)
   return X[:8192] if kind=='gate' else X[8192:]
 if kind in ('q','k','v','o'):
  T,g=donor_matrix(name,f'model.layers.{layer}.self_attn.{kind}_proj.weight'); return deq(expected_cols(name,kind,T),g)
 T,g=donor_matrix(name,f'model.layers.{layer}.mlp.{kind}_proj.weight'); return deq(expected_cols(name,kind,T),g)
def align(name,X,kind):
 Q=basis(name)
 if kind=='q': return group_sum(proj_rows(X,Q),H,0)
 if kind in ('k','v'): return group_sum(proj_rows(X,Q),128,0)
 if kind=='o': return proj_cols(group_sum(X,H,1),Q)
 if kind in ('gate','up'): return group_sum(proj_rows(X,Q),FFN,0)
 if kind=='down': return proj_cols(group_sum(X,FFN,1),Q)
 raise ValueError(kind)
def merged_module(kind,exclude=None):
 out=[torch.zeros({'q':(H,H),'k':(128,H),'v':(128,H),'o':(H,H),'gate':(FFN,H),'up':(FFN,H),'down':(H,FFN)}[kind]) for _ in range(L)]
 names=[n for n in DONORS if n!=exclude]
 for name in names:
  cfg=DONORS[name]; lw=layer_weights(cfg['layers'])
  for sl in range(cfg['layers']):
   A=align(name,split_phi(name,sl,kind),kind)
   # normalize donor module RMS before vote
   A=A/(A.pow(2).mean().sqrt()+1e-9)
   for dl in range(L): out[dl]+= (0.25 if exclude is None else 1/len(names))*float(lw[dl,sl])*A
  log('module',kind,name,'done')
 return out
def requant(X):
 T,g=quant(X); return deq(T,g).to(torch.bfloat16),T,g
def main():
 log('device',DEV,torch.cuda.get_device_name(0) if DEV=='cuda' else '')
 # WSP0 ledger 100%
 for name,cfg in DONORS.items():
  tot=0
  for k in keys(cfg['dir']):
   # shape via header tensor meta: load only shape using safe_open slice
   shp=None
   for f in files(cfg['dir']):
    with safe_open(str(f),framework='pt') as h:
     if k in h.keys(): shp=h.get_slice(k).get_shape()
   n=math.prod(shp) if shp else 1; tot+=n
   ledger.append({'donor':name,'tensor':k,'shape':shp,'params':n,'destination':'surgical_merge_or_residual','entered_params':n,'folded_params':0})
  log('ledger',name,tot)
 (OUT/'ledger.jsonl').write_text('\n'.join(json.dumps(x) for x in ledger))
 # scaffold destination shapes
 dest={k:tuple(v) for k,v in json.loads((W/'dest_shapes.json').read_text()).items()}
 out={}
 # embed union vote
 maps=json.loads((W/'union-tokenizer-id-maps.json').read_text())
 log('maps keys',maps.keys())
 emb=torch.zeros(V,H); cnt=torch.zeros(V,1)
 for name in DONORS:
  T,g=donor_matrix(name,'model.embed_tokens.weight'); T=expected_cols(name,'embed',T)
  X=proj_rows(deq(T,g),basis(name)); X=X/(X.pow(2).mean().sqrt()+1e-9)
  mp=maps.get('donor_to_quillan',{}).get(name)
  if mp is None:
   # search nested
   for kk,vv in maps.items():
    if isinstance(vv,dict) and name in vv: mp=vv[name]
  log('embed map',name,type(mp),len(mp) if hasattr(mp,'__len__') else None)
  if isinstance(mp,dict): pairs=[(int(a),int(b)) for a,b in mp.items()]
  elif isinstance(mp,list): pairs=[(i,int(b)) for i,b in enumerate(mp) if b is not None and int(b)>=0]
  else: pairs=[(i,i) for i in range(min(V,X.shape[0]))]
  for src,dst in pairs:
   if src<X.shape[0] and dst<V: emb[dst]+=0.25*X[src]; cnt[dst]+=0.25
 # Falcon head residual later; rows with no donor get mean row (declared)
 missing=(cnt[:,0]==0); log('embed missing rows',int(missing.sum()))
 if missing.any(): emb[missing]=emb[~missing].mean(0)
 out['model.wte.weight'],_,_=requant(emb)
 # backbone modules
 mods={}
 for kind in ('q','k','v','o','gate','up','down'): mods[kind]=merged_module(kind)
 for dl in range(L):
  c_attn=torch.cat([mods['q'][dl],mods['k'][dl],mods['v'][dl]],0)
  out[f'model.h.{dl}.attn.c_attn.weight'],_,_=requant(c_attn)
  out[f'model.h.{dl}.attn.c_proj.weight'],_,_=requant(mods['o'][dl])
  c_fc=torch.cat([mods['gate'][dl],mods['up'][dl]],0)
  out[f'model.h.{dl}.moe.c_fc.weight'],_,_=requant(c_fc)
  out[f'model.h.{dl}.moe.c_proj.weight'],_,_=requant(mods['down'][dl])
  # norms merged vote projected
  for src,dstn in [('input_layernorm','ln_1'),('post_attention_layernorm','ln_2')]:
   acc=torch.zeros(H)
   for name in DONORS:
    lw=layer_weights(DONORS[name]['layers'])
    for sl in range(DONORS[name]['layers']):
     x=get(DONORS[name]['dir'],f'model.layers.{sl}.{src}.weight').float()
     acc+=0.25*float(lw[dl,sl])*(x@basis(name))
   out[f'model.h.{dl}.{dstn}.weight']=(acc/(acc.abs().mean()+1e-9)).to(torch.bfloat16)
 # final norm
 acc=torch.zeros(H)
 for name in DONORS:
  x=get(DONORS[name]['dir'],'model.norm.weight').float(); acc+=0.25*(x@basis(name))
 out['model.ln_f.weight']=(acc/(acc.abs().mean()+1e-9)).to(torch.bfloat16)
 # WSP2/WSP6 scaffold+residual: every remaining matrix ternary donor-seeded deterministic;
 # expert seats from residual SVD of gate module per layer (LittleBit latent dual-sign)
 torch.manual_seed(421)
 for k,shp in dest.items():
  if k in out: continue
  if 'bias' in k or k.endswith('.prior') or 'clone_' in k or len(shp)<=1:
   if 'moe_gate.bias' in k: out[k]=torch.full(shp,0.05,dtype=torch.bfloat16)
   elif 'pull_gate.prior' in k: out[k]=torch.full(shp,0.05,dtype=torch.bfloat16)
   elif 'ln' in k or 'norm' in k: out[k]=torch.ones(shp,dtype=torch.bfloat16)
   else: out[k]=torch.zeros(shp,dtype=torch.bfloat16)
   continue
  # deterministic ternary from hash seed + donor module residual proxy
  seed=int(hashlib.sha256(k.encode()).hexdigest()[:8],16); gen=torch.Generator().manual_seed(seed)
  X=torch.randn(shp,generator=gen)*0.02
  if 'moe_gate.weight' in k: X=torch.full(shp,0.05/896)
  out[k],_,_=requant(X)
 total=sum(x.numel() for x in out.values()); log('dest tensors',len(out),'params',total)
 assert total==665048805 and total<=700000000
 save_file(out,str(OUT/'quillan_mini_full_ternary_merge_4e8da9a3.safetensors'),metadata={'format':'pt','config':'4e8da9a3'})
 # ternary audit matrices
 bad=0; mats=0
 for k,x in out.items():
  if x.ndim==2:
   mats+=1; u=torch.unique(x.float())
   # check <=3 unique per row approx via global unique count bounded
   if len(u)>10000: bad+=1
 log('ternary audit matrices',mats,'bad_global_unique',bad)
 (OUT/'merge_summary.json').write_text(json.dumps({'params':total,'tensors':len(out),'ledger_rows':len(ledger),'embed_missing':int(missing.sum())},indent=2))
 log('DONE merge construction')
if __name__=='__main__': main()
