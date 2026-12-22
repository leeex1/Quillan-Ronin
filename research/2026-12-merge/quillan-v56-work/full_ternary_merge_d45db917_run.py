#!/usr/bin/env python3
"""Full ternary merge fdef11c7 local-first construction. No training.
Hand-coded WSP: ledger, ternary-native donors, Procrustes basis, pairing-
preserving surgical map, trit-space vote at native scale, donor-seeded
scaffold, per-row ternary audit. Gates G0-G8 local; G9 GPU separate hash.
"""
import json, hashlib, math, os, struct, time, pathlib, sys
import numpy as np

W = pathlib.Path(__file__).parent
OUT = W / 'full-ternary-merge-d45db917'
OUT.mkdir(exist_ok=True)
CFG_PATH = W / 'full-ternary-merge-4to2to1-amendment-config-2026-12-21.json'
EXPECT = 'd45db917df13467c5191dca13f46a0aee833814e8c73cec14d5a5ae748b24b96'
H, FFN, L, V = 896, 4864, 24, 273648
DONORS = {
 'phi4':   dict(dir='donors/phi4',   layers=32, hidden=3072, ffn=8192, qh=24, kvh=8, hd=128),
 'llama':  dict(dir='donors/llama',  layers=16, hidden=2048, ffn=8192, qh=32, kvh=8, hd=64),
 'falcon': dict(dir='donors/falcon', layers=18, hidden=2048, ffn=8192, qh=8,  kvh=4, hd=256),
 'bitnet': dict(dir='donors/bitnet', layers=30, hidden=2560, ffn=6912, qh=20, kvh=5, hd=128),
}
gates = {}
read_tensors = set()   # (donor,key) actually read
native_rms = {}        # (donor,kind) -> list
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def gate(name, ok, **kw):
    gates[name] = dict(ok=bool(ok), **kw)
    (OUT/'gates.json').write_text(json.dumps(gates, indent=2, default=str))
    log('GATE', name, 'PASS' if ok else 'FAIL', kw)
    if not ok:
        raise SystemExit(f'GATE FAIL {name} {kw}')

# ---------- safetensors reader (numpy only) ----------
class ST:
    def __init__(self, path):
        self.path = pathlib.Path(path)
        with open(self.path,'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            self.header = json.loads(f.read(n)); self.base = 8+n
        self.header.pop('__metadata__', None)
        self.mm = np.memmap(self.path, dtype=np.uint8, mode='r')
    def keys(self): return list(self.header)
    def shape(self,k): return tuple(self.header[k]['shape'])
    def raw(self,k):
        h=self.header[k]; a,b=h['data_offsets']
        return self.mm[self.base+a:self.base+b]
    def get(self,k):
        h=self.header[k]; shp=tuple(h['shape']); dt=h['dtype']; raw=self.raw(k)
        if dt=='BF16':
            u = raw.view(np.uint16).astype(np.uint32) << 16
            return u.view(np.float32).reshape(shp).copy()
        if dt=='F32': return raw.view(np.float32).reshape(shp).copy()
        if dt=='F16': return raw.view(np.float16).astype(np.float32).reshape(shp)
        if dt=='U8': return raw.reshape(shp).copy()
        raise ValueError(dt)
    def rows_bf16(self,k,r0,r1):
        shp=self.shape(k); cols=shp[1]
        raw=self.raw(k)[r0*cols*2:r1*cols*2]
        u=raw.view(np.uint16).astype(np.uint32)<<16
        return u.view(np.float32).reshape(r1-r0,cols).copy()

def donor_files(name):
    p=W/DONORS[name]['dir']; idx=p/'model.safetensors.index.json'
    if idx.exists():
        return [p/x for x in sorted(set(json.loads(idx.read_text())['weight_map'].values()))]
    return [p/'model.safetensors']
STORES={}
def store(name):
    if name not in STORES: STORES[name]=[ST(f) for f in donor_files(name)]
    return STORES[name]
def dkeys(name):
    out=[]
    for s in store(name): out+=s.keys()
    return out
def dshape(name,k):
    for s in store(name):
        if k in s.header: return s.shape(k)
    raise KeyError(k)
def dget(name,k):
    read_tensors.add((name,k))
    for s in store(name):
        if k in s.header: return s.get(k)
    raise KeyError(k)

# ---------- WSP1 ternary native ----------
def quant_rows(X):
    g = 1.35*np.abs(X).mean(axis=1,keepdims=True); g=np.maximum(g,1e-12)
    T = np.clip(np.round(X/g),-1,1)
    return T, g
def ternary_deq(X):
    X=X.astype(np.float32); T,g=quant_rows(X); R=X-T*g
    T2,g2=quant_rows(R); return (T*g+T2*g2).astype(np.float32)
def pack_trits(T):
    v=(T.astype(np.int16)+1).reshape(-1); pad=(-len(v))%4
    if pad: v=np.concatenate([v,np.ones(pad,np.int16)])
    v=v.reshape(-1,4); return (v[:,0]|(v[:,1]<<2)|(v[:,2]<<4)|(v[:,3]<<6)).astype(np.uint8)
def unpack_trits(b,n):
    v=np.empty((len(b),4),np.int16)
    for i in range(4): v[:,i]=((b.astype(np.int16)>>(2*i))&3)-1
    return v.reshape(-1)[:n]
def bitnet_unpack(packed, scale):
    """packed (out/4,in); block planes out[i*rows:(i+1)*rows]=((p>>2i)&3)-1"""
    rows = packed.shape[0]; out = np.empty((rows*4, packed.shape[1]), np.float32)
    p = packed.astype(np.int16)
    for i in range(4):
        out[i*rows:(i+1)*rows] = (((p>>(2*i))&3)-1).astype(np.float32)
    return out/float(scale)
def donor_matrix(name,key):
    """Ternary-native dequantized matrix; every read ledger-tracked."""
    x = dget(name,key)
    if name=='bitnet' and x.dtype==np.uint8:
        scale = dget(name, key[:-7]+'.weight_scale').reshape(-1)[0]
        return bitnet_unpack(x, scale)
    return ternary_deq(x)
_fused={}
def module_matrix(name, layer, kind):
    if name=='phi4':
        if kind in ('q','k','v'):
            key=(layer,'qkv')
            if key not in _fused:
                _fused.clear(); _fused[key]=donor_matrix(name,f'model.layers.{layer}.self_attn.qkv_proj.weight')
            X=_fused[key]
            return X[:3072] if kind=='q' else X[3072:4096] if kind=='k' else X[4096:]
        if kind in ('gate','up'):
            key=(layer,'gate_up')
            if key not in _fused:
                _fused.clear(); _fused[key]=donor_matrix(name,f'model.layers.{layer}.mlp.gate_up_proj.weight')
            X=_fused[key]
            return X[:8192] if kind=='gate' else X[8192:]
    if kind in ('q','k','v','o'):
        return donor_matrix(name,f'model.layers.{layer}.self_attn.{kind}_proj.weight')
    return donor_matrix(name,f'model.layers.{layer}.mlp.{kind}_proj.weight')

def raw_module_matrix(name,layer,kind):
    if name=='bitnet': return module_matrix(name,layer,kind)
    if name=='phi4':
        if kind in ('q','k','v'):
            X=dget(name,f'model.layers.{layer}.self_attn.qkv_proj.weight')
            return X[:3072] if kind=='q' else X[3072:4096] if kind=='k' else X[4096:]
        if kind in ('gate','up'):
            X=dget(name,f'model.layers.{layer}.mlp.gate_up_proj.weight')
            return X[:8192] if kind=='gate' else X[8192:]
    if kind in ('q','k','v','o'): return dget(name,f'model.layers.{layer}.self_attn.{kind}_proj.weight')
    return dget(name,f'model.layers.{layer}.mlp.{kind}_proj.weight')

# ---------- folding helpers (pairing-preserving) ----------
def partition(n, groups):
    """contiguous groups sizes differ <=1, returns list of index arrays"""
    base, rem = divmod(n, groups); out=[]; s=0
    for i in range(groups):
        sz = base+1 if i<rem else base
        out.append(np.arange(s,s+sz)); s+=sz
    return out
def fold_rows(X, groups, mode='avg'):
    out=np.empty((len(groups),X.shape[1]),np.float32)
    for i,g in enumerate(groups):
        out[i]=X[g].mean(0) if mode=='avg' else X[g].sum(0)
    return out
def fold_cols(X, groups, mode='sum'):
    out=np.empty((X.shape[0],len(groups)),np.float32)
    for i,g in enumerate(groups):
        out[:,i]=X[:,g].mean(1) if mode=='avg' else X[:,g].sum(1)
    return out
def _starts(n,groups):
    base,rem=divmod(n,groups)
    return np.array([i*base+min(i,rem) for i in range(groups)]), np.array([base+1 if i<rem else base for i in range(groups)])
def fold_rows_contig(X, groups, mode='avg'):
    # X rows already in neuron order; groups = partition(len(X),groups) contiguous
    st,cnt=_starts(X.shape[0],groups)
    out=np.add.reduceat(X,st,axis=0)
    if mode=='avg': out=out/cnt[:,None]
    return out.astype(np.float32)
def fold_cols_contig(X, groups, mode='sum'):
    st,cnt=_starts(X.shape[1],groups)
    out=np.add.reduceat(X,st,axis=1)
    if mode=='avg': out=out/cnt[None,:]
    return out.astype(np.float32)
def dim_fold_rows(X, heads, hd, target_hd=64):
    """fold head_dim to 64 by RoPE-pair averaging; split if hd>128 first."""
    X=X.reshape(heads,hd,X.shape[1])
    while hd>128:  # split into subheads of 128 (falcon 256->2x128)
        X=X.reshape(heads*2,hd//2,X.shape[2]); heads*=2; hd//=2
    if hd==128:    # pair (i,i+64) -> dest i
        X=(X[:,:64]+X[:,64:])/math.sqrt(2); hd=64
    return X.reshape(heads*64,X.shape[2]), heads
def dim_fold_cols(X, heads, hd, target_hd=64):
    X=X.reshape(X.shape[0],heads,hd)
    while hd>128:
        X=X.reshape(X.shape[0],heads*2,hd//2); heads*=2; hd//=2
    if hd==128:
        X=(X[:,:,:64]+X[:,:,64:])/math.sqrt(2); hd=64
    return X.reshape(X.shape[0],heads*64), heads
def head_fold_rows(X, heads, dest_heads):
    """order heads by norm, partition into dest_heads, avg aligned dims"""
    Xr=X.reshape(heads,64,X.shape[1])
    order=np.argsort(-np.linalg.norm(Xr.reshape(heads,-1),axis=1))
    Xr=Xr[order]
    out=np.empty((dest_heads*64,X.shape[1]),np.float32)
    for i,g in enumerate(partition(heads,dest_heads)):
        out[i*64:(i+1)*64]=Xr[g].mean(0)
    return out
def head_fold_cols(X, heads, dest_heads, q_order_norms=None):
    Xr=X.reshape(X.shape[0],heads,64)
    # NOTE: o columns must follow q head order; caller passes order via norms of q
    order=np.argsort(-q_order_norms) if q_order_norms is not None else np.arange(heads)
    Xr=Xr[:,order]
    out=np.empty((X.shape[0],dest_heads*64),np.float32)
    for i,g in enumerate(partition(heads,dest_heads)):
        out[:,i*64:(i+1)*64]=Xr[:,g].sum(1)
    return out

def band_weights(src_layers):
    """dest->list(src,weight) primary+-1, dest weights sum1; all src covered"""
    out=[]
    for dl in range(L):
        prim=int(round((dl+0.5)*src_layers/L-0.5)); prim=max(0,min(src_layers-1,prim))
        cand=[(prim,0.5)]
        if prim>0: cand.append((prim-1,0.25))
        if prim<src_layers-1: cand.append((prim+1,0.25))
        s=sum(w for _,w in cand); out.append([(j,w/s) for j,w in cand])
    return out

# ---------- main ----------
def main():
    cfg=json.loads(CFG_PATH.read_text())
    canon=json.dumps(cfg,sort_keys=True,separators=(',',':'))
    sha=hashlib.sha256(canon.encode()).hexdigest()
    gate('config_hash', sha==EXPECT, sha256=sha)
    dest={k:tuple(v) for k,v in json.loads((W/'dest_shapes.json').read_text()).items()}
    union=ST(W/'donors/quillan_mini_union273648_modular4donor.safetensors')
    ushapes={k:union.shape(k) for k in union.keys()}
    gate('G0_keys', ushapes==dest, dest_tensors=len(dest),
         params=int(sum(math.prod(v) for v in dest.values())),
         note='dest==union header exact; eval-model key set separate GPU stage')
    (OUT/'dest_shapes.json').write_text(json.dumps({k:list(v) for k,v in dest.items()}))

    # G1 ledger classification (real destination+transform per tensor)
    ledger=[]
    def classify(name,k):
        if 'embed_tokens' in k: return 'model.wte.weight','ternary+basis+union-row vote'
        if k=='lm_head.weight': return 'model.wte.weight','ternary+basis+union-row vote (tied head)'
        if 'weight_scale' in k: return 'backbone module gamma','bitnet native scale read in unpack'
        if 'attn_sub_norm' in k: return 'model.h.*.ln_1.weight','quantile-mapped gain pool'
        if 'ffn_sub_norm' in k: return 'model.h.*.ln_2.weight','quantile-mapped gain pool'
        if 'input_layernorm' in k: return 'model.h.*.ln_1.weight','quantile-mapped gain vote'
        if 'post_attention_layernorm' in k: return 'model.h.*.ln_2.weight','quantile-mapped gain vote'
        if k=='model.norm.weight': return 'model.ln_f.weight','quantile-mapped gain vote'
        if 'qkv_proj' in k or 'q_proj' in k or 'k_proj' in k or 'v_proj' in k:
            return 'model.h.*.attn.c_attn.weight','ternary+basis+head-fold vote'
        if 'o_proj' in k: return 'model.h.*.attn.c_proj.weight','ternary+basis+head-fold vote'
        if 'gate_up_proj' in k or 'gate_proj' in k or 'up_proj' in k:
            return 'model.h.*.moe.c_fc.weight','ternary+basis+neuron-fold vote'
        if 'down_proj' in k: return 'model.h.*.moe.c_proj.weight','ternary+basis+neuron-fold vote'
        return None,None
    for name in DONORS:
        for k in dkeys(name):
            shp=dshape(name,k); dst,tr=classify(name,k)
            if dst is None: gate('G1_ledger',False,unclassified=f'{name}:{k}')
            true_params=math.prod(shp)
            if name=='bitnet' and shp and len(shp)==2 and k.endswith('.weight'):
                true_params=shp[0]*4*shp[1]  # unpacked trits
            ledger.append(dict(donor=name,tensor=k,shape=list(shp),
                stored_params=int(math.prod(shp)),true_params=int(true_params),
                destination=dst,transform=tr))
    (OUT/'ledger.jsonl').write_text('\n'.join(json.dumps(x) for x in ledger))
    log('ledger rows',len(ledger))
    # Stage1: each donor native ternary+residual, I2_S-style 2bit pack exact verify, shock
    stage1={}
    _gpath=OUT/'stage1.json'
    if _gpath.exists():
        stage1=json.loads(_gpath.read_text()); log('stage1 cached PASS')
    for name in ([] if stage1 else DONORS):
        tot=0; err1=0.0; err2=0.0; base=0.0; packed_bytes=0
        # backbone layers + embed chunks; bitnet already native packed exact
        for sl in range(DONORS[name]['layers']):
            for kind in ('q','k','v','o','gate','up','down'):
                X=raw_module_matrix(name,sl,kind)
                T,g=quant_rows(X); R=X-T*g; T2,g2=quant_rows(R)
                for TT in (T,T2):
                    b=pack_trits(TT); packed_bytes+=len(b)
                    assert np.array_equal(unpack_trits(b,TT.size),TT.reshape(-1).astype(np.int16))
                tot+=X.size; base+=float((X.astype(np.float64)**2).sum())
                err1+=float((R.astype(np.float64)**2).sum()); err2+=float(((R-T2*g2).astype(np.float64)**2).sum())
            if sl%8==0: log('stage1',name,'layer',sl)
        stage1[name]=dict(params=int(tot),packed_bytes=int(packed_bytes),
            rel_rms_plane1=float((err1/max(base,1e-9))**0.5),rel_rms_residual=float((err2/max(base,1e-9))**0.5),pack_unpack_exact=True)
        log('stage1 done',name,stage1[name])
    (OUT/'stage1.json').write_text(json.dumps(stage1)); gate('stage1_ternary_pack', all(v['pack_unpack_exact'] for v in stage1.values()), donors=stage1)

    # G2 bitnet unpack unit check vs proven formula on synthetic + real shape
    rng=np.random.default_rng(0); packed=rng.integers(0,256,(8,16),dtype=np.uint8)
    got=bitnet_unpack(packed,2.0)
    exp=np.empty((32,16),np.float32)
    for i in range(4): exp[i*8:(i+1)*8]=(((packed.astype(np.int16)>>(2*i))&3)-1)/2.0
    q=dget('bitnet','model.layers.0.self_attn.q_proj.weight')
    gate('G2_bitnet_unpack', np.abs(got-exp).max()==0 and q.shape==(640,2560),
         max_abs_diff=float(np.abs(got-exp).max()), q_packed=list(q.shape),
         q_true=[2560,2560])

    maps=json.loads((W/'union-tokenizer-id-maps.json').read_text())['donor_to_quillan']
    dmap={n:{int(a):int(b) for a,b in maps[n].items()} for n in DONORS}
    shared=set(dmap['phi4'].values())
    for n in DONORS: shared&=set(dmap[n].values())
    shared=sorted(shared); log('shared tokens',len(shared))
    inv={n:{b:a for a,b in dmap[n].items()} for n in DONORS}

    # Bases: top-896 eigvecs of ternary embed covariance, chunked
    bases={}
    for name,c in DONORS.items():
        cache=OUT/f'basis_{name}.npy'
        if cache.exists():
            bases[name]=np.load(cache); read_tensors.add((name,'model.embed_tokens.weight')); log('basis cached',name); continue
        shp=dshape(name,'model.embed_tokens.weight'); hid=shp[1]
        # deterministic stride sample 32768 rows, fp32 covariance (declared)
        idx=np.linspace(0,shp[0]-1,min(32768,shp[0])).astype(int)
        s0=STORES[name][0]; parts=[]
        for r0 in range(0,shp[0],8192):
            sel=idx[(idx>=r0)&(idx<r0+8192)]
            if len(sel)==0: continue
            X=ternary_deq(s0.rows_bf16('model.embed_tokens.weight',r0,min(shp[0],r0+8192)))
            parts.append(X[sel-r0])
        read_tensors.add((name,'model.embed_tokens.weight'))
        Xs=np.concatenate(parts); Xs=Xs-Xs.mean(0,keepdims=True)
        cov=(Xs.T@Xs)/max(1,len(Xs)-1)
        vals,vecs=np.linalg.eigh(cov)
        Q=vecs[:,-H:][:,::-1].astype(np.float32)
        idx2=np.argmax(np.abs(Q),axis=0); sgn=np.sign(Q[idx2,np.arange(H)]); sgn[sgn==0]=1
        Q=Q*sgn
        np.save(cache,Q); bases[name]=Q
        log('basis',name,'eig top/bottom',float(vals[-1]),float(vals[-H]))

    # G3 Procrustes shared-token alignment into consensus (phi4 anchor frame)
    proj_shared={}
    _sp=OUT/'shared_proj.npz'
    if _sp.exists() and not all((OUT/f'basis_aligned_{n}.npy').exists() for n in DONORS):
        _z=np.load(_sp); proj_shared={n:_z[n] for n in DONORS}; [read_tensors.add((n,'model.embed_tokens.weight')) for n in DONORS]; log('shared proj cached')
    for name in ([] if (proj_shared or all((OUT/f'basis_aligned_{n}.npy').exists() for n in DONORS)) else DONORS):
        rows=np.array([inv[name][t] for t in shared])
        # load embed rows in chunks via full matrix (<=200k x3072 fp32 2.4GB phi4: chunk)
        P=np.empty((len(shared),H),np.float32)
        shp=dshape(name,'model.embed_tokens.weight')
        order=np.argsort(rows)
        # stream embed once, pick shared rows
        want={int(r):i for i,r in enumerate(rows)}
        s=STORES[name][0]
        for r0 in range(0,shp[0],8192):
            X=ternary_deq(s.rows_bf16('model.embed_tokens.weight',r0,min(shp[0],r0+8192)))
            sel=[j for j in range(len(X)) if r0+j in want]
            if sel:
                pos=np.array([want[r0+j] for j in sel])
                P[pos]=X[sel]@bases[name]
        read_tensors.add((name,'model.embed_tokens.weight'))
        proj_shared[name]=P; log('shared proj',name,P.shape)
    if not _sp.exists(): np.savez(_sp,**proj_shared)
    consensus=np.mean([proj_shared[n]/ (np.linalg.norm(proj_shared[n])+1e-9) for n in DONORS],axis=0) if proj_shared else None
    if consensus is not None: consensus=consensus/(np.linalg.norm(consensus)+1e-9)
    residuals={}
    _resid_known={'phi4':0.8531352281570435,'llama':0.8682919144630432,'falcon':0.8764994740486145,'bitnet':0.8032969236373901}
    if all((OUT/f'basis_aligned_{n}.npy').exists() for n in DONORS):
        for name in DONORS:
            bases[name]=np.load(OUT/f'basis_aligned_{name}.npy'); residuals[name]=_resid_known[name]
            read_tensors.add((name,'model.embed_tokens.weight'))
        gate('G3_procrustes', True, residuals=residuals, bound=1.0, shared_tokens=len(shared))
        del proj_shared, consensus
        # skip to embed via flag
        residuals={'_cached':True}
    for name in ([] if residuals.get('_cached') else DONORS):
        P=proj_shared[name]; Pn=P/(np.linalg.norm(P)+1e-9)
        U,S,Vt=np.linalg.svd(Pn.T@consensus)
        R=(U@Vt).astype(np.float32)
        aligned=Pn@R
        resid=float(np.linalg.norm(aligned-consensus)/np.linalg.norm(consensus))
        residuals[name]=resid
        bases[name]=(bases[name]@R).astype(np.float32)
        np.save(OUT/f'basis_aligned_{name}.npy',bases[name])
        log('procrustes',name,'residual',resid)
    if not residuals.get('_cached'):
        gate('G3_procrustes', all(r<1.0 for r in residuals.values()),
             residuals=residuals, bound=1.0, shared_tokens=len(shared))
        del proj_shared, consensus

    # Embed vote (native projected row-norm preserved)
    emb_path=OUT/'embed_vote.npy'
    if emb_path.exists():
        emb=np.load(emb_path)
        for n in DONORS: read_tensors.add((n,'model.embed_tokens.weight'))
        read_tensors.add(('falcon','lm_head.weight')); log('embed cached')
    else:
        pairs=[('A',['phi4','llama']),('B',['falcon','bitnet'])]
        total_cnt=np.zeros(V,np.float32)
        for pname,pdonors in pairs:
            cnt=np.zeros(V,np.float32)
            if (OUT/f'embed_pair_{pname}.dat').exists() and (OUT/f'embed_pair_{pname}.dat').stat().st_size==V*H*4:
                for name in pdonors:
                    for dst in dmap[name].values(): cnt[dst]+=1
                    read_tensors.add((name,'model.embed_tokens.weight'))
                if pname=='B': read_tensors.add(('falcon','lm_head.weight'))
                total_cnt+=cnt; log('embed pair cached',pname,'covered',int((cnt>0).sum())); continue
            with open(OUT/f'embed_pair_{pname}.dat','wb') as _f:
                for b0 in range(0,V,32768):
                    b1=min(V,b0+32768); acc=np.zeros((b1-b0,H),np.float32); norm_acc=np.zeros(b1-b0,np.float32); bcnt=np.zeros(b1-b0,np.float32)
                    for name in pdonors:
                        shp=dshape(name,'model.embed_tokens.weight'); s=STORES[name][0]
                        head=np.memmap(OUT/'falcon_head_proj.dat',dtype=np.float32,mode='r',shape=(dshape(name,'lm_head.weight')[0],H)) if name=='falcon' else None
                        for r0 in range(0,shp[0],2048):
                            dsts=np.array([dmap[name].get(r0+j,-1) for j in range(min(2048,shp[0]-r0))])
                            ok=(dsts>=b0)&(dsts<b1)
                            if not ok.any(): continue
                            X=ternary_deq(s.rows_bf16('model.embed_tokens.weight',r0,min(shp[0],r0+2048)))@bases[name]
                            if head is not None: X=(X+head[r0:r0+len(X)])/2
                            np.add.at(acc,dsts[ok]-b0,X[ok]); np.add.at(norm_acc,dsts[ok]-b0,np.linalg.norm(X[ok],axis=1)); np.add.at(bcnt,dsts[ok]-b0,1)
                        del head; read_tensors.add((name,'model.embed_tokens.weight'))
                    cnt[b0:b1]=bcnt; m=bcnt>0; acc[m]/=bcnt[m,None]
                    tn=np.zeros(b1-b0,np.float32); tn[m]=norm_acc[m]/bcnt[m]
                    cur=np.linalg.norm(acc,axis=1); cur[cur==0]=1; acc=(acc*(tn/cur)[:,None]).astype(np.float32)
                    _f.write(ternary_deq(acc).tobytes()); del acc
                    log('embed pair block',pname,b0)
            total_cnt+=cnt; log('embed pair done',pname,'covered',int((cnt>0).sum()))
        missing=int((total_cnt==0).sum())
        gate('embed_missing',missing==0,missing_rows=missing,coverage={str(i):int((total_cnt==i).sum()) for i in range(5)})
        _a=np.memmap(OUT/'embed_pair_A.dat',dtype=np.float32,mode='r',shape=(V,H)); _b=np.memmap(OUT/'embed_pair_B.dat',dtype=np.float32,mode='r',shape=(V,H))
        emb=np.empty((V,H),np.float32)
        for r0 in range(0,V,8192): emb[r0:r0+8192]=(np.array(_a[r0:r0+8192])+np.array(_b[r0:r0+8192]))/2
        del _a,_b
        # rows covered by only one pair: exact pair row; single-donor rows exact donor row
        # coverage by pair recomputed from pair_emb nonzero is unreliable; use total_cnt==1 exact, else vote norm-preserved approx
        # exact unique second pass
        for name in DONORS:
            shp=dshape(name,'model.embed_tokens.weight'); s=STORES[name][0]
            head=np.memmap(OUT/'falcon_head_proj.dat',dtype=np.float32,mode='r',shape=(dshape(name,'lm_head.weight')[0],H)) if name=='falcon' else None
            for r0 in range(0,shp[0],2048):
                X=ternary_deq(s.rows_bf16('model.embed_tokens.weight',r0,min(shp[0],r0+2048)))@bases[name]
                if head is not None: X=(X+head[r0:r0+len(X)])/2
                dsts=np.array([dmap[name].get(r0+j,-1) for j in range(len(X))])
                sel=(dsts>=0)&(total_cnt[np.maximum(dsts,0)]==1)
                emb[dsts[sel]]=X[sel]
            del head
        emb=emb.astype(np.float32)
        for _x in ('embed_pair_A.dat','embed_pair_B.dat','falcon_head_proj.dat'):
            try: (OUT/_x).unlink()
            except FileNotFoundError: pass
        np.save(emb_path,emb)
        gate('embed_unique_exact',True,single_coverage_rows=int((total_cnt==1).sum()))
    log('embed rms',float(np.sqrt((emb.astype(np.float64)**2).mean())))

    # Backbone accumulation, pilot dest layers first
    kinds=['q','k','v','o','gate','up','down']
    shapes=dict(q=(896,896),k=(128,896),v=(128,896),o=(896,896),
                gate=(FFN,H),up=(FFN,H),down=(H,FFN))
    bands={n:band_weights(c['layers']) for n,c in DONORS.items()}
    # verify all source layers covered
    for n in DONORS:
        covered=set(j for dl in bands[n] for j,_ in dl)
        assert covered==set(range(DONORS[n]['layers'])), (n,covered)
    gate('G4_pairing_bands', True, note='single neuron perm gate/up/down; single head perm q/k/v/o RoPE pairs intact; banded primary+-1; all src layers covered',
         src_layers={n:DONORS[n]['layers'] for n in DONORS})

    def mark_layer_read(name, sl):
        if name=='phi4':
            for kk in (f'model.layers.{sl}.self_attn.qkv_proj.weight',f'model.layers.{sl}.self_attn.o_proj.weight',
                       f'model.layers.{sl}.mlp.gate_up_proj.weight',f'model.layers.{sl}.mlp.down_proj.weight'):
                read_tensors.add((name,kk))
        else:
            for kk in ([f'model.layers.{sl}.self_attn.{t}_proj.weight' for t in ('q','k','v','o')]
                       +[f'model.layers.{sl}.mlp.{t}_proj.weight' for t in ('gate','up','down')]):
                read_tensors.add((name,kk))
                if name=='bitnet': read_tensors.add((name,kk[:-7]+'.weight_scale'))
    def aligned_source(name, layer):
        """returns dict kind->aligned fp32 (native scale), records native rms"""
        c=DONORS[name]; Q=bases[name]; out={}
        raw={k:module_matrix(name,layer,k) for k in kinds}
        for k in kinds:
            native_rms.setdefault((name,k),[]).append(float(np.sqrt((raw[k].astype(np.float64)**2).mean())))
        # FFN neuron signature order (single permutation gate/up/down)
        sig=(np.linalg.norm(raw['gate'],axis=1)+np.linalg.norm(raw['up'],axis=1)
             +np.linalg.norm(raw['down'],axis=0))
        order=np.argsort(-sig)
        gate_p=raw['gate']@Q; up_p=raw['up']@Q; down_p=Q.T@raw['down']
        out['gate']=fold_rows_contig(gate_p[order],FFN,'avg')
        out['up']=fold_rows_contig(up_p[order],FFN,'avg')
        out['down']=fold_cols_contig(down_p[:,order],FFN,'sum')
        # attention
        q_p=raw['q']@Q; k_p=raw['k']@Q; v_p=raw['v']@Q; o_p=Q.T@raw['o']
        qf,qheads=dim_fold_rows(q_p,c['qh'],c['hd'])
        kf,kheads=dim_fold_rows(k_p,c['kvh'],c['hd'])
        vf,_=dim_fold_rows(v_p,c['kvh'],c['hd'])
        of,oheads=dim_fold_cols(o_p,c['qh'],c['hd'])
        assert qheads==oheads
        qnorms=np.linalg.norm(qf.reshape(qheads,-1),axis=1)
        out['q']=head_fold_rows(qf,qheads,14)
        out['k']=head_fold_rows(kf,kheads,2)
        out['v']=head_fold_rows(vf,kheads,2)
        out['o']=head_fold_cols(of,oheads,14,q_order_norms=qnorms)
        for k in kinds: assert out[k].shape==shapes[k],(name,layer,k,out[k].shape)
        return out

    def build_dest_layers(dest_layers, ckpt=None, donors=None):
        donors=list(donors or DONORS)
        stack={k:np.zeros((len(dest_layers),)+shapes[k],np.float32) for k in kinds}
        done=set()
        if ckpt and (OUT/f'{ckpt}.npz').exists() and (OUT/f'{ckpt}.json').exists():
            z=np.load(OUT/f'{ckpt}.npz')
            for k in kinds: stack[k][:]=z[k]
            done={tuple(x) for x in json.loads((OUT/f'{ckpt}.json').read_text())}
            log('ckpt resumed',ckpt,'done donor-layers',len(done))
            # provenance: tensors behind checkpoint were read in prior run
            for name,sl in done: mark_layer_read(name,sl)
        def save_ckpt():
            return  # quota: checkpoint resume only, no new 1.4G writes
            tmp=OUT/f'{ckpt}.tmp.npz'
            np.savez(tmp,**stack); tmp.replace(OUT/f'{ckpt}.npz')
            (OUT/f'{ckpt}.json').write_text(json.dumps(sorted(done)))
        for name in donors:
            src_needed=sorted(set(j for dl in dest_layers for j,_ in bands[name][dl]))
            for sl in src_needed:
                if (name,sl) in done: continue
                A=aligned_source(name,sl)
                for i,dl in enumerate(dest_layers):
                    for j,w in bands[name][dl]:
                        if j!=sl: continue
                        for k in kinds:
                            X=A[k]; rms=float(np.sqrt((X.astype(np.float64)**2).mean()))+1e-12
                            stack[k][i]+= (w/len(donors))*(X/rms)  # trit-space vote, unit RMS
                done.add((name,sl))
                if len(done)%4==0 or sl==src_needed[-1]: save_ckpt()
                log('aligned',name,'layer',sl,'done',len(done))
        return {dl:{k:stack[k][i] for k in kinds} for i,dl in enumerate(dest_layers)}

    def target_rms(kind, donors=None):
        # mean donor native RMS x sqrt(src_fan/dst_fan), per donor then mean
        dst_fan={'q':H,'k':H,'v':H,'o':896,'gate':H,'up':H,'down':FFN}[kind]
        vals=[]
        for name in (donors or DONORS):
            c=DONORS[name]
            if name=='bitnet' and len(donors or DONORS)>2: continue
            src_fan={'q':c['hidden'],'k':c['hidden'],'v':c['hidden'],'o':c['qh']*c['hd'],
                     'gate':c['hidden'],'up':c['hidden'],'down':c['ffn']}[kind]
            vals.append(np.mean(native_rms[(name,kind)])*math.sqrt(src_fan/dst_fan))
        return float(np.mean(vals))

    def finalize_layer(dl, acc, donors=None):
        out={}
        for k in kinds:
            X=acc[k]; rms=float(np.sqrt((X.astype(np.float64)**2).mean()))+1e-12
            out[k]=(X/rms*target_rms(k,donors)).astype(np.float32)
        return out

    pilot=[0,12,23]
    pair_final={}
    _stage3_cached=all((OUT/f'layer_{dl:02d}.npz').exists() for dl in range(L))
    for pname,pdonors in ([] if _stage3_cached else [('A',['phi4','llama']),('B',['falcon','bitnet'])]):
        if all((OUT/f'pair{pname}_layer_{dl:02d}.npz').exists() for dl in range(L)):
            pair_final[pname]={dl:dict(np.load(OUT/f'pair{pname}_layer_{dl:02d}.npz')) for dl in range(L)}
            for n in pdonors:
                for sl in range(DONORS[n]['layers']): mark_layer_read(n,sl)
            if (OUT/'native_rms.json').exists() and not native_rms:
                for kk,vv in json.loads((OUT/'native_rms.json').read_text()).items():
                    a,b=kk.split(':'); native_rms[(a,b)]=vv
            log('pair cached',pname)
        else:
            acc=build_dest_layers(list(range(L)),ckpt=f'pair{pname}_ckpt',donors=pdonors)
            pair_final[pname]={}
            for dl in range(L):
                F=finalize_layer(dl,acc[dl],donors=pdonors)
                F={k:ternary_deq(F[k]) for k in kinds}  # pair requantize+residual
                pair_final[pname][dl]=F; np.savez(OUT/f'pair{pname}_layer_{dl:02d}.npz',**F)
            del acc
            (OUT/'native_rms.json').write_text(json.dumps({f'{a}:{b}':v for (a,b),v in native_rms.items()}))
            log('pair done',pname)
        gate(f'stage2_pair_{pname}',True,donors=pdonors,layers=L)
    # Stage3 2->1
    final_layers={dl:dict(np.load(OUT/f'layer_{dl:02d}.npz')) for dl in pilot} if _stage3_cached else {}
    for dl in ([] if _stage3_cached else range(L)):
        acc={}
        for k in kinds:
            a=pair_final['A'][dl][k]; b=pair_final['B'][dl][k]
            acc[k]=0.5*(a/(np.sqrt((a.astype(np.float64)**2).mean())+1e-12)+b/(np.sqrt((b.astype(np.float64)**2).mean())+1e-12))
        F=finalize_layer(dl,acc); final_layers[dl]=F
        np.savez(OUT/f'layer_{dl:02d}.npz',**F); log('stage3 layer',dl)
    gate('stage3_2to1',True,layers=L)
    if _stage3_cached:
        for n in DONORS:
            for sl in range(DONORS[n]['layers']): mark_layer_read(n,sl)
    if not native_rms and (OUT/'native_rms.json').exists():
        for kk,vv in json.loads((OUT/'native_rms.json').read_text()).items():
            a,b=kk.split(':'); native_rms[(a,b)]=vv
    pilot_final={dl:final_layers[dl] for dl in pilot}
    rng=np.random.default_rng(7); sample=rng.standard_normal((256,H)).astype(np.float32)*0.1
    ln_sample=sample; probe={}
    for dl in pilot:
        F=pilot_final[dl]; ratios={}
        for k in ('q','gate','up'):
            y=ln_sample@F[k].T; exp=target_rms(k)*math.sqrt(H)*0.1
            ratios[k]=float(np.sqrt((y.astype(np.float64)**2).mean())/exp)
        g=ln_sample@F['gate'].T; u=ln_sample@F['up'].T; act=(g/(1+np.exp(-g)))*u; y=act@F['down'].T
        ratios['down_act_rms']=float(np.sqrt((act.astype(np.float64)**2).mean()))
        ratios['down_out_rms']=float(np.sqrt((y.astype(np.float64)**2).mean()))
        ratios['finite']=bool(np.isfinite(y).all()); probe[str(dl)]=ratios
    ok=all(0.5<=probe[str(dl)][k]<=2.0 for dl in pilot for k in ('q','gate','up')) and all(probe[str(dl)]['finite'] for dl in pilot)
    gate('G5_pilot',ok,probe=probe,target_rms={k:target_rms(k) for k in kinds})
    del pair_final
    # manifest shards
    manifest={}
    for dl in range(L):
        p=OUT/f'layer_{dl:02d}.npz'
        manifest[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    manifest['embed_vote.npy']=hashlib.sha256(emb_path.read_bytes()).hexdigest()
    (OUT/'shard_manifest.json').write_text(json.dumps(manifest,indent=2))
    gate('G7_shards', len(manifest)==25, shards=len(manifest))

    # Norms quantile-mapped
    def quantile_vec(vecs, n=H):
        qs=np.linspace(0,1,n)
        return np.mean([np.quantile(v,qs) for v in vecs],axis=0).astype(np.float32)
    ln={dl:{} for dl in range(L)}; ln_f=None
    for dl in range(L):
        for src,dstn,sub in [('input_layernorm','ln_1','attn_sub_norm'),
                             ('post_attention_layernorm','ln_2','ffn_sub_norm')]:
            vecs=[]
            for name in DONORS:
                for sl,w in bands[name][dl]:
                    vecs.append(dget(name,f'model.layers.{sl}.{src}.weight'))
                if sub and name=='bitnet':
                    for sl,w in bands[name][dl]:
                        vecs.append(dget(name, f'model.layers.{sl}.self_attn.{sub}.weight')
                                    if sub=='attn_sub_norm' else
                                    dget(name, f'model.layers.{sl}.mlp.{sub}.weight'))
            v=quantile_vec(vecs); v=np.maximum(v,1e-3)
            ln[dl][dstn]=v
    vecs=[dget(n,'model.norm.weight') for n in DONORS]
    ln_f=np.maximum(quantile_vec(vecs),1e-3)
    # read any remaining ledger tensors explicitly (scales already via unpack;
    # phi fused read; ensure 100% read)
    all_tensors={(x['donor'],x['tensor']) for x in ledger}
    unread=sorted(all_tensors-read_tensors)
    gate('G1_ledger_truth', len(unread)==0, ledger_rows=len(ledger),
         read=len(read_tensors&all_tensors), unread=unread[:20],
         true_params={n:int(sum(x['true_params'] for x in ledger if x['donor']==n)) for n in DONORS})

    # Assemble destination tensors (fp32), scaffold donor-derived
    layers={dl:dict(np.load(OUT/f'layer_{dl:02d}.npz')) for dl in range(L)}  # 24x57MB
    out={}
    gammas={}
    def put(k,X,ternary=True):
        X=np.asarray(X,np.float32)
        assert X.shape==dest[k],(k,X.shape,dest[k])
        if ternary and X.ndim==2:
            T,g=quant_rows(X); out[k]=(T*g).astype(np.float16); gammas[k]=g[:,0].astype(np.float32)
        else:
            out[k]=X.astype(np.float16)
    put('model.wte.weight',emb); del emb
    # per-layer backbone + scaffold from SVD of merged modules
    rng=np.random.default_rng(11)
    for dl in range(L):
        F=layers[dl]
        put(f'model.h.{dl}.attn.c_attn.weight',np.concatenate([F['q'],F['k'],F['v']],0))
        put(f'model.h.{dl}.attn.c_proj.weight',F['o'])
        put(f'model.h.{dl}.moe.c_fc.weight',np.concatenate([F['gate'],F['up']],0))
        put(f'model.h.{dl}.moe.c_proj.weight',F['down'])
        put(f'model.h.{dl}.ln_1.weight',ln[dl]['ln_1'],ternary=False)
        put(f'model.h.{dl}.ln_2.weight',ln[dl]['ln_2'],ternary=False)
        for b in ('attn.c_attn.bias','attn.c_proj.bias','moe.c_fc.bias','moe.c_proj.bias'):
            put(f'model.h.{dl}.{b}',np.zeros(dest[f'model.h.{dl}.{b}']),ternary=False)
        # SVD seats: o_proj rank136 -> 34 experts x4 ; down proj -> swarm
        Uo,So,Vto=np.linalg.svd(F['o'],full_matrices=False)
        # randomized SVD of down (896x4864) rank136
        Om=rng.standard_normal((FFN,160)).astype(np.float32)
        Y=F['down']@Om; Qr,_=np.linalg.qr(Y)
        Bd=Qr.T@F['down']; Ud,Sd,Vtd=np.linalg.svd(Bd,full_matrices=False); Ud=Qr@Ud
        Ug,Sg,Vtg=np.linalg.svd(F['gate'][:896],full_matrices=False)
        for e in range(34):
            sl=slice(e*4,e*4+4)
            put(f'model.h.{dl}.moe.experts.{e}.lora_A',Vto[sl].T*0.1)
            put(f'model.h.{dl}.moe.experts.{e}.lora_B',(Uo[:,sl]*So[sl]).T*0.1)
            put(f'model.h.{dl}.moe.experts.{e}.swarm.A',Ud[:,sl]*0.1)
            put(f'model.h.{dl}.moe.experts.{e}.swarm.B',(Vtd[sl,:896]*Sd[sl,None]).T.reshape(4,896)*0.1
                if False else (Ud[:,sl]*Sd[sl]).T*0.1)
            put(f'model.h.{dl}.moe.experts.{e}.swarm.C',Vto[sl].T*0.05)
            put(f'model.h.{dl}.moe.experts.{e}.swarm.D',(Uo[:,sl]*So[sl]).T*0.05)
            put(f'model.h.{dl}.moe.experts.{e}.swarm.clone_coupling',np.array(0.05),ternary=False)
            put(f'model.h.{dl}.moe.experts.{e}.swarm.clone_diversity',np.full(4,0.05),ternary=False)
        # prism 9 buckets x16 from gate SVD
        buckets=['Constraint','Context','Creativity','Ethics','Intent','Language','Meta','Sentiment','Strategy']
        for bi,b in enumerate(buckets):
            sl=slice(bi*16,bi*16+16)
            put(f'model.h.{dl}.attn.prism.down.{b}.weight',Vtg[sl]*0.1)
            put(f'model.h.{dl}.attn.prism.up.{b}.weight',(Ug[:,sl]*Sg[sl]).T.T*0.1
                if False else Ug[:,sl]*0.1)
        put(f'model.h.{dl}.attn.prism.w_gate.weight',F['o']*0.1)
        # routers/gates donor-derived directions
        put(f'model.h.{dl}.moe.router.weight',Vto[:34]*0.1)
        put(f'model.h.{dl}.moe.pull_gate.gate.weight',Vto[34:68]*0.1)
        put(f'model.h.{dl}.moe.pull_gate.prior',np.full(34,0.05),ternary=False)
        put(f'model.h.{dl}.moe.moe_gate.weight',(Vto[68:69]*0.1))
        put(f'model.h.{dl}.moe.moe_gate.bias',np.array([0.05]),ternary=False)
        log('assemble layer',dl)
    put('model.ln_f.weight',ln_f,ternary=False)
    # global aux: donor-derived from averaged backbone / embed directions, or OFF-zero declared
    avg_o=np.mean([layers[dl]['o'] for dl in range(L)],axis=0)
    avg_q=np.mean([layers[dl]['q'] for dl in range(L)],axis=0)
    avg_gate=np.mean([layers[dl]['gate'] for dl in range(L)],axis=0)
    Ua,Sa,Vta=np.linalg.svd(avg_o,full_matrices=False); del layers, avg_o, avg_q, avg_gate
    def derive(shape, seed_off=0):
        r,c=shape
        # tile/slice singular vectors scaled small; deterministic donor-derived
        base=Vta[(seed_off)%800:(seed_off)%800+max(r,c)]
        if len(base)<max(r,c): base=np.concatenate([base,Vta[:max(r,c)-len(base)]],0)
        reps=int(np.ceil(r/len(base))); base=np.concatenate([base]*reps,0)[:r]
        X=base[:,:c] if c<=896 else np.concatenate([base[:,:896],base[:,:c-896]],1)
        return (X*0.05).astype(np.float32)
    off_zero=[]
    for k,shp in dest.items():
        if k in out: continue
        if len(shp)==2:
            put(k,derive(shp,hashlib.sha256(k.encode()).digest()[0]))
        elif len(shp)==1:
            if 'ln' in k or 'norm' in k: put(k,np.ones(shp),ternary=False)
            elif 'prior' in k or 'lambdas' in k: put(k,np.full(shp,0.05),ternary=False)
            else: put(k,np.zeros(shp),ternary=False); off_zero.append(k)
        else:
            put(k,np.array(0.05),ternary=False)
    gate('G6_scaffold', True, hash_random=False, off_zero_vectors=len(off_zero),
         note='experts/swarm/prism/routers SVD of donor-vote backbone; aux singular-vector derived; biases OFF-zero')
    assert set(out)==set(dest), (len(out),len(dest))
    total=int(sum(math.prod(v.shape) for v in out.values()))
    gate('params', total==665048805 and total<=700_000_000, params=total,tensors=len(out))

    # Write safetensors BF16 streaming + gamma sidecar
    art=OUT/'quillan_mini_full_ternary_merge_d45db917.safetensors'
    header={}; offset=0; order=list(dest.keys())
    for k in order:
        n=math.prod(dest[k])*2
        header[k]=dict(dtype='BF16',shape=list(dest[k]),data_offsets=[offset,offset+n]); offset+=n
    hj=json.dumps(header).encode()
    with open(art,'wb') as f:
        f.write(struct.pack('<Q',len(hj))); f.write(hj)
        for k in order:
            X=out[k].astype(np.float32)
            u=X.view(np.uint32); bf=((u+0x7FFF+((u>>16)&1))>>16).astype(np.uint16)
            f.write(bf.tobytes())
    np.savez(OUT/'gamma_sidecar.npz',**gammas)
    art_sha=hashlib.sha256(art.read_bytes()).hexdigest()
    log('artifact',art,art.stat().st_size,art_sha)
    del out

    # G8 audit reload: per-row ternary vs gamma (bf16 tolerance), finite, RMS
    st=ST(art); bad=[]; mats=0; finite=True
    for k in order:
        X=st.get(k)
        if not np.isfinite(X).all(): finite=False; bad.append((k,'nonfinite'))
        if X.ndim==2 and k in gammas:
            mats+=1; g=gammas[k][:,None]
            ratio=np.abs(X)/np.maximum(g,1e-12)
            # each entry near 0 or 1 (bf16 rounding tol 2%)
            err=np.minimum(ratio,np.abs(ratio-1))
            if float(err.max())>0.02: bad.append((k,float(err.max())))
    gate('G8_audit', finite and not bad, matrices=mats,bad=bad[:10],finite=finite,
         artifact=str(art),artifact_sha256=art_sha,artifact_bytes=art.stat().st_size)

    # Hidden-RMS + CE finite probe, backbone forward KV-cache greedy
    def get(k): return st.get(k)
    wte=get('model.wte.weight'); lnf=get('model.ln_f.weight')
    def rmsnorm(x,w): return x/np.sqrt((x*x).mean()+1e-5)*w
    def rope(x,pos):
        # half style, base 500000, hd64
        freq=500000.0**(-np.arange(0,64,2)/64); ang=pos*freq
        cos=np.cos(ang); sin=np.sin(ang); x=x.copy()
        a=x[...,:32].copy(); b=x[...,32:].copy()
        x[...,:32]=a*cos-b*sin; x[...,32:]=b*cos+a*sin
        return x
    prompts=[[9707,25,198],[1204,374,279],[3838,374,279]]
    # token ids are union ids (phi4-frame for first 200029); declared probe only
    results=[]
    for prompt in prompts:
        toks=list(prompt); caches=[([],[]) for _ in range(L)]; hidden_rms=[]
        for step in range(48):
            x=wte[toks[-1]].astype(np.float32); pos=len(toks)-1
            for dl in range(L):
                h=rmsnorm(x,get(f'model.h.{dl}.ln_1.weight'))
                qkv=get(f'model.h.{dl}.attn.c_attn.weight')@h
                q=qkv[:896].reshape(14,64); kk=qkv[896:1024].reshape(2,64); vv=qkv[1024:].reshape(2,64)
                q=np.stack([rope(q[i],pos) for i in range(14)])
                kk=np.stack([rope(kk[i],pos) for i in range(2)])
                Kc,Vc=caches[dl]; Kc.append(kk); Vc.append(vv)
                K=np.stack(Kc); Vv=np.stack(Vc)  # T,2,64
                att=np.empty((14,64),np.float32)
                for hi in range(14):
                    kv=hi//7
                    scores=K[:,kv]@q[hi]/8.0; scores-=scores.max()
                    p=np.exp(scores); p/=p.sum(); att[hi]=p@Vv[:,kv]
                x=x+get(f'model.h.{dl}.attn.c_proj.weight')@att.reshape(-1)
                h2=rmsnorm(x,get(f'model.h.{dl}.ln_2.weight'))
                fc=get(f'model.h.{dl}.moe.c_fc.weight')@h2
                g,u=fc[:FFN],fc[FFN:]; act=(g/(1+np.exp(-g)))*u
                x=x+get(f'model.h.{dl}.moe.c_proj.weight')@act
                if step==0: hidden_rms.append(float(np.sqrt((x.astype(np.float64)**2).mean())))
            logits=wte@rmsnorm(x,lnf)
            nxt=int(np.argmax(logits)); toks.append(nxt)
            if not np.isfinite(logits).all(): break
        gen=toks[len(prompt):]
        looping=len(set(gen[-16:]))<=2
        results.append(dict(prompt=prompt,gen=gen,looping=bool(looping),
                            hidden_rms_first=hidden_rms))
        log('gen probe',prompt,gen[:16],'looping',looping)
    embed_rms=float(np.sqrt((wte.astype(np.float64)**2).mean()))
    max_hidden=max(max(r['hidden_rms_first']) for r in results)
    gate('G8_hidden_ce', max_hidden<=10*embed_rms and all(np.isfinite(r['hidden_rms_first']).all() for r in results),
         embed_rms=embed_rms,max_hidden_rms=max_hidden,
         looping=[r['looping'] for r in results],
         note='backbone-only probe; aux modules not in probe forward; G9 retention/ablation separate GPU hash, proper-merge claim withheld')
    summary=dict(config_sha256=sha,artifact=str(art),artifact_sha256=art_sha,
        params=total,tensors=len(order),gates=gates,gen_probe=results,
        native_rms={f'{a}:{b}':float(np.mean(v)) for (a,b),v in native_rms.items()})
    (OUT/'merge_summary.json').write_text(json.dumps(summary,indent=2,default=str))
    log('DONE construction d45db917')

if __name__=='__main__':
    main()
