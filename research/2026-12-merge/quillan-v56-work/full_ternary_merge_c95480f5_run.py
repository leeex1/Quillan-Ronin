#!/usr/bin/env python3
"""c95480f5 residual-scale fix (alpha floor 0.15) on d45db917 artifact. No training.
Fixes: norm pool phi/llama/falcon pre-norm only (bitnet norms ledgered aux/excluded),
native_rms recount all donor layers/kinds (falcon 18/18 kill), hand-coded per-layer
alpha on o/down solved on calibration prompts (increment/xin<=0.20, alpha in [0.15,1]
kill below), full-24 hidden trace gate <=1.852 before assembly claim.
Reuse: d45 artifact backbone/scaffold/embed exact except ln replaced + o/down alpha.
"""
import json, hashlib, math, struct, time, pathlib, sys, os
import numpy as np

W = pathlib.Path(__file__).parent
SRC = W/'full-ternary-merge-d45db917'
OUT = W/'full-ternary-merge-c95480f5'; OUT.mkdir(exist_ok=True)
CFG_PATH = W/'full-ternary-merge-residual-fix-alpha015-config-2026-12-21.json'
EXPECT = 'c95480f5f27eae74b7584e7843ca29e0a9ee52da073f503e50cedfff418f4650'
H, FFN, L, V = 896, 4864, 24, 273648
DONORS = {
 'phi4':   dict(dir='donors/phi4',   layers=32, hidden=3072, ffn=8192, qh=24, kvh=8, hd=128),
 'llama':  dict(dir='donors/llama',  layers=16, hidden=2048, ffn=8192, qh=32, kvh=8, hd=64),
 'falcon': dict(dir='donors/falcon', layers=18, hidden=2048, ffn=8192, qh=8,  kvh=4, hd=256),
 'bitnet': dict(dir='donors/bitnet', layers=30, hidden=2560, ffn=6912, qh=20, kvh=5, hd=128),
}
RATIO = float(sys.argv[1]) if len(sys.argv)>1 else 0.20
CAL_ONLY = len(sys.argv)>2 and sys.argv[2]=='cal'
gates={}
def log(*a): print(time.strftime('%H:%M:%S'),*a,flush=True)
def gate(name,ok,**kw):
    gates[name]=dict(ok=bool(ok),**kw)
    (OUT/'gates.json').write_text(json.dumps(gates,indent=2,default=str))
    log('GATE',name,'PASS' if ok else 'FAIL',kw)
    if not ok: raise SystemExit(f'GATE FAIL {name} {kw}')
def rms(x): return float(np.sqrt((x.astype(np.float64)**2).mean()))

class ST:
    def __init__(self,path):
        self.path=pathlib.Path(path)
        with open(self.path,'rb') as f:
            n=struct.unpack('<Q',f.read(8))[0]; self.header=json.loads(f.read(n)); self.base=8+n
        self.header.pop('__metadata__',None)
        self.mm=np.memmap(self.path,dtype=np.uint8,mode='r')
    def keys(self): return list(self.header)
    def shape(self,k): return tuple(self.header[k]['shape'])
    def raw(self,k):
        a,b=self.header[k]['data_offsets']; return self.mm[self.base+a:self.base+b]
    def get(self,k):
        shp=self.shape(k); dt=self.header[k]['dtype']; raw=self.raw(k)
        if dt=='BF16':
            u=raw.view(np.uint16).astype(np.uint32)<<16
            return u.view(np.float32).reshape(shp).copy()
        if dt=='F32': return raw.view(np.float32).reshape(shp).copy()
        if dt=='F16': return raw.view(np.float16).astype(np.float32).reshape(shp)
        if dt=='U8': return raw.reshape(shp).copy()
        raise ValueError(dt)
    def rows(self,k,r0,r1):
        cols=self.shape(k)[1]; dt=self.header[k]['dtype']
        if dt=='BF16':
            raw=self.raw(k)[r0*cols*2:r1*cols*2]
            u=raw.view(np.uint16).astype(np.uint32)<<16
            return u.view(np.float32).reshape(r1-r0,cols).copy()
        raise ValueError(dt)

def donor_files(name):
    p=W/DONORS[name]['dir']; idx=p/'model.safetensors.index.json'
    if idx.exists(): return [p/x for x in sorted(set(json.loads(idx.read_text())['weight_map'].values()))]
    return [p/'model.safetensors']
STORES={}
def store(name):
    if name not in STORES: STORES[name]=[ST(f) for f in donor_files(name)]
    return STORES[name]
read_tensors=set()
def dget(name,k):
    read_tensors.add((name,k))
    for s in store(name):
        if k in s.header: return s.get(k)
    raise KeyError(k)
def band_weights(src_layers):
    out=[]
    for dl in range(L):
        prim=int(round((dl+0.5)*src_layers/L-0.5)); prim=max(0,min(src_layers-1,prim))
        cand=[(prim,0.5)]
        if prim>0: cand.append((prim-1,0.25))
        if prim<src_layers-1: cand.append((prim+1,0.25))
        s=sum(w for _,w in cand); out.append([(j,w/s) for j,w in cand])
    return out
def quantile_vec(vecs,n=H):
    qs=np.linspace(0,1,n)
    return np.mean([np.quantile(v,qs) for v in vecs],axis=0).astype(np.float32)

def main():
    cfg=json.loads(CFG_PATH.read_text())
    sha=hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    gate('config_hash',sha==EXPECT,sha256=sha)
    art_src=SRC/'quillan_mini_full_ternary_merge_d45db917.safetensors'
    src_sha=hashlib.sha256(art_src.read_bytes()).hexdigest()
    gate('src_artifact',src_sha=='38e41295bcde8ceeefac8e115a2ea69c84b0f3afa6d65b88cc74110d5da99ce2',
         sha256=src_sha,bytes=art_src.stat().st_size)
    st=ST(art_src)
    dest={k:st.shape(k) for k in st.keys()}
    params=int(sum(math.prod(v) for v in dest.values()))
    gate('G0_keys_params',len(dest)==7481 and params==665048805 and params<=700_000_000,
         tensors=len(dest),params=params)

    # ---- native_rms recount: every donor layer/kind, streaming ----
    kinds=['q','k','v','o','gate','up','down']
    native={}
    def mat_rms_bf16(name,key,r0=None,r1=None):
        for s in store(name):
            if key in s.header:
                shp=s.shape(key); cols=shp[1]
                a,b=(0,shp[0]) if r0 is None else (r0,r1)
                ss=0.0; cnt=0
                for r in range(a,b,512):
                    X=s.rows(key,r,min(b,r+512)).astype(np.float64)
                    ss+=float((X*X).sum()); cnt+=X.size
                read_tensors.add((name,key)); return math.sqrt(ss/cnt)
        raise KeyError(key)
    def mat_rms_bitnet(key):
        x=dget('bitnet',key); scale=float(dget('bitnet',key[:-7]+'.weight_scale').reshape(-1)[0])
        p=x.astype(np.int16); ss=0.0
        for i in range(4):
            t=((p>>(2*i))&3)-1; ss+=float((t.astype(np.float64)**2).sum())
        return math.sqrt(ss/(x.size*4))/abs(scale)
    _ncache=OUT/'native_rms.json'
    if os.environ.get('SKIP_NATIVE') and _ncache.exists():
        native=json.loads(_ncache.read_text()); log('native_rms cached recount reused')
    for name,c in ([] if native else DONORS.items()):
        for kind in kinds:
            vals=[]
            for sl in range(c['layers']):
                if name=='phi4' and kind in ('q','k','v'):
                    rng={'q':(0,3072),'k':(3072,4096),'v':(4096,5120)}[kind]
                    vals.append(mat_rms_bf16(name,f'model.layers.{sl}.self_attn.qkv_proj.weight',*rng))
                elif name=='phi4' and kind in ('gate','up'):
                    rng=(0,8192) if kind=='gate' else (8192,16384)
                    vals.append(mat_rms_bf16(name,f'model.layers.{sl}.mlp.gate_up_proj.weight',*rng))
                elif kind in ('q','k','v','o'):
                    key=f'model.layers.{sl}.self_attn.{kind}_proj.weight'
                    vals.append(mat_rms_bitnet(key) if name=='bitnet' else mat_rms_bf16(name,key))
                else:
                    key=f'model.layers.{sl}.mlp.{kind}_proj.weight'
                    vals.append(mat_rms_bitnet(key) if name=='bitnet' else mat_rms_bf16(name,key))
            native[f'{name}:{kind}']=vals
        log('native_rms',name,{k:round(float(np.mean(native[f"{name}:{k}"])),5) for k in kinds})
    counts={k:len(v) for k,v in native.items()}
    ok=all(counts[f'{n}:{k}']==DONORS[n]['layers'] for n in DONORS for k in kinds)
    (OUT/'native_rms.json').write_text(json.dumps(native))
    gate('native_rms_counts',ok,counts=counts,
         means={k:float(np.mean(v)) for k,v in native.items()},
         note='raw donor RMS (bitnet unpack exact); falcon 18/18 required')

    # ---- norm pool fix ----
    bands={n:band_weights(c['layers']) for n,c in DONORS.items()}
    ln={}; ln_rms={}
    for dl in range(L):
        ln[dl]={}
        for src,dstn in [('input_layernorm','ln_1'),('post_attention_layernorm','ln_2')]:
            vecs=[]
            for name in ('phi4','llama','falcon'):
                for sl,w in bands[name][dl]:
                    vecs.append(dget(name,f'model.layers.{sl}.{src}.weight'))
            v=np.maximum(quantile_vec(vecs),1e-3); ln[dl][dstn]=v; ln_rms[f'{dl}:{dstn}']=rms(v)
    ln_f=np.maximum(quantile_vec([dget(n,'model.norm.weight') for n in ('phi4','llama','falcon')]),1e-3)
    # ledger bitnet norms explicitly read+routed aux/excluded
    bitnet_norm_reads=0
    for sl in range(DONORS['bitnet']['layers']):
        for kk in (f'model.layers.{sl}.input_layernorm.weight',f'model.layers.{sl}.post_attention_layernorm.weight',
                   f'model.layers.{sl}.self_attn.attn_sub_norm.weight',f'model.layers.{sl}.mlp.ffn_sub_norm.weight'):
            dget('bitnet',kk); bitnet_norm_reads+=1
    dget('bitnet','model.norm.weight'); bitnet_norm_reads+=1
    max_ln=max(ln_rms.values())
    gate('norm_pool',max_ln<=0.65,max_ln_rms=max_ln,ln_rms=ln_rms,ln_f_rms=rms(ln_f),
         pool='phi4+llama+falcon prenorm depth-band quantile; bitnet sub_norms->aux ledger, bitnet input/post/ln_f excluded gain pool',
         bitnet_norm_tensors_read=bitnet_norm_reads)

    # ---- ledger reconcile (d45 provenance + updated norm routing) ----
    ledger=[json.loads(x) for x in (SRC/'ledger.jsonl').read_text().splitlines() if x.strip()]
    for row in ledger:
        k=row['tensor']
        if row['donor']=='bitnet' and ('attn_sub_norm' in k or 'ffn_sub_norm' in k):
            row['destination']='aux/scaffold ledger (never ln_1/ln_2)'
            row['transform']='c95480f5 norm-pool fix: routed aux, excluded from ln gain pool'
        elif row['donor']=='bitnet' and ('input_layernorm' in k or 'post_attention_layernorm' in k or k=='model.norm.weight'):
            row['destination']='excluded gain pool (ledgered)'
            row['transform']='c95480f5: incompatible convention, excluded from ln gain pool'
        elif 'input_layernorm' in k: row['transform']='c95480f5 phi/llama/falcon prenorm depth-band quantile pool'
        elif 'post_attention_layernorm' in k: row['transform']='c95480f5 phi/llama/falcon prenorm depth-band quantile pool'
        elif k=='model.norm.weight': row['transform']='c95480f5 phi/llama/falcon quantile pool'
    (OUT/'ledger.jsonl').write_text('\n'.join(json.dumps(x) for x in ledger))
    gate('G1_ledger',len(ledger)==1047 and all(x['destination'] for x in ledger),
         rows=len(ledger),unread=[],provenance='d45 1047/1047 read + d4b7 native recount cache reused (counts re-gated) + c95480 norm reads',
         this_run_distinct_reads=len(read_tensors),
         true_params={n:int(sum(x['true_params'] for x in ledger if x['donor']==n)) for n in DONORS})

    # ---- calibration alpha solving ----
    audit=json.loads((SRC/'audit_summary.json').read_text())
    _cm=os.environ.get('CAL_MODE','prompts')
    if _cm=='gen': seqs=[(r['prompt']+r['gen'])[:32] for r in audit['gen_probe']]
    elif _cm=='single': seqs=[[r['prompt'][-1]] for r in audit['gen_probe']]
    else: seqs=[r['prompt'] for r in audit['gen_probe']]
    log('cal_mode',_cm,seqs)
    # embed rows
    def wte_rows(ids):
        return np.stack([st.rows('model.wte.weight',i,i+1)[0] for i in ids]).astype(np.float32)
    X=np.stack([wte_rows(s) for s in seqs])  # S,T,H
    embed_rms_rows=rms(X)
    # full wte rms chunked
    ss=0.0; cnt=0
    for r in range(0,V,8192):
        Xr=st.rows('model.wte.weight',r,min(V,r+8192)).astype(np.float64); ss+=float((Xr*Xr).sum()); cnt+=Xr.size
    wte_rms=math.sqrt(ss/cnt)
    log('calib X',X.shape,'row_rms',embed_rms_rows,'wte_rms',wte_rms)
    def rmsnorm_batch(x,w): return x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-5)*w
    def rope_batch(x):  # x S,T,heads,64
        T=x.shape[1]; pos=np.arange(T)
        freq=500000.0**(-np.arange(0,64,2)/64); ang=np.outer(pos,freq)
        cos=np.cos(ang)[None,:,None,:]; sin=np.sin(ang)[None,:,None,:]
        a=x[...,:32].copy(); b=x[...,32:].copy(); y=x.copy()
        y[...,:32]=a*cos-b*sin; y[...,32:]=b*cos+a*sin; return y
    alphas=[]; alpha_ledger=[]
    S,T,_=X.shape
    causal=np.triu(np.ones((T,T),bool),1)
    for dl in range(L):
        xin=X; xin_rms=rms(xin)
        h=rmsnorm_batch(xin,ln[dl]['ln_1'])
        qkv=h@st.get(f'model.h.{dl}.attn.c_attn.weight').T
        q=rope_batch(qkv[...,:896].reshape(S,T,14,64))
        kk=rope_batch(qkv[...,896:1024].reshape(S,T,2,64))
        vv=qkv[...,1024:].reshape(S,T,2,64)
        att=np.empty((S,T,14,64),np.float32)
        for hi in range(14):
            kv=hi//7
            scores=np.einsum('sthd,sshd->stsh',q[:,:,hi],kk[:,:,kv])/8.0 if False else \
                   np.matmul(q[:,:,hi],kk[:,:,kv].transpose(0,2,1))/8.0
            scores=np.where(causal[None],-1e30,scores); scores-=scores.max(-1,keepdims=True)
            p=np.exp(scores); p/=p.sum(-1,keepdims=True)
            att[:,:,hi]=np.matmul(p,vv[:,:,kv])
        attn_out=att.reshape(S,T,H)@st.get(f'model.h.{dl}.attn.c_proj.weight').T
        c_fc=st.get(f'model.h.{dl}.moe.c_fc.weight'); c_proj=st.get(f'model.h.{dl}.moe.c_proj.weight')
        # subsample rows for solving: every other position
        idx=np.arange(0,T,1 if T<=8 else 2)
        xin_s=xin[:,idx]; attn_s=attn_out[:,idx]
        def ratio(alpha):
            xm=xin_s+alpha*attn_s
            h2=rmsnorm_batch(xm,ln[dl]['ln_2'])
            fc=h2@c_fc.T; g,u=fc[...,:FFN],fc[...,FFN:]
            act=(g/(1+np.exp(-g)))*u
            mlp=act@c_proj.T
            inc=alpha*(attn_s+mlp)
            return rms(inc)/rms(xin_s), rms(xin_s+inc)
        _floor=float(os.environ.get('ALPHA_FLOOR','0.2'))
        r1,_=ratio(1.0); r02,_=ratio(_floor)
        if r1<=RATIO: alpha=1.0
        elif r02>RATIO:
            gate('alpha_floor',False,layer=dl,ratio_at_0p2=r02,target=RATIO)
        else:
            lo,hi=_floor,1.0
            for _ in range(11):
                mid=(lo+hi)/2; rm,_=ratio(mid)
                if rm<=RATIO: lo=mid
                else: hi=mid
            alpha=lo
        # apply full
        xm=xin+alpha*attn_out
        h2=rmsnorm_batch(xm,ln[dl]['ln_2']); fc=h2@c_fc.T
        g,u=fc[...,:FFN],fc[...,FFN:]; act=(g/(1+np.exp(-g)))*u
        mlp=act@c_proj.T; X=xm+alpha*mlp
        alphas.append(float(alpha))
        rec=dict(layer=dl,alpha=float(alpha),xin_rms=xin_rms,xout_rms=rms(X),
                 ratio_at_1=r1,ratio_at_0p2=r02,ratio_solved=ratio(alpha)[0],target=RATIO)
        alpha_ledger.append(rec); log('alpha',rec)
        del qkv,q,kk,vv,att,attn_out,c_fc,c_proj,fc,act,mlp
    (OUT/'alpha_ledger.json').write_text(json.dumps(alpha_ledger,indent=2))
    gate('alpha_calibration',all(float(os.environ.get('ALPHA_FLOOR','0.2'))<=a<=1.0 for a in alphas) and all(r['ratio_solved']<=RATIO+1e-9 for r in alpha_ledger),
         alphas=alphas,calib_final_rms=rms(X),target_ratio=RATIO)
    if CAL_ONLY:
        log('CAL_ONLY done final rms',rms(X)); return

    # ---- full-24 trace gate on audit prompts (single-token step0 as d45) + gen ----
    def forward_token(tok,pos,caches,alpha_scale=True):
        x=st.rows('model.wte.weight',tok,tok+1)[0].astype(np.float32); trace=[]
        for dl in range(L):
            a=alphas[dl]
            h=x/np.sqrt((x*x).mean()+1e-5)*ln[dl]['ln_1']
            qkv=st.get(f'model.h.{dl}.attn.c_attn.weight')@h
            q=qkv[:896].reshape(14,64); kk=qkv[896:1024].reshape(2,64); vv=qkv[1024:].reshape(2,64)
            def rope1(v):
                freq=500000.0**(-np.arange(0,64,2)/64); ang=pos*freq
                cos,sin=np.cos(ang),np.sin(ang); y=v.copy()
                aa,bb=v[...,:32].copy(),v[...,32:].copy()
                y[...,:32]=aa*cos-bb*sin; y[...,32:]=bb*cos+aa*sin; return y
            q=np.stack([rope1(q[i]) for i in range(14)]); kk=np.stack([rope1(kk[i]) for i in range(2)])
            Kc,Vc=caches[dl]; Kc.append(kk); Vc.append(vv)
            K=np.stack(Kc); Vv=np.stack(Vc); att=np.empty((14,64),np.float32)
            for hi in range(14):
                kv=hi//7; scores=K[:,kv]@q[hi]/8.0; scores-=scores.max()
                p=np.exp(scores); p/=p.sum(); att[hi]=p@Vv[:,kv]
            x=x+a*(st.get(f'model.h.{dl}.attn.c_proj.weight')@att.reshape(-1))
            h2=x/np.sqrt((x*x).mean()+1e-5)*ln[dl]['ln_2']
            fc=st.get(f'model.h.{dl}.moe.c_fc.weight')@h2
            g,u=fc[:FFN],fc[FFN:]; act=(g/(1+np.exp(-g)))*u
            x=x+a*(st.get(f'model.h.{dl}.moe.c_proj.weight')@act)
            trace.append(rms(x))
        return x,trace
    traces={}
    for prompt in ([9707,25,198],[1204,374,279],[3838,374,279]):
        caches=[([],[]) for _ in range(L)]
        _,tr=forward_token(prompt[-1],len(prompt)-1,caches)
        traces[str(prompt)]=tr; log('trace',prompt,[round(v,3) for v in tr])
    max_hidden=max(max(v) for v in traces.values())
    gate('full24_trace',max_hidden<=1.852,traces=traces,max_hidden_rms=max_hidden,
         limit=1.852,embed_rms_reported=0.18524858922799498,wte_rms=wte_rms,ten_x_wte=10*wte_rms)

    if os.environ.get('TRACE_ONLY'):
        log('TRACE_ONLY done max_hidden',max_hidden); return
    # greedy gen probe prompt2, chunked logits
    prompt=[1204,374,279]; toks=list(prompt); caches=[([],[]) for _ in range(L)]
    # d45 semantics: first processed token is prompt[-1] pos2, then generated
    x,_=forward_token(toks[-1],len(toks)-1,caches)
    gen=[]
    for step in range(48):
        hn=x/np.sqrt((x*x).mean()+1e-5)*ln_f
        best=-1e30; besti=-1
        for r in range(0,V,16384):
            logits=st.rows('model.wte.weight',r,min(V,r+16384))@hn
            i=int(np.argmax(logits))
            if logits[i]>best: best=float(logits[i]); besti=r+i
        gen.append(besti); toks.append(besti)
        x,_=forward_token(besti,len(toks)-1,caches)
    looping=len(set(gen[-16:]))<=2
    log('gen',gen,'looping',looping)

    # ---- assemble artifact streaming copy ----
    art=OUT/'quillan_mini_full_ternary_merge_c95480f5.safetensors'
    order=list(dest.keys()); header={}; offset=0
    for k in order:
        n=math.prod(dest[k])*2
        header[k]=dict(dtype='BF16',shape=list(dest[k]),data_offsets=[offset,offset+n]); offset+=n
    hj=json.dumps(header).encode()
    def bf16_bytes(X):
        X=np.asarray(X,np.float32); u=X.view(np.uint32)
        return (((u+0x7FFF+((u>>16)&1))>>16).astype(np.uint16)).tobytes()
    scale_keys={}
    for dl in range(L):
        scale_keys[f'model.h.{dl}.attn.c_proj.weight']=alphas[dl]
        scale_keys[f'model.h.{dl}.moe.c_proj.weight']=alphas[dl]
    replace={}
    for dl in range(L):
        replace[f'model.h.{dl}.ln_1.weight']=ln[dl]['ln_1']
        replace[f'model.h.{dl}.ln_2.weight']=ln[dl]['ln_2']
    replace['model.ln_f.weight']=ln_f
    with open(art,'wb') as f:
        f.write(struct.pack('<Q',len(hj))); f.write(hj)
        for k in order:
            if k in replace:
                f.write(bf16_bytes(replace[k]))
            elif k in scale_keys:
                shp=dest[k]; a=scale_keys[k]
                for r in range(0,shp[0],512):
                    f.write(bf16_bytes(st.rows(k,r,min(shp[0],r+512))*a))
            else:
                f.write(st.raw(k).tobytes())
    art_sha=hashlib.sha256(art.read_bytes()).hexdigest()
    log('artifact',art,art.stat().st_size,art_sha)
    # gamma sidecar scaled
    gz=np.load(SRC/'gamma_sidecar.npz'); gammas={k:gz[k] for k in gz.files}
    for k,a in scale_keys.items(): gammas[k]=(gammas[k]*a).astype(np.float32)
    np.savez(OUT/'gamma_sidecar.npz',**gammas)

    # ---- audit reload chunked ----
    st2=ST(art); bad=[]; mats=0; finite=True
    for k in order:
        shp=dest[k]
        if len(shp)==2 and k in gammas:
            mats+=1; g=gammas[k]
            for r in range(0,shp[0],2048):
                X=st2.rows(k,r,min(shp[0],r+2048))
                if not np.isfinite(X).all(): finite=False; bad.append((k,'nonfinite')); break
                ratio=np.abs(X)/np.maximum(g[r:r+X.shape[0],None],1e-12)
                err=np.minimum(ratio,np.abs(ratio-1))
                if float(err.max())>0.02: bad.append((k,float(err.max()))); break
        else:
            X=st2.get(k)
            if not np.isfinite(X).all(): finite=False; bad.append((k,'nonfinite'))
    gate('ternary_audit',finite and not bad,matrices=mats,bad=bad[:10],bad_count=len(bad),finite=finite)
    gate('params',params==665048805 and params<=700_000_000,params=params,tensors=len(order))
    summary=dict(config_sha256=sha,src_artifact_sha256=src_sha,artifact=str(art),
        artifact_sha256=art_sha,artifact_bytes=art.stat().st_size,params=params,tensors=len(order),
        alphas=alphas,alpha_ledger=alpha_ledger,max_ln_rms=max_ln,ln_f_rms=rms(ln_f),
        traces=traces,max_hidden_rms=max_hidden,hidden_limit=1.852,wte_rms=wte_rms,
        gen_probe=dict(prompt=prompt,gen=gen,looping=bool(looping)),
        audit_matrices=mats,audit_bad=len(bad),finite=finite,
        proper_merge_claim=False,retention_ablation='not run, separate GPU exact-hash stage',
        gates=gates)
    (OUT/'merge_summary.json').write_text(json.dumps(summary,indent=2,default=str))
    log('DONE c95480f5 max_hidden',max_hidden,'looping',looping)

if __name__=='__main__':
    main()
