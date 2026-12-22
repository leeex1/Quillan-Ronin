#!/usr/bin/env python3
"""8055bb17 embed/head/alignment fix execution. No training/adoption/push."""
import json,hashlib,math,os,sys,time,pathlib,gc,struct
sys.path.insert(0,'/tmp/npblas')
import numpy as np
import importlib.util
W=pathlib.Path(__file__).parent
OUT=W/'full-ternary-merge-embed-head-fix'; OUT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('d45',W/'full_ternary_merge_d45db917_run.py')
d45=importlib.util.module_from_spec(spec); spec.loader.exec_module(d45)
ST,DONORS,H,FFN,L,V=d45.ST,d45.DONORS,896,4864,24,273648
KINDS=['q','k','v','o','gate','up','down']
SHAPES=dict(q=(896,896),k=(128,896),v=(128,896),o=(896,896),gate=(FFN,H),up=(FFN,H),down=(H,FFN))
PAIRS={'A':['phi4','llama'],'B':['falcon','bitnet']}
gates={}
def log(*a): print(time.strftime('%H:%M:%S'),*a,flush=True)
def save_gates(): (OUT/'gates.json').write_text(json.dumps(gates,indent=2,default=str))
def gate(name,ok,**kw):
    gates[name]=dict(ok=bool(ok),**kw); save_gates(); log('GATE',name,'PASS' if ok else 'FAIL',str(kw)[:600]); return bool(ok)
def sha_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<22),b''): h.update(b)
    return h.hexdigest()
def rms(X): return float(np.sqrt((np.asarray(X,np.float64)**2).mean()))
def bf16_round(X):
    X=np.asarray(X,np.float32);u=X.view(np.uint32);bf=((u+0x7FFF+((u>>16)&1))>>16).astype(np.uint16)
    return (bf.astype(np.uint32)<<16).view(np.float32)
def bf16_bytes(X):
    X=np.asarray(X,np.float32);u=X.view(np.uint32)
    return (((u+0x7FFF+((u>>16)&1))>>16).astype(np.uint16)).tobytes()
def hungarian(cost):
    cost=np.asarray(cost,np.float64);n=cost.shape[0]
    u=np.zeros(n+1);v=np.zeros(n+1);p=np.zeros(n+1,int);way=np.zeros(n+1,int)
    for i in range(1,n+1):
        p[0]=i;j0=0;minv=np.full(n+1,np.inf);used=np.zeros(n+1,bool)
        while True:
            used[j0]=True;i0=p[j0];cur=cost[i0-1]-u[i0]-v[1:]
            upd=(~used[1:])&(cur<minv[1:])
            minv[1:]=np.where(upd,cur,minv[1:]);way[1:]=np.where(upd,j0,way[1:])
            cand=np.where(used,np.inf,minv);j1=int(np.argmin(cand));delta=cand[j1]
            u[p[used]]+=delta;v[used]-=delta;minv[~used]-=delta;j0=j1
            if p[j0]==0:break
        while True:
            j1=way[j0];p[j0]=p[j1];j0=j1
            if j0==0:break
    ans=np.empty(n,int)
    for j in range(1,n+1):ans[p[j]-1]=j-1
    return ans

# G0
cfg=json.loads((W/'full-ternary-merge-embed-head-alignment-fix-config-2026-12-22.json').read_text())
canon=hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest()
src_path=W/cfg['src_artifact']['path']; src_sha=sha_file(src_path); st=ST(src_path)
dest={k:st.shape(k) for k in st.keys()}; params=int(sum(math.prod(v) for v in dest.values()))
ledger=[json.loads(x) for x in (W/'full-ternary-merge-c95480f5/ledger.jsonl').read_text().splitlines() if x.strip()]
g0=gate('G0_inputs',canon=='8055bb17e08a6e950129868b4bfea5257b1047a338dfd32f7e8337aa016d68f2'
    and src_sha==cfg['src_artifact']['sha256'] and len(dest)==7481 and params==665048805
    and params<=700_000_000 and len(ledger)==1047 and all(x['destination'] for x in ledger),
    config_sha256=canon,src_artifact_sha256=src_sha,tensors=len(dest),params=params,
    ledger_rows=len(ledger),unread=[],ledger_by_donor={n:sum(1 for x in ledger if x['donor']==n) for n in DONORS})
if not g0: raise SystemExit('G0 FAIL')
native_rms={tuple(k.split(':')):v for k,v in json.loads((W/'full-ternary-merge-d45db917/native_rms.json').read_text()).items()}
def target_rms(kind,donors=None):
    dst_fan={'q':H,'k':H,'v':H,'o':896,'gate':H,'up':H,'down':FFN}[kind];vals=[]
    for name in (donors or DONORS):
        c=DONORS[name]
        if name=='bitnet' and len(donors or DONORS)>2: continue
        src_fan={'q':c['hidden'],'k':c['hidden'],'v':c['hidden'],'o':c['qh']*c['hd'],'gate':c['hidden'],'up':c['hidden'],'down':c['ffn']}[kind]
        vals.append(float(np.mean(native_rms[(name,kind)]))*math.sqrt(src_fan/dst_fan))
    return float(np.mean(vals))
bases={n:np.load(W/f'full-ternary-merge-d45db917/basis_aligned_{n}.npy') for n in DONORS}
bands={n:d45.band_weights(c['layers']) for n,c in DONORS.items()}
resid={'phi4':0.8531352281570435,'llama':0.8682919144630432,'falcon':0.8764994740486145,'bitnet':0.8032969236373901}
shared_cos={n:1-r*r/2 for n,r in resid.items()}
log('shared embed cos',shared_cos,'mean',float(np.mean(list(shared_cos.values()))))

# ---- donor dest contributions (unit-RMS aligned, band-weighted) ----
def aligned_source(name,layer):
    c=DONORS[name];Q=bases[name];out={}
    raw={k:d45.module_matrix(name,layer,k) for k in KINDS}
    sig=np.linalg.norm(raw['gate'],axis=1)+np.linalg.norm(raw['up'],axis=1)+np.linalg.norm(raw['down'],axis=0)
    order=np.argsort(-sig)
    out['gate']=d45.fold_rows_contig((raw['gate']@Q)[order],FFN,'avg')
    out['up']=d45.fold_rows_contig((raw['up']@Q)[order],FFN,'avg')
    out['down']=d45.fold_cols_contig((Q.T@raw['down'])[:,order],FFN,'sum')
    qf,qheads=d45.dim_fold_rows(raw['q']@Q,c['qh'],c['hd'])
    kf,kheads=d45.dim_fold_rows(raw['k']@Q,c['kvh'],c['hd'])
    vf,_=d45.dim_fold_rows(raw['v']@Q,c['kvh'],c['hd'])
    of,oheads=d45.dim_fold_cols(Q.T@raw['o'],c['qh'],c['hd'])
    qnorms=np.linalg.norm(qf.reshape(qheads,-1),axis=1)
    out['q']=d45.head_fold_rows(qf,qheads,14);out['k']=d45.head_fold_rows(kf,kheads,2)
    out['v']=d45.head_fold_rows(vf,kheads,2);out['o']=d45.head_fold_cols(of,oheads,14,q_order_norms=qnorms)
    return out
CDIR=OUT/'contrib';CDIR.mkdir(exist_ok=True)
for name in DONORS:
    if all((CDIR/f'{name}_layer_{dl:02d}.npz').exists() for dl in range(L)):
        log('contrib cached',name);continue
    stack={k:np.zeros((L,)+SHAPES[k],np.float32) for k in KINDS}
    for sl in range(DONORS[name]['layers']):
        A=aligned_source(name,sl)
        for dl in range(L):
            for j,w in bands[name][dl]:
                if j!=sl:continue
                for k in KINDS: stack[k][dl]+=w*(A[k]/(rms(A[k])+1e-12))
        log('contrib',name,'src layer',sl)
    for dl in range(L):
        np.savez(CDIR/f'{name}_layer_{dl:02d}.npz',**{k:stack[k][dl].astype(np.float16) for k in KINDS})
    del stack;gc.collect()

# ---- embed fix ----
emb_path=OUT/'embed_fixed.npy';cov_path=OUT/'coverage.npy'
maps=json.loads((W/'union-tokenizer-id-maps.json').read_text())['donor_to_quillan']
dmap={n:{int(a):int(b) for a,b in maps[n].items()} for n in DONORS}
target_norm=math.sqrt(H)*0.02
if emb_path.exists() and cov_path.exists():
    emb=np.load(emb_path);coverage=np.load(cov_path);log('embed cached',emb.shape)
else:
    acc=np.memmap(OUT/'embed_acc.dat',dtype=np.float32,mode='w+',shape=(V,H));acc[:]=0;coverage=np.zeros(V,np.int32)
    for name in DONORS:
        shp=d45.dshape(name,'model.embed_tokens.weight')
        s=[ss for ss in d45.store(name) if 'model.embed_tokens.weight' in ss.header][0]
        dst_arr=np.full(shp[0],-1,np.int64)
        for a,b in dmap[name].items(): dst_arr[a]=b
        for r0 in range(0,shp[0],2048):
            r1=min(shp[0],r0+2048)
            X=d45.ternary_deq(s.rows_bf16('model.embed_tokens.weight',r0,r1))@bases[name]
            n=np.linalg.norm(X,axis=1,keepdims=True);n[n==0]=1
            X=(X/n*target_norm).astype(np.float32)
            dsts=dst_arr[r0:r1];ok=dsts>=0
            np.add.at(acc,dsts[ok],X[ok]);np.add.at(coverage,dsts[ok],1)
        log('embed donor done',name,'covered',int((coverage>0).sum()))
    # falcon lm_head: read separate, NOT averaged
    shp=d45.dshape('falcon','lm_head.weight');s=[ss for ss in d45.store('falcon') if 'lm_head.weight' in ss.header][0]
    ss=0.0
    for r0 in range(0,shp[0],4096):
        X=s.rows_bf16('lm_head.weight',r0,min(shp[0],r0+4096)).astype(np.float64);ss+=float((X*X).sum())
    log('falcon lm_head read separate rms',math.sqrt(ss/(shp[0]*shp[1])),'not averaged into embed')
    assert int((coverage==0).sum())==0
    np.save(cov_path,coverage)
    emb=np.lib.format.open_memmap(emb_path,mode='w+',dtype=np.float32,shape=(V,H))
    for r0 in range(0,V,8192):
        emb[r0:r0+8192]=(np.array(acc[r0:r0+8192])/np.maximum(coverage[r0:r0+8192],1)[:,None]).astype(np.float32)
    emb.flush();del acc
    try:(OUT/'embed_acc.dat').unlink()
    except FileNotFoundError:pass
log('embed rms',rms(emb),'coverage',{str(i):int((coverage==i).sum()) for i in range(5)})

# norms: ln from src (c954 pool), ln_f RMS->1; read all donor norms for ledger
ln1={dl:st.get(f'model.h.{dl}.ln_1.weight') for dl in range(L)}
ln2={dl:st.get(f'model.h.{dl}.ln_2.weight') for dl in range(L)}
ln_f_src=st.get('model.ln_f.weight');ln_f=(ln_f_src/rms(ln_f_src)).astype(np.float32)
norm_reads=0
for name,c in DONORS.items():
    for sl in range(c['layers']):
        for kk in [f'model.layers.{sl}.input_layernorm.weight',f'model.layers.{sl}.post_attention_layernorm.weight']:
            d45.dget(name,kk);norm_reads+=1
        if name=='bitnet':
            for kk in [f'model.layers.{sl}.self_attn.attn_sub_norm.weight',f'model.layers.{sl}.mlp.ffn_sub_norm.weight']:
                d45.dget(name,kk);norm_reads+=1
    d45.dget(name,'model.norm.weight');norm_reads+=1
log('ln_f rms src/new',rms(ln_f_src),rms(ln_f),'norm tensors read',norm_reads)

# ---- alignment permutations + cosine-weighted 4->2->1 vote ----
rng=np.random.default_rng(8055);P=rng.standard_normal((H,16)).astype(np.float32)/4;Qp=rng.standard_normal((H,16)).astype(np.float32)/4
def neuron_feat(F):
    X=np.concatenate([F['gate']@P,F['up']@P,F['down'].T@Qp],axis=1).astype(np.float32)
    n=np.linalg.norm(X,axis=1,keepdims=True);n[n==0]=1;return X/n
def neuron_perm(donorF,consF):
    fd=neuron_feat(donorF);fc=neuron_feat(consF)
    sd=np.linalg.norm(donorF['gate'],axis=1)+np.linalg.norm(donorF['up'],axis=1)+np.linalg.norm(donorF['down'],axis=0)
    sc=np.linalg.norm(consF['gate'],axis=1)+np.linalg.norm(consF['up'],axis=1)+np.linalg.norm(consF['down'],axis=0)
    od=np.argsort(-sd);oc=np.argsort(-sc);perm=np.empty(FFN,int)  # donor idx -> dest pos
    Wd=64
    for a in range(0,FFN,Wd):
        di=od[a:a+Wd];ci=oc[a:a+Wd]
        cost=-(fd[di]@fc[ci].T)
        assign=hungarian(cost)  # donor window row -> consensus window col
        perm[di]=ci[assign]
    return perm
def head_perm(donorF,consF):
    # q/o joint 14 heads
    def qfeat(F):
        q=F['q'].reshape(14,64,H);o=F['o'].reshape(H,14,64)
        X=np.concatenate([q.reshape(14,-1),np.transpose(o,(1,0,2)).reshape(14,-1)],axis=1)
        n=np.linalg.norm(X,axis=1,keepdims=True);n[n==0]=1;return X/n
    def kvfeat(F):
        k=F['k'].reshape(2,64,H);v=F['v'].reshape(2,64,H)
        X=np.concatenate([k.reshape(2,-1),v.reshape(2,-1)],axis=1)
        n=np.linalg.norm(X,axis=1,keepdims=True);n[n==0]=1;return X/n
    pq=hungarian(-(qfeat(donorF)@qfeat(consF).T))
    pkv=hungarian(-(kvfeat(donorF)@kvfeat(consF).T))
    return pq,pkv
def apply_perm(F,perm_n,pq,pkv):
    out={}
    inv_n=np.empty(FFN,int);inv_n[perm_n]=np.arange(FFN)  # dest pos -> donor idx
    out['gate']=F['gate'][inv_n];out['up']=F['up'][inv_n];out['down']=F['down'][:,inv_n]
    inv_q=np.empty(14,int);inv_q[pq]=np.arange(14)
    out['q']=F['q'].reshape(14,64,H)[inv_q].reshape(896,H)
    out['o']=F['o'].reshape(H,14,64)[:,inv_q].reshape(H,896)
    inv_kv=np.empty(2,int);inv_kv[pkv]=np.arange(2)
    out['k']=F['k'].reshape(2,64,H)[inv_kv].reshape(128,H)
    out['v']=F['v'].reshape(2,64,H)[inv_kv].reshape(128,H)
    return out
def cos_flat(A,B):
    a=A.astype(np.float64).ravel();b=B.astype(np.float64).ravel()
    return float((a*b).sum()/math.sqrt((a*a).sum()*(b*b).sum()))
align_meta={}
perm_cache={}
def load_contrib(name,dl):
    z=np.load(CDIR/f'{name}_layer_{dl:02d}.npz');return {k:z[k].astype(np.float32) for k in KINDS}
def vote_layer(dl,ablate=None):
    """returns final prequant kinds, meta. ablate: zero that donor, denominators held exact."""
    raw={n:load_contrib(n,dl) for n in DONORS}
    cons={}
    for k in KINDS:
        cons[k]=np.mean([raw[n][k]/(rms(raw[n][k])+1e-12) for n in DONORS],axis=0).astype(np.float32)
    permuted={};meta={'cos_pre':{},'cos_post':{},'weights':{},'sign':{}}
    # leave-one-out consensus: matching to self-inclusive consensus anchors
    # original order and permutation destroys self term (cos 0.50->0.30 measured)
    loo={}
    for n in DONORS:
        loo[n]={k:np.mean([raw[m][k]/(rms(raw[m][k])+1e-12) for m in DONORS if m!=n],axis=0).astype(np.float32) for k in KINDS}
    for n in DONORS:
        key=(n,dl)
        if key not in perm_cache:
            perm_cache[key]=(neuron_perm(raw[n],loo[n]),)+head_perm(raw[n],loo[n])
        pn,pq,pkv=perm_cache[key]
        permuted[n]=apply_perm(raw[n],pn,pq,pkv)
        meta['cos_pre'][n]={k:cos_flat(raw[n][k],loo[n][k]) for k in KINDS}
        meta['cos_post'][n]={k:cos_flat(permuted[n][k],loo[n][k]) for k in KINDS}
    pair_acc={};pair_final={};pair_rms={}
    for pname,pdonors in PAIRS.items():
        pair_acc[pname]={};pair_final[pname]={};pair_rms[pname]={}
        for k in KINDS:
            ws={};signs={}
            for n in pdonors:
                c=meta['cos_post'][n][k];signs[n]=-1.0 if c<0 else 1.0;ws[n]=abs(c)
            tot=sum(ws.values()) or 1.0;ws={n:w/tot for n,w in ws.items()}
            meta['weights'].setdefault(k,{}) .update(ws);meta['sign'].setdefault(k,{}).update(signs)
            acc_full=sum(ws[n]*signs[n]*(permuted[n][k]/(rms(permuted[n][k])+1e-12)) for n in pdonors)
            acc=acc_full.copy()
            if ablate in pdonors:
                n=ablate;acc=acc-ws[n]*signs[n]*(permuted[n][k]/(rms(permuted[n][k])+1e-12))
            pair_acc[pname][k]=acc
            denom=rms(acc_full)+1e-12  # held exact under ablation
            pair_rms[pname][k]=denom
            pair_final[pname][k]=d45.ternary_deq((acc/denom*target_rms(k,pdonors)).astype(np.float32))
    # stage3 weights from pair_final cos to consensus (full, held under ablation:
    # recompute full pair finals for weights/denominators when ablating)
    if ablate is None:
        full_pair=pair_final
    else:
        full_pair={}
        for pname,pdonors in PAIRS.items():
            full_pair[pname]={}
            for k in KINDS:
                ws={n:meta['weights'][k][n] for n in pdonors};signs={n:meta['sign'][k][n] for n in pdonors}
                acc_full=sum(ws[n]*signs[n]*(permuted[n][k]/(rms(permuted[n][k])+1e-12)) for n in pdonors)
                full_pair[pname][k]=d45.ternary_deq((acc_full/(rms(acc_full)+1e-12)*target_rms(k,pdonors)).astype(np.float32))
    final={};meta['stage3_weights']={};meta['pair_cos']={}
    for k in KINDS:
        pcs={p:cos_flat(full_pair[p][k],cons[k]) for p in PAIRS}
        meta['pair_cos'][k]=pcs
        ws={p:abs(pcs[p]) for p in PAIRS};tot=sum(ws.values()) or 1.0;ws={p:w/tot for p,w in ws.items()}
        meta['stage3_weights'][k]=ws
        acc_full=sum(ws[p]*(full_pair[p][k]/(rms(full_pair[p][k])+1e-12)) for p in PAIRS)
        acc=sum(ws[p]*(pair_final[p][k]/(rms(full_pair[p][k])+1e-12)) for p in PAIRS)
        final[k]=(acc/(rms(acc_full)+1e-12)*target_rms(k)).astype(np.float32)
    meta['dest_cos']={n:{k:cos_flat(permuted[n][k],final[k]) for k in KINDS} for n in DONORS}
    meta['dest_sign']={n:{k:float((np.sign(permuted[n][k])==np.sign(final[k])).mean()) for k in KINDS} for n in DONORS}
    return final,meta

FDIR=OUT/'final_layers';FDIR.mkdir(exist_ok=True)
if all((FDIR/f'layer_{dl:02d}.npz').exists() for dl in range(L)) and (OUT/'align_meta.json').exists():
    align_meta=json.loads((OUT/'align_meta.json').read_text());log('final layers cached')
else:
    for dl in range(L):
        F,meta=vote_layer(dl);align_meta[str(dl)]=meta
        np.savez(FDIR/f'layer_{dl:02d}.npz',**{k:v.astype(np.float16) for k,v in F.items()});log('vote layer',dl,
            'cos_post_mean',{n:round(float(np.mean(list(meta['cos_post'][n].values()))),4) for n in DONORS})
    (OUT/'align_meta.json').write_text(json.dumps(align_meta,indent=2))
# save perms for LODO reuse in-process only; align summary
cos_post_mean={n:float(np.mean([align_meta[str(dl)]['cos_post'][n][k] for dl in range(L) for k in KINDS])) for n in DONORS}
cos_pre_mean={n:float(np.mean([align_meta[str(dl)]['cos_pre'][n][k] for dl in range(L) for k in KINDS])) for n in DONORS}
dest_cos_mean={n:float(np.mean([align_meta[str(dl)]['dest_cos'][n][k] for dl in range(L) for k in KINDS])) for n in DONORS}
dest_sign_mean={n:float(np.mean([align_meta[str(dl)]['dest_sign'][n][k] for dl in range(L) for k in KINDS])) for n in DONORS}
log('cos pre/post/dest',cos_pre_mean,cos_post_mean,dest_cos_mean,dest_sign_mean)

# ---- alpha recalibrate on fixed embed ----
def rmsnorm_batch(x,w): return x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-5)*w
FREQ=500000.0**(-np.arange(0,64,2)/64)
def rope_batch(x):
    T=x.shape[1];ang=np.outer(np.arange(T),FREQ);cos=np.cos(ang)[None,:,None,:];sin=np.sin(ang)[None,:,None,:]
    a=x[...,:32].copy();b=x[...,32:].copy();y=x.copy();y[...,:32]=a*cos-b*sin;y[...,32:]=b*cos+a*sin;return y
prompts_cal=[[9707,25,198],[1204,374,279],[3838,374,279]]
X=np.stack([emb[s] for s in prompts_cal]).astype(np.float32)
alphas=[];alpha_ledger=[]
for dl in range(L):
    F=dict(np.load(FDIR/f'layer_{dl:02d}.npz'))
    c_attn=np.concatenate([F['q'].astype(np.float32),F['k'].astype(np.float32),F['v'].astype(np.float32)],0);c_proj=F['o'].astype(np.float32)
    c_fc=np.concatenate([F['gate'].astype(np.float32),F['up'].astype(np.float32)],0);down=F['down'].astype(np.float32)
    xin=X;xin_rms=rms(xin);h=rmsnorm_batch(xin,ln1[dl]);qkv=h@c_attn.T
    S,T,_=X.shape;causal=np.triu(np.ones((T,T),bool),1)
    q=rope_batch(qkv[...,:896].reshape(S,T,14,64));kk=rope_batch(qkv[...,896:1024].reshape(S,T,2,64));vv=qkv[...,1024:].reshape(S,T,2,64)
    att=np.empty((S,T,14,64),np.float32)
    for hi in range(14):
        kv=hi//7;scores=np.matmul(q[:,:,hi],kk[:,:,kv].transpose(0,2,1))/8.0
        scores=np.where(causal[None],-1e30,scores);scores-=scores.max(-1,keepdims=True)
        p=np.exp(scores);p/=p.sum(-1,keepdims=True);att[:,:,hi]=np.matmul(p,vv[:,:,kv])
    attn_out=att.reshape(S,T,H)@c_proj.T
    def ratio(alpha):
        xm=xin+alpha*attn_out;h2=rmsnorm_batch(xm,ln2[dl]);fc=h2@c_fc.T
        g,u=fc[...,:FFN],fc[...,FFN:];act=(g/(1+np.exp(-g)))*u;mlp=act@down.T
        inc=alpha*(attn_out+mlp);return rms(inc)/rms(xin)
    r1=ratio(1.0);r_floor=ratio(0.15)
    if r1<=0.20: alpha=1.0
    elif r_floor>0.20: alpha=0.15  # floor clamp; ratio verbatim, no silent relaxation below floor
    else:
        lo,hi=0.15,1.0
        for _ in range(14):
            mid=(lo+hi)/2
            if ratio(mid)<=0.20:lo=mid
            else:hi=mid
        alpha=lo
    xm=xin+alpha*attn_out;h2=rmsnorm_batch(xm,ln2[dl]);fc=h2@c_fc.T
    g,u=fc[...,:FFN],fc[...,FFN:];X=xm+alpha*((g/(1+np.exp(-g)))*u@down.T)
    alphas.append(float(alpha))
    rec=dict(layer=dl,alpha=float(alpha),xin_rms=xin_rms,xout_rms=rms(X),ratio_at_1=r1,ratio_at_floor=r_floor,ratio_solved=ratio(alpha),target=0.20,floor_clamped=bool(r_floor>0.20))
    alpha_ledger.append(rec);log('alpha',rec)
(OUT/'alpha_ledger.json').write_text(json.dumps(alpha_ledger,indent=2))

# ---- assemble artifact ----
art=OUT/'quillan_mini_full_ternary_merge_embed_head_fix_8055bb17.safetensors'
gammas={}
def quant_put(X):
    T,g=d45.quant_rows(np.asarray(X,np.float32));return (T*g).astype(np.float32),g[:,0].astype(np.float32)
def replace_tensor(k):
    if k=='model.wte.weight':
        qx,g=quant_put(np.array(emb));gammas[k]=g;return qx
    if k=='model.ln_f.weight':return ln_f
    parts=k.split('.')
    if len(parts)<3 or parts[1]!='h':return None
    dl=int(parts[2]);F=dict(np.load(FDIR/f'layer_{dl:02d}.npz'))
    if k.endswith('attn.c_attn.weight'):X=np.concatenate([F['q'].astype(np.float32),F['k'].astype(np.float32),F['v'].astype(np.float32)],0)
    elif k.endswith('attn.c_proj.weight'):X=F['o'].astype(np.float32)*alphas[dl]
    elif k.endswith('moe.c_fc.weight'):X=np.concatenate([F['gate'].astype(np.float32),F['up'].astype(np.float32)],0)
    elif k.endswith('moe.c_proj.weight'):X=F['down'].astype(np.float32)*alphas[dl]
    else:return None
    qx,g=quant_put(X);gammas[k]=g;return qx
order=list(dest.keys());header={};offset=0
for k in order:
    n=math.prod(dest[k])*2;header[k]=dict(dtype='BF16',shape=list(dest[k]),data_offsets=[offset,offset+n]);offset+=n
hj=json.dumps(header).encode()
with open(art,'wb') as f:
    f.write(struct.pack('<Q',len(hj)));f.write(hj)
    for k in order:
        if k=='model.wte.weight':
            gs=[]
            for r0 in range(0,V,8192):
                qx,g=quant_put(np.array(emb[r0:r0+8192]));gs.append(g);f.write(bf16_bytes(qx));del qx
            gammas[k]=np.concatenate(gs)
            continue
        X=replace_tensor(k)
        if X is not None: f.write(bf16_bytes(X));del X
        else: f.write(st.raw(k).tobytes())
art_sha=sha_file(art);log('artifact',art,art.stat().st_size,art_sha)
gz=np.load(W/'full-ternary-merge-c95480f5/gamma_sidecar.npz')
all_gammas={k:gz[k] for k in gz.files};all_gammas.update(gammas)
np.savez(OUT/'gamma_sidecar.npz',**all_gammas)
# ledger updated routing
for row in ledger:
    if row['donor']=='falcon' and row['tensor']=='lm_head.weight':
        row['destination']='aux/head ledger separate (not averaged into embed)'
        row['transform']='8055bb17: read separate, excluded from embed vote; tied wte retained'
    elif 'embed_tokens' in row['tensor']:
        row['transform']='8055bb17 row-norm common target sqrt(896)*0.02, coverage-weighted mean, no pair halving'
    elif row['tensor']=='model.norm.weight' and row['donor']!='bitnet':
        row['transform']='8055bb17 ln_f quantile pool RMS-normalized to 1.0'
(OUT/'ledger.jsonl').write_text('\n'.join(json.dumps(x) for x in ledger))
del emb;gc.collect()
st2=ST(art)
# audit
bad=[];mats=0;finite=True
for k in order:
    shp=dest[k]
    if len(shp)==2 and k in all_gammas:
        mats+=1;g=all_gammas[k]
        for r in range(0,shp[0],2048):
            X=st2.get(k) if False else None
            # rows via raw bf16
            raw=st2.raw(k)[r*shp[1]*2:min(shp[0],r+2048)*shp[1]*2]
            u=raw.view(np.uint16).astype(np.uint32)<<16;X=u.view(np.float32).reshape(-1,shp[1])
            if not np.isfinite(X).all():finite=False;bad.append((k,'nonfinite'));break
            ratio=np.abs(X)/np.maximum(g[r:r+X.shape[0],None],1e-12)
            err=np.minimum(ratio,np.abs(ratio-1))
            if float(err.max())>0.02:bad.append((k,float(err.max())));break
    else:
        X=st2.get(k)
        if not np.isfinite(X).all():finite=False;bad.append((k,'nonfinite'))
g3=gate('G3_ternary_audit',finite and mats==5594 and not bad,matrices=mats,bad=bad[:10],bad_count=len(bad),finite=finite,
        artifact=str(art),artifact_sha256=art_sha,artifact_bytes=art.stat().st_size)

# ---- forward / CE / loop machinery ----
sys.path.insert(0,str(W/'full-ternary-merge-retention-ablation-cef96eed'))
# bpe_pure needs regex in /tmp/tok; check
try:
    import regex
except ImportError:
    sys.path.insert(0,'/tmp/tok');import regex
exec(open(W/'full-ternary-merge-retention-ablation-cef96eed/bpe_pure.py').read().split("if __name__")[0])
class TokWrap:
    def __init__(self,path):self.b=BPE(str(path))
    def encode(self,t):
        class E:pass
        e=E();e.ids=self.b.encode(t);return e
    def decode(self,ids):return self.b.decode(ids)
tok_u=TokWrap(W/'union-tokenizer.json');tok_l=TokWrap(W/'mini_ckpt/tokenizer.json')
eval_recs=json.loads((W/'donor-geometry-eval-records.json').read_text())
ood=[json.loads(l) for l in (W/'ood-50-2026-12-20.jsonl').read_text().splitlines() if l.strip()]
ret_cfg=json.loads((W/'full-ternary-merge-retention-ablation-config-2026-12-21.json').read_text())
prompts9=ret_cfg['looping_ood']['prompts_9']
wte=st2.get('model.wte.weight');lnf=st2.get('model.ln_f.weight')
def rmsnorm(x,w):return x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-5)*w
def rope_seq(x):
    T=x.shape[0];ang=np.outer(np.arange(T),FREQ);cos=np.cos(ang)[:,None,:];sin=np.sin(ang)[:,None,:]
    a=x[...,:32].copy();b=x[...,32:].copy();y=x.copy();y[...,:32]=a*cos-b*sin;y[...,32:]=b*cos+a*sin;return y
def layer_from_artifact(dl):
    return dict(ln1=st2.get(f'model.h.{dl}.ln_1.weight'),ln2=st2.get(f'model.h.{dl}.ln_2.weight'),
        c_attn=st2.get(f'model.h.{dl}.attn.c_attn.weight'),c_proj=st2.get(f'model.h.{dl}.attn.c_proj.weight'),
        fc=st2.get(f'model.h.{dl}.moe.c_fc.weight'),down=st2.get(f'model.h.{dl}.moe.c_proj.weight'))
def forward_hidden(ids,provider):
    x=wte[np.array(ids)].astype(np.float32);T=len(ids);mask=np.triu(np.ones((T,T),bool),1);trace=[]
    for dl in range(L):
        ly=provider(dl);h=rmsnorm(x,ly['ln1']);qkv=h@ly['c_attn'].T
        q=rope_seq(qkv[:,:896].reshape(T,14,64));k=rope_seq(qkv[:,896:1024].reshape(T,2,64));v=qkv[:,1024:].reshape(T,2,64)
        att=np.empty((T,14,64),np.float32)
        for kv in range(2):
            sc=np.einsum('thd,sd->hts',q[:,kv*7:(kv+1)*7],k[:,kv])/8.0
            sc=np.where(mask[None],-1e30,sc);sc-=sc.max(-1,keepdims=True);p=np.exp(sc);p/=p.sum(-1,keepdims=True)
            att[:,kv*7:(kv+1)*7]=np.einsum('hts,sd->thd',p,v[:,kv])
        x=x+att.reshape(T,896)@ly['c_proj'].T
        h2=rmsnorm(x,ly['ln2']);fc=h2@ly['fc'].T;g,u=fc[:,:FFN],fc[:,FFN:]
        x=x+((g/(1+np.exp(-g)))*u)@ly['down'].T;trace.append(rms(x))
    return rmsnorm(x,lnf),trace
def encode_rec(rec,tok):
    ids=tok.encode(rec['_text']).ids[:512]
    prefix='\n'.join(str(rec[k]) for k in ('system','user') if rec.get(k) not in (None,''))
    plen=min(len(tok.encode(prefix).ids),len(ids)) if prefix else 0
    return ids,plen
def ce_variant(provider,logit_stats=False):
    out={};ls_std=[];ls_max=[]
    for tname,tok in [('like',tok_l),('union',tok_u)]:
        for split in ('heldout','anchor'):
            tot=0.0;cnt=0;per=[]
            for rec in eval_recs[split]:
                ids,plen=encode_rec(rec,tok);hid,_=forward_hidden(ids,provider);s=0.0;c=0
                for a in range(0,len(ids)-1,64):
                    b=min(a+64,len(ids)-1);logits=hid[a:b]@wte.T
                    if logit_stats and tname=='union':
                        ls_std.extend(logits.std(axis=1).tolist());ls_max.extend(logits.max(axis=1).tolist())
                    if tname=='like':logits[:,200005:]-=30.0
                    tgt=np.array(ids[a+1:b+1]);lse=np.logaddexp.reduce(logits,axis=1)
                    nll=lse-logits[np.arange(b-a),tgt]
                    keep=np.array([t>=plen for t in range(a+1,b+1)])
                    s+=float(nll[keep].sum());c+=int(keep.sum())
                per.append(dict(nll=s,tokens=c,ce=s/c if c else None,ids_len=len(ids),prefix_len=plen));tot+=s;cnt+=c
            out[f'{tname}_{split}']=dict(ce=tot/cnt,nll=tot,tokens=cnt,per_record=per);log('ce',tname,split,out[f'{tname}_{split}']['ce'],cnt)
    out['pooled_union_ce']=(out['union_heldout']['nll']+out['union_anchor']['nll'])/(out['union_heldout']['tokens']+out['union_anchor']['tokens'])
    out['pooled_union_tokens']=out['union_heldout']['tokens']+out['union_anchor']['tokens']
    if logit_stats:
        out['logit_std_mean']=float(np.mean(ls_std));out['logit_max_mean']=float(np.mean(ls_max));out['logit_positions']=len(ls_std)
    return out
# trace + embed scale stats
_,trace=forward_hidden([1204,374,279],layer_from_artifact)
max_hidden=max(trace)
row_norms=np.linalg.norm(wte.astype(np.float64),axis=1)
p5,p95=np.percentile(row_norms,[5,95])
cov_means={str(i):float(row_norms[coverage==i].mean()) for i in range(1,5)}
cov_ratio=max(cov_means.values())/min(cov_means.values())
log('trace max',max_hidden,'wte row norm p5/p95',p5,p95,'cov means',cov_means)
ce_path=OUT/'ce_full.json'
if ce_path.exists(): ce_full=json.loads(ce_path.read_text());log('ce cached',ce_full['pooled_union_ce'])
else:
    ce_full=ce_variant(layer_from_artifact,logit_stats=True);ce_path.write_text(json.dumps(ce_full,indent=2))
g1=gate('G1_embed_scale',p95/p5<=3.0 and cov_ratio<=1.5 and ce_full['logit_std_mean']<=2.0 and ce_full['logit_max_mean']<=20,
    wte_row_norm_p5=float(p5),p95=float(p95),p95_p5=float(p95/p5),coverage_class_means=cov_means,coverage_ratio=cov_ratio,
    logit_std_mean=ce_full['logit_std_mean'],logit_max_mean=ce_full['logit_max_mean'],logit_positions=ce_full['logit_positions'],
    target_row_norm=target_norm,coverage={str(i):int((coverage==i).sum()) for i in range(5)})
g2=gate('G2_trace',max_hidden<=1.852 and all(a>=0.15 for a in alphas) and bool(np.isfinite(trace).all()),
    max_hidden_rms=max_hidden,trace=trace,alphas=alphas,alpha_floor=0.15,
    ratio_solved=[r['ratio_solved'] for r in alpha_ledger],floor_clamped_layers=[r['layer'] for r in alpha_ledger if r['floor_clamped']],
    shared_embed_cos=shared_cos,shared_embed_cos_mean=float(np.mean(list(shared_cos.values()))))
g4=gate('G4_ce',ce_full['pooled_union_ce']<=12.0 and all(math.isfinite(ce_full[f'{t}_{s}']['ce']) for t in ('like','union') for s in ('heldout','anchor')),
    like_held_ce=ce_full['like_heldout']['ce'],like_anchor_ce=ce_full['like_anchor']['ce'],
    union_held_ce=ce_full['union_heldout']['ce'],union_anchor_ce=ce_full['union_anchor']['ce'],
    pooled_union_ce=ce_full['pooled_union_ce'],uniform_ln273648=math.log(273648),
    tokens={k:ce_full[k]['tokens'] for k in ce_full if isinstance(ce_full[k],dict)})
# looping/OOD (load backbone once)
loop_path=OUT/'looping_ood.json'
if loop_path.exists():
    _lo=json.loads(loop_path.read_text());loop_res=_lo['prompts9'];ood_res=_lo['ood50'];log('loop cached')
else:
    layers=[layer_from_artifact(dl) for dl in range(L)]
    def gen_greedy(prompt,n=48):
        toks=list(prompt);caches=[([],[]) for _ in range(L)]
        for step in range(len(prompt)+n-1):
            pos=step;x=wte[toks[pos]].astype(np.float32).copy()
            for dl,ly in enumerate(layers):
                h=rmsnorm(x,ly['ln1']);qkv=ly['c_attn']@h
                q=qkv[:896].reshape(14,64);kk=qkv[896:1024].reshape(2,64);vv=qkv[1024:].reshape(2,64)
                ang=pos*FREQ;cos=np.cos(ang);sin=np.sin(ang)
                def rp(z):
                    a=z[...,:32].copy();b=z[...,32:].copy();z=z.copy();z[...,:32]=a*cos-b*sin;z[...,32:]=b*cos+a*sin;return z
                q=rp(q);kk=rp(kk);Kc,Vc=caches[dl];Kc.append(kk);Vc.append(vv)
                K=np.stack(Kc);Vv=np.stack(Vc);att=np.empty((14,64),np.float32)
                for hi in range(14):
                    kv=hi//7;sc=K[:,kv]@q[hi]/8.0;sc-=sc.max();p=np.exp(sc);p/=p.sum();att[hi]=p@Vv[:,kv]
                x=x+ly['c_proj']@att.reshape(-1)
                h2=rmsnorm(x,ly['ln2']);fc=ly['fc']@h2;g,u=fc[:FFN],fc[FFN:]
                x=x+ly['down']@((g/(1+np.exp(-g)))*u)
            if step>=len(prompt)-1:
                logits=wte@rmsnorm(x,lnf);toks.append(int(np.argmax(logits)))
        return toks[len(prompt):]
    def is_looping(gen):
        if len(gen)>=8:
            run=1
            for i in range(1,len(gen)):
                run=run+1 if gen[i]==gen[i-1] else 1
                if run>=8:return True
        for period in range(1,5):
            reps=0
            for i in range(len(gen)-period):
                reps=reps+1 if gen[i]==gen[i+period] else 0
                if reps>=period*3:return True
        seen={}
        for i in range(len(gen)-5):
            gram=tuple(gen[i:i+6])
            if gram in seen:return True
            seen[gram]=i
        return False
    loop_res=[]
    for p in prompts9:
        ids=tok_u.encode(p).ids;g=gen_greedy(ids)
        loop_res.append(dict(prompt=p,prompt_ids=ids,gen_ids=g,gen_text=tok_u.decode(g),looping=is_looping(g)))
        log('loop9',p,loop_res[-1]['looping'],g[:12])
    ood_res=[]
    for r in ood:
        ids=tok_u.encode(r['prompt']).ids;g=gen_greedy(ids);txt=tok_u.decode(g)
        hit=any(s.lower() in txt.lower() for s in r['must_include_any']);lp=is_looping(g)
        ood_res.append(dict(id=r['id'],prompt=r['prompt'],must_include_any=r['must_include_any'],gen_ids=g,gen_text=txt,hit=hit,looping=lp,correct=bool(hit and not lp)))
    log('ood correct',sum(x['correct'] for x in ood_res),'nonloop',sum(not x['looping'] for x in ood_res))
    loop_path.write_text(json.dumps(dict(prompts9=loop_res,ood50=ood_res),indent=2))
    del layers;gc.collect()
nloop=sum(x['looping'] for x in loop_res)
g6=gate('G6_looping',nloop<9,looping_count=nloop,of=9,ood_correct=sum(x['correct'] for x in ood_res),
    ood_scored=len(ood_res),ood_nonlooping=sum(not x['looping'] for x in ood_res))
# retention (quantization, prior exact measurement reused + dest diagnostic)
retention=json.loads((W/'full-ternary-merge-retention-ablation-cef96eed/retention.json').read_text())
# corrected LODO ablation
abl_path=OUT/'ablation_ce.json'
ablation=json.loads(abl_path.read_text()) if abl_path.exists() else {}
for ablated in DONORS:
    if ablated in ablation: log('ablation cached',ablated);continue
    variant={}
    for dl in range(L):
        F,_=vote_layer(dl,ablate=ablated)
        mats=dict(c_attn=np.concatenate([F['q'],F['k'],F['v']],0),c_proj=F['o']*alphas[dl],
                  fc=np.concatenate([F['gate'],F['up']],0),down=F['down']*alphas[dl])
        variant[dl]={}
        for kk,X in mats.items():
            qx,_g=quant_put(X);variant[dl][kk]=bf16_round(qx)
        log('lodo',ablated,'layer',dl)
    def provider(dl,variant=variant):
        return dict(ln1=ln1[dl],ln2=ln2[dl],**variant[dl])
    ce=ce_variant(provider);del variant;gc.collect()
    ablation[ablated]=dict(ce=ce,delta_pooled_union=ce['pooled_union_ce']-ce_full['pooled_union_ce'],
        delta_like_held=ce['like_heldout']['ce']-ce_full['like_heldout']['ce'],
        delta_like_anchor=ce['like_anchor']['ce']-ce_full['like_anchor']['ce'],
        delta_union_held=ce['union_heldout']['ce']-ce_full['union_heldout']['ce'],
        delta_union_anchor=ce['union_anchor']['ce']-ce_full['union_anchor']['ce'],
        method='zero donor contribution; weights/signs/pair+stage denominators/target_rms/alphas/embed/head/ln held exact; no survivor renormalization')
    abl_path.write_text(json.dumps(ablation,indent=2));log('ABLATION',ablated,ablation[ablated]['delta_pooled_union'])
ret_ok=all(retention[n]['scopes']['backbone']['retention']>=0.90 and retention[n]['scopes']['pooled_backbone_embed']['retention']>=0.90 and retention[n]['pack_unpack_exact'] for n in DONORS)
g5=gate('G5_retention_ablation',ret_ok and all(ablation[n]['delta_pooled_union']>=0.02 for n in DONORS),
    quantization_retention={n:dict(backbone_pct=100*retention[n]['scopes']['backbone']['retention'],
        pooled_pct=100*retention[n]['scopes']['pooled_backbone_embed']['retention'],
        embed_pct=100*retention[n]['scopes']['embed_pooled']['retention'],
        pack_unpack_exact=retention[n]['pack_unpack_exact'],
        label='quantization retention donor vs ternary_deq, prior exact measurement reused') for n in DONORS},
    dest_cos_mean=dest_cos_mean,dest_sign_mean=dest_sign_mean,cos_pre_mean=cos_pre_mean,cos_post_mean=cos_post_mean,
    ablation_deltas={n:ablation[n]['delta_pooled_union'] for n in DONORS},
    ablation_per_split={n:{k:ablation[n][k] for k in ablation[n] if k.startswith('delta_')} for n in DONORS})
proper=bool(g0 and g1 and g2 and g3 and g4 and g5 and g6)
gate('proper_merge_claim',proper,claim=proper,note='ONLY if G0-G6 all pass' if proper else 'withheld; core bind blocked; next lever new exact hash')
summary=dict(config_sha256=canon,src_artifact_sha256=src_sha,artifact=str(art),artifact_sha256=art_sha,
    artifact_bytes=art.stat().st_size,params=params,tensors=len(order),gates=gates,alphas=alphas,
    alpha_ledger=alpha_ledger,ce_full=ce_full,ablation_deltas={n:ablation[n]['delta_pooled_union'] for n in DONORS},
    looping=f'{nloop}/9',ood_correct=sum(x['correct'] for x in ood_res),
    ood_nonlooping=sum(not x['looping'] for x in ood_res),proper_merge_claim=proper,
    alignment=dict(shared_embed_cos=shared_cos,cos_pre_mean=cos_pre_mean,cos_post_mean=cos_post_mean,
                   dest_cos_mean=dest_cos_mean,dest_sign_mean=dest_sign_mean,
                   hungarian='exact heads q/o 14 + k/v 2; neuron windowed Hungarian 64 by signature rank, 48d projected features, gate/up/down pairing preserved, RoPE pairs intact'))
(OUT/'merge_summary.json').write_text(json.dumps(summary,indent=2,default=str))
(OUT/'retention_ablation.json').write_text(json.dumps(dict(retention={n:{s:{k:v for k,v in retention[n]['scopes'][s].items() if k!='per_kind'} for s in retention[n]['scopes']} for n in DONORS},ablation=ablation),indent=2))
lines=[f"# Embed/head/alignment fix 8055bb17","",
 f"Proper-merge claim: **{proper}** (G0 {g0} G1 {g1} G2 {g2} G3 {g3} G4 {g4} G5 {g5} G6 {g6})","",
 f"Artifact: {art.name} sha256 {art_sha} bytes {art.stat().st_size} params {params} tensors {len(order)}","",
 f"CE full: like_held {ce_full['like_heldout']['ce']} like_anchor {ce_full['like_anchor']['ce']} union_held {ce_full['union_heldout']['ce']} union_anchor {ce_full['union_anchor']['ce']} pooled_union {ce_full['pooled_union_ce']}","",
 f"Logit std mean {ce_full['logit_std_mean']} max mean {ce_full['logit_max_mean']}; wte p95/p5 {p95/p5}; coverage ratio {cov_ratio}; max hidden RMS {max_hidden}","",
 "Quantization retention backbone/pooled %: "+"; ".join(f"{n} {100*retention[n]['scopes']['backbone']['retention']:.4f}/{100*retention[n]['scopes']['pooled_backbone_embed']['retention']:.4f}" for n in DONORS),"",
 "Corrected LODO delta pooled union: "+"; ".join(f"{n} {ablation[n]['delta_pooled_union']}" for n in DONORS),"",
 f"Looping {nloop}/9; OOD correct {sum(x['correct'] for x in ood_res)}/50 nonlooping {sum(not x['looping'] for x in ood_res)}/50","",
 "No adoption/push/publish/training. Backbone scope only."]
(OUT/'summary.md').write_text("\n".join(lines))
log('DONE proper',proper)
