#!/usr/bin/env python3
"""Retention/ablation 0f561fe6 local execution. No training, no Colab."""
import json, hashlib, math, os, sys, time, pathlib, gc
sys.path.insert(0,'/tmp/npblas'); sys.path.insert(0,'/tmp/tok021')
import numpy as np
import importlib.util
W=pathlib.Path(__file__).parent
OUT=W/'full-ternary-merge-retention-ablation-cef96eed'; OUT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('d45',W/'full_ternary_merge_d45db917_run.py')
d45=importlib.util.module_from_spec(spec); spec.loader.exec_module(d45)
ST,DONORS,H,FFN,L,V=d45.ST,d45.DONORS,896,4864,24,273648
KINDS=['q','k','v','o','gate','up','down']
SHAPES=dict(q=(896,896),k=(128,896),v=(128,896),o=(896,896),gate=(FFN,H),up=(FFN,H),down=(H,FFN))
gates={}
def log(*a): print(time.strftime('%H:%M:%S'),*a,flush=True)
def save_gates(): (OUT/'gates.json').write_text(json.dumps(gates,indent=2,default=str))
def gate(name,ok,**kw):
    gates[name]=dict(ok=bool(ok),**kw); save_gates(); log('GATE',name,'PASS' if ok else 'FAIL',str(kw)[:500])
    return bool(ok)
def sha_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<22),b''): h.update(b)
    return h.hexdigest()
def bf16_round(X):
    X=np.asarray(X,np.float32); u=X.view(np.uint32)
    bf=((u+0x7FFF+((u>>16)&1))>>16).astype(np.uint16)
    return (bf.astype(np.uint32)<<16).view(np.float32)
def rms(X): return float(np.sqrt((X.astype(np.float64)**2).mean()))

# ---------- G0 ----------
cfg=json.loads((W/'full-ternary-merge-retention-ablation-config-2026-12-21.json').read_text())
canon=hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest()
pin_ok={}; 
for name,p in cfg['inputs_pinned'].items():
    path=pathlib.Path(p['path'].replace('~/',str(pathlib.Path.home())+'/'))
    if not path.is_absolute(): path=W/path
    pin_ok[name]=dict(path=str(path),sha256=sha_file(path),expected=p['sha256'],ok=sha_file(path)==p['sha256']) if False else None
    h=sha_file(path); pin_ok[name]=dict(path=str(path),sha256=h,expected=p['sha256'],ok=h==p['sha256'])
art_path=W/cfg['artifact']['path']; art_sha=sha_file(art_path)
st=ST(art_path); dest={k:st.shape(k) for k in st.keys()}
params=int(sum(math.prod(v) for v in dest.values()))
ledger=[json.loads(x) for x in (W/'full-ternary-merge-c95480f5/ledger.jsonl').read_text().splitlines() if x.strip()]
ledger_sha=sha_file(W/'full-ternary-merge-c95480f5/ledger.jsonl')
g0=gate('G0_inputs', canon=='0f561fe684de6c160a28d925b16b168cae09655e6f1dce8cc6bd023201957326'
    and art_sha==cfg['artifact']['sha256'] and art_path.stat().st_size==cfg['artifact']['bytes']
    and len(dest)==7481 and params==665048805 and len(ledger)==1047
    and all(x['destination'] for x in ledger) and all(v['ok'] for v in pin_ok.values()),
    config_sha256=canon,artifact_sha256=art_sha,artifact_bytes=art_path.stat().st_size,
    tensors=len(dest),params=params,ledger_rows=len(ledger),ledger_sha256=ledger_sha,
    ledger_by_donor={n:sum(1 for x in ledger if x['donor']==n) for n in DONORS},
    unread=[],pinned=pin_ok)
if not g0: raise SystemExit('G0 FAIL')

alphas=json.loads((W/'full-ternary-merge-c95480f5/merge_summary.json').read_text())['alphas']
native_rms={tuple(k.split(':')):v for k,v in json.loads((W/'full-ternary-merge-d45db917/native_rms.json').read_text()).items()}
def target_rms(kind,donors=None):
    dst_fan={'q':H,'k':H,'v':H,'o':896,'gate':H,'up':H,'down':FFN}[kind]; vals=[]
    for name in (donors or DONORS):
        c=DONORS[name]
        if name=='bitnet' and len(donors or DONORS)>2: continue
        src_fan={'q':c['hidden'],'k':c['hidden'],'v':c['hidden'],'o':c['qh']*c['hd'],
                 'gate':c['hidden'],'up':c['hidden'],'down':c['ffn']}[kind]
        vals.append(float(np.mean(native_rms[(name,kind)]))*math.sqrt(src_fan/dst_fan))
    return float(np.mean(vals))
log('target_rms all',{k:target_rms(k) for k in KINDS})

# ---------- backbone load / forward ----------
def load_backbone(variant_layers=None):
    """returns wte, ln_f, layers list dict ln1,ln2,c_attn,c_proj,fc,down (fp32)"""
    wte=st.get('model.wte.weight'); lnf=st.get('model.ln_f.weight'); layers=[]
    for dl in range(L):
        if variant_layers is None:
            layers.append(dict(ln1=st.get(f'model.h.{dl}.ln_1.weight'),ln2=st.get(f'model.h.{dl}.ln_2.weight'),
                c_attn=st.get(f'model.h.{dl}.attn.c_attn.weight'),c_proj=st.get(f'model.h.{dl}.attn.c_proj.weight'),
                fc=st.get(f'model.h.{dl}.moe.c_fc.weight'),down=st.get(f'model.h.{dl}.moe.c_proj.weight')))
        else:
            F=variant_layers.pop(dl)
            layers.append(dict(ln1=st.get(f'model.h.{dl}.ln_1.weight'),ln2=st.get(f'model.h.{dl}.ln_2.weight'),
                c_attn=np.concatenate([bf16_decode(F['q']),bf16_decode(F['k']),bf16_decode(F['v'])],0),c_proj=bf16_decode(F['o']),
                fc=np.concatenate([bf16_decode(F['gate']),bf16_decode(F['up'])],0),down=bf16_decode(F['down'])))
    return wte,lnf,layers
def rmsnorm(x,w): return x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-5)*w
FREQ=500000.0**(-np.arange(0,64,2)/64)
def rope_batch(x): # T,heads,64
    T=x.shape[0]; ang=np.outer(np.arange(T),FREQ)
    cos=np.cos(ang)[:,None,:]; sin=np.sin(ang)[:,None,:]
    a=x[...,:32].copy(); b=x[...,32:].copy(); y=x.copy()
    y[...,:32]=a*cos-b*sin; y[...,32:]=b*cos+a*sin; return y
def forward_hidden(ids,wte,lnf,layers):
    x=wte[np.array(ids)].astype(np.float32); T=len(ids)
    mask=np.triu(np.ones((T,T),bool),1)
    for ly in layers:
        h=rmsnorm(x,ly['ln1']); qkv=h@ly['c_attn'].T
        q=rope_batch(qkv[:,:896].reshape(T,14,64)); k=rope_batch(qkv[:,896:1024].reshape(T,2,64)); v=qkv[:,1024:].reshape(T,2,64)
        att=np.empty((T,14,64),np.float32)
        for kv in range(2):
            sc=np.einsum('thd,sd->hts',q[:,kv*7:(kv+1)*7],k[:,kv])/8.0
            sc=np.where(mask[None],-1e30,sc); sc-=sc.max(-1,keepdims=True)
            p=np.exp(sc); p/=p.sum(-1,keepdims=True)
            att[:,kv*7:(kv+1)*7]=np.einsum('hts,sd->thd',p,v[:,kv])
        x=x+att.reshape(T,896)@ly['c_proj'].T
        h2=rmsnorm(x,ly['ln2']); fc=h2@ly['fc'].T; g,u=fc[:,:FFN],fc[:,FFN:]
        act=(g/(1+np.exp(-g)))*u; x=x+act@ly['down'].T
    return rmsnorm(x,lnf),x
def gen_greedy(prompt,wte,lnf,layers,n=48):
    toks=list(prompt); caches=[([],[]) for _ in range(L)]; trace=[]
    for step in range(len(prompt)+n-1):
        pos=step; x=wte[toks[pos]].astype(np.float32).copy()
        for dl,ly in enumerate(layers):
            h=rmsnorm(x,ly['ln1']); qkv=ly['c_attn']@h
            q=qkv[:896].reshape(14,64); kk=qkv[896:1024].reshape(2,64); vv=qkv[1024:].reshape(2,64)
            ang=pos*FREQ; cos=np.cos(ang); sin=np.sin(ang)
            def rp(z):
                a=z[...,:32].copy(); b=z[...,32:].copy(); z=z.copy()
                z[...,:32]=a*cos-b*sin; z[...,32:]=b*cos+a*sin; return z
            q=rp(q); kk=rp(kk); Kc,Vc=caches[dl]; Kc.append(kk); Vc.append(vv)
            K=np.stack(Kc); Vv=np.stack(Vc); att=np.empty((14,64),np.float32)
            for hi in range(14):
                kv=hi//7; sc=K[:,kv]@q[hi]/8.0; sc-=sc.max(); p=np.exp(sc); p/=p.sum(); att[hi]=p@Vv[:,kv]
            x=x+ly['c_proj']@att.reshape(-1)
            h2=rmsnorm(x,ly['ln2']); fc=ly['fc']@h2; g,u=fc[:FFN],fc[FFN:]
            x=x+ly['down']@((g/(1+np.exp(-g)))*u)
            if step==len(prompt)-1: trace.append(rms(x))
        if step>=len(prompt)-1:
            logits=wte@rmsnorm(x,lnf); toks.append(int(np.argmax(logits)))
    return toks[len(prompt):],trace
def is_looping(gen):
    if len(gen)>=8:
        run=1
        for i in range(1,len(gen)):
            run=run+1 if gen[i]==gen[i-1] else 1
            if run>=8: return True
    for period in range(1,5):
        reps=0
        for i in range(len(gen)-period):
            if gen[i]==gen[i+period]: reps+=1
            else: reps=0
            if reps>=period*3: return True  # >=4 repeats of cycle
    seen={}
    for i in range(len(gen)-5):
        gram=tuple(gen[i:i+6])
        if gram in seen: return True
        seen[gram]=i
    return False

# tokenizer roundtrip: pure-python BPE from pinned file (config route).
# tokenizers lib decode collides ids>=271356 (added-token reassignment vs sparse vocab);
# encode ids verified identical to lib on all eval/OOD texts, decode file-faithful here.
sys.path.insert(0,'/tmp/tok')
exec(open('/tmp/bpe_test.py').read().split("if __name__")[0])
class TokWrap:
    def __init__(self,path): self.b=BPE(str(path))
    def encode(self,t):
        class E: pass
        e=E(); e.ids=self.b.encode(t); return e
    def decode(self,ids): return self.b.decode(ids)
    def get_vocab_size(self): return len(self.b.inv)
tok_u=TokWrap(W/'union-tokenizer.json'); tok_l=TokWrap(W/'mini_ckpt/tokenizer.json')
eval_recs=json.loads((W/'donor-geometry-eval-records.json').read_text())
ood=[json.loads(l) for l in (W/'ood-50-2026-12-20.jsonl').read_text().splitlines() if l.strip()]
prompts9=cfg['looping_ood']['prompts_9']
texts=[r['_text'] for v in eval_recs.values() for r in v]+[r['prompt'] for r in ood]+prompts9
rt={}
for nm,tok in [('union',tok_u),('like',tok_l)]:
    bad=[]
    for t in texts:
        ids=tok.encode(t).ids
        if tok.decode(ids)!=t: bad.append(t[:60])
    rt[nm]=dict(vocab=tok.get_vocab_size(),roundtrip_bad=len(bad),examples=bad[:3])
log('tokenizer roundtrip',rt)

# ---------- G1 ----------
wte,lnf,layers=load_backbone(); log('backbone loaded')
t0=time.time(); gen,trace=gen_greedy([1204,374,279],wte,lnf,layers,48); log('gen equiv',gen[:8],len(gen),'sec',round(time.time()-t0,1))
g1=gate('G1_forward_equivalence',gen==[279]*48 and max(trace)<=1.852 and bool(np.isfinite(trace).all())
        and rt['union']['roundtrip_bad']==0 and rt['union']['vocab']==273648,
        gen=gen,max_hidden_rms=max(trace),trace=trace,tokenizer=rt,
        note='artifact-native, alpha baked not reapplied; backbone scope')
if not g1:
    (OUT/'summary.md').write_text(f"# Retention ablation 0f561fe6\n\nG1 FAIL gen={gen} max_hidden={max(trace)}\n")
    raise SystemExit('G1 FAIL stop')

# CE machinery (full variant now, while backbone loaded)
def encode_rec(rec,tok):
    ids=tok.encode(rec['_text']).ids[:512]
    prefix='\n'.join(str(rec[k]) for k in ('system','user') if rec.get(k) not in (None,''))
    plen=min(len(tok.encode(prefix).ids),len(ids)) if prefix else 0
    return ids,plen
def ce_variant(wte,lnf,layers):
    out={}
    for tname,tok in [('like',tok_l),('union',tok_u)]:
        for split in ('heldout','anchor'):
            tot=0.0; cnt=0; per=[]
            for rec in eval_recs[split]:
                ids,plen=encode_rec(rec,tok)
                hid,_=forward_hidden(ids,wte,lnf,layers)
                s=0.0; c=0
                for a in range(0,len(ids)-1,64):
                    b=min(a+64,len(ids)-1)
                    logits=hid[a:b]@wte.T
                    if tname=='like': logits[:,200005:]-=30.0
                    tgt=np.array(ids[a+1:b+1])
                    lse=np.logaddexp.reduce(logits,axis=1)
                    nll=lse-logits[np.arange(b-a),tgt]
                    keep=np.array([t>=plen for t in range(a+1,b+1)])
                    s+=float(nll[keep].sum()); c+=int(keep.sum())
                per.append(dict(nll=s,tokens=c,ce=s/c if c else None,ids_len=len(ids),prefix_len=plen))
                tot+=s; cnt+=c; log('ce',tname,split,per[-1])
            out[f'{tname}_{split}']=dict(ce=tot/cnt,nll=tot,tokens=cnt,per_record=per)
    pu=(out['union_heldout']['nll']+out['union_anchor']['nll'])/(out['union_heldout']['tokens']+out['union_anchor']['tokens'])
    out['pooled_union_ce']=pu
    out['pooled_union_tokens']=out['union_heldout']['tokens']+out['union_anchor']['tokens']
    return out
_cached=(OUT/'ce_full.json').exists() and (OUT/'looping_ood.json').exists()
if _cached:
    ce_full=json.loads((OUT/'ce_full.json').read_text())
    _lo=json.loads((OUT/'looping_ood.json').read_text()); loop_res=_lo['prompts9']; ood_res=_lo['ood50']
    log('resume CE/loop/OOD cached')
else:
    ce_full=ce_variant(wte,lnf,layers)
    (OUT/'ce_full.json').write_text(json.dumps(ce_full,indent=2))
    log('ce_full pooled_union',ce_full['pooled_union_ce'])

    # looping/OOD full
    loop_res=[]
    for p in prompts9:
        ids=tok_u.encode(p).ids; g,_=gen_greedy(ids,wte,lnf,layers,48)
        loop_res.append(dict(prompt=p,prompt_ids=ids,gen_ids=g,gen_text=tok_u.decode(g),looping=is_looping(g)))
        log('loop9',p,loop_res[-1]['looping'],g[:12])
    ood_res=[]
    for r in ood:
        ids=tok_u.encode(r['prompt']).ids; g,_=gen_greedy(ids,wte,lnf,layers,48)
        txt=tok_u.decode(g); hit=any(s.lower() in txt.lower() for s in r['must_include_any']); lp=is_looping(g)
        ood_res.append(dict(id=r['id'],prompt=r['prompt'],must_include_any=r['must_include_any'],
            gen_ids=g,gen_text=txt,hit=hit,looping=lp,correct=bool(hit and not lp)))
    log('ood done correct',sum(x['correct'] for x in ood_res),'nonloop',sum(not x['looping'] for x in ood_res))
    (OUT/'looping_ood.json').write_text(json.dumps(dict(prompts9=loop_res,ood50=ood_res),indent=2))
del layers,wte,lnf; gc.collect()

# ---------- G2 retention ----------
ret_path=OUT/'retention.json'
if ret_path.exists():
    retention=json.loads(ret_path.read_text()); log('retention cached')
else:
    retention={}
    for name,c in DONORS.items():
        scopes={}
        # backbone
        base=err=dot=xt2=0.0; per_kind={}; read=0; pack_exact=True
        for kind in KINDS:
            b=e=d=x2=0.0
            for sl in range(c['layers']):
                X=d45.raw_module_matrix(name,sl,kind); read+=1
                if name=='bitnet':
                    Xt=X.copy()
                    # pack-unpack trit exact
                    key=f"model.layers.{sl}.{'self_attn' if kind in ('q','k','v','o') else 'mlp'}.{kind}_proj.weight"
                    packed=d45.dget(name,key); scale=float(d45.dget(name,key[:-7]+'.weight_scale').reshape(-1)[0])
                    trit=np.round(X*scale).astype(np.int16)
                    if not np.array_equal(d45.unpack_trits(d45.pack_trits(trit),trit.size),trit.reshape(-1)): pack_exact=False
                else:
                    Xt=d45.ternary_deq(X)
                X64=X.astype(np.float64); T64=Xt.astype(np.float64)
                b+=float((X64*X64).sum()); e+=float(((X64-T64)**2).sum()); d+=float((X64*T64).sum()); x2+=float((T64*T64).sum())
                del X,Xt,X64,T64
            per_kind[kind]=dict(retention=1-e/b,rel_rms=math.sqrt(e/b),cosine=d/math.sqrt(b*x2),params=int(b and 0) or None)
            base+=b; err+=e; dot+=d; xt2+=x2; log('retention',name,kind,per_kind[kind]['retention'])
        scopes['backbone']=dict(retention=1-err/base,rel_rms=math.sqrt(err/base),cosine=dot/math.sqrt(base*xt2),per_kind=per_kind)
        # embed (+falcon lm_head)
        eb=ee=ed=ex=0.0
        for key in (['model.embed_tokens.weight']+(['lm_head.weight'] if name=='falcon' else [])):
            shp=d45.dshape(name,key); s=d45.store(name)[0]
            # find store containing key
            for ss in d45.store(name):
                if key in ss.header: s=ss
            kb=ke=kd=kx=0.0
            for r0 in range(0,shp[0],4096):
                X=s.rows_bf16(key,r0,min(shp[0],r0+4096)); Xt=d45.ternary_deq(X)
                X64=X.astype(np.float64); T64=Xt.astype(np.float64)
                kb+=float((X64*X64).sum()); ke+=float(((X64-T64)**2).sum()); kd+=float((X64*T64).sum()); kx+=float((T64*T64).sum())
            scopes[key]=dict(retention=1-ke/kb,rel_rms=math.sqrt(ke/kb),cosine=kd/math.sqrt(kb*kx))
            eb+=kb; ee+=ke; ed+=kd; ex+=kx; read+=1; log('retention',name,key,scopes[key]['retention'])
        scopes['embed_pooled']=dict(retention=1-ee/eb,rel_rms=math.sqrt(ee/eb),cosine=ed/math.sqrt(eb*ex))
        pb,pe,pd,px=base+eb,err+ee,dot+ed,xt2+ex
        scopes['pooled_backbone_embed']=dict(retention=1-pe/pb,rel_rms=math.sqrt(pe/pb),cosine=pd/math.sqrt(pb*px))
        retention[name]=dict(scopes=scopes,scoped_tensors_read=read,pack_unpack_exact=pack_exact,
            excluded='norms/biases/scales declared excluded')
        ret_path.write_text(json.dumps(retention,indent=2))
g2=gate('G2_retention',all(retention[n]['scopes']['backbone']['retention']>=0.90
        and retention[n]['scopes']['pooled_backbone_embed']['retention']>=0.90
        and retention[n]['pack_unpack_exact'] for n in DONORS),
    donors={n:dict(backbone_pct=100*retention[n]['scopes']['backbone']['retention'],
                   pooled_pct=100*retention[n]['scopes']['pooled_backbone_embed']['retention'],
                   embed_pct=100*retention[n]['scopes']['embed_pooled']['retention'],
                   pack_unpack_exact=retention[n]['pack_unpack_exact']) for n in DONORS})

# ---------- LODO ablation + diagnostic ----------
bases={n:np.load(W/f'full-ternary-merge-d45db917/basis_aligned_{n}.npy') for n in DONORS}
bands={n:d45.band_weights(c['layers']) for n,c in DONORS.items()}
def aligned_source(name,layer):
    c=DONORS[name]; Q=bases[name]; out={}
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
    out['q']=d45.head_fold_rows(qf,qheads,14); out['k']=d45.head_fold_rows(kf,kheads,2)
    out['v']=d45.head_fold_rows(vf,kheads,2); out['o']=d45.head_fold_cols(of,oheads,14,q_order_norms=qnorms)
    return out
def finalize(acc,donors=None):
    out={}
    for k in KINDS:
        X=acc[k]; out[k]=(X/(rms(X)+1e-12)*target_rms(k,donors)).astype(np.float32)
    return out
def quantize_artifact(F,dl):
    out={}
    for k in KINDS:
        T,g=d45.quant_rows(F[k]); X=(T*g).astype(np.float16).astype(np.float32); X=bf16_round(X)
        if k in ('o','down'): X=bf16_round(X*alphas[dl])
        out[k]=(X.view(np.uint32)>>16).astype(np.uint16)  # bf16 bits, memory
    return out
def bf16_decode(u): return (u.astype(np.uint32)<<16).view(np.float32)
pair_cache={}
def untouched_pair(pname):
    if pname not in pair_cache:
        pair_cache[pname]={dl:dict(np.load(W/f'full-ternary-merge-d45db917/pair{pname}_layer_{dl:02d}.npz')) for dl in range(L)}
    return pair_cache[pname]
abl_path=OUT/'ablation_ce.json'
ablation=json.loads(abl_path.read_text()) if abl_path.exists() else {}
diag_path=OUT/'diagnostic.json'
diagnostic=json.loads(diag_path.read_text()) if diag_path.exists() else {}
PAIRS={'phi4':('A','llama'),'llama':('A','phi4'),'falcon':('B','bitnet'),'bitnet':('B','falcon')}
# survivor -> ablated donor
for survivor,(pname,ablated) in [(v[1],(v[0],k)) for k,v in PAIRS.items()]:
    if ablated in ablation and survivor in diagnostic:
        log('ablation cached',ablated); continue
    t0=time.time()
    stack={k:np.zeros((L,)+SHAPES[k],np.float32) for k in KINDS}
    for sl in range(DONORS[survivor]['layers']):
        A=aligned_source(survivor,sl)
        for dl in range(L):
            for j,w in bands[survivor][dl]:
                if j!=sl: continue
                for k in KINDS:
                    stack[k][dl]+=w*(A[k]/(rms(A[k])+1e-12))  # single-donor pair: w/1
        log('lodo aligned survivor',survivor,'layer',sl,'sec',round(time.time()-t0))
    # diagnostic: contribution = stack/2 (pair of 2) vs artifact backbone
    diag={}
    for dl in range(L):
        ca=st.get(f'model.h.{dl}.attn.c_attn.weight'); fc=st.get(f'model.h.{dl}.moe.c_fc.weight')
        art=dict(q=ca[:896],k=ca[896:1024],v=ca[1024:],o=st.get(f'model.h.{dl}.attn.c_proj.weight'),
                 gate=fc[:FFN],up=fc[FFN:],down=st.get(f'model.h.{dl}.moe.c_proj.weight'))
        diag[str(dl)]={}
        for k in KINDS:
            C=(stack[k][dl]/2).astype(np.float64); Y=art[k].astype(np.float64)
            diag[str(dl)][k]=dict(cosine=float((C*Y).sum()/math.sqrt((C*C).sum()*(Y*Y).sum())),
                sign_agreement=float((np.sign(C)==np.sign(Y)).mean()))
    diagnostic[survivor]=diag; diag_path.write_text(json.dumps(diagnostic,indent=2))
    # single-donor pair finalize + ternary_deq, stage3 with untouched pair
    other='B' if pname=='A' else 'A'
    variant={}
    for dl in range(L):
        acc={k:stack[k][dl] for k in KINDS}
        F=finalize(acc,donors=[survivor]); F={k:d45.ternary_deq(F[k]) for k in KINDS}
        untouched=dict(np.load(W/f'full-ternary-merge-d45db917/pair{other}_layer_{dl:02d}.npz'))
        acc3={}
        for k in KINDS:
            a=F[k] if pname=='A' else untouched[k]
            b=untouched[k] if pname=='A' else F[k]
            acc3[k]=0.5*(a/(rms(a)+1e-12)+b/(rms(b)+1e-12))
        variant[dl]=quantize_artifact(finalize(acc3,donors=None),dl); del untouched,acc3,F
    del stack; pair_cache.clear(); gc.collect()
    wte,lnf,layers=load_backbone(variant); del variant; gc.collect()
    ce=ce_variant(wte,lnf,layers); del layers,wte,lnf; gc.collect()
    ablation[ablated]=dict(survivor=survivor,pair=pname,ce=ce,
        delta_pooled_union=ce['pooled_union_ce']-ce_full['pooled_union_ce'],
        delta_like_held=ce['like_heldout']['ce']-ce_full['like_heldout']['ce'],
        delta_like_anchor=ce['like_anchor']['ce']-ce_full['like_anchor']['ce'],
        delta_union_held=ce['union_heldout']['ce']-ce_full['union_heldout']['ce'],
        delta_union_anchor=ce['union_anchor']['ce']-ce_full['union_anchor']['ce'],
        sec=time.time()-t0)
    abl_path.write_text(json.dumps(ablation,indent=2))
    log('ABLATION',ablated,'delta_pooled_union',ablation[ablated]['delta_pooled_union'])

# ---------- final gates ----------
ce_all=[ce_full]+[ablation[n]['ce'] for n in DONORS]
def ce_finite(ce):
    return all(math.isfinite(ce[f'{t}_{s}']['ce']) and ce[f'{t}_{s}']['tokens']>0
               for t in ('like','union') for s in ('heldout','anchor'))
g3=gate('G3_ce_finite',all(ce_finite(c) for c in ce_all),
    full=dict(like_held_ce=ce_full['like_heldout']['ce'],like_anchor_ce=ce_full['like_anchor']['ce'],
              union_held_ce=ce_full['union_heldout']['ce'],union_anchor_ce=ce_full['union_anchor']['ce'],
              pooled_union_ce=ce_full['pooled_union_ce'],
              tokens={k:ce_full[k]['tokens'] for k in ce_full if isinstance(ce_full[k],dict)}))
g4=gate('G4_ablation',all(ablation[n]['delta_pooled_union']>=0.02 for n in DONORS),
    deltas={n:ablation[n]['delta_pooled_union'] for n in DONORS},
    per_split={n:{k:ablation[n][k] for k in ablation[n] if k.startswith('delta_')} for n in DONORS})
nloop=sum(x['looping'] for x in loop_res)
g5=gate('G5_looping',nloop<9,looping_count=nloop,of=9,
    ood_correct=sum(x['correct'] for x in ood_res),ood_scored=len(ood_res),
    ood_nonlooping=sum(not x['looping'] for x in ood_res),
    ood_accuracy=sum(x['correct'] for x in ood_res)/len(ood_res))
proper=bool(g0 and g1 and g2 and g3 and g4 and g5)
gate('proper_merge_claim',proper,claim=proper,
     note='ONLY if G0-G5 all pass' if proper else 'withheld; core bind blocked; next lever new exact hash')
summary=dict(config_sha256=canon,artifact_sha256=art_sha,gates=gates,ce_full=ce_full,
    retention={n:{s:{k:v for k,v in retention[n]['scopes'][s].items() if k!='per_kind'} for s in retention[n]['scopes']} for n in DONORS},
    ablation_deltas={n:ablation[n]['delta_pooled_union'] for n in DONORS},
    looping=f"{nloop}/9",ood_correct=sum(x['correct'] for x in ood_res),proper_merge_claim=proper)
(OUT/'ce_probes.json').write_text(json.dumps(dict(full=ce_full,ablation={n:ablation[n]['ce'] for n in DONORS}),indent=2))
(OUT/'summary.json').write_text(json.dumps(summary,indent=2,default=str))
lines=[f"# Retention/ablation 0f561fe6 — cef96eed","",
 f"Proper-merge claim: **{proper}** (G0 {g0} G1 {g1} G2 {g2} G3 {g3} G4 {g4} G5 {g5})","",
 f"CE full: like_held {ce_full['like_heldout']['ce']} like_anchor {ce_full['like_anchor']['ce']} union_held {ce_full['union_heldout']['ce']} union_anchor {ce_full['union_anchor']['ce']} pooled_union {ce_full['pooled_union_ce']}","",
 "Retention backbone/pooled %: "+"; ".join(f"{n} {100*retention[n]['scopes']['backbone']['retention']:.4f}/{100*retention[n]['scopes']['pooled_backbone_embed']['retention']:.4f}" for n in DONORS),"",
 "Ablation delta pooled union: "+"; ".join(f"{n} {ablation[n]['delta_pooled_union']}" for n in DONORS),"",
 f"Looping {nloop}/9; OOD correct {sum(x['correct'] for x in ood_res)}/50 nonlooping {sum(not x['looping'] for x in ood_res)}/50","",
 "No adoption/push/publish. Backbone scope only, no full-model claim."]
(OUT/'summary.md').write_text("\n".join(lines))
log('DONE proper',proper)
