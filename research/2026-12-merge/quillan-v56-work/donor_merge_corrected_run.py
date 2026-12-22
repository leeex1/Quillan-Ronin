#!/usr/bin/env python3
"""Corrected donor merge phase1: donor-mean substrate (backbone a=1, embed capped delta a=1).
Config hash verified by caller. Memory-chunked for 7GB VM."""
import hashlib, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, "/home/hatch/workspace/quillan-build")
from donor_projection_fixed import fit_alignment, project_layer, assemble, donor_layer_index, unpack_bitnet, PAIRS, GEOMETRY
from safetensors import safe_open
from safetensors.torch import save_file
torch.set_num_threads(4)
W = Path("/home/hatch/workspace/quillan-v56-work")
DONOR_CFG = {"phi4":{"dir":"phi4","head_dim":128,"layers":32},"llama":{"dir":"llama","head_dim":64,"layers":16},
 "bitnet":{"dir":"bitnet","head_dim":128,"layers":30},"falcon":{"dir":"falcon","head_dim":256,"layers":18}}
ROLE_KEYS = {"q":"self_attn.q_proj.weight","k":"self_attn.k_proj.weight","v":"self_attn.v_proj.weight",
 "o":"self_attn.o_proj.weight","gate":"mlp.gate_proj.weight","up":"mlp.up_proj.weight","down":"mlp.down_proj.weight"}
def vocab(p):
    t=json.load(open(p)); v=dict(t["model"]["vocab"])
    for a in t.get("added_tokens",[]): v[a["content"]]=a["id"]
    return v
def files(d): return sorted((W/"donors"/d).glob("*.safetensors"))
def get(fs,key):
    for f in fs:
        with safe_open(str(f),framework="pt") as fh:
            if key in fh.keys():
                t=fh.get_tensor(key)
                if t.dtype==torch.uint8:
                    return unpack_bitnet(t, fh.get_tensor(key+"_scale").float().item())
                return t
    raise KeyError(key)
def main():
    t0=time.time(); cfg=json.load(open(W/"donor-merge-corrected-config-2026-12-19.json"))
    mini_tok=vocab(W/"mini_ckpt/tokenizer.json"); reach={s:i for s,i in mini_tok.items() if i<200000}
    with safe_open(str(W/"mini_ckpt/model.safetensors"),framework="pt") as fh:
        sd={k:fh.get_tensor(k) for k in fh.keys()}
    print("owner params",sum(v.numel() for v in sd.values()),flush=True)
    ck=W/"donor-merge-acc-ckpt.pt"
    if ck.exists():
        d=torch.load(ck); out=assemble(sd,d["embedding"],d["acc"])
        outp=W/"donors/quillan_mini_donor_substrate_a1.safetensors"
        save_file(out,str(outp),metadata={"build":"corrected_4to2to1_substrate_backbone_a1_embed_capped_a1"})
        print("saved-resume",outp,outp.stat().st_size,"params",sum(v.numel() for v in out.values()),"sha256",hashlib.sha256(outp.read_bytes()).hexdigest(),flush=True); return
    owner_emb=sd["model.wte.weight"].float()
    # embedding accumulation: pair-mean of pair-means = weighted by pair counts (merge_embedding logic, chunked)
    pair_acc=[torch.zeros_like(owner_emb),torch.zeros_like(owner_emb)]
    pair_cnt=[torch.zeros(200005),torch.zeros(200005)]
    maps={}; cos={}
    for pi,pair in enumerate(PAIRS):
        for name in pair:
            dc=DONOR_CFG[name]; fs=files(dc["dir"])
            dv=vocab(W/"donors"/dc["dir"]/"tokenizer.json")
            pairs=sorted((i,dv[s]) for s,i in reach.items() if s in dv)
            ok=torch.tensor([p[0] for p in pairs]); did=torch.tensor([p[1] for p in pairs])
            emb=get(fs,"model.embed_tokens.weight")  # bf16
            n=min(30000,len(pairs)//2); idx=torch.linspace(0,len(pairs)-1,2*n).long()
            X=emb[did[idx[:n]]].float(); Y=owner_emb[ok[idx[:n]]]
            P,Q,md,mo=fit_alignment(X,Y,1e-3); del X,Y
            ev=idx[n:]; rec=(emb[did[ev]].float()-md)@P+mo
            cos[name]=float(torch.nn.functional.cosine_similarity(rec,owner_emb[ok[ev]],dim=-1).mean()); del rec
            print(name,"coverage",len(pairs),"cos",round(cos[name],4),f"{time.time()-t0:.0f}s",flush=True)
            for s in range(0,len(pairs),20000):
                sl=slice(s,s+20000)
                pair_acc[pi][ok[sl]] += (emb[did[sl]].float()-md)@P+mo
                pair_cnt[pi][ok[sl]] += 1
            del emb
            maps[name]=(P,Q)
    total=pair_cnt[0]+pair_cnt[1]; merged=torch.zeros_like(owner_emb); know=total>0
    for pi in range(2):
        nz=pair_cnt[pi]>0; pair_acc[pi][nz]/=pair_cnt[pi][nz].unsqueeze(-1)
    merged[know]=(pair_acc[0][know]*pair_cnt[0][know,None]+pair_acc[1][know]*pair_cnt[1][know,None])/total[know,None]
    del pair_acc
    delta=merged-owner_emb; del merged
    cap=0.35*owner_emb[:200000].norm(dim=-1); dn=delta[:200000].norm(dim=-1)
    scale=torch.where(dn>cap,cap/(dn+1e-8),torch.ones_like(dn))
    embedding=owner_emb.clone(); embedding[:200000]+=delta[:200000]*scale.unsqueeze(-1)
    embedding[200000:]=owner_emb[200000:]; del delta,owner_emb
    print("embedding done",f"{time.time()-t0:.0f}s",flush=True)
    L=GEOMETRY["layers"]; acc=None
    for pair in PAIRS:
        for name in pair:
            dc=DONOR_CFG[name]; fs=files(dc["dir"]); P,Q=maps[name]
            for i in range(L):
                dl=donor_layer_index(i,L,dc["layers"]); pre=f"model.layers.{dl}."
                try: Wd={r:get(fs,pre+k) for r,k in ROLE_KEYS.items()}
                except KeyError:
                    qkv=get(fs,pre+"self_attn.qkv_proj.weight"); gu=get(fs,pre+"mlp.gate_up_proj.weight")
                    D=qkv.shape[1]; kvd=(qkv.shape[0]-D)//2; Fd=gu.shape[0]//2
                    Wd={"q":qkv[:D],"k":qkv[D:D+kvd],"v":qkv[D+kvd:],"o":get(fs,pre+ROLE_KEYS["o"]),
                        "gate":gu[:Fd],"up":gu[Fd:],"down":get(fs,pre+ROLE_KEYS["down"])}
                for nk,dk in (("ln1","input_layernorm.weight"),("ln2","post_attention_layernorm.weight")):
                    try: Wd[nk]=get(fs,pre+dk)
                    except KeyError: pass
                proj=project_layer(Wd,P,Q,dc["head_dim"]); del Wd
                if acc is None: acc=[None]*L
                if acc[i] is None: acc[i]={k:v/4.0 for k,v in proj.items()}
                else:
                    for k in acc[i]: acc[i][k]+=proj[k]/4.0
                del proj
            print("projected",name,f"{time.time()-t0:.0f}s",flush=True)
    torch.save({"embedding":embedding,"acc":acc},W/"donor-merge-acc-ckpt.pt")
    out=assemble(sd,embedding,acc)
    outp=W/"donors/quillan_mini_donor_substrate_a1.safetensors"
    save_file(out,str(outp),metadata={"build":"corrected_4to2to1_substrate_backbone_a1_embed_capped_a1","align_cos":json.dumps(cos)})
    print("saved",outp,outp.stat().st_size,"params",sum(v.numel() for v in out.values()),
          "sha256",hashlib.sha256(outp.read_bytes()).hexdigest(),f"{time.time()-t0:.0f}s",flush=True)
    json.dump({"cos":cos,"seconds":time.time()-t0},open(W/"donor-merge-phase1.json","w"),indent=2)
if __name__=="__main__": main()
