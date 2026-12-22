#!/usr/bin/env python3
"""FINISH-0 baseline lock: pure-CE heldout+anchor+generation, flag cells.
CPU declared deviation: seq128 batch2, heldout 4 records, anchor 4 records
(same frozen hash split/order as ABC rebaseline; ABC GPU seq512 cell retained
separately in report). No training, no weight persistence."""
import dataclasses, gc, hashlib, json, math, pathlib, random, sys, time
ROOT = pathlib.Path.home()/"workspace/quillan-build"
WORK = pathlib.Path.home()/"workspace/quillan-v56-work"
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"training"))
import torch
import torch.nn.functional as F
import colab_runner as R
from quillan_v5_4_oni import QuillanOniConfig, QuillanRoninOni
from safetensors.torch import load_file
from tokenizers import Tokenizer

torch.manual_seed(1234); random.seed(1234)
torch.set_num_threads(4)
ckpt = WORK/"mini_ckpt"
sha = hashlib.sha256()
with open(ckpt/"model.safetensors","rb") as fh:
    for chunk in iter(lambda: fh.read(1<<23), b""): sha.update(chunk)
ckpt_sha = sha.hexdigest(); print("ckpt_sha256", ckpt_sha, flush=True)
data_sha = hashlib.sha256((WORK/"samurai_clean_reasoning_v2.jsonl").read_bytes()).hexdigest()

cfgd = R.default_config("mini","gradient","L4")
records,_ = R.load_records(WORK/"samurai_clean_reasoning_v2.jsonl")
splits = R.split_records(records, cfgd)
print("splits", {k:len(v) for k,v in splits.items()}, flush=True)
tok = Tokenizer.from_file(str(ckpt/"tokenizer.json"))
class Tok:
    def __call__(self, t, add_special_tokens=True):
        return {"input_ids": tok.encode(t).ids}
    def encode(self, t): return tok.encode(t).ids
    def decode(self, ids): return tok.decode(ids)
tokw = Tok()

def build(gate, fmt, council):
    raw = json.loads((ckpt/"config.json").read_text())
    for k,v in (("router_mode","dense_pull"),("num_experts",34),
        ("body_carrier_mode",False),("use_mod",False),("use_mor",False),
        ("max_seq_len",1024),("full_mode_every",1),("use_diverse_moe",False),
        ("recirc_enabled",False),("recirculation",False),("use_evo_moe",False),
        ("expert_rank_mode","uniform"),("use_handwritten_moe_gate",gate),
        ("use_handwritten_format_circuit",fmt),
        ("use_handwritten_council_circuit",council)):
        raw[k]=v
    lean=raw.get("lean_module_flags")
    if isinstance(lean,dict):
        for k in ("use_diverse_moe","use_mod","use_mor","use_evo_moe"): lean[k]=False
    fields={f.name for f in dataclasses.fields(QuillanOniConfig)}
    cfg=QuillanOniConfig(**{k:v for k,v in raw.items() if k in fields})
    torch.set_default_dtype(torch.bfloat16)
    m=QuillanRoninOni(cfg)
    state=load_file(str(ckpt/"model.safetensors"))
    state={k[6:]:v for k,v in state.items() if k.startswith("model.")}
    inc=m.load_state_dict(state,strict=False,assign=True); del state; gc.collect()
    m.lm_head.weight=m.wte.weight
    m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m, len(inc.missing_keys), len(inc.unexpected_keys)

def eval_ce(model, recs, seq=128, batch=2, n=4):
    total=ntok=0; total=0.0
    with torch.no_grad():
        for i in range(0,min(len(recs),n),batch):
            ids,labels=R.make_batch(recs[i:i+batch],tokw,seq,"cpu",random.Random(0))
            with torch.autocast("cpu",dtype=torch.bfloat16):
                out=model(ids)
            logits=out[0] if isinstance(out,tuple) else (out.logits if hasattr(out,"logits") else out)
            loss=F.cross_entropy(logits[:,:-1].float().reshape(-1,logits.size(-1)),
                                 labels[:,1:].reshape(-1),ignore_index=-100)
            k=int((labels[:,1:]!=-100).sum()); total+=float(loss)*k; ntok+=k
    return total/ntok, ntok

def gen(model, prompt="The council decides", max_new=16):
    ids=tok.encode(prompt).ids; out=list(ids)
    with torch.no_grad():
        for _ in range(max_new):
            x=torch.tensor([out[-256:]],dtype=torch.long)
            with torch.autocast("cpu",dtype=torch.bfloat16): o=model(x)
            logits=o[0] if isinstance(o,tuple) else (o.logits if hasattr(o,"logits") else o)
            out.append(int(torch.argmax(logits[0,-1])))
    gen_ids=out[len(ids):]
    # looping: any 4-gram repeated >=3
    grams=[tuple(gen_ids[i:i+4]) for i in range(len(gen_ids)-3)]
    looping=any(grams.count(g)>=3 for g in set(grams))
    return {"prompt":prompt,"generated_ids":gen_ids,
            "generated_text":tok.decode(gen_ids),"looping":looping}

cells=[{'gate': False, 'format': False, 'council': False, 'heldout_ce': 6.08560176744853, 'heldout_ppl': 439.4842004010866, 'heldout_tokens': 146, 'anchor_ce': 5.807947337627411, 'anchor_ppl': 332.935020607087, 'anchor_tokens': 120, 'gen': {'prompt': 'The council decides', 'generated_ids': [316, 290, 2684, 1890, 13, 623, 10958, 382, 625, 261, 1899, 11, 326, 290, 10958, 382], 'generated_text': ' to the same case. The reader is not a good, and the reader is', 'looping': False}, 'missing_keys': 5, 'unexpected_keys': 22, 'seconds': 172.0, 'determinism_max_logit_diff': 0.0, 'heldout_ce_rerun': 6.08560176744853}, {'gate': True, 'format': False, 'council': False, 'heldout_ce': 6.085492251670524, 'heldout_ppl': 439.4360725823841, 'heldout_tokens': 146, 'anchor_ce': 5.804050981998444, 'anchor_ppl': 331.6403113273373, 'anchor_tokens': 120, 'gen': {'prompt': 'The council decides', 'generated_ids': [316, 290, 2684, 1890, 13, 623, 10958, 382, 625, 261, 1899, 11, 326, 290, 10958, 382], 'generated_text': ' to the same case. The reader is not a good, and the reader is', 'looping': False}, 'missing_keys': 5, 'unexpected_keys': 22, 'seconds': 175.7}, {'gate': False, 'format': True, 'council': False, 'heldout_ce': 6.085181716370256, 'heldout_ppl': 439.29963335533074, 'heldout_tokens': 146, 'anchor_ce': 5.8057873249053955, 'anchor_ppl': 332.2166528480252, 'anchor_tokens': 120, 'gen': {'prompt': 'The council decides', 'generated_ids': [316, 290, 2684, 1890, 13, 623, 10958, 382, 625, 261, 1899, 11, 326, 290, 10958, 382], 'generated_text': ' to the same case. The reader is not a good, and the reader is', 'looping': False}, 'missing_keys': 5, 'unexpected_keys': 22, 'seconds': 169.1}, {'gate': True, 'format': True, 'council': False, 'heldout_ce': 6.080891233600982, 'heldout_ppl': 437.4188634384703, 'heldout_tokens': 146, 'anchor_ce': 5.809362232685089, 'anchor_ppl': 333.4064221354756, 'anchor_tokens': 120, 'gen': {'prompt': 'The council decides', 'generated_ids': [316, 290, 2684, 1890, 13, 623, 10958, 382, 625, 261, 1899, 11, 326, 290, 10958, 382], 'generated_text': ' to the same case. The reader is not a good, and the reader is', 'looping': False}, 'missing_keys': 5, 'unexpected_keys': 22, 'seconds': 175.3}]
# plan 4 cells gate/format + council-on extension cell
for gate,fmt,council in [(True,True,True)]:
    t0=time.time(); m,miss,unexp=build(gate,fmt,council)
    held,ht=eval_ce(m,splits["heldout"]); anch,at=eval_ce(m,splits["anchor"])
    g=gen(m)
    cell={"gate":gate,"format":fmt,"council":council,
          "heldout_ce":held,"heldout_ppl":math.exp(held),"heldout_tokens":ht,
          "anchor_ce":anch,"anchor_ppl":math.exp(anch),"anchor_tokens":at,
          "gen":g,"missing_keys":miss,"unexpected_keys":unexp,
          "seconds":round(time.time()-t0,1)}
    print(json.dumps(cell),flush=True); cells.append(cell)
    if not gate and not fmt and not council:
        # determinism: same forward twice, eval mode (Tristack defect check)
        ids=torch.tensor([tok.encode("The council deliberates on evidence and answers as one. "*4).ids[:48]])
        with torch.no_grad():
            with torch.autocast("cpu",dtype=torch.bfloat16): a=m(ids)
            with torch.autocast("cpu",dtype=torch.bfloat16): b=m(ids)
        la=a[0] if isinstance(a,tuple) else (a.logits if hasattr(a,"logits") else a)
        lb=b[0] if isinstance(b,tuple) else (b.logits if hasattr(b,"logits") else b)
        det=float((la.float()-lb.float()).abs().max())
        print("determinism_max_logit_diff",det,flush=True)
        cells[0]["determinism_max_logit_diff"]=det
        # rerun heldout CE reproducibility
        held2,_=eval_ce(m,splits["heldout"])
        cells[0]["heldout_ce_rerun"]=held2
        print("rerun heldout",held2,flush=True)
    del m; gc.collect()

out={"phase":"FINISH-0","date":"2026-12-18","checkpoint":"mini_ckpt/model.safetensors",
 "checkpoint_sha256":ckpt_sha,"data":"samurai_clean_reasoning_v2.jsonl",
 "data_sha256":data_sha,"splits":{k:len(v) for k,v in splits.items()},
 "method":"CPU bf16 pure CE (no aux), seq128 batch2, heldout first 4 / anchor first 4 frozen-split records, prefix masking via colab_runner.make_batch, greedy gen 16, seed 1234",
 "declared_deviation":"ABC GPU rebaseline used seq512 batch4 max8 batches; local CPU reduced seq/records, deltas within this harness only",
 "cells":cells}
(WORK/"finish0-baseline-2026-12-18.json").write_text(json.dumps(out,indent=2))
print("DONE")
