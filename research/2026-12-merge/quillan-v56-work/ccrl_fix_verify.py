import json, math, pathlib, random, sys, gc, statistics
ROOT=pathlib.Path.home()/"workspace/quillan-build"
sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"training"))
import torch, colab_runner as R
WORK=pathlib.Path.home()/"workspace/quillan-v56-work"
cfg=R.default_config("mini","gradient","L4")
records,_=R.load_records(WORK/"samurai_clean_reasoning_v2.jsonl")
splits=R.split_records(records,cfg)
from tokenizers import Tokenizer as _Tok
_raw=_Tok.from_file(str(WORK/"mini_ckpt/tokenizer.json"))
class _Wrap:
    def __call__(self,text,add_special_tokens=True):
        return {"input_ids":_raw.encode(text,add_special_tokens=add_special_tokens).ids}
tok=_Wrap()
raw=json.loads((WORK/"mini_ckpt/config.json").read_text())
for k,v in (("router_mode","dense_pull"),("num_experts",34),("body_carrier_mode",False),
 ("use_mod",False),("use_mor",False),("max_seq_len",1024),("full_mode_every",1),
 ("use_diverse_moe",False),("recirc_enabled",False),("recirculation",False),
 ("use_evo_moe",False),("expert_rank_mode","uniform")): raw[k]=v
lean=raw.get("lean_module_flags")
if isinstance(lean,dict):
    for k in ("use_diverse_moe","use_mod","use_mor","use_evo_moe"): lean[k]=False
from configuration_quillan_oni import QuillanOniConfig
from modeling_quillan_oni import QuillanOniForCausalLM
from safetensors.torch import load_file
torch.set_default_dtype(torch.bfloat16)
model=QuillanOniForCausalLM(QuillanOniConfig(**{k:v for k,v in raw.items() if k not in ("architectures","auto_map","torch_dtype")}))
state=load_file(str(WORK/"mini_ckpt/model.safetensors"))
for k in list(state):
    if k in R.MIGRATION_DROPS: del state[k]
model.load_state_dict(state,strict=False,assign=True); del state; gc.collect()
core=model.model; core.lm_head.weight=core.wte.weight
grad_params=R.scoped_params(model,"backbone_no_wte")
for _,p in model.named_parameters(): p.requires_grad_(False)
for _,p in grad_params: p.requires_grad_(True)
params=[p for _,p in grad_params]; names=[n for n,_ in grad_params]
rng=random.Random(cfg["seed"]); train=splits["train"]
chunks=[[train[rng.randrange(len(train))]] for _ in range(4)]
model.train()
def batch(i):
    return R.make_batch(chunks[i],tok,256,"cpu",random.Random(1000+i))
# identity + single count beta 0.1
ids,labels=batch(0)
def wrapper_loss(w,beta,seed=7):
    core.cfg.ccrl_reward_weight=w; core.cfg.ccrl_beta=beta
    core.cfg.ccrl_lambda_vir=1.0; core.cfg.ccrl_lambda_ice=1.0
    torch.manual_seed(seed)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        return model(input_ids=ids,labels=labels)
out0=wrapper_loss(0.0,0.1); loss0=float(out0.loss.detach())
print("w0 ccrl in aux", "ccrl_value" in out0.aux_loss, "last_ccrl", core._last_ccrl, flush=True)
del out0; gc.collect()
out1=wrapper_loss(0.03,0.1); loss1=float(out1.loss.detach())
aux=out1.aux_loss; ccrl=float(aux["ccrl_value"].detach())
ta=float(core.total_aux_loss(aux).detach())
ta_no=float(core.total_aux_loss({k:v for k,v in aux.items() if k!="ccrl_value"}).detach())
print("w003 beta0.1 ccrl",ccrl,"loss_diff",loss1-loss0,"expected",0.03*ccrl,
      "single_count_contrib",ta-ta_no,flush=True)
del out1; gc.collect()
for beta in (0.01,0.1,0.3):
    rows=[]
    for i in range(4):
        ids,labels=batch(i)
        core.cfg.ccrl_reward_weight=0.03; core.cfg.ccrl_beta=beta
        with torch.autocast("cpu",dtype=torch.bfloat16):
            logits,ce,aux=core(ids,labels=labels,return_aux=True,compute_aux=True)
        cc=aux["ccrl_value"]
        def gn(loss,idx=None):
            ps=params if idx is None else [params[j] for j in idx]
            g=torch.autograd.grad(loss,ps,retain_graph=True,allow_unused=True)
            return float(sum(float(x.float().norm())**2 for x in g if x is not None)**0.5)
        ridx=[j for j,n in enumerate(names) if "pull_gate" in n]
        row={"ce":float(ce.detach()),"ccrl":float(cc.detach()),"g_ce":gn(ce),
             "g_ccrl_raw":gn(cc),"g_ccrl_router":gn(cc,ridx),"g_ce_router":gn(ce,ridx),
             "last_ccrl":dict(core._last_ccrl)}
        row["ratio_w003"]=0.03*row["g_ccrl_raw"]/row["g_ce"]
        rows.append(row); print("beta",beta,"batch",i,json.dumps(row),flush=True)
        del logits,ce,aux,cc; gc.collect()
    print("BETA_SUMMARY",beta,"ccrl_mean",statistics.mean(r["ccrl"] for r in rows),
          "g_ccrl_raw_mean",statistics.mean(r["g_ccrl_raw"] for r in rows),
          "g_ce_mean",statistics.mean(r["g_ce"] for r in rows),
          "ratio_w003_mean",statistics.mean(r["ratio_w003"] for r in rows),
          "router_ccrl_mean",statistics.mean(r["g_ccrl_router"] for r in rows),
          "router_ce_mean",statistics.mean(r["g_ce_router"] for r in rows),flush=True)
