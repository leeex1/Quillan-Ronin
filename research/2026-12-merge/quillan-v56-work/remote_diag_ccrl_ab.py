import sys, os, json, math, random, pathlib, gc, statistics
sys.path.insert(0,'/content/src'); sys.path.insert(0,'/content/training')
os.chdir('/content')
import torch
import torch.nn.functional as F
import colab_runner as R
cfg=R.default_config("mini","gradient","L4")
cfg.update(gradient_scope="backbone_no_wte",gradient_lr_peak=2e-6,micro_batch=2,grad_accum=16,
 ccrl_reward_weight=0.03,ccrl_beta=0.01,ccrl_lambda_vir=1.0,ccrl_lambda_ice=1.0,
 checkpoint_every_steps=20,probe_every_steps=5,run_id="diag")
records,audit=R.load_records(pathlib.Path('/content/samurai_clean_reasoning_v2.jsonl'))
splits=R.split_records(records,cfg)
print("splits",{k:len(v) for k,v in splits.items()},flush=True)
tok,tok_info=R.load_tokenizer(pathlib.Path('/content/mini_ckpt/mini_ckpt'),allow_byte=False)
print("tok",tok_info,flush=True)
# prep A/B dirs with config
import shutil
for run in ("v56-mini-ccrl-ab-a-off","v56-mini-ccrl-ab-b-on"):
    d=pathlib.Path(f"/content/work/runs/{run}/step-000005")
    if not (d/"config.json").exists():
        shutil.copy('/content/mini_ckpt/mini_ckpt/config.json', d/"config.json")
ckpts={"baseline":"/content/mini_ckpt/mini_ckpt",
 "A_off_step5":"/content/work/runs/v56-mini-ccrl-ab-a-off/step-000005",
 "B_on_step5":"/content/work/runs/v56-mini-ccrl-ab-b-on/step-000005"}
results={}
for name,path in ckpts.items():
    model,rep=R.load_real_model(pathlib.Path(path),cfg,"cuda")
    core=getattr(model,"model",model)
    for f,v in (("ccrl_reward_weight",0.03),("ccrl_beta",0.01),("ccrl_lambda_vir",1.0),("ccrl_lambda_ice",1.0)):
        setattr(core.cfg,f,v)
    held=R.eval_ce(model,splits["heldout"],tok,512,"cuda")
    anch=R.eval_ce(model,splits["anchor"],tok,512,"cuda")
    gen=R.gen_check(model,tok,"cuda",seq_len=512)
    # pull utilization: 4 batches heldout micro2 seq512, capture last block probs + expert out
    captured={}
    def block_hook(mod,inp,out):
        try: captured['probs']=out[2].detach().float().cpu()
        except Exception as e: captured['probs_err']=str(e)
    def moe_hook(mod,inp,out):
        eo=getattr(mod,"_last_expert_out",None)
        if eo is not None: captured['expert_out']=eo.detach()
    h1=core.h[-1].register_forward_hook(block_hook)
    h2=core.h[-1].moe.register_forward_hook(moe_hook)
    rows=[]
    model.train()
    rng=random.Random(1234)
    for bi in range(4):
        chunk=[splits["heldout"][rng.randrange(len(splits["heldout"]))] for _ in range(2)]
        ids,labels=R.make_batch(chunk,tok,512,"cuda",random.Random(1000+bi))
        captured.clear()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out=model(input_ids=ids,labels=labels)
        probs=captured.get('probs')
        row={"batch":bi,"loss":float(out.loss.detach()),"last_ccrl":getattr(core,"_last_ccrl",None),
             "aux":{k:float(v.detach()) for k,v in (out.aux_loss or {}).items() if hasattr(v,'detach')}}
        if probs is not None:
            p=probs.reshape(-1,probs.shape[-1])
            mean_pull=p.mean(dim=0)
            ent_tok=float((-(p.clamp_min(1e-12)*p.clamp_min(1e-12).log()).sum(-1)).mean())
            ent_mean=float((-(mean_pull.clamp_min(1e-12)*mean_pull.clamp_min(1e-12).log()).sum()))
            row.update({"probs_shape":list(probs.shape),"mean_pull_max":float(mean_pull.max()),
             "mean_pull_top5":[round(float(x),4) for x in mean_pull.topk(5).values],
             "per_token_max_pull_mean":float(p.max(dim=-1).values.mean()),
             "entropy_per_token":ent_tok,"eff_experts_per_token":math.exp(ent_tok),
             "entropy_mean_pull":ent_mean,"eff_experts_mean_pull":math.exp(ent_mean),
             "mean_pull":[round(float(x),5) for x in mean_pull]})
            # per-expert costs + pull-logit gradient decomposition
            eo=captured.get('expert_out')
            if eo is not None:
                with torch.no_grad():
                    ef=eo.float()
                    cls=core.e_ice.classifier(ef)
                    vir=F.softmax(cls,dim=-1)[...,:3].sum(-1)  # E,BT
                    energy=torch.sigmoid(core.e_ice.energy_estimator(ef).squeeze(-1))
                    ice=torch.clamp(vir*(1-0.3*energy),0,1)
                vir_c=vir.T.cpu(); ice_c=ice.T.cpu()  # BT,E
                row["vir_cost_mean_per_expert"]=[round(float(x),4) for x in vir_c.mean(0)]
                row["ice_cost_mean_per_expert"]=[round(float(x),4) for x in ice_c.mean(0)]
                row["vir_cost_spread_std_across_experts"]=float(vir_c.mean(0).std())
                row["ice_cost_spread_std_across_experts"]=float(ice_c.mean(0).std())
                row["vir_cost_token_std_mean"]=float(vir_c.std(dim=1).mean())
                # gradient wrt pull logits: cost term vs entropy term
                z=p.clamp_min(1e-12).log().clone().requires_grad_(True)
                alpha=F.softmax(z,dim=-1)
                cost_term=(alpha*(vir_c+ice_c)).sum(-1).mean()
                ent=-(alpha*F.log_softmax(z,dim=-1)).sum(-1).mean()
                g_cost=torch.autograd.grad(cost_term,z,retain_graph=True)[0]
                g_ent=torch.autograd.grad(-0.01*ent,z)[0]
                row["pull_logit_grad_cost_norm"]=float(g_cost.norm())
                row["pull_logit_grad_beta_entropy_norm"]=float(g_ent.norm())
                row["pull_logit_grad_ratio_entropy_over_cost"]=float(g_ent.norm()/max(g_cost.norm(),1e-12))
                row["cost_term_value"]=float(cost_term.detach()); row["beta_entropy_value"]=float(0.01*ent.detach())
        rows.append(row)
        print(name,"batch",bi,json.dumps(row)[:1200],flush=True)
        del out,ids,labels; torch.cuda.empty_cache()
    h1.remove(); h2.remove()
    results[name]={"heldout_ce_v2":held,"heldout_ppl_v2":math.exp(held) if held else None,
      "anchor_ce_v2":anch,"gen":gen,"batches":rows,
      "missing_n":len(rep.get("missing_keys",[])),"unexpected_n":len(rep.get("unexpected_keys",[]))}
    print("RESULT",name,json.dumps({k:v for k,v in results[name].items() if k!='batches'}),flush=True)
    # gradient decomposition baseline only
    if name=="baseline":
        grad_params=R.scoped_params(model,"backbone_no_wte")
        for _,p in model.named_parameters(): p.requires_grad_(False)
        for _,p in grad_params: p.requires_grad_(True)
        params=[p for _,p in grad_params]
        grows=[]
        for bi in range(4):
            chunk=[splits["train"][rng.randrange(len(splits["train"]))] for _ in range(2)]
            ids,labels=R.make_batch(chunk,tok,512,"cuda",random.Random(2000+bi))
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits,ce,aux=core(ids,labels=labels,return_aux=True,compute_aux=True)
            ccrl=aux.get("ccrl_value")
            total_aux=core.total_aux_loss(aux)
            def gn(loss):
                g=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
                return float(sum(float(x.float().norm())**2 for x in g if x is not None)**0.5)
            row={"batch":bi,"ce":float(ce.detach()),"ccrl":float(ccrl.detach()) if ccrl is not None else None,
                 "total_aux":float(total_aux.detach()),
                 "aux":{k:float(v.detach()) for k,v in aux.items() if hasattr(v,'detach')},
                 "g_ce":gn(ce),"g_ccrl_raw":gn(ccrl) if ccrl is not None else None,
                 "g_total_aux":gn(total_aux)}
            row["g_ccrl_w003"]=0.03*row["g_ccrl_raw"] if row["g_ccrl_raw"] else None
            row["ratio_w003_over_ce"]=row["g_ccrl_w003"]/row["g_ce"] if row["g_ccrl_w003"] else None
            grows.append(row); print("GRAD",json.dumps(row)[:1500],flush=True)
            del logits,ce,aux,ccrl,total_aux,ids,labels; torch.cuda.empty_cache()
        results[name]["grad_batches"]=grows
    del model,core; gc.collect(); torch.cuda.empty_cache()
print("DIAG_JSON_BEGIN")
print(json.dumps(results))
print("DIAG_JSON_END")
