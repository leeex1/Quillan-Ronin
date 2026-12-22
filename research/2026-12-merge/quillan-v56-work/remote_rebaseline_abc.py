"""Re-baseline pure CE + generation + pull on fixed pipeline, before ABC step 1.
Writes measured P6 into /content/work/probe_report.json (prior probe gate
retained, declared) and /content/work/rebaseline_abc.json."""
import sys, os, json, math, pathlib
sys.path.insert(0, '/content/src'); sys.path.insert(0, '/content/training'); sys.path.insert(0, '/content')
os.chdir('/content')
import torch
import colab_runner as R
from remote_pull_capture import pull_stats

cfg = R.default_config("mini", "gradient", "L4")
cfg.update(gradient_scope="backbone_no_wte", gradient_lr_peak=2e-6, micro_batch=2,
           grad_accum=16, effective_batch_seqs=32, aux_loss_scale=0.0,
           checkpoint_every_steps=20, probe_every_steps=5, run_id="v56-mini-diag-ceonly")
print("cfg hash A", R.config_hash(cfg), flush=True)
assert R.config_hash(cfg) == "1a178648f611f6bc24f175403b3e6ee999ba6e7fd0db90a5981ad5c37f2320db"
records, audit = R.load_records(pathlib.Path('/content/samurai_clean_reasoning_v2.jsonl'))
splits = R.split_records(records, cfg)
print("splits", {k: len(v) for k, v in splits.items()}, flush=True)
tok, tok_info = R.load_tokenizer(pathlib.Path('/content/mini_ckpt/mini_ckpt'), allow_byte=False)
print("tok", tok_info, flush=True)
model, rep = R.load_real_model(pathlib.Path('/content/mini_ckpt/mini_ckpt'), cfg, "cuda")
print("load missing", len(rep.get("missing_keys", [])), "unexpected", len(rep.get("unexpected_keys", [])),
      "unknown_missing", len(rep.get("unknown_missing", [])), "n_params", rep.get("n_params"), flush=True)
held = R.eval_ce(model, splits["heldout"], tok, 512, "cuda")
anch = R.eval_ce(model, splits["anchor"], tok, 512, "cuda")
gen = R.gen_check(model, tok, "cuda", seq_len=512)
pull = pull_stats(model, splits["heldout"], tok, R)
out = {"heldout_ce": held, "heldout_ppl": math.exp(held), "anchor_ce": anch,
       "anchor_ppl": math.exp(anch), "gen": gen, "pull": pull,
       "splits": {k: len(v) for k, v in splits.items()},
       "eval_method": "eval_ce pure CE seq512 batch4 max8 (same as train probes), fixed record_text+prefix masking",
       "load_missing_n": len(rep.get("missing_keys", [])),
       "load_unexpected_n": len(rep.get("unexpected_keys", [])),
       "load_unknown_missing_n": len(rep.get("unknown_missing", []))}
print("REBASELINE_JSON_BEGIN"); print(json.dumps(out)); print("REBASELINE_JSON_END", flush=True)
pathlib.Path('/content/work/rebaseline_abc.json').write_text(json.dumps(out, indent=2))
pr_path = pathlib.Path('/content/work/probe_report.json')
pr = json.loads(pr_path.read_text())
pr["rebaseline_abc_2026_12_18"] = out
pr["probes"]["P6_anchor"] = {"anchor_ce": anch, "anchor_ppl": math.exp(anch),
                             "heldout_ce": held, "heldout_ppl": math.exp(held),
                             "label": "RE-BASELINED 2026-12-18 fixed pipeline pure CE (ABC arms); prior P6 superseded"}
pr_path.write_text(json.dumps(pr, indent=2, default=str))
print("probe_report P6 updated; gate_passed retained from prior probe:", pr.get("gate_passed"), flush=True)
print("REBASELINE_OK", flush=True)
