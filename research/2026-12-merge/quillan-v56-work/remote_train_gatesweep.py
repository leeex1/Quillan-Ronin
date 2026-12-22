"""FINISH-2 adoption driver: exact JD-approved hashes, kill criteria per
config JSON (heldout >rebaseline+0.10, entropy drop >0.05, max pull >0.25;
runner anchor/looping/non-finite kills remain). Usage: ARM env."""
import sys, os, json, math, pathlib
sys.path.insert(0, '/content/src'); sys.path.insert(0, '/content/training'); sys.path.insert(0, '/content')
os.chdir('/content')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import colab_runner as R
from remote_pull_capture import pull_stats

ARMS = {
 "g025": dict(run_id="v56-mini-gatesweep-g025", expected="e6805bef6f268472ce23e9ae3881de319eb4a2dc3f33746842d9bd1cb973dc86", extra=['--use-handwritten-moe-gate','--handwritten-moe-gate-target','0.025']),
 "g010": dict(run_id="v56-mini-gatesweep-g010", expected="f560ab02cc4ba626e3f69f3c0d2b29c9e392f93e50d6c1c0a5d36fcad3d3e71d", extra=['--use-handwritten-moe-gate','--handwritten-moe-gate-target','0.01']),
 "g025-parity": dict(run_id="v56-mini-gatesweep-g025-parity", expected="3ebdd2b4eb3357f3205552c61df87f65d513d56c281bbc7266a35ce5b17738c0", extra=['--use-handwritten-moe-gate','--handwritten-moe-gate-target','0.025','--expert-train-eval-parity']),
}
arm = os.environ['ARM']; spec = ARMS[arm]
base = json.loads(pathlib.Path('/content/work/rebaseline_abc.json').read_text())
BASE_HELD, BASE_ENT = base["heldout_ce"], base["pull"]["entropy_per_token"]
print(f"ARM {arm} {spec['run_id']} baseline held={BASE_HELD:.4f} anch={base['anchor_ce']:.4f} pull_ent={BASE_ENT:.4f}", flush=True)
common = ['--model','mini','--lane','gradient','--run-id',spec['run_id'],'--gradient-scope','backbone_no_wte','--micro-batch','2','--grad-accum','16','--gpu-class','L4','--checkpoint-every-steps','20','--probe-every-steps','5','--gradient-lr-peak','2e-7','--aux-loss-scale','1.0'] + spec['extra']
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    R.main(['--print-config'] + common)
printed = buf.getvalue(); print(printed[-1200:], flush=True)
if spec['expected'] not in printed:
    print("HASH_MISMATCH_STOP expected", spec['expected'], flush=True); sys.exit(9)
print("HASH_MATCH", spec['expected'], flush=True)
orig_eval_ce = getattr(R, '_f2_orig_eval_ce', R.eval_ce)
orig_kill = getattr(R, '_f2_orig_kill', R.kill_check)
R._f2_orig_eval_ce = orig_eval_ce; R._f2_orig_kill = orig_kill
state = {"pull": None, "captured": False, "probe_pulls": []}
def patched_eval_ce(model, records, tok, seq_len, device, batch=4, max_batches=8):
    val = orig_eval_ce(model, records, tok, seq_len, device, batch=batch, max_batches=max_batches)
    if not state["captured"]:
        try:
            state["pull"] = pull_stats(model, records, tok, R, device)
            print("PULL_CAPTURE", json.dumps({k: state["pull"].get(k) for k in ("entropy_per_token","eff_experts_per_token","max_mean_pull","max_mean_pull_expert","error")}), flush=True)
        except Exception as e:
            state["pull"] = {"error": f"{type(e).__name__}: {e}"}; print("PULL_CAPTURE_ERROR", state["pull"], flush=True)
        state["captured"] = True
    return val
def patched_kill_check(*, heldout_ce, anchor_ce=None, anchor_baseline_ce=None, history_ce=(), gen_looping=False, cfg=None):
    pull = state["pull"]; state["probe_pulls"].append(pull); state["captured"] = False; state["pull"] = None
    if heldout_ce is not None and math.isfinite(heldout_ce) and heldout_ce - BASE_HELD > 0.10:
        return {"action":"kill","reason":f"heldout pure-CE regressed {heldout_ce-BASE_HELD:.4f} > 0.10 vs re-baseline {BASE_HELD:.4f}"}
    if pull and "entropy_per_token" in pull:
        if BASE_ENT - pull["entropy_per_token"] > 0.05:
            return {"action":"kill","reason":f"pull entropy dropped {BASE_ENT-pull['entropy_per_token']:.4f} > 0.05 vs baseline {BASE_ENT:.4f}"}
        if pull["max_mean_pull"] > 0.25:
            return {"action":"kill","reason":f"max mean pull {pull['max_mean_pull']:.4f} > 0.25"}
    return orig_kill(heldout_ce=heldout_ce, anchor_ce=anchor_ce, anchor_baseline_ce=anchor_baseline_ce, history_ce=history_ce, gen_looping=gen_looping, cfg=cfg)
R.eval_ce = patched_eval_ce; R.kill_check = patched_kill_check
cmd = ['--train-segment'] + common + ['--max-steps','20','--approval',f'/content/approval-gatesweep-{arm}.json','--checkpoint-dir','/content/mini_ckpt/mini_ckpt','--data-path','/content/samurai_clean_reasoning_v2.jsonl','--workdir','/content/work','--skip-probe']
print('CMD',' '.join(cmd),flush=True)
try: rc = R.main(cmd)
except SystemExit as e: rc = e.code
print('EXIT',rc,flush=True)
pathlib.Path(f"/content/work/pull_probes_{spec['run_id']}.json").write_text(json.dumps(state["probe_pulls"],indent=2,default=str))
print("PULL_PROBES_SAVED",len(state["probe_pulls"]),flush=True)
sys.exit(rc if isinstance(rc,int) else 0)
