"""ABC arm driver: exact approved config via colab_runner.main, with
kill-criteria enforcement the runner lacks (heldout regression >+0.10 vs
re-baseline; C pull entropy drop >0.05 / max mean pull >25%) via
monkeypatched eval_ce (pull capture) + kill_check. Runner's own anchor/
looping/non-finite kills remain. Usage: remote_train_abc.py A|B|C"""
import sys, os, json, math, pathlib
sys.path.insert(0, '/content/src'); sys.path.insert(0, '/content/training'); sys.path.insert(0, '/content')
os.chdir('/content')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import colab_runner as R
from remote_pull_capture import pull_stats

ARMS = {
    "A": dict(run_id="v56-mini-diag-ceonly",
              expected="1a178648f611f6bc24f175403b3e6ee999ba6e7fd0db90a5981ad5c37f2320db",
              extra=['--gradient-lr-peak', '2e-6', '--aux-loss-scale', '0.0'],
              approval="/content/approval-a.json"),
    "B": dict(run_id="v56-mini-diag-lowlr",
              expected="dd3936e2a275d0c3e7a5312a487ec06fd6a86720234f709755e4efa93a0f3302",
              extra=['--gradient-lr-peak', '2e-7', '--aux-loss-scale', '1.0'],
              approval="/content/approval-b.json"),
    "C": dict(run_id="v56-mini-diag-gateopen-ceonly",
              expected="6eee9160dbb325748b191af525b52d0fa05abf113ff140c160b341c4f03e58b8",
              extra=['--gradient-lr-peak', '2e-6', '--aux-loss-scale', '0.0',
                     '--moe-gate-bias-init', '0.05004'],
              approval="/content/approval-c.json"),
}
arm = os.environ['ARM']
spec = ARMS[arm]
base = json.loads(pathlib.Path('/content/work/rebaseline_abc.json').read_text())
BASE_HELD, BASE_ANCH = base["heldout_ce"], base["anchor_ce"]
BASE_ENT = base["pull"]["entropy_per_token"]
print(f"ARM {arm} {spec['run_id']} baseline held={BASE_HELD:.4f} anch={BASE_ANCH:.4f} "
      f"pull_ent={BASE_ENT:.4f} max_pull={base['pull']['max_mean_pull']:.4f}", flush=True)

common = ['--model', 'mini', '--lane', 'gradient', '--run-id', spec['run_id'],
          '--gradient-scope', 'backbone_no_wte', '--micro-batch', '2',
          '--grad-accum', '16', '--gpu-class', 'L4',
          '--checkpoint-every-steps', '20', '--probe-every-steps', '5'] + spec['extra']

# hash verification via runner print-config path (in-process)
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = R.main(['--print-config'] + common)
printed = buf.getvalue()
print(printed[-1500:], flush=True)
if spec['expected'] not in printed:
    print("HASH_MISMATCH_STOP expected", spec['expected'], flush=True)
    sys.exit(9)
print("HASH_MATCH", spec['expected'], flush=True)

# --- kill enforcement patches ---
# kernel persists across execs: unwrap prior patch if present
orig_eval_ce = getattr(R, '_abc_orig_eval_ce', R.eval_ce)
orig_kill = getattr(R, '_abc_orig_kill', R.kill_check)
R._abc_orig_eval_ce = orig_eval_ce
R._abc_orig_kill = orig_kill
state = {"pull": None, "captured_this_probe": False, "probe_pulls": []}

def patched_eval_ce(model, records, tok, seq_len, device, batch=4, max_batches=8):
    val = orig_eval_ce(model, records, tok, seq_len, device, batch=batch, max_batches=max_batches)
    if not state["captured_this_probe"]:
        # first eval_ce of a probe = heldout; capture pull on same records
        try:
            state["pull"] = pull_stats(model, records, tok, R, device)
            print("PULL_CAPTURE", json.dumps({k: state["pull"].get(k) for k in
                  ("entropy_per_token", "eff_experts_per_token", "max_mean_pull",
                   "max_mean_pull_expert", "error")}), flush=True)
        except Exception as e:
            state["pull"] = {"error": f"{type(e).__name__}: {e}"}
            print("PULL_CAPTURE_ERROR", state["pull"], flush=True)
        state["captured_this_probe"] = True
    return val

def patched_kill_check(*, heldout_ce, anchor_ce=None, anchor_baseline_ce=None,
                       history_ce=(), gen_looping=False, cfg=None):
    pull = state["pull"]
    state["probe_pulls"].append(pull)
    state["captured_this_probe"] = False
    state["pull"] = None
    if heldout_ce is not None and math.isfinite(heldout_ce) and heldout_ce - BASE_HELD > 0.10:
        return {"action": "kill",
                "reason": f"heldout pure-CE regressed {heldout_ce - BASE_HELD:.4f} > 0.10 vs re-baseline {BASE_HELD:.4f} (ABC kill criterion)"}
    if arm == "C" and pull and "entropy_per_token" in pull:
        if BASE_ENT - pull["entropy_per_token"] > 0.05:
            return {"action": "kill",
                    "reason": f"pull entropy dropped {BASE_ENT - pull['entropy_per_token']:.4f} > 0.05 vs baseline {BASE_ENT:.4f} (C kill criterion)"}
        if pull["max_mean_pull"] > 0.25:
            return {"action": "kill",
                    "reason": f"max mean pull {pull['max_mean_pull']:.4f} > 0.25 (C kill criterion)"}
    return orig_kill(heldout_ce=heldout_ce, anchor_ce=anchor_ce,
                     anchor_baseline_ce=anchor_baseline_ce, history_ce=history_ce,
                     gen_looping=gen_looping, cfg=cfg)

R.eval_ce = patched_eval_ce
R.kill_check = patched_kill_check

cmd = ['--train-segment'] + common + ['--max-steps', '20', '--approval', spec['approval'],
       '--checkpoint-dir', '/content/mini_ckpt/mini_ckpt',
       '--data-path', '/content/samurai_clean_reasoning_v2.jsonl',
       '--workdir', '/content/work', '--skip-probe']
print('CMD', ' '.join(cmd), flush=True)
try:
    rc = R.main(cmd)
except SystemExit as e:
    rc = e.code
print('EXIT', rc, flush=True)
pathlib.Path(f"/content/work/pull_probes_{spec['run_id']}.json").write_text(
    json.dumps(state["probe_pulls"], indent=2, default=str))
print("PULL_PROBES_SAVED", len(state["probe_pulls"]), flush=True)
sys.exit(rc if isinstance(rc, int) else 0)
