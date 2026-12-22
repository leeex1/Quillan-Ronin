#!/usr/bin/env python3
"""Generate exact CCRL A/B configs + hashes for JD approval. Launches nothing."""
import json, pathlib, sys
ROOT = pathlib.Path.home() / "workspace/quillan-build"
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "training"))
import colab_runner as R

WORK = pathlib.Path.home() / "workspace/quillan-v56-work"
verify = json.loads((WORK / "ccrl-wiring-verify-2026-12-17.json").read_text())
agg = verify["aggregates"]
w_for_001 = agg["weight_for_ratio_001"]["mean"]
# Round Arm B weight to a clean value near measured ratio~0.01 point,
# bounded to [0.01, 0.2]; declared, not hidden.
candidates = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2]
W = min(candidates, key=lambda c: abs(c - w_for_001))
print("measured weight_for_ratio_0.01 mean", w_for_001, "chosen Arm B weight", W)
print("predicted ratio at chosen weight (mean of per-batch ratio_at_001 * W/0.01)",
      agg["ratio_at_001"]["mean"] * W / 0.01)

def make(run_id, ccrl_w):
    cfg = R.default_config("mini", "gradient", "L4")
    cfg.update(gradient_scope="backbone_no_wte",
               gradient_lr_peak=2e-6,
               micro_batch=2, grad_accum=16,
               ccrl_reward_weight=ccrl_w,
               ccrl_beta=0.01, ccrl_lambda_vir=1.0, ccrl_lambda_ice=1.0,
               checkpoint_every_steps=20, probe_every_steps=5,
               run_id=run_id)
    cfg["effective_batch_seqs"] = cfg["micro_batch"] * cfg["grad_accum"]
    bad = R.validate_config(cfg)
    assert not bad, bad
    return cfg

arms = {}
for name, run_id, w in (("A_ccrl_off", "v56-mini-ccrl-ab-a-off", 0.0),
                        ("B_ccrl_on", "v56-mini-ccrl-ab-b-on", W)):
    cfg = make(run_id, w)
    arms[name] = dict(run_id=run_id, ccrl_reward_weight=w, config=cfg,
                      config_hash=R.config_hash(cfg),
                      approval_template=dict(
                          run_id=run_id, model="mini", lane="gradient",
                          jd_approved=True,
                          gradient_scope="backbone_no_wte",
                          gradient_max_epochs=cfg["gradient_max_epochs"],
                          approved_config_hash=R.config_hash(cfg),
                          expires_unix=0))
    print(name, run_id, "ccrl_w", w, "hash", arms[name]["config_hash"])

# arms must differ ONLY in run_id + ccrl_reward_weight
a, b = arms["A_ccrl_off"]["config"], arms["B_ccrl_on"]["config"]
diff = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
print("config diff A vs B:", diff)
assert set(diff) == {"run_id", "ccrl_reward_weight"}, diff

out = dict(chosen_arm_b_weight=W,
           measured_weight_for_ratio_001_mean=w_for_001,
           predicted_ratio_at_chosen_weight=agg["ratio_at_001"]["mean"] * W / 0.01,
           max_steps=20, arms=arms, diff={k: list(v) for k, v in diff.items()})
(WORK / "ccrl-ab-configs-2026-12-17.json").write_text(json.dumps(out, indent=2))
print("WROTE ccrl-ab-configs-2026-12-17.json")
