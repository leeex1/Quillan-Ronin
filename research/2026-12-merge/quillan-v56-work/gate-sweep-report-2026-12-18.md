# Gate Sweep Report — 2026-12-18

JD approved g025 → g010 → g025-parity-if-both-loop. Sequential Colab L4.
No push/publish/upload; checkpoints remote workdir only; originals untouched.
Raw: train_gatesweep_*.log, gatesweep_collected.json.

## Pre-launch
- All three hashes recomputed exact locally (torch + PYTHONPATH=src).
- First remote attempt HASH_MISMATCH_STOP before any training: persistent
  Colab kernel held pre-parity colab_runner module (config missing
  expert_train_eval_parity). Cleared __pycache__, restarted kernel,
  remote hash then matched. Each arm HASH_MATCH in-driver before launch;
  kernel restarted between arms.

## Probe table (heldout pure CE / anchor CE; rebaseline 5.5782/5.4497;
## FINISH-2 control step5 5.5701/5.4424, step10 5.5604/5.4354, step20 5.5730/5.4527)
| arm | hash | step5 | step10 | verdict |
|---|---|---|---|---|
| g025 | e6805bef | 5.5138/5.3943 non-loop | 5.5121/5.3951 LOOP | KILL step10 looping |
| g010 | f560ab02 | 5.5438/5.4195 non-loop | 5.5376/5.4159 LOOP | KILL step10 looping |
| g025-parity | 3ebdd2b4 | 5.5140/5.3944 non-loop | 5.5122/5.3934 LOOP | KILL step10 looping |

Pull entropy/max (baseline 3.0370/0.1736): g025 3.0493→3.0517 / 0.1667→0.1655;
g010 3.0435→3.0463 / 0.1700→0.1686; parity 3.0505→3.0544 / 0.1661→0.1640.
No entropy/max-pull/CE/anchor kill in any arm; all CE well under control.

Generation: step5 all non-looping repetitive prose; step10 all identical
degenerate loop "1.5% of 5% of 5%…" — same loop as gate@0.05 (which died
step5) and ABC-C.

## Verdict
- No gate target adopted as-is: looping threshold fails for all three.
- Lower cap delays looping (0.05→step5; 0.025/0.01→step10) and CE gain
  scales with cap (step10 Δ vs control: g025 −0.048, g010 −0.023).
- Parity fix does NOT change outcome: g025-parity ≈ g025 to 4 decimals CE,
  identical generation. Train/eval expert mismatch is therefore NOT the
  (sole) looping cause at this recipe — proven by direct A/B.
- Looping onset coincides with LR reaching peak 2e-7 at step10 in all
  arms (step5 lr 1e-7 non-looping). Binding constraint reads as
  gate-open × peak-LR, not cap or mismatch alone.

## Adopted gate target recommendation
0.025 (best CE gain, entropy/pull healthy) — conditional on LR peak
≤1e-7, the highest LR at which gate-open generation stayed non-looping
in every arm. Parity ON retained (train==eval semantics, zero measured
cost; swarm-gradient tradeoff declared in prep report).

## Next finish-recipe proposal (NOT launched; JD exact-hash approval)
run_id v56-mini-finish-g025-parity-lr1e7, config_hash
`253b8090fcd6115671633325066869d153ed2b29146718517bb0771833448d96`
Recipe: ABC-B base, LR peak 1e-7, aux 1.0, backbone_no_wte, gate target
0.025, expert_train_eval_parity ON, L4 micro2×accum16, seq1024,
probe/5, ckpt/20, cleaned v2, Mini ckpt 26e0866b…a8943.
Proposed segment: 200 steps (max-steps is launch arg, not in hash —
JD approves hash + 200-step segment together), same kill criteria.
Proves: gate-open training survives past step10 without looping at
1e-7 and CE keeps improving toward finish; kill at any probe still
enforced. If 200 completes non-looping, extend segment / raise LR
probe next, each new hash JD-approved.
