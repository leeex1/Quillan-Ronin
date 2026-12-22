# CCRL A/B report — Dec 18, 2026 (JD approved 2:43 AM EST, v2 data approved 2:48 AM)

Both arms ran exactly as approved on Colab L4, hash-verified remote before
training (print-config + approval gate). Kill criteria fired at step 5 in
BOTH arms. No push, no extra steps, no config changes during arms.

## Dataset
- `samurai_clean_reasoning_v2.jsonl`, 25,393 rows,
  sha256 `6f11e83cd90af13012854b91aa123b6d875cf61f3b8912b41068a7217c1156d6`
  (verified remote after assembly). Splits: train 22,770 / heldout 469 /
  anchor 240; train tokens 11,652,277.
- Baseline in ledger (5.5117/5.6198) is the v1 probe_report baseline, NOT
  v2. Measured v2 baseline (diag, same eval): heldout CE 5.5778
  (PPL 264.5), anchor 5.6831, gen not looping
  (" to the same case. The reader is not a good, and the reader will...").

## Results (ledger probe step 5; steps 10/15/20 never reached — kill)
| | baseline v2 | A off (w=0) step5 | B on (w=0.03) step5 |
|---|---|---|---|
| heldout CE | 5.5778 | 6.0609 | 6.0869 |
| heldout PPL | 264.5 | 428.8 | 440.1 |
| anchor CE | 5.6831 | 6.1498 | 6.1754 |
| train loss | — | 6.0240 | 6.0557 |
| gen | not looping | looping "..**1.1.1..." | looping, identical text |
| verdict | — | kill gen looping | kill gen looping |

Diag re-eval of step-5 checkpoints: A CE 6.0933, B CE 6.0870 — A/B
difference is inside eval noise. Plain verdict: **CCRL at w=0.03/beta=0.01
did nothing measurable; the regression (+0.51 CE in 5 steps at LR 2e-6)
happens with CCRL off too. The training step itself is the problem, not
CCRL.** Checkpoints (remote only, not downloaded/pushed):
A `/content/work/runs/v56-mini-ccrl-ab-a-off/step-000005`
sha256 e95ce4bccecc79abe3e65b807428d8d2abea3d0b43b0aaa9d6c23acce4c5f97d;
B `/content/work/runs/v56-mini-ccrl-ab-b-on/step-000005`
sha256 c0a65dd6dd7247ca4cf1761ef4b3510cc414bbbd7e9f8f8d7b7d27ab9acc3165.

## Pull entropy / expert utilization (diag, 4 heldout batches, last block)
| | baseline | A step5 | B step5 |
|---|---|---|---|
| entropy/token | 3.074 | 2.983 | 2.986 |
| effective experts exp(H) | 21.7 | 19.8 | 19.9 |
| mean-pull entropy | 3.300 | 3.206 | 3.210 |
| max mean pull (expert 26) | 14.7% | 19.3% | 19.2% |
| per-token max pull | 19.1% | 22.9% | 22.8% |

Training concentrated pulls (expert 26 +4.6pts in 5 steps); CCRL B vs A
moved entropy by +0.0035 and max share by −0.16pts — it did not
counteract dominance at w=0.03/beta=0.01.

## Diagnosis (measured, real Mini + v2 batches)
- Per-expert costs are near-identical across all 34 experts: C_VIR mean
  0.645, spread std 0.00032; E_ICE mean 0.542, spread std 0.00027.
  The E_ICE heads do not discriminate experts. Cost term value
  1.188 vs beta*H 0.031 (beta=0.01): loss is a near-constant offset.
- Pull-logit gradient: entropy term is already 10.7× the cost term
  (cost spread ≈ 0), but absolute size at w·beta=0.0003 is negligible.
- Full-parameter gradient (GPU, seq512): ‖g_CE‖ 67.0, ‖g_CCRL raw‖ 50.4,
  ratio at w=0.03 = 2.4%. Almost all of that CCRL gradient flows through
  expert outputs/E_ICE heads (uniform push to lower predicted violation),
  not the pull gate (router-only raw grad 0.07 measured Dec 17).
  CCRL as wired was a representation distorter, not an anti-collapse
  pull regularizer.

## Math fix (build copy only, NOT launched)
- `quillan_p1_losses.ccrl_loss_from_expert_costs(center_costs=True)`:
  subtract per-token mean cost across experts (relative cost only).
- Call site (`quillan_v5_4_oni.py`): costs detached — CCRL gradient
  moves pulls only, not expert states/E_ICE heads. Telemetry c_vir/e_ice
  remain raw expected costs.
- Verified: identity at w=0 (ccrl absent from aux), single-count exact
  (contrib −0.008789 = 0.03×ccrl at beta 0.1), test_p1_losses 14/14.
  Loss-diff check was confounded by forward stochasticity (declared).
- Gradient after fix (CPU, 4 batches seq256, v2): beta 0.01 raw grad
  0.96 (was 41.7 pre-fix Dec 17), ratio at w=0.03 = 0.00025 — too weak.
  Beta 0.10 raw grad 8.85, ratio at w=0.03 = 0.00234. Beta 0.3 first
  2 batches raw ~34 (verify process OOM-killed after batch 1 of beta
  0.3; beta 0.01/0.10 complete).
- Corrected config for JD approval: run_id `v56-mini-ccrl-ab-b2-on`,
  ccrl weight 0.3, beta 0.10, everything else identical to arm B,
  predicted gradient ratio ≈2.3% of CE. Hash
  `c5dd58a5c54192f41b0e146c264050e5d100ce71e923c3b49fa803331f5e048b`
  (`ccrl-ab-corrected-config-2026-12-18.json`). Fresh tarball from
  quillan-build required (remote has pre-fix code). NOT launched.

## Deviations / notes
- Runner had no `--probe-every-steps` CLI arg, so CLI could not produce
  the approved probe_every=5 config (hash mismatch on that field only).
  Added the arg (mirrors --checkpoint-every-steps, default unchanged) to
  build copy; both arm hashes then matched approved exactly, verified
  locally and remote. Config values unchanged.
- Fresh tarball from quillan-build (post-CCRL-fix), sha256
  e6fa5036a085dbfa023fbabed836d642e8d75f0f3f4c38cb755828a62287d54b.
- Upload: 25MB chunks failed after 17 (write timeouts, bandwidth
  collapse); remaining checkpoint + v2 uploaded as 4MB subchunks
  (234 files). Assembly verified tar size 1,321,523,200 and v2 sha/rows.
- Arm B showed CUDA OOM-mapping warnings (CCRL expert capture, last
  block uncheckpointed) but completed to probe/kill.
- Baseline CE in ledger is v1 probe baseline; v2 baseline measured in
  diag (above). Kill verdicts unaffected (gen looping).
- Corrected CCRL will not fix the A-arm regression: gradient training
  at LR 2e-6/backbone_no_wte destroys generation in 5 steps with or
  without CCRL. That needs its own diagnosis (aux-loss gradient is
  13% of CE; grad norm >> clip 1.0 every step) before any long run.
