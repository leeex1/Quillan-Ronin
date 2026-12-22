# Experts-Only Structural Run Report — 2026-12-18

JD-approved `v56-mini-structural-experts-only`, hash
`4d4d904fffd93275806ad57b650da12dff9ab82c0cd82225dac7f8b3e76e5b4d`
verified exact locally (`--print-config`) and in-driver
(`HASH_MATCH`) before launch. Colab L4, gate 0.025 + parity,
LR peak 2e-6, full aux, cleaned v2, 200-step segment.
Trainable 5,849,088 expert LoRA params; backbone frozen.
No push/publish; originals untouched; session stopped.
Raw: train_experts_only.log, experts_only_ledger.jsonl,
experts_only_segment_report.json, experts_only_pull_probes.json.
Incident: first upload pass failed on missing remote dirs
(work/abc_sub4/data_v2_sub); mkdir + re-upload, 0 FAIL,
assemble sha256-verified checkpoint + data before training.

## Probes (rebaseline heldout/anchor 5.5782/5.4497, entropy 3.0370)
| step | lr | heldout CE | anchor CE | entropy | max pull | generation |
|---|---|---|---|---|---|---|
| 5 | 1.0e-6 | 5.5182 | 5.3983 | 3.0486 | 0.1671 | non-looping |
| 10 | 2.0e-6 | 5.5173 | 5.3973 | 3.0505 | 0.1662 | non-looping |
| 15 | 2.0e-6 | 5.5158 | 5.3960 | 3.0525 | 0.1650 | non-looping |
| 20 | 2.0e-6 | 5.5147 | 5.3947 | 3.0546 | 0.1640 | non-looping |
| 25 | 2.0e-6 | 5.5139 | 5.3939 | 3.0555 | 0.1634 | non-looping |
| 30 | 2.0e-6 | 5.5131 | 5.3929 | 3.0570 | 0.1627 | non-looping |

Ended step 30, EXIT 3: runner plateau kill — "plateau above
PPL target over 5 probes (min delta 0.01 CE)". No looping,
CE/anchor/entropy/pull kill. Checkpoints remote-only:
step-20 sha256 `8c71b05e…`, step-30 `0714f5cc…`, push null.
Tokens 983,040.

## Verdict
- **Generation survives past step 25** — first gate-open run to
  do so (backbone died step 5–25 across cap/LR). Freezing the
  backbone removes the looping mechanism, as designed.
- **CE slope too flat to finish**: −0.0051 CE over steps 5→30
  (~−0.001/5 steps) at LR 2e-6; LoRA-flat risk declared in the
  config materialized. Heldout 5.5131 is −0.065 vs rebaseline
  (mostly gate-open effect, cf. g025 step5 5.5138) and nowhere
  near PPL≤7 (CE≤1.946) on this slope.
- Pull healthy throughout: entropy rising 3.049→3.057,
  max pull easing 0.167→0.163, no collapse.

## Next segment proposal (NOT launched; JD exact-hash approval)
Experts-only at 10x LR — backbone still frozen, so the
generation-survival property should hold while testing whether
expert LoRA can move CE at a useful slope:
`v56-mini-structural-experts-only-lr2e-5`, LR peak 2e-5,
hash `a29865813490dfc0d95a89a19f240b1307d1e943bd58ac1776e3e3d92b0037fb`,
200 steps, same kill criteria. Config:
structural-experts-only-lr2e5-config-2026-12-18.json,
`launched:false`. Fallback 5x: LR 1e-5 hash
`592d57fc95485e45e5568771808a535ea7414fa7a88faf64935cd3faa07422ab`.
If 2e-5 also plateaus flat, experts-only is a generation-safe
dead end for convergence and the lever moves to gate ramp-in
(`5a6f80db…`) / gen unlikelihood (`725ef4a6…`).
