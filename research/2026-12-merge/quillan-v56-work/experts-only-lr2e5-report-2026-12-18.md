# Experts-Only LR 2e-5 Report — 2026-12-18

JD-approved `v56-mini-structural-experts-only-lr2e-5`, hash
`a29865813490dfc0d95a89a19f240b1307d1e943bd58ac1776e3e3d92b0037fb`
verified exact locally (`--print-config`) and in-driver
(`HASH_MATCH`) before launch. Colab L4, gate 0.025 + parity,
LR peak 2e-5 (10x prior experts-only), full aux, cleaned v2,
200-step segment. Trainable 5,849,088 expert LoRA params;
backbone frozen. No push/publish; originals untouched;
session stopped, no active sessions. Raw:
train_experts_lr2e5.log, experts_lr2e5_ledger.jsonl,
experts_lr2e5_segment_report.json, experts_lr2e5_pull_probes.json.
Incident: first upload pass interrupted by runtime restart at
94/347 files; resumed missing-only, 347 OK, 0 FAIL; assemble
sha256-verified checkpoint + data before training.

## Probes (rebaseline heldout/anchor 5.5782/5.4497, entropy 3.0370)
| step | lr | heldout CE | PPL | anchor CE | entropy | max pull | generation |
|---|---|---|---|---|---|---|---|
| 5 | 1.0e-5 | 5.5149 | 248.37 | 5.3951 | 3.0562 | 0.1632 | non-looping |
| 10 | 2.0e-5 | 5.5119 | 247.61 | 5.3918 | 3.0687 | 0.1564 | **LOOPING** "1.5% of 5% of 5%…" |

Ended step 10, EXIT 3: gen_check looping kill. No
CE/anchor/entropy/pull kill; pull healthy (entropy up,
max pull easing). Checkpoint remote-only step-10 sha256
`4e892d81…`, push null. Tokens 327,680.

## Verdict vs LR 2e-6 experts-only
- **CE slope ~3x steeper, still flat**: step5→10 −0.0030 CE
  (vs −0.0009 at 2e-6); step10 heldout 5.5119 vs 5.5173 at
  2e-6. 10x LR bought ~3x slope — nowhere near PPL≤7
  (CE≤1.946) trajectory.
- **Generation survival lost**: 2e-6 survived to step 30
  plateau; 2e-5 loops at step 10 with the identical
  "1.5% of 5%…" mode as backbone runs. Freezing the backbone
  delays looping, it does not remove the mechanism at
  useful LR — expert LoRA alone can drive the loop.
- Experts-only window is bounded both sides: ≤2e-6 safe but
  LoRA-flat, 2e-5 loops. Intermediate 1e-5 (hash
  `592d57fc…`, from prior report) would at best interpolate
  a flat slope; not recommended as the finish lever.

## Next proposal (NOT launched; JD exact-hash approval)
Lever moves to the pre-hashed structural arms:
1. **Gate ramp-in 100 steps** (recommended next) —
   `v56-mini-structural-gate-ramp100`, backbone_no_wte,
   LR peak 1e-7, hash
   `5a6f80db8c81818c31700f76cb192854a934da69486f65742af398a7c1ed3334`,
   200 steps, same kill criteria. Config:
   structural-gate-ramp100-config-2026-12-18.json.
2. **Gen unlikelihood 0.1** —
   `v56-mini-structural-gen-unlikelihood`, backbone_no_wte,
   LR peak 1e-7, hash
   `725ef4a63b17ca8a657eea1fae72327e063d7dcc295d064feabe35c988d7f20d`,
   200 steps, same kill criteria. Config:
   structural-gen-unlikelihood-config-2026-12-18.json.
Both `launched:false`.
