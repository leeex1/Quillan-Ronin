# FINISH-2 Adoption Prep Report — 2026-12-18
Plan v2 §FINISH-2. Prep only: NO training launched, no push/publish, originals untouched, build copy only. JD exact-hash approval required per launch.

## Runner wiring (done, build copy)
`quillan-build/training/colab_runner.py`: handwritten keys in `default_config` (all default OFF = exact legacy parity, in config hash), CLI flags (`--use-handwritten-moe-gate`, `--use-handwritten-format-circuit`, `--use-handwritten-council-circuit` + knob overrides), `build_cfg` binding, core-cfg binding with fail-loud, and post-load re-apply of gate/council written weights (checkpoint load overwrites them — FINISH-0 catch) with GateError if blocks missing. Compile OK.

## Base recipe decision
Old gate/council A/B configs based on candidate A (CE-only LR 2e-6) — A was KILLED step 10 (+0.5412). Superseded. New base = ABC-B winner recipe: low-LR full-aux, LR peak 2e-7, aux_loss_scale 1.0, backbone_no_wte, L4 micro2×accum16, seq1024, probe/5, checkpoint/20, max_steps 20, cleaned v2 data, Mini checkpoint sha256 26e0866b…a8943. Control hash differs from ABC-B dd3936e2… only because new handwritten keys entered the hash; recipe identical. ABC arm C verdict still pending at prep time — if C changes the recipe verdict, re-hash before launch.

## Configs (launched:false, jd_approved:false)
| arm | run_id | config_hash (JD approves this) | proves |
|---|---|---|---|
| control | v56-mini-finish2-control | `6c1cf525d21a5b90d3fc378d3714f641932516fa0cbd5dbcf358b4ac00f5e54d` | shared baseline, all programs off |
| gate | v56-mini-finish2-gate | `0144ab0c71adb0f35b240df5d20dcdf167754c8e0714f55d9379226216573101` | council contributes, experts get gradient, no CE/entropy regression in training |
| gate-format | v56-mini-finish2-gate-format | `b61f05216003f2cd2fcfc02a6f3fb58ca9c58ed42d81209ec55e4b2f180ab768` | format emission repaired, no CE collateral (FINISH-0: exact parity off-target) |
| gate-council | v56-mini-finish2-gate-council | `1983fc92260dc5e35e039500067d68038ee1f3020a0e4671091d3e8c7c4151c7` | floor+priors hold entropy/pull, CE noise-class (+0.003 evaluator) |

Files: finish2-adoption-{control,gate,gate-format,gate-council}-config-2026-12-18.json — full config, launch command, approval template, thresholds, kill criteria, doc_sha256 each.

## Thresholds (plan §FINISH-2)
Adopt per program: step-20 heldout pure CE ≤ control +0.05, anchor ≤ control +0.05, pull entropy drop ≤0.05 vs control and ≥2.82 floor, max mean pull ≤25%, generation non-looping; format arm additionally letter-argmax ≥96% on MMLU-validation slice (slice, not score). Kill any arm: probe heldout > rebaseline +0.10, anchor > +0.10, looping, non-finite, entropy drop >0.05, max pull >25%.

## Verification
Tests: gate 7/7, format 7/7, council 8/8, system-prompt-lock 5/5, training-regression-fixes 5/5 PASS. Flag-off parity: defaults OFF in runner + model cfg; FINISH-0 cells already proved format parity and gate/council deltas on real Mini. Config hashes computed by runner `--print-config` itself (not hand-rolled).

## Unverified / pending
Training-time deltas (that's the launch), ABC-C verdict, Flagship transfer (FINISH-7), prism #4/identity #5/ARC #6 programs (separate FINISH-2 items, prism file exists in build copy), GRT/CCRL/Tristack verify-adopt (Tristack determinism verified FINISH-0).
Next: JD approves hashes (all four, or gate pair first) → launch sequentially control→gate→gate-format→gate-council, 20 steps each, kill criteria enforced.
