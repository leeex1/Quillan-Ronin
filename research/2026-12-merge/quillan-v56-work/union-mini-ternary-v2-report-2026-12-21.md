# Mini ternary v2 fa4c0edf — final report — 2026-12-21

Verdict: **NO PASS** at final gate. No bound artifact saved. No adoption/push/publish. Originals untouched.

Approved config: `union-mini-ternary-v2-config-2026-12-20.json`, SHA-256 `fa4c0edf430777bed34935e985c87da75c5209ce7610c2b2826d9e9363dd305a`.
Ledger downloaded: `union-mini-ternary-v2.jsonl`, SHA-256 `a8b2dc1bd54f9275afc1a8449535040faffe83effc3fd4526682fba0684325b6`.
Log downloaded: `ternary_v2.log`, SHA-256 `3ab733a9952ed3fbcbbe8844c7acb261b5583a4cdc919bfaf4ffad64c2419bed`.
Latest trainable checkpoint step500 remote SHA-256 `4b1125d094f239b6649cd9839d19ceaefdaca7dda05a0d802ac76836bd4cb536` (993,767,824 bytes). It is the KD-degraded checkpoint; v3 fail branch explicitly does not start from it.

## Gate0 ablation

bf16 reference CE: like-held 5.8431, union-held 6.1559. Shock = larger CE increase.

| Arm | INT8 | Like-held CE | Union-held CE | Shock |
|---|---:|---:|---:|---:|
| A per-row gamma x1.35 weight-only | no | 5.9218 | 6.2274 | 0.0787 nat |
| B per-row gamma x1.35 + INT8 | yes | 5.9148 | 6.2320 | 0.0761 nat |
| C per-row absmean gamma x1.0 + INT8 | yes | 8.5169 | 8.6563 | 2.6738 nat |

Winner B, shock 0.0761 <= 1.0, KD STE leak 0.1 unlocked. Gate0 B anchors: like-anchor 5.5876, union-anchor 5.6740. Pooled baselines: CE pull 3.1463 (57,178 rows, floor 3.0963), generation pull 3.1721 (182,160 rows, floor 3.1221). Looping baseline 9/9 mini, 6/6 union. OOD baseline 0.0% (0/46 scored, 1/50 non-looping). Ternary audit pass: 96 tensors, 357,826,560 ternary params, zero fraction 0.2766; stage-1 backbone 100% ternary, 53.8% whole model, exempt embed/head/prism/expert/router/bias/norm/aux declared.

## Final gate numbers

Final probe step500 and stageA step500 probe are identical CE/pull/looping values:

- Like-held CE 6.0037 (gate0 B 5.9148, +0.0889; final bound gate0+0.05 = 5.9648) — FAIL
- Like-anchor CE 5.6683 (gate0 5.5876, +0.0807; bound 5.6376) — FAIL
- Union-held CE 6.2393 (gate0 6.2320, +0.0073; bound 6.2820) — pass alone
- Union-anchor CE 5.7402 (gate0 5.6740, +0.0662; bound 5.7240) — FAIL
- CE pooled pull 3.1348 (drop 0.0115, floor 3.0963) — pass
- Generation pooled pull 3.1704 (drop 0.0017, floor 3.1221) — pass
- Looping 9/9 mini, 6/6 union; primary non-looping 0/3, secondary 0/3 — FAIL
- OOD final 0.0% (0/46 scored, 0/50 non-looping) vs gate0 0.0% — FAIL, no improvement
- CE plateau check like-held 6.0037 <= 7.0 — pass alone
- Ternary audit pass, finite true, max mean pull 0.0526, gen max mean pull 0.0461
- Core drift norm 0.03262386, nonzero 368,663/369,560, LN max 0.00016478, bias RMS max 0.00007337, LoRA F-norm max 0.01023, loop-row L2 max 0.00165, loop cosine min 1.0
- Trit flips 52 since resume-425 snapshot; snapshot resets on resume, not cumulative

OOD history: gate0 0.0% 0/46 1/50 non-looping; step100 0.0% 0/46 2/50; step200 0.0% 0/46 1/50; step300 0.0% 0/46 0/50; step400 0.0% 0/46 2/50; step500 0.0% 0/46 0/50; final OOD repeat 0.0% 0/46 0/50.

Selected probes: step100 like-held 5.9962 union-held 6.2406 CE pull 3.1443; step200 6.0123/6.2479 pull 3.1380; step300 first pass 6.0474/6.2732 pull 3.1364, rerun 5.9757/6.2186 pull 3.1402; step400 5.9921/6.2354 pull 3.1368; step500 6.0037/6.2393 pull 3.1348.

## Final-gate crash disclosure

After final probe and final OOD completed, original runner crashed before writing `final_gate` ledger entry:

`NameError: name 'p0' is not defined` at final like-CE comparison, because gate0 was skipped on resume and `p0` was never reconstructed.

Verdict above is computed directly from downloaded ledger final probe + final OOD + gate0 B baselines. Multiple fail criteria are already mathematically decisive (primary/secondary looping, OOD no improvement, like CE regression, union-anchor regression), so specials/other-existing-row checks not reached cannot change NO PASS; those two checks are not claimed. No bound artifact was saved.

## Deviations, deaths, resumes

- Step2 CUDA OOM teacher+student logits/fragmentation; resumed from step90 floor, step1 lost. Declared fix batch1 x accum8 same tokens/step and mix cycle, bf16 logits chunk-float KD, expandable segments.
- Restart at step3 added eval-only cached effective ternary weight, identical tensor, cleared for training.
- Host/process disappearances: after probe75 resume50; after125 resume100; after175 resume150; after250 resume225; after300 resume275; after350 resume350; after425 resume425. Duplicated ranges: 50-75, 100-125, 150-175, 225-250, 275-300. Data order restarted on resumes, declared. Ledger deviation notes for several middle resumes repeated stale step75 text; actual resume steps are as listed here from monitor/checkpoint records.
- Checkpoints 350 and 425 existed without ledger checkpoint entries; both verified loadable before resume (993,767,824 bytes, 1,974 tensors, 496,417,486 params; step350 SHA daebea50715a4710d0cf605c85cc854d2a10068f961f60f4c373886f0fe23e02; step425 SHA c41d34163a789ab48a97403f9b8414cdb44917e931a5357b21e9af575c6567db).
- Venue upgrade attempt while T4 running: A100/L4/G4 precondition-failed refusal, H100 quota/entitlement refusal; T4 not interrupted. Exact refusal text in interim file.
- Host RAM growth/death cause not proven. `pulls.clear()` did not stop deaths. Do not claim leak fixed.

## Credits / venue

Colab Tesla T4 session `quillan-ternary-v2`. Balance before session creation 273.78 compute units. Balance at final-gate check 2026-12-21 16:55 UTC: 256.84, usage rate 1.32/hr, 1 active assignment. Session disposition and v3 venue attempt reported separately; no double-burn parallel session was run.

## Interpretation

Per-row optimal gamma solved ternary conversion shock (2.9638 nat v1 to 0.0761 nat v2 arm B; INT8 cost negligible). KD Stage A did not improve capability: CE worsened vs gate0, looping unchanged 9/9 + 6/6, OOD stayed 0%. Pooled pull held, so diversity collapse is not the observed failure. This does not prove core capability, OOD generalization, whole-model ternary, donor full-memory, modules/prism/oscillator/swarm/governance, Flagship/Dragon, or benchmarks.

V3 branch per approved ed42b82c rule: **fail_fresh** — fresh ternary conversion from union base + step90 floor, gate0 arm B only, shock <=0.15, not KD checkpoint.
