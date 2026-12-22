# FINISH-0 Baseline Lock Report — 2026-12-18
Plan: model-finish-plan-v2 §FINISH-0. Measurement only; no training launched by this phase, no push/publish/upload, originals untouched.

## Method / declared deviation
- Checkpoint `mini_ckpt/model.safetensors` sha256 `26e0866bc0f59cf257814c2b092528279c2147138eb1b0f427bf3b5d423a8943`; data `samurai_clean_reasoning_v2.jsonl` (sha in JSON); frozen hash split train 24,656 / heldout 505 / anchor 232 (same split/order as ABC rebaseline).
- Local CPU bf16 pure CE (no aux), seq128 batch2, heldout first 4 records (146 target tokens), anchor first 4 (120 tokens), prefix masking via colab_runner.make_batch, greedy generation 16 tokens prompt "The council decides", seed 1234 reset per cell build. ABC GPU reference cell (seq512 batch4 max8) retained below; local deltas comparable only within this harness.
- Hand-written gate/council re-applied post-load (checkpoint load overwrites written gate/prior — code notes this; first harness version missed it and produced random-init-noise deltas, discarded).
- Baseline JSON: finish0-baseline-2026-12-18.json. Harness: finish0_baseline.py, log finish0_baseline2.log.

## Cells (heldout CE/PPL, anchor CE/PPL, gen looping)
| gate | format | council | heldout CE | heldout PPL | anchor CE | anchor PPL | looping |
|---|---|---|---|---|---|---|---|
| off | off | off | 6.0856 | 439.48 | 5.8079 | 332.94 | false |
| on | off | off | 6.0169 | 410.30 | 5.7336 | 309.09 | false |
| off | on | off | 6.0856 | 439.48 | 5.8079 | 332.94 | false |
| on | on | off | 6.0169 | 410.30 | 5.7336 | 309.09 | false |
| on | on | on | 6.0199 | 411.55 | 5.7337 | 309.11 | false |

- Gate delta: heldout −0.0687 CE, anchor −0.0743 CE (4-record slice, directional not held-out-set evidence).
- Format circuit: exact parity on these records (no "Answer:" positions; expected, confirms no collateral damage).
- Council on top of gate+format: heldout +0.0030 CE, anchor +0.0001 (noise-class, matches council evaluator +0.003).
- Generation all cells non-looping by 4-gram rule; gate-on text differs (number-token pattern), quality not claimed.
- Missing keys 5 / unexpected 21 on load (declared legacy keys, same as ABC rebaseline).

## Reference cell (ABC GPU rebaseline, seq512)
Heldout CE 5.5782/PPL 264.60, anchor 5.4497/PPL 232.68, gen non-looping, pull entropy/token 3.037, eff experts 20.84, max mean pull 0.1736 (expert 26). Source rebaseline_abc.log. Local slice CE higher due to seq128/first-4 records — not a regression.

## Determinism / Tristack defect
- Fix already in code: Langevin noise training-only (quillan_v5_4_oni.py ~4513; GAPS-CLOSED-REPORT §1c). Verified here on real Mini: eval forward twice, max logit diff **0.0**.
- Rerun reproducibility: heldout CE rerun exact 6.08560176744853 = first run.
- Scorer harness: quillan-eval/scorer.py runs unmodified (--help verified). Loglikelihood adapter exists (mmlu_loglikelihood_adapter.py, prior run logs). Regression suites: gate 7/7, format 7/7, council 8/8 PASS (direct script run; pytest absent in venv).
- lm-eval anchor deferred per plan (PPL not yet reasonable).

## ABC diagnostic status (evidence only, not interfered with)
- Approval JSONs jd_approved:true all arms; hashes A 1a178648…, B dd3936e2…, C 6eee9160….
- Arm A (CE-only LR2e-6): KILLED step 10, heldout 6.1194 (+0.5412 vs rebaseline 5.5782 > +0.10 kill), anchor 6.0095. Log train_abc_a.log.
- Arm B (full-aux LR2e-7): two infra failures first (RecursionError in pull-capture patch; CUDA OOM), third attempt COMPLETED 20 steps EXIT 0: step5 heldout 5.5700, step10 5.5604, step15 5.5664, step20 5.5730; anchor step10 5.4354. All probes better than rebaseline 5.5782/5.4497, no kill. Log train_abc_b3.log.
- Arm C (gate-open CE-only): log train_abc_c.log exists, in progress at report time; no verdict yet.
- Reading so far: aux at low LR (B) stable/improving; CE-only at LR2e-6 (A) regresses hard. Final verdict waits C + ABC report.

## Proven / unverified
Proven: frozen baseline JSON + checkpoint/data hashes; pure-CE cells same split/order/seed; rerun exact; eval determinism 0.0 diff; format parity off-target; gate directional CE improvement on slice; scorer unmodified; program suites pass.
Unverified: full heldout/anchor set CE locally (slice only); gate/council deltas at seq512/full set; generation quality; Flagship baseline (FINISH-7); lm-eval anchor; ABC C verdict.

## Exit gate vs plan
- Rerun reproduces within noise: PASS (exact).
- Harness runs scorer unmodified: PASS.
- Nondeterminism resolved: PASS (fix in code + 0.0 diff verified).
- Baseline frozen: PASS (JSON + hashes).
FINISH-0 exit: **PASS with declared CPU slice deviation.** Next: FINISH-1 donor audit / FINISH-2 program adoption decisions ready; training launches still exact-hash per JD approval; ABC verdict pending arm C.
