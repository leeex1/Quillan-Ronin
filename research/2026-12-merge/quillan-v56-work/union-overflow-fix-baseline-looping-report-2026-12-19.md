# Union overflow-fix baseline-looping bind — report (2026-12-19 config, run completed 2026-12-20)

Config: `union-overflow-fix-baseline-looping-config-2026-12-19.json`
sha256 verified exact before every attempt: `c4d81cef5dd32db3aaae3fc738dbddcdcd14eab07f1577df2ae3adef6fcd862b`
Start artifact: `donors/quillan_mini_union273648_modular4donor.safetensors`
sha256 `487e3db43d3eaeadb9fb9945a99368651fec325056263d7a4d3f8ec31b99dc92` (unchanged after run; originals untouched, no push/publish)

## Verdict: FINAL GATE FAIL — looping only. No bound artifact saved, no adoption.

Every CE/pull/specials/params gate passed. The single failing criterion is the
pre-existing `def fibonacci(n):` loop, present at gate0 before any training and
unchanged at final bias0, in both mini and union encodings. Council and capital
prompts are non-looping at every probe; no new looping vs baseline ever triggered.

## Execution history (declared deviations)

- Attempt 1: OOM step 2 (chunked retain-graph CE). Log `union-overflow-fix-attempt1-oom.jsonl`.
- Attempt 2: single-backward CE (mathematically identical masked mean), OOM step 2. Log `union-overflow-fix-attempt2-oom.jsonl`.
- Attempt 3: new-row delta parameter, stopped (slow probes). Log `union-overflow-fix-attempt3-slowprobe.jsonl`.
- Attempt 4: delta merged at probe start; runtime restart killed it at step 50. Log `union-overflow-fix-attempt4-restart-step50.jsonl`.
- Attempt 5: exact rerun (seeds fixed), SIGTERM at step 88. Log `union-overflow-fix-attempt5-sigterm-step88.jsonl`. Probes 0–80 below are from this exact run.
- Completion: resume from step-60 trainable checkpoint, steps 61–90, fresh AdamW
  (optimizer moments reset — deviation), data order fast-forwarded to oi=60
  (batch sequence differs from exact steps 61–90 — deviation), probes 70/80 taken
  from exact attempt 5, final bias0 probe measured on resumed weights.
  Log `union-overflow-fix-resume60.jsonl`, runner `union_overflow_fix_resume60_run.py`.
- CPU 2+2 seq512 slice vs config 32/32 GPU; runner-only vocab unfreeze
  (`colab_runner.VOCAB_SIZE=273648` + `quillan_v5_4_oni.VOCAB_SIZE=273648`);
  probe gens mini-encoding, final gens both encodings.
- Empty-mask batches (ntok=0, all-prefix records) produced NaN loss with zero
  grads at steps 42, 49, 66, 67; params not poisoned (subsequent losses/probes
  finite), experts still took AdamW weight-decay step. Declared, no gate impact.

## Stage 0 / overflow assertions — PASS

Direct new-row IDs 32 = runner new-row IDs 32; token 200000 count 0 both;
mismatches 0; records 4; runner vocab 273,648. Coverage 100% all four donors,
roundtrip pass both tokenizers. Params artifact 665,048,805 exact (≤700M cap),
live 662,221,883. Data: 300 records scanned from 456, new tokens/batch mean
5.46 (min 1, max 21), expert trainable 5,849,088, new rows 73,643.

## Probes (CPU 2+2 seq512 slice)

| step | bias | like held | like anchor | union held | union anchor | looping |
|---|---|---|---|---|---|---|
| 0 | −30 | 5.8437 | 5.5294 | 7.2442 | 6.0102 | fibonacci only (pre-existing) |
| 10 | −30 | 5.8455 | 5.5290 | 7.2439 | 6.0044 | fibonacci only |
| 20 | −30 | 5.8448 | 5.5248 | 7.2424 | 6.0048 | fibonacci only |
| 30 | −30 | 5.8452 | 5.5253 | 7.2429 | 6.0060 | fibonacci only |
| 40 | −6 | 5.8450 | 5.5257 | 6.3703 | 5.6914 | fibonacci only |
| 50 | −4.579 | 5.8462 | 5.5258 | 6.3157 | 5.6727 | fibonacci only |
| 60 | −3 | 5.8449 | 5.5229 | 6.2570 | 5.6512 | fibonacci only |
| 70 | −2.069 | 5.8431 | 5.5194 | 6.2289 | 5.6396 | fibonacci only |
| 80 | −1.034 | 5.8448 | 5.5236 | 6.1927 | 5.6259 | fibonacci only |
| 90 final | 0 | 5.8460 | 5.5228 | 6.1568 | 5.6150 | fibonacci only |

Gate0 like-for-like vs prior bind (5.8444/5.5277): Δheld −0.0007, Δanchor
+0.0017 — PASS, backbone/transplant intact. Final like Δheld +0.0016,
Δanchor −0.0049 — PASS (≤+0.05).

Union CE: final bias0 held 6.1568 vs gate0 masked reference 7.2442 (improves,
config criterion met) and vs gate0 bias0 reference 6.1640 (Δ−0.0072, honest
like-for-like improvement). Anchor 5.6150 vs 6.0102 masked / 5.6256 bias0
(Δ−0.0106). Union target Δ≤+0.05 vs pre-union baseline (5.9394/5.5617):
NOT met (held +0.2174, anchor +0.0533) — reported, not a kill criterion.

Pull entropy 3.3174 → 3.3158 (drop 0.0016, limit 0.05); max mean pull
0.0534 → 0.0539 (limit 0.25). New-row norm mean 1.8964 throughout (delta
updates tiny at these LRs). Specials exact at final; existing-row norm
delta 0.0. Anneal holds 0. Finite throughout (except declared ntok=0 NaNs).

## Final generations (bias0, both encodings identical text)

- "The council decides" → " to the same case. The reader is not a good thing. I want to" (non-looping)
- "The capital of France is" → " the *The *The* (1980) is the *The *The" (repetitive, below loop threshold)
- "def fibonacci(n):" → ` { "string": "string": "string": "string": "string":` (LOOPING, pre-existing since gate0)

## Artifacts

- Trainable step90: `union-overflow-fix-trainable-step90.safetensors`
  sha256 `1ba1a5607083d2f75b1592b54e14c2b84672a9485ef249b7dae7126b178214e8`
- Trainable step30/60 checkpoints retained.
- Bound90 full artifact NOT saved (final gate fail exits before save, per config).
- No push, no publish, originals untouched.

## Interpretation

Overflow fix works: union IDs reach the model, backbone intact like-for-like,
anneal completes with zero holds, union CE improves honestly vs bias0 gate0
reference. Stage A masked training barely moved union CE (7.2442→7.2429 by
step 30); most union CE drop is the bias anneal itself, with a small real
gain (−0.007/−0.011) at bias0. The bind does not fix the pre-existing
fibonacci loop and does not reach union Δ≤+0.05 vs pre-union baseline.
Next step needs a new exact-hash config targeting the loop (and/or longer
new-row training) — JD approval required before any launch.
