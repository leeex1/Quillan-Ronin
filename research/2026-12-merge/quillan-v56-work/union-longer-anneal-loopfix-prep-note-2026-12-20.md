# Longer anneal + loop fix — prep note (2026-12-20)

Config: `union-longer-anneal-loopfix-config-2026-12-20.json`, `launched:false`.
Prep only. No training launched, nothing pushed/published, originals untouched.
JD exact-hash approval required before any launch.

## Why combined, not loop-target alone

The overflow-fix run passed every CE/pull/specials/params gate and failed only
on the pre-existing `def fibonacci(n):` loop. But its own report shows the
union rows barely trained: stage A masked union CE moved 7.2442→7.2429, new-row
norm mean sat at 1.8964 the whole run, and most of the union CE drop was the
bias anneal itself (honest bias0 gain only −0.0072/−0.0106). Union CE
6.1568/5.6150 still sits well above like-for-like 5.8460/5.5228. Loop-only
leaves undertrained union rows to fail later; rows-only leaves the sole gate
failure standing. Combined, staged, fixes both with readable attribution.

## Design

- **Start:** deterministic merge of step90 trainable (`1ba1a560…`) onto the
  union transplant (`487e3db4…`) — reconstructs the exact final-probe weights
  (bound90 was never saved) instead of discarding the completed anneal.
  Gate0 must reproduce final CE within ±0.005 and the fibonacci loop, or kill
  before training.
- **Stage 1 (90 steps):** extended new-row training at bias0 — the "longer
  anneal" done as real row learning. New rows LR 1e-5→5e-6 (2× prior peak;
  rows didn't move at 5e-6), experts 2e-6 (proven safe). Union batches with
  verified new-row inputs+labels; zero-new-row batches don't count; ntok=0
  batches skipped with no optimizer step (fixes prior NaN steps).
- **Stage 2 (60 steps):** loop target. Positive code CE on diverse Python
  records filtered from clean data (`def ` records: 1345 SFT + 622 text before
  filtering; all `fibonacci` records excluded so the gate can't be memorized;
  <500 surviving = kill) + unlikelihood weight 0.5 only at repeat positions of
  the model's own frozen loop continuations + 25% union replay so row gains
  can't be traded away. Experts 5e-6→2e-6, new rows 5e-6. Gen probes every
  5 steps, checkpoint every probe.
- **Scope throughout:** experts + new rows only. Backbone, existing rows,
  specials, moe_gate frozen. Params 665,048,805 exact ≤ 0.7B cap, vocab
  273,648, 100% donor coverage, zero added params, Quillan geometry unchanged.

## Why this isn't the failed unlikelihood recipe

Gen-unlikelihood 0.1 (725ef4a6) was backbone-scope gate-open training — 417M
trainable, killed step 10, identical loop text, no positive pairing. Every
gate-open backbone recipe looped ≤step 25. Here the backbone never trains;
gradient flows only through the two generation-safe scopes measured
(experts ≤2e-6 proven, new rows), unlikelihood is paired with positive code CE
so mass has somewhere correct to go, and it targets repeat positions of the
actual `{ "string":` attractor. No repetition penalty or decoding trick at the
gate — raw greedy or it doesn't count.

## Gates / kill

Final pass: all 3 primary prompts non-looping strict at bias0 (explicit loop
definition calibrated to prior verdicts), ≥2/3 secondary code prompts
(factorial/quicksort/Stack) non-looping, like-for-like dCE ≤+0.02 vs
5.8460/5.5228, union CE no regression vs 6.1568/5.6150 (held improvement
≥0.01 is the stage-1 target, shortfall reported not hidden), specials/params/
coverage exact, pull bounds. Kill on gate0 reproduction mismatch, new looping
on council/capital at any probe, CE regression beyond bounds, nonfinite,
pull breach, or code corpus <500. Bound artifact saved only on pass.

## Risks

Experts 5e-6 is untested (safe 2e-6, looping 2e-5) — bounded by 5-step probes
and rollback to stage-1 weights. Loop tokens are frozen existing rows, so the
unlikelihood gradient reaches the attractor only through expert paths; if
experts can't move it, this fails honestly at the strict gate and the next
lever needs its own JD-approved config. New-row LR 1e-5 at bias0 could
softmax-steal; probe CE + norm-drift reporting bounds it.
