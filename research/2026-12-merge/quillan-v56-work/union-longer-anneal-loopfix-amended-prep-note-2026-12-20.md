# Longer anneal + loop fix — AMENDED prep note (2026-12-20)

Config: `union-longer-anneal-loopfix-amended-config-2026-12-20.json`, `launched:false`.
sha256 `980b7d6d90c4d2320e0b30805793b9503f6c83bab92b609d668fbe84536691d1`
Prep only. No training launched, nothing pushed/published, originals untouched.
JD exact-hash approval required before any launch. Supersedes a8aafa78, which
JD approved and which killed at gate0 before any training.

## What gate0 actually proved

The a8aafa78 gate0 split cleanly in two:

- **Weights merge: exact.** Step90 trainable (`1ba1a560…`) merged onto the union
  transplant (`487e3db4…`) reproduced all four overflow-fix final CE numbers to
  the digit: like 5.8460/5.5228, union 6.1568/5.6150, Δ 0.0000. Params
  665,048,805 exact, coverage 100%, specials exact, pull bounds pass.
- **Baseline assumption: false.** The config demanded council + capital
  non-looping at gate0 under its own 48-token loop definition. Prior
  non-looping verdicts were 16-token generations. At 48 tokens **all six
  prompts loop**, both encodings: council cycles "I want to be a good / the
  reader is not a good thing", capital cycles "*The *The* (1980)",
  fibonacci/quicksort cycle `{ "string":`, factorial cycles `\frac{1}`, stack
  cycles `{ "description":`.

So looping is a general generation attractor, not a fibonacci defect. The
16-token verdicts must not be quoted as 48-token evidence again. The final
strict gate is a substantially harder bar than the first prep note implied,
and this amendment says so instead of quietly lowering it.

## What the amendment changes (and what it does not)

Changed, calibration only:

- **Gate0:** baseline looping recorded for all six prompts at 48 tokens, both
  encodings. Kill only on CE reproduction beyond ±0.005, specials, params,
  coverage, pull breach, nonfinite, overflow assertion failure. Baseline
  looping is evidence, not a kill.
- **Stage 1 (90 steps, unchanged design):** extended new-row training at
  bias0, new rows 1e-5→5e-6, experts 2e-6, union batches with verified
  new-row inputs+labels, zero-new-row batches don't count, ntok=0 skipped
  with no optimizer step. Advance/kill on CE + pull + finiteness only;
  looping recorded (onset token, cycle period) for attribution, never killed
  on — it is expected to persist through stage 1.
- **Stage 2 (90 steps, widened from 60):** anti-loop now covers general text
  as well as code, because council/capital loop too. Mix per step: 40%
  positive code CE, 40% positive general-text CE, 20% union replay, plus
  unlikelihood weight 0.5 at repeat positions of frozen 48-token loop
  continuations for **all six** prompts. Experts 5e-6→2e-6, new rows 5e-6.
  Gen probes every 5 steps (six prompts + 3 reported-only general prompts),
  CE probes every 10, checkpoint every probe, rollback to stage-1 weights.

Data justification, counted from the clean corpus 2026-12-20:
`sft_clean.jsonl` 28,082 records + `text_clean.jsonl` 12,830 = 40,912 total.
`def `-containing: 1,360 + 644 raw; runner filter measured 1,880 code records
surviving in a8aafa78 gate0 (≥500 required). Non-code pool ≈38,900 before
filtering — general text is ~20× the code pool, so a 40/40 split is not
data-starved. Council-mentioning records 493, france-mentioning 246: topical
coverage exists. General surviving <5,000 after filtering = kill before
stage 2.

Gate-memorization exclusions, both pools: all `fibonacci` records, any record
containing an exact gate prompt string, and any record containing an exact
gate continuation substring from the gate0 baseline generations. Stage0
reports exclusion counts per rule. The gate is passed by generalization or
not at all.

Unchanged, deliberately:

- **Final strict gate:** all 3 primary non-looping at 48 tokens bias0 raw
  greedy both encodings, secondary ≥2/3, like dCE ≤+0.02 vs 5.8460/5.5228,
  union no regression vs 6.1568/5.6150, params 665,048,805 exact ≤0.7B cap,
  vocab 273,648, coverage 100%, zero added params, specials/pull bounds.
  Bound artifact only on pass.
- **Scope:** experts + new rows only. Backbone, existing rows, specials,
  moe_gate frozen. Quillan geometry, donor assignment unchanged.
- No repetition penalty or decoding trick anywhere. Raw greedy or it doesn't
  count.

## Honest difficulty assessment

Is experts+new-rows plausibly enough to break general 48-token looping?
**Uncertain, plausibly partial. Do not oversell a pass.**

Why it could work: unlikelihood gradient reaches every attractor through
expert hidden-state paths in all layers (dense-pull 34), positive CE in both
domains gives mass somewhere correct to go, and 5e-6 is stronger than any
generation-safe expert rate measured so far.

Why it may not: loop tokens are frozen existing rows — their embedding/head
vectors never move, and new-row training barely touches existing-token logits
except through hidden states. Experts are 5,849,088 LoRA params at dense-pull
scaling 0.05 against a frozen backbone at like CE 5.8460. Six attractors
across two domains at 48 tokens is consistent with base generation quality,
not a narrow defect. Experts-only 2e-6 for 90 steps never broke looping in
prior runs; 2e-5 looped. This scope may delay loop onset or weaken cycles
without reaching 48-token non-looping everywhere.

Evidence that would prove scope insufficient (any of these, declared in the
report, not spun):

- Loop onset delays but cycles persist through stage-2 step 90 on any primary.
- Unlikelihood loss falls on frozen continuations while fresh greedy still
  cycles (suppression memorized, attractor intact).
- Code breaks but council/capital persist, or vice versa.
- CE kill bounds hit before looping breaks.
- Reported general prompts loop at final even if gated prompts pass.

Next lever if so — each its own JD-approved exact-hash config, none
authorized here: (a) unfreeze a bounded subset of existing loop-token
embedding/head rows at low LR; (b) low-LR backbone LoRA / late-layer training
with loop-aware gates, designed against the historical backbone-looping
evidence; (c) larger-scale SFT on the clean corpus; (d) hand-written WSP
anti-loop program in the model. A decoding repetition penalty is not a model
fix and stays excluded.

## Declared deviations, up front

- CPU slice if no GPU: eval 2+2 seq512 batch1, train batch1 seq256, frozen
  split seed20261216; CE valid only against same-slice references. Gate0
  probe measured 2,268.5s on CPU; 5/10-step probes carry real wall-clock
  cost, declared not hidden.
- KV-cache generation only after ID-for-ID equivalence vs uncached greedy
  (a8aafa78: matched).
- Runner-only vocab unfreeze monkeypatch carried over; code still freezes
  200005, adoption fix is separate.
- Restart resilience: checkpoint every probe; resume from last probe with
  fresh AdamW declared (prior sessions died ~30–35 min).
- Delta-parameter new-row training if memory requires, declared.

## Next step

JD exact-hash approval of `980b7d6d` before any launch. Nothing in this
amendment authorizes scope widening mid-run; if the scope proves
insufficient, the run fails honestly and the next lever comes back for its
own approval.
