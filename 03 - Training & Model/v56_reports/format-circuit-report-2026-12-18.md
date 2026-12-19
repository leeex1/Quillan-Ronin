# Answer-format circuit (hand-written WSP program #2) — report 2026-12-18

JD approved Dec 18: download MMLU + ARC public sets, start format
circuit. Alignment same day: benchmark goals are GPQA Diamond 198,
full MMLU 14,042, ARC-AGI-1 public eval 400 pass@2, baseline-vs-harness
identical conditions, HLE reporting-only. Legit scores only: official
protocol/full set for claimed scores; slices labeled slices.
Build copy only, no training launch, nothing pushed/uploaded/published.

## Datasets downloaded (verified counts + hashes)

Manifest: `benchmarks/README.md`. Store: `~/workspace/quillan-v56-work/benchmarks/`

| set | source | license | count | role |
|---|---|---|---|---|
| MMLU dev | cais/mmlu HF parquet | MIT | 285 | visible (calibration fit) |
| MMLU validation | cais/mmlu HF parquet | MIT | 1,531, 57 subjects | visible (iteration) |
| MMLU test | cais/mmlu HF parquet | MIT | 14,042 | HIDDEN, reporting only, untouched |
| ARC-AGI-1 training | fchollet/ARC-AGI GitHub | Apache-2.0 | 400 | visible (iteration) |
| ARC-AGI-1 evaluation | fchollet/ARC-AGI GitHub | Apache-2.0 | 400 | public eval pass@2, reporting |
| ARC-AGI-2 training | arcprize/ARC-AGI-2 GitHub | Apache-2.0 | 1,000 | additional, never mixed with ARC-1 |
| ARC-AGI-2 evaluation | arcprize/ARC-AGI-2 GitHub | Apache-2.0 | 120 | additional, reporting |
| GPQA Diamond 198 | Idavidrein/gpqa HF | gated | — | NOT downloaded; JD free access request + HF_TOKEN pending |
| HLE | cais/hle HF | gated, MIT | — | NOT downloaded; JD HF access pending, reporting-only |

Hashes (sha256): MMLU dev 2b19bde1…, validation 66cdf0b0…, test
74a41822…; ARC-1 tarball 4eccacd4…, training tree 463a92a2…,
evaluation tree e934677a…; ARC-2 tarball ef4c54b5…, training tree
1424604d…, evaluation tree 183b4e0f…. Full hashes in manifest.

Tooling note: no torch existed in any persistent venv on this VM
(gate evaluator's environment was transient). Installed CPU torch
2.16.0 + safetensors + tokenizers<1.0 + pyarrow into
`~/workspace/.venv-torch` to run Mini/tests. Tooling only, no other
downloads.

## Adapter

`mmlu_loglikelihood_adapter.py` — loads real Mini checkpoint
(`mini_ckpt/model.safetensors`, same loading path as gate evaluator),
scores P(" A")..P(" D") at the "Answer:" position, zero-shot,
batch-1 CPU bf16. Emits scorer.py-compatible JSONL per condition
(existing harness scorer reused, not duplicated; quillan_eval.py is
generation/HF-shaped and stays the Kaggle/GPU generation-track runner).
Generation track remains invalid while Mini loops (CE 5.5117/PPL
247.6); loglikelihood is the honest Mini metric until non-looping.

Slice protocol (SLICE, not an MMLU score): stratified-by-subject
deterministic round-robin, validation n=50, dev n=30. Identical
questions/order/prompt across conditions; prompt template sha256
logged in every JSONL record.

## Circuit

`quillan-build/src/quillan_handwritten_format.py`, wired in
`quillan_v5_4_oni.py` behind `use_handwritten_format_circuit=False`
(default exact legacy parity), validated fail-loud, no added
parameters, dense-pull upstream untouched.

Mechanism, plainly: lm_head is tied to wte with no bias, so there is
no answer-head bias to write. The circuit is a written constant logit
vector applied in forward only at answer positions (last tokens
"Answer" ":" = ids 17045, 25): uniform boost B=4.0 to letter tokens
" A".." D" (355, 418, 363, 415, tokenizer-verified) plus per-letter
calibration offsets c_L = -log(p_L) mean-centered, p_L = letter-choice
share measured on the dev slice and frozen before validation scoring.
Uniform boost cannot change letter ranking (test-proven); it removes
format loss (letter vs prose emission). Offsets are the only part
that can move loglikelihood accuracy, by correcting marginal letter
preference. Spec ≤200 words, test-enforced.

Tests: `test_handwritten_format_circuit.py` 7/7 PASS (spec length,
bias exactness, ranking invariance + mass increase, only-answer-
position touched, calibration rule, fail-loud, config default-off).
Regressions: handwritten gate 7/7, system-prompt lock 5/5.

## Results (slice, labeled slice — NOT an MMLU score)

MMLU validation stratified slice n=50 (50 subjects), loglikelihood,
zero-shot, batch-1 CPU bf16, ~5.5–6.2 s/question. Random = 25%.
Raw: `benchmarks/results/mmlu_validation_slice50_*.jsonl` +
`mmlu_validation_slice50_summary.json`. Existing `scorer.py` runs on
the JSONL unmodified (baseline vs calibrated: 0.1800 → 0.4200,
flips 21 to correct / 9 to wrong, identical prompt hash).

| condition | acc | letter mass | argmax-is-letter | pred dist |
|---|---|---|---|---|
| baseline shipped (gate off) | 9/50 = 18% | 3.2% | 0% | A×50 |
| gate on | 9/50 = 18% | 3.4% | 2% | A×50 |
| gate + circuit boost 4.0 | 9/50 = 18% | 61.3% | 96% | A×50 |
| gate + circuit + calibration | 21/50 = 42% | 47.5% | 90% | B×44 C×5 D×1 |
| baseline + circuit (decomp.) | 9/50 = 18% | 60.6% | 100% | A×50 |

Dev slice n=30 gate-on (calibration fit): 10/30, letter counts
[A30 B0 C0 D0], offsets [-2.575, +0.858, +0.858, +0.858] frozen
before validation scoring. In-forward wiring == post-hoc bias
within bf16 rounding (max diff 0.0147, verified 5 rows).

Headline finding: **total letter collapse.** Mini predicts " A" on
130/130 scored prompts (dev+validation, gate on or off); top emitted
token at the answer position is prose (" The"), letter mass ~3%.
Letter logits decay A>B>C>D by position, not content (hand-checked
first 3: abstract_algebra gold A correct; anatomy gold D
"Homeostasis" pred A; astronomy gold D pred A — letter logits
14.4/12.4/11.8/11.5). Baseline 18% is below 25% random because the
slice gold is only 18% A. This is format/procedure collapse on top
of whatever knowledge exists — exactly what this circuit targets,
and it means loglikelihood accuracy currently measures letter
preference, not knowledge.

Honest read of the 42%: calibration converts A-collapse into
mostly-B-collapse (B×44), and this slice's gold is B-heavy
(19/50 = 38% B vs 25% expected), so the +24pp is confounded by
slice gold skew. It proves offsets move predictions and can remove
marginal bias; it does NOT prove 42% knowledge accuracy. A balanced
larger visible run is required before any accuracy claim. Kill
condition check (design): format-valid (argmax-is-letter) 96% at
boost 4.0 — below the 99% bar, iteration 1 of 50; boost sweep is
the obvious next iteration (mass/argmax rise monotonically with
boost). Accuracy delta of boost alone is 0 by construction
(ranking invariance); calibration delta is positive but confounded
as above. Circuit not killed; not adopted either.

## Results table (model × benchmark, protocol per cell)

| model | GPQA Diamond 198 | MMLU 14,042 | ARC-AGI-1 eval 400 pass@2 | HLE |
|---|---|---|---|---|
| Mini v5.5 shipped | gated, not run | not run (full); val slice50 LL 18% | not run | gated, not run |
| Mini + gate + circuit | gated, not run | not run (full); val slice50 LL 18% boost / 42% cal (confounded) | not run | gated, not run |

No cell is a claimed benchmark score. Claimed scores require full
set + official protocol + JD review (goal rule).

## Proven vs unverified

PROVEN: datasets downloaded with verified counts/hashes/licenses;
adapter scores real Mini locally and emits scorer-compatible logs;
letter collapse is total (130/130 A, ~3% letter mass, prose argmax);
circuit wiring exact (flag-off parity, only answer position touched,
in-forward == post-hoc within bf16); boost raises letter mass
3.4%→61% and argmax-is-letter 2%→96% with zero ranking change;
dev-fitted offsets move validation predictions (A×50 → B×44/C×5/D×1).
UNVERIFIED: any knowledge accuracy (slice n=50, gold-skewed,
calibration confounded); generation-track format compliance (boost
predicts letter emission, generation still loops — untested);
full-validation/full-test numbers; ARC/GPQA/HLE anything; Flagship
transfer; boost value optimal (4.0 is iteration 1, unswept).

## Next step + approval needed

1. Larger visible run on Colab (JD exact approval): full MMLU
   validation 1,531 loglikelihood, baseline vs gate vs gate+circuit
   vs calibrated, boost sweep {2,4,6,8} post-hoc from stored logits,
   calibration refit on dev 285. CPU estimate at measured ~6 s/q:
   ~2.5 h/condition — Colab minutes. Config/hash prepared on approval.
2. GPQA access: JD requests Idavidrein/gpqa on HF (free), token as
   secret. HLE access: JD accepts cais/hle conditions. Neither
   downloaded here.
3. ARC-AGI-1 training-set program work (transformation library) is
   CPU-feasible locally when JD picks it; eval 400 stays reporting.
4. Knowledge substrate remains the ceiling: corrected training on
   cleaned data (candidate configs awaiting JD approval) is what
   can move MMLU/HLE beyond letter-preference repair.
