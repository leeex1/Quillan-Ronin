# Quillan hand-written WSP benchmark loop — design, 2026-12-18

JD direction: "we want that same 100% but our test is the mmlu and arc agi and
humanity last exam and stuff." Design only. Nothing downloaded, no benchmark
run, no training launched in this pass.

## 1. What iWSP proved, what it did not, what transfers

Source read in full text: Mehta et al., arXiv:2611.18114 (PDF in
`papers/`, pdftotext verified this pass).

Proved:
- 13 algorithmic tasks (addition, sorting, GCD, edit distance, etc.):
  26/26 Opus runs 100% on visible (200) AND hidden (2,000) sets, often by
  implementing a known algorithm in the weights. 99% visible within the
  first tenth of iterations; rest spent compressing (~3,400 → ~200 params;
  median smallest 100% model 166 params for Opus).
- Loop discipline: 30–50 iterations/run (~39 avg, ~1,340 per LLM), agent
  writes weights in code, fixed evaluator returns visible accuracy only,
  hidden set touched after the run. Audit + rebuild-from-≤200-words test:
  algorithmic rebuilds 100% hidden; NLP rebuilds −1.4 pts avg.
- Brain encoding: readable feature programs can match/beat interpretable
  baselines and expose dataset confounds.

Not proved (authors' own limits):
- NLP (TREC/SST-2/MRPC/SNLI): respectable on 3/4, paraphrase BELOW majority
  baseline, plateau after ~75% of iterations near 190k params. No known
  full solution → hand-written rules approximate, they do not complete.
- "100% performance on our eval tasks does not guarantee correct outputs on
  all inputs" — adversarial/out-of-spec inputs can fail completely.
- Agents recombine known motifs; they do not invent new computational
  principles. Deep hierarchical representations without backprop remain
  open; shallow motifs trail deep models on harder language tasks.
- Harness cannot stop the agent's own Python from training/computing
  corpus statistics — integrity is audit-based, not enforced. Search is
  slow/costly (~$17,500 API list for the paper's experiments).

Transfer split for our three tests:
- **MMLU (knowledge):** mostly NLP-side of the iWSP divide. Facts must live
  in weights/data; no hand-written program contains 57 subjects of
  knowledge. Programs help around the knowledge: answer-format circuit,
  elimination/calibration procedure, council deliberation. Expect the
  knowledge substrate (corrected training on cleaned data) to carry the
  score; programs remove format/procedure losses on top.
- **ARC-AGI (novel abstraction):** closest to the algorithmic side. Grid
  transformations ARE known-motif programs (rotate/reflect/tile/crop/
  recolor/complete-pattern). A hand-written transformation library +
  search-over-compositions is a legitimate iWSP-style attack. But eval
  tasks are novel by design — library must generalize compositionally,
  not memorize tasks. This is where hand-writing has the highest ceiling.
- **HLE (expert knowledge + reasoning):** hardest split — frontier
  knowledge AND multi-step reasoning, ~14% multimodal. Programs help
  procedure/calibration; knowledge ceiling is substrate-bound. Frontier
  models sit far from 100% here; treat HLE as the long ladder, not the
  first proof.

100% is the north star, framed as a measured ladder: random/majority →
current Mini → format-clean → procedure programs → knowledge substrate →
compositional ARC search. Each rung is a number with logs. Never promised,
never called impossible.

## 2. Evaluator design per benchmark

Shared loop discipline (iWSP-mirrored):
- Visible/dev set is the ONLY iteration feedback. Hidden/reporting set is
  touched only for reporting a frozen candidate. Any program tuned against
  hidden numbers is contamination and voids the claim.
- 30–50 iterations per program run; keep best-on-visible; then ONE hidden
  evaluation. Log every iteration: program hash, visible score, spec text.
- Rebuild audit per adopted program: ≤200-word spec, fresh rebuild must
  match behavior/score within declared tolerance (gate program already
  test-enforces spec length).
- Baselines always reported beside scores: random/majority, and current
  Mini state — CE 5.5117 / PPL 247.6, generation looping. Generation-based
  eval WILL fail until Mini is non-looping; loglikelihood scoring is the
  only honest Mini metric until then. Say so in every report.

MMLU (14,042 questions, 57 subjects, cais/mmlu open):
- Visible: official validation split (1,531) + a fixed stratified dev slice
  of test for iteration ONLY if declared; cleaner: iterate on validation,
  report on full test once per frozen candidate.
- Scoring, two tracks, never mixed: (a) loglikelihood MC — compare
  P(A)/P(B)/P(C)/P(D) at answer position, works pre-non-looping;
  (b) generation + FINAL-letter extraction (existing harness scorer)
  once generation is stable. Report which track produced every number.
- Random baseline 25%. Per-subject breakdown mandatory (knowledge gaps are
  subject-shaped).

ARC-AGI (use ARC-AGI-2: 1,000 public training tasks, 120 public eval,
pass@2 exact grid match; ARC-AGI-1 400 public eval in existing harness):
- Visible: public TRAINING set (1,000) for program/library development.
  Hidden-for-reporting: public eval (120) touched only for frozen
  candidates. Semi-private/private sets are leaderboard-gated — not ours
  to touch locally.
- Scoring: exact grid match (shape+color+position), pass@2 (two attempts
  per test output), averaged over test outputs. Pixel-accuracy only as a
  diagnostic, never the headline.
- Random baseline ≈0%. Any nonzero exact-match on public eval with a
  readable program is real signal.

HLE (2,500 questions, cais/hle gated, MIT, canary, ~24% MC / rest
short-answer exact-match, ~14% image):
- No public dev split exists — that is the contamination trap. Visible set
  must be built from OTHER expert QA (e.g. GPQA-style/GSM-style proxies,
  our own authored items) and HLE itself is reporting-only, touched rarely
  (frozen candidates), text-only subset declared (Mini has no vision path
  claimed). Never train on HLE, never iterate on HLE items, keep canary
  intact, do not redistribute.
- Scoring: exact-match (normalized) for short answer, letter accuracy for
  MC, plus calibration (stated confidence vs accuracy) since HLE's
  official protocol asks confidence. Judge-graded variants must be
  declared as such, never blended with exact-match numbers.

Existing harness reuse (goal workspace, verified this pass):
`quillan-eval/` — baseline-vs-harness A/B runner + scorer, GPQA/MMLU/
ARC-AGI-1, per-question JSONL with prompt hash. `scorer.py --help` runs;
`quillan_eval.py --help` fails here (no torch in this environment) — it is
built for Kaggle/Colab GPU, not this VM. It is generation-based and
HF-model-shaped; Mini needs a loglikelihood adapter + local-checkpoint
loader before it can score Mini at all. Reuse scorer/extraction/logging;
do not duplicate.

## 3. Program queue (ordered; each: benchmark moved, evaluator, kill condition)

0. **moe_gate program — DONE** (gate report 2026-12-18): experts receive
   gradient 0 → 7.28, pull preserved. Adoption A/B awaits JD approval.
   Moves: everything (dead council → live council).
1. **Answer-format / answer-head circuit.** Written program shaping
   final-answer emission (single letter / FINAL marker / grid JSON) +
   calibration bias correction. Moves: MMLU/HLE generation track, ARC
   parse rate. Evaluator: format-valid rate + accuracy delta on visible
   sets, flag-off parity. Kill: format-valid rate <99% on visible after
   50 iterations, or accuracy delta ≤0 vs flag-off.
2. **Council deliberation program.** Written pull/deliberation procedure
   (parse → solve → challenge → verify as weight-space behavior, CCRL
   anti-collapse included). Moves: MMLU/HLE reasoning items, ARC attempt
   diversity for pass@2. Evaluator: visible accuracy delta vs single-pass,
   pull entropy/max-share, latency cost declared. Kill: no visible delta
   over 2 independent runs, or max pull share rises (collapse).
3. **ARC transformation library + composition search.** Hand-written grid
   primitives (geometric, recolor, crop/extend, tile, object-move,
   pattern-complete) as weight-space programs; search composes ≤N
   primitives per task against train pairs only. Moves: ARC-AGI directly.
   Evaluator: exact-match on public training tasks (visible), frozen
   candidate → public eval pass@2. Kill: training-set exact-match does
   not beat a fixed-transform baseline after 50 iterations, or programs
   only solve tasks they were written against (memorization check:
   held-out training slice).
4. **Prism + recurrence/depth programs** (from plan file). Moves: long
   MMLU/HLE items, ARC multi-step. Evaluator: unit tests + visible delta.
   Kill: no measurable delta on any visible set.
5. **Identity/behavior circuits.** Anchor-prompt eval; protects score
   integrity (model answers as Quillan, format holds under pressure).
   Kill: identity eval fails with anchor alone.

Knowledge substrate (not a program): corrected training path on cleaned
SFT/text data is what raises the MMLU/HLE ceiling. Programs and substrate
are complements; neither is claimed as the other.

## 4. Data / licensing / access — approvals needed

- MMLU: open (cais/mmlu), 14,042 test + validation. Download needs JD
  approval (nothing downloaded in this pass).
- ARC-AGI-2: public training (1,000) + public eval (120) open on GitHub
  (Apache-2.0 per ARC Prize); semi-private/private gated by leaderboard.
  Existing harness targets ARC-AGI-1 (400 public eval). JD approval to
  download either.
- HLE: gated HF (cais/hle) — JD must accept access conditions on his HF
  account; MIT license but explicit asks: no redistribution, no training
  use, canary intact. Private held-out set exists to detect overfitting.
  Approval needed before requesting access, and HLE stays reporting-only.
- GPQA (existing goal): gated, free access request — already in goal scope.
- No benchmark run, download, or training launch without JD exact approval
  per item. Scores publish only after JD reviews them (goal rule).

## 5. Cost/compute per loop iteration (estimates, labeled)

Grounded anchor: gate evaluator on real Mini, CPU, batch 1×seq 48, was a
small declared-deviation run (seconds-to-minutes class; exact wall time
not recorded in gate report — do not invent it). Diagnosis CPU batches
(seq ≤256) measured ~170s each. Estimates from those anchors:
- One visible-set scoring pass, loglikelihood, ~1,500 MMLU validation
  items, Mini CPU: ESTIMATE hours (batch-1 CPU forward on 596M params);
  Colab L4: ESTIMATE minutes. CPU loop is for unit evaluators only.
- ARC library search: CPU-feasible (grid programs are tiny; search cost
  is combinatorial, capped by composition depth) — ESTIMATE minutes/task
  worst case, parallelizable.
- Full 30–50 iteration program run with visible scoring each iteration:
  Colab GPU required for MMLU/HLE tracks; ARC track can start CPU-local.
- iWSP's own cost warning stands: agent iteration tokens dominate
  (~$17,500 API list for their full study). Our loop must budget
  iterations, not just GPU minutes.

## Next approval needed from JD
1. Download MMLU + ARC-AGI-2 public sets (open) to build visible/dev
   evaluators — yes/no.
2. HLE gated access request on his HF account — yes/no (reporting-only).
3. Which program next after gate adoption: format circuit (recommended,
   unblocks generation-track scoring) vs ARC library (highest hand-written
   ceiling).

## JD addendum 2026-12-18 12:20 EST
Legit scores only: whatever each test's official protocol calls for (full set size, standard shots/scoring), that is what we run for any claimed score. Slices/samples labeled as slices, never official. Results reported in a harness table: model x benchmark, with protocol (shots, scoring track, set size, visible vs hidden, date, config hash) per cell, across the full test suite the harness covers — Mini, Flagship, Dragon, and harness-boosted variants tested the same way so comparisons are apples-to-apples.

## JD addendum 2026-12-18 12:22 EST — Big Boy Stats
The big Comprehensive Benchmark Table (~75 benchmarks: SWE-bench, HellaSwag-class, vision/video/agent/medical etc.) is rented/frontier model + Quillan harness (Track A). The three-model table (Mini/Flagship/Dragon native) is separate (Track B). JD: retest ALL of them legitimately — both tracks, official protocols, raw logs, pending re-test cells first-class. Benchmark list extracted: ~/workspace/quillan-v56-work/big-boy-stats-benchmark-list-2026-12-18.md
