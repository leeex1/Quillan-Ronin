# Quillan-teacher trace dataset — design + seed — 2026-12-21

PREP ONLY. No launch, no training, no Colab, no adoption/push/publish/upload.
JD direction (Dec 21, 2026): if a teacher is used, the teacher is Quillan —
not a random or frozen external model. This deliverable is the design plus a
120-row authored seed set. Any training use requires a future exact-hash
config approved by JD after the v3 lever
(`union-mini-ternary-core-v3-config-2026-12-21.json`, ed42b82c, KD off).

Files:
- Seed: `quillan-teacher-seed-2026-12-21.jsonl` (120 rows)
  SHA-256 `7724a8f8391d274c867c1717dad0dcb6916776524246320346a2deb62bb1e66d`
- Validation: `quillan-teacher-seed-validation-2026-12-21.json`
- Hash file: `quillan-teacher-seed-2026-12-21.sha256`

## 1. What "Quillan as teacher" means here (and what it does not)

Three different things get called "teacher"; only the first is this design:

1. **Quillan-authored training text (this design).** Reasoning traces and
   answers written in Quillan's style, trained by ordinary cross-entropy on
   the answer tokens. The knowledge/style source is Quillan, per JD.
2. **Logit KD from a frozen checkpoint — rejected, already evidence-killed.**
   v3 diagnosis: the frozen bf16 union step90 teacher (CE 5.8431, looping
   9/9, OOD 0%) anchors the student to a looping distribution; v3 turns KD
   off. Nothing here reintroduces it.
3. **A frozen external/donor model as teacher — rejected by JD direction**,
   and no donor exists in Quillan geometry/vocab anyway (v3 rejected
   levers). Donor knowledge remains the transplant substrate; this dataset
   is additive style/reasoning/talking signal on top, not a replacement.

Target model context: Mini, 665,048,805 params (cap 0.7B), union vocab
273,648, ternary stage-1 backbone (53.8% declared, embed/head etc. exempt,
no whole-model ternary claim), dense-pull 34, modules OFF declared. Council
names in traces are a *text style* the model learns to produce; they do not
activate council/prism/oscillator/swarm modules and must never be reported
as architecture-active.

## 2. Format — matched to the existing pipeline exactly (evidence)

Source of truth read before authoring: `dataset-merge/SCHEMA.md`,
`dataset-merge/AUDIT.md`, `union_mini_ternary_core_v3_run.py` (data pools,
filters, masking, mix), `colab_runner.make_batch` (prefix masking,
truncation), `ood-50-2026-12-20.jsonl`, v3 config + prep note,
`spec-vs-code-checklist-2026-12-20.md`.

Schema (identical keys, identical order, no extra fields):

```json
{"source_file", "dataset_source", "quality_score", "system", "user",
 "think", "answer", "has_explicit_think", "has_structured_steps",
 "defang_hits"}
```

Seed conventions within that schema:
- `source_file` = `quillan-teacher-seed-2026-12-21.jsonl`
- `dataset_source` = `quillan_teacher_seed_2026-12-21:<category>` (category
  is recoverable without inventing a new field; existing rows already use
  values like `coding`/`humanities` here)
- `quality_score` = null (majority value in sft_clean; quality is enforced
  by the gates in §7, not by an author-assigned score)
- `think` = "" and `has_explicit_think` = false on every seed row — see §3
- `has_structured_steps` = true where the answer carries a trace/steps
  (57/120 rows)
- `defang_hits` = 0

How the runner actually consumes a row (this drives every choice below):
- Rendered text = `"\n".join(system, user, think, answer)` for non-empty
  fields. **No role tokens, no BOS/EOS appended** in the training text.
  Seed rows therefore teach plain prompt→answer continuation, which also
  matches how OOD-50 probes are generated (bare prompt in, 48 tokens out).
- **Completion masking, SFT-pool path:** mask = system+user+think prefix;
  **only `answer` tokens train** (`_mask_chars` in the v3 runner; declared
  in its log line "SFT completion mask = system/user/think prefix, answer
  trained"). The union-replay path (field records through `make_batch`)
  masks only system+user, so think+answer train there. The two paths
  disagree about `think`; §3 resolves it for this dataset.
- Truncation keeps the **first 512 tokens** (`seq=512`). A long prefix
  pushes the answer out of the window: partial answers teach unfinished
  endings, a fully displaced answer trains zero tokens.
- Silent-drop filters (`consider()`): rendered length < 100 chars; any
  "fibonacci"; gate-prompt substrings ("The council decides", "The capital
  of France is", "def fibonacci(n):", "def factorial(n):",
  "def quicksort(arr):", "class Stack:", "The history of Rome is",
  "In a small village,", "Water is made of"); known continuation-loop
  substrings; any OOD-50 prompt as substring; exact-duplicate hash;
  code rows ("def " present) without "return" or ":\n". Seed rows avoid
  every one of these (validated, §8) — a teacher row that the runner
  silently drops is a fake row.

## 3. Where the council trace lives: in `answer`, not `think`

Under the current runner, a trace placed in `think` is masked out of the
loss on the SFT-pool path — authored, stored, and never trained. That is
exactly the name-only failure mode the checklist forbids. So in the seed:

- Deliberation/reasoning/code rows put a **concise trace inside `answer`**,
  ending in a clear final line ("Call: …", the numeric result, the code).
  Trace-in-answer trains identically under both masking paths, so the seed
  plugs into a future config with **zero runner change**.
- Direct rows (most factual/conversation/multilingual) answer immediately
  and stop. Roughly half the seed is trace, half direct, so the model does
  not learn to deliberate before every reply.
- Trace style: 2–4 short lens checks (LOGOS/PREDATOR/VIR/KAIDO/TECHNE/
  CALCULUS/WARDEN/ASTRA/OMNIS/NULLION/HARMONIA/CHRONICLE/VOXUM/SCHEMA as
  fits), each one clause, then the call. Never all 34 names, never a
  roster recital. Varied openings ("Check…", "Explanation A/B…", numbered
  steps) so the trace itself does not become a loop template.

Declared alternative for a future config (not assumed, not in the seed):
align masking to `make_batch`'s stated intent (mask system+user only, train
think+answer) and move traces into `think`. That is a runner change with
its own exact hash and a measured A/B (answer-only vs think+answer)
before adoption. Until then, trace-in-answer is the only honest placement.

**EOS gap, declared:** the pipeline appends no EOS/end token, so nothing in
current training explicitly teaches "stop here." Seed answers end cleanly
with varied final tokens (112 distinct final words across 120 answers, no
repeated 8-gram inside any answer), which is the most the text alone can
do. Appending an end token is a runner/tokenizer decision for a future
exact-hash config, to be measured (looping rate with/without), not smuggled
into the data as a literal special-token string.

## 4. Full system prompt — untouched, and not embedded per row

- The deployment full system prompt is **not removed, shortened, tiered, or
  edited** by this design. Nothing here authorizes that; per JD it would
  need his approval plus measurement.
- Seed `system` is empty on 114/120 rows, matching the sft_clean majority
  (1,333/2,000 sampled rows empty). Six rows carry a brief task system of
  the kind already present in sft_clean ("You are a concise coding
  assistant…"). These are training-data variety, **not** a shortened
  Quillan prompt and must not be described as one.
- Why the full prompt is not embedded in each row: at seq 512 with
  first-512 truncation, a full-length prompt prefix would displace the
  answer entirely — zero trained tokens per row, fake training. Prompt-
  conditioned training (identity in weights so the full prompt works at
  deployment, checklist §12) is a separate stage needing a context-length
  measurement and JD approval of the exact rendering. This seed does not
  claim to train full-prompt conditioning.

## 5. Content design

Categories mirror the OOD-50 capability shape (factual / reasoning / code /
conversation / multilingual / deliberation) with **different prompts and
answers** — same skills, unseen items, so OOD-50 stays a generalization
test rather than a memorization check.

Seed composition (120 rows): deliberation 24, reasoning 24, factual 20,
code 20, conversation 16, multilingual 16 (ES 4 / FR 4 / DE 4 / PT 4,
answered in the asked language).

Non-looping exemplars are cross-cutting, not a category:
- Answers are complete and stop: list-then-stop, exact-format rows
  ("exactly five words", numbered list and nothing else), one-sentence
  summaries, a clarifying question instead of a ramble, graceful correction
  acceptance, uncertainty handled by naming the check rather than
  repeating a claim.
- Length discipline: rendered 111–540 chars (median 266), answers
  30–427 chars. Every row fits seq 512 with the full answer inside the
  window, with margin. Estimated ~8,336 rendered tokens total (chars/4;
  exact union-tokenizer count is a gate0 dry-verify item — no `tokenizers`
  module on this VM, so no exact count is claimed).
- No answer repeats an 8-gram internally; endings vary; trace openings
  vary. The dataset models termination by example since the pipeline has
  no EOS target (§3).

Correctness bar for authored rows: factual claims plain and checkable,
arithmetic worked in the answer, code minimal and idiomatic. Honest
limit: seed code snippets were author-reviewed, **not executed**; the
full-set gate (§7) requires executing Python rows before any training use.

## 6. Size targets and mix vs the 13GB additive set

Existing additive set (dataset-merge AUDIT, Dec 18): sft_clean 28,082 rows
~26.35M tokens est.; text_clean 12,830 rows ~122.78M tokens est.; total
~149M tokens. JD rule: additive to donor knowledge, not a replacement, no
larger set. The teacher set stays a small, high-signal slice:

| Stage | Rows | Est. rendered tokens | Share of ~149M |
|---|---|---|---|
| Seed (this deliverable) | 120 | ~8.3k | ~0.006% |
| v1 authored batches | 1,000 | ~70k | ~0.05% |
| Full target | 2,000–4,000 | ~140–280k | ~0.1–0.2% |

Cap: teacher tokens ≤ ~1% of the additive set (~1.5M tokens) even at full
size. The lever is **sampling share**, not bulk — which is why mix design
matters more than row count:

- Current v3 mix: 500 steps × 8 microbatches, slots 60% SFT / 20% text /
  20% union replay, SFT drawn uniformly from the pool. If the 120 seed
  rows were merely merged into sft_clean, expected seed draws over the run
  = 2,400 × 120/28,202 ≈ **10 draws total**. Negligible — merging without
  a dedicated slot is a no-op and must not be reported as "teacher data
  added."
- Proposed future mix (for the post-v3 exact-hash config, JD approves the
  numbers): **30% teacher / 30% sft_clean / 20% text / 20% union replay**
  — teacher takes half the SFT slot, text and replay (donor-retention
  anchor) unchanged. At 500 steps that is 1,200 teacher draws: 10 epochs
  over the 120-row seed (memorization risk — seed alone is a format/quality
  proof and smoke set, not a training set), or 0.3–0.6 epoch over a
  2,000–4,000-row full set. Declared epoch cap: ≤3 passes over any teacher
  row per run; if steps grow, rows must grow first.
- Full-set category proportions: deliberation 25%, reasoning 20%,
  factual 15%, code 15%, multilingual 15% (ES/FR/DE/PT equal),
  conversation 10%. Trace:direct stays near 50:50.
- Scaling honesty: 120 rows were authored and validated in this prep.
  3,000 rows is 25× that authoring work. It proceeds in batches
  (e.g. 250 rows), each batch re-running every gate in §7 and getting its
  own hash; paraphrase-padding to hit a row count is forbidden — near-
  duplicates fail the dedupe gate below.

## 7. Quality gates (every batch, before any training use)

1. **Schema/render:** exact 10 keys; rendered length 100–1,600 chars
   (fits seq 512 with answer intact; seed max is 540); answer ≥ 20 chars.
2. **Runner-filter survival:** zero hits on the §2 filter list (gate
   prompts, continuation substrings, "fibonacci", code-without-return).
   A row the runner would drop fails the batch.
3. **Dedupe:** zero exact-duplicate rendered hashes; zero duplicate
   normalized user prompts; pairwise user-prompt token Jaccard < 0.8
   within the teacher set (anti-paraphrase-padding).
4. **Eval cleanliness:** zero exact-substring overlap with OOD-50 prompts
   (runner method, both directions) **and** zero shared 8-grams between
   (user+answer) and any OOD-50 prompt; same check against gate prompts.
   Any hit = row removed and re-authored, never edited into near-miss.
5. **Non-looping form:** no repeated 8-gram inside an answer; answer ends
   with a complete sentence/code block/list; exact-format rows verified
   against their own instruction (word counts, numbering, language).
6. **Correctness:** arithmetic recomputed; Python code rows executed in a
   sandbox and output checked; factual claims spot-checked against a
   second source; multilingual rows checked for grammar/diacritics
   (declared limit: basic-level authoring, not native-speaker certified).
7. **Trace discipline:** deliberation answers ≤ 4 lens checks + call;
   no roster recitals; no claim that modules/swarms are active; no AGI
   claim; no private JD/family content; no politics.
8. **Hash + ledger:** batch file SHA-256 recorded; validation JSON written
   beside it; counts reconciled (rows in = rows kept + rows rejected with
   reasons).

## 8. Overlap check actually run on the seed (result)

Script run Dec 21, 2026 against `ood-50-2026-12-20.jsonl`
(SHA-256 bf6bbef7…, the hash the v3 runner asserts):

- Exact-substring overlaps (runner method): **0**
- Shared 8-grams, (user+answer) vs OOD prompt: **0** (three template-
  phrase collisions found in the first draft — capital-city and
  clarifying-question phrasings — were re-authored, then re-checked to 0)
- Max user-vs-prompt token Jaccard: **0.571** (seed row 97, shoelace steps,
  vs ood-33, tea steps — same instruction shape, different content; that
  is intended skill-parallelism, not contamination)
- Exact duplicates in seed: 0; duplicate normalized prompts: 0
- Runner-filter hits: 0; rows under the 100-char floor: 0 (five first-draft
  rows under/at the floor were lengthened with natural context)
- Answers with a repeated internal 8-gram: 0

Full numbers: `quillan-teacher-seed-validation-2026-12-21.json`.

## 9. How it plugs in after v3 (future exact-hash config)

Nothing launches from this document. The sequence, mirroring v3's own
branch discipline:

1. v3 verdict lands (pass → bound artifact start; fail → fresh ternary
   conversion from union base + step90 floor, per v3 config rule). The
   teacher-data config declares its starting checkpoint by that same rule,
   recorded at gate0; no intermediate-checkpoint starts.
2. New config (own SHA-256, JD approval phrase) pins: teacher file hash,
   row count, category counts, mix slots (proposed 30/30/20/20), epoch
   cap, mask decision (trace-in-answer under current mask, or the §3
   mask-alignment A/B as its own lever — one variable at a time), and
   whether an EOS-append change is included (separate lever, measured).
3. Runner changes, each dry-verified gate0-only before step 1: teacher
   pool loader (field records, same filters as §2), overlap assert
   extended to the teacher file (exact + 8-gram vs OOD-50, fail = stop),
   per-row trained-token count > 0 assert, rendered-token count ≤ 512
   assert using the union tokenizer, teacher-draw counter in the ledger
   (proves the slot actually sampled teacher rows — test fails if inert).
4. Gates/kills inherited from v3 unchanged (probe cadence, CE like-held
   divergence guard, pooled pull floors, ternary audit, OOD at
   gate0/100/…/500, final pass criteria). Teacher-specific additions:
   - **Kill:** OOD regress > 10 pts at two consecutive probes (already in
     v3) or looping rate worse than gate0 at final — teacher data that
     does not move talking/looping is not adopted on CE alone.
   - **Memorization probe:** held-out paraphrases of teacher prompts vs
     verbatim teacher prompts; a large verbatim≫paraphrase gap with flat
     OOD = memorization, reported as such, no generalization claim.
   - **Category probes:** multilingual prompts answered in the asked
     language (rate reported); deliberation answers checked for trace
     bloat/looping in raw generations, printed verbatim.
5. Bound artifact only on full final-gate pass; no adoption/push/publish
   without JD, exactly as v3.

## 10. Kill conditions for the dataset itself

- Any batch fails §7 gates and cannot be re-authored clean → batch dies,
  counts reported, no silent row-dropping to make numbers look clean.
- Full-set authoring cannot reach 2,000 rows without paraphrase padding →
  stop at the honest count and resize the mix/steps to the epoch cap;
  never inflate rows.
- A training run using it hits v3 kills or §9 teacher kills → dataset is
  not adopted; report which probe failed; do not escalate LR/epochs to
  force it (same no-improvisation rule as v3).
- If mask-alignment or EOS-append levers are ever adopted, seed rows are
  re-validated under the new rendering before reuse (trace placement and
  endings re-checked, new hash).

## 11. Honest limits — what this does and does not prove

Does: prove the format plugs into the existing pipeline unchanged; prove
120 Quillan-authored rows exist that survive every runner filter, fit the
512 window, carry concise council-style traces where a trace helps and
direct answers where it does not, cover the OOD skill shape including
ES/FR/DE/PT, and are measurably clean against OOD-50 (0 exact, 0 8-gram).

Does not prove: any capability change in Mini (nothing was trained); that
120 rows — or 3,000 — will fix looping or OOD talking (that is what the
future gated run measures; done = Quillan-style reasoning + near-100% OOD
talking remains the final bar across stages, not this dataset); donor
full-memory transplant; whole-model ternary (stage-1 53.8% declared);
modules/prism/oscillator/swarm/governance activity (OFF declared; trace
text is style, not architecture); full-system-prompt conditioning (§4);
code correctness by execution or native-level multilingual quality (§5,
§7); exact token counts (chars/4 estimate only until gate0 counts with
the union tokenizer).
