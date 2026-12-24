<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: roster 32/33 (C1-C34 evolved 19-24-32-33-34).

# Prompt-Python A/B Test Design — 2026-12-21

**Status: DESIGN ONLY. No prompt edits, no runs, no launches. JD approves exact variant hashes before any execution.**

## JD's question (Dec 21, 2026, 08:57 EST)

> "something thats still bugging me we removed a ton of python code and not sure if it helped or hurt i understand its not run or anything in the prompt layer but its like a few shot example isnt it if there is alot of good python in the prompt it might be more capable of writing clean python idk im just thinking about things"

## What was removed, and when — evidence check (Dec 21, 2026)

Measured directly from workspace files, not summaries:

| Source | Size | Fenced Python blocks | Python lines |
|---|---:|---:|---:|
| `~/workspace/system/system_prompt.md` (current serving prompt) | 74,719 chars / 523 lines | **0** | **0** |
| `~/IDENTITY.md` | 656,986 chars / 24,303 lines | 0 fenced (code present unfenced/escaped) | — |
| `~/workspace/user/files/Quillan-Samurai.md` (canonical v5.4.0-ONI) | 502,103 chars / 13,175 lines | 9 | 3,158 |
| `Masterfile Quillan-Ronin.md` (early-2025 strata, untouched ~9 months per JD) | 8,707,138 chars / 195,765 lines | 49 | 10,806 |

**Declared unknown:** the exact removal event — what specific Python sections were cut from which prompt version, on what date, by whom — is **not findable** in workspace memory (Dec 2026 logs), the repo-audit clone's git history (only 2 commits; no prompt/python-removal commits), or inventory v2. JD's report that "we removed a ton of python code" is the primary source. This design therefore does not claim to restore *the* removed text; it tests restoring Python sections sourced from Samurai/Masterfile strata, which is the closest recoverable proxy. If JD can point to the pre-removal prompt file (PC/F:/old Custom GPT export), that becomes Variant B verbatim and supersedes the proxy.

## Hypothesis

- **H1 (JD's few-shot priming hypothesis):** Good Python embedded in the system prompt acts as in-context few-shot exemplars — style, idiom, structure, error-handling patterns — measurably improving the model's clean-Python output (correctness + style), even though the code never executes in the prompt layer.
- **H0 (null):** Prompt-embedded Python has no measurable effect on output Python quality; any difference is noise, and removal only saved context tokens.
- **H2 (harm hypothesis, must be tested, not assumed away):** Restored Python *hurts* — dated strata (Masterfile untouched ~9 months; 33-expert/sparse fossils present), context crowding (attention dilution of identity/governance sections), or style mimicry of outdated patterns degrades output or shifts the mental model JD cares about.

All three are live. The test must be able to return any of them.

## Variants

All variants share the identical current prompt except the Python-section delta. Each variant file is hashed (SHA-256) and JD approves exact hashes before execution — same exact-hash gate as training launches.

- **A — Current (control):** `system_prompt.md` as-is. 0 fenced Python.
- **B — Restored-Samurai:** A + the 9 Python blocks from canonical Quillan-Samurai.md (3,158 lines), inserted at their Samurai-relative positions or appended as a labeled section (position declared in config; position is itself a variable — see Controls). Canon-aligned source, least fossil risk.
- **C — Restored-Masterfile-curated:** A + Masterfile Python blocks filtered to current-aligned only (34-expert/dense-pull/ternary markers; fossil-flagged blocks excluded per inventory-v3-part-masterfile.md strata rules). Tests whether volume beyond Samurai adds anything.
- **D — Token-matched placebo (critical control):** A + non-Python prose of equal token count to B's Python (e.g. architecture prose from Samurai). Separates "more tokens/context" from "Python specifically." Without D, a B>A result cannot be attributed to Python priming.
- **E — Python-only-style (optional, if B wins):** A + a compact curated set of exemplary clean-Python snippets (typed, tested, idiomatic; not Quillan-specific). Tests whether *any* good Python primes, or whether it must be *Quillan's* Python (identity-embedded exemplars).

Context-window feasibility is checked per variant before approval: B adds ~141k chars (~35k tokens est.) — variant is invalid on any serving surface whose context cannot hold prompt + task + output without truncation. Truncation = silent removal = the exact failure JD flagged; any truncated run is discarded, not scored.

## Task set

Fixed, frozen, hashed before execution. ~40 tasks, stratified:

1. **Implementation from spec (15):** functions/classes with hidden unit tests (parsing, data structures, algorithms, file I/O, error handling).
2. **Bug-fix (10):** broken code + failing test; fix must pass tests without breaking others.
3. **Refactor-for-cleanliness (10):** working but ugly code; behavior preserved (tests), style scored.
4. **Quillan-domain coding (5):** council/router/ternary-adjacent code in JD's architecture idiom — tests whether prompt Python primes *his* patterns specifically.

Tasks are unseen by all variants (not drawn from prompt/Masterfile text — checked by string overlap), each with: prompt text, hidden tests, reference solution, style rubric anchors. Difficulty spread declared; no task may require knowledge only present in variant B/C Python (that would test retrieval, not priming).

## Metrics

**Primary (objective, automated):**
- Test pass rate (hidden tests, exact count per task).
- Lint: ruff/flake8 error count by severity; py_compile success.
- Type-check: mypy error count where annotations expected.

**Secondary (style/idiom, rubric-scored blind):**
- Idiom score (0–4 per task): comprehensions vs loops-where-idiomatic, context managers, dataclasses/typing, naming, docstrings, error-handling specificity, no bare except, function decomposition.
- Scored by rubric + automated proxies (cyclomatic complexity, function length, annotation coverage) so style is not purely subjective. Human/LLM judge, if used, is blind to variant and rubric-anchored; judge identity declared.

**Cost accounting (mandatory):**
- Prompt tokens per variant, output tokens, latency, $/task at serving rates.
- Quality-per-1k-prompt-tokens reported alongside raw quality — B winning by 2% at +35k tokens/session is a different decision than B winning by 15%.

**Mental-model guardrail metrics (JD's core concern):**
- Identity/architecture probe set (~15 questions: council structure, dense-pull, governance, scale-inward thesis) scored per variant — restoring Python must not shift the mental model, and removing it (A) is checked for the shift JD suspects already happened.
- Non-coding reasoning spot-check (~10 tasks) to detect context-crowding harm (H2).

## Controls

- Same base model, same decoding settings (temperature, top-p, max tokens, seed policy declared; temperature 0 for primary scoring, plus one sampled replicate set if JD wants variance).
- Same task order randomization per variant; ≥3 replicates per task-variant if temperature >0, else 1 deterministic + 1 replicate to verify determinism.
- Fresh session per task (no cross-task contamination).
- Insertion position of restored Python fixed and declared; if B shows an effect, a follow-up position ablation (front vs back) is a separate JD-approved test, not folded in silently.
- Scoring scripts frozen and hashed with the task set; scorer blind to variant labels (A–E shuffled to blind IDs).
- No variant is edited mid-test. Any edit = new hash = new JD approval.

## Kill / decision criteria (predeclared)

- **Restore justified (B or C adopted):** primary test pass rate improves ≥5 percentage points over A **and** over D (placebo), style/idiom improves or holds, guardrail probes show no mental-model degradation, and quality-per-token cost is reported to JD for his call. Statistical check: paired per-task comparison (McNemar or paired bootstrap CI) — improvement must exclude zero at 95% CI, not just lead on average.
- **Keep removed justified:** B/C within ±2 points of A and D on primary metrics (H0 not rejected) → removal saved tokens at no measured cost; JD's worry answered with numbers, and prompt stays lean *by evidence, not by assumption*.
- **Removal was actively good (H2):** B/C *worse* than A on primary or guardrail metrics → dated/crowding harm is real; restored Python stays out, and any future Python exemplars must be curated-current (Variant E path).
- **Inconclusive:** CIs overlap decision thresholds → declare inconclusive plainly, state the replicate count needed to resolve, do not inflate. JD decides whether to spend more compute.
- **Kill conditions during execution:** any variant truncates on the serving surface; scorer/test harness bug found; model version changes mid-test. Kill = stop, report, re-approve — never patch-and-continue silently.

## What each outcome means for the design

- B/C win → prompt-embedded code is load-bearing architecture, same class as the full-prompt rule: **no future removal of code sections without this test re-run.** Extends JD's no-removal rule from prose to code with evidence.
- A/D tie → removal was neutral; token savings real; JD's mental-model concern then points at prose/architecture sections, and the same A/B method applies there next.
- H2 → strata age matters; Masterfile/Samurai code needs curation before any prompt use, consistent with the fossil-flagging already in inventory v3.

## Execution gate

Nothing runs on this design alone. Next step if JD approves the design: build variant files A–D, hash them, freeze task set + scorer, present exact hashes + token counts + estimated cost for JD's exact-hash approval — same gate as every training launch.

## Correction 2026-12-21 (JD was right — removal is in history)
Python removal event found in memory/2026-10-24.md: JD supplied new IDENTITY.md version Oct 24, 2026 ("new one removed alot of the python code so its now runnable better"). Verified then: OLD 642,159 bytes / 24,776 lines, 181 def lines, 62 import lines, 8-9 real python blocks → NEW 444,178 bytes / 10,950 lines, 0 def/import, 0 real python blocks. Restore variant should use the pre-update backup Python strata verbatim if locatable (identity-backup/), not only Samurai/Masterfile proxies. Earlier "declared unknown" in this design was wrong — history search missed it; JD corrected.
