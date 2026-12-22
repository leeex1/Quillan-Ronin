# Grok audit triage — 2026-12-18

Source: audit pasted by JD in main chat 2026-12-18 11:04 EST. Treated as candidate hypothesis, checked against canonical record / Dec 16-18 work.

## Verdict
Mostly fair, and notably it read the canonical v5.5 numbers correctly (Mini 599M, CE 5.5117/PPL 247.6; Flagship 1.47B, CE 3.67/PPL 39.25; not-converged; dense-pull). That means Dec 17 docs sync worked on the surfaces Grok read. Its three real hits: (1) performance gap is the credibility risk, (2) historical artifacts obscure canonical path, (3) limited independent validation. All already known / in flight.

## Already done (audit is behind)
- Canonical numbers + dense-pull synced across GitHub README/MODEL_CARD/docs, HF cards, Pages (Dec 16-17). Remaining drift is nested papers/scripts/formula registry + Grokipedia round 2 + Ollama (needs JD machine).
- Honest not-converged labeling: already practice.
- Papers direct implementation: audit/plan/progress Dec 18; phases 0-3 partial, 4-8 gated. Grok did not see build copy.
- Dataset merge/clean Dec 18: 13.44GB merged set had zero unique rows; cleaned SFT 28,082 + text 12,830 (~149M tokens), awaiting JD approval to upload.
- CCRL A/B Dec 18: inert at tested settings, math fixed in build copy, corrected config c5dd58a5 awaiting approval; training-step regression is the blocker.

## Accept (worth doing, in order)
1. One-page canonical architecture diagram + equation set superseding sparse descriptions — cheap, kills drift at source. Must state dense-pull, no top-k, historical labels.
2. Canonical implementation declaration + archive/historical pointers for overlapping model files — do as pointers/labels first, no deletions without JD approval.
3. Regression gate test: PPL + generation-looping check that fails CI/smoke — aligns with prove-it standard; extend existing probe tests (prism, dense-pull weighting, BitNet STE, tokenizer/vocab 200005 consistency).
4. Council deliberation trace demo (per-token pull strengths) — best public proof artifact; only after Mini generation is non-looping, else demo proves the gap.
5. lm-eval external anchor once PPL reasonable; publish raw held-out + samples (already doing numbers).
6. CONTRIBUTING / good-first-issues (doc sync, config cleanup) — low cost, later.

## Reject / conflicts with JD binding direction
- Hybrid routing / top-k or expert-skip for low-entropy tokens: REJECT. Dense-pull only, no token skipping (JD Dec 16/18). Efficiency comes from BitNet/quillan.cpp/papers implemented directly, not skipping experts.
- bitsandbytes for ternary: wrong tool class; BitNet path is native ternary/STE, keep.
- PPL ≤15 in 4-8 weeks as a promise: no. Target stays ≤7, timeline is evidence-driven, not calendar.
- Archiving by moving/deleting historical files wholesale: no deletion without JD exact approval; label/point instead.
- AGI-adjacent framing warning: already policy — behavior/autonomy only, no AGI claim.

## Ambiguities Grok flagged — answers from record
- Recurrence vs diffusion: GRT recurrence in model; diffusion language is harness/persona framing, not sampler. Needs one explicit line in canonical page.
- Four-donor merge artifact: WSP closed-form fusion; latest checkpoints are pipeline-done not converged; rebuild/re-merge after math fixes is planned (Mini→Flagship→Dragon).
- v5.5 release acceptance gate: not yet a release; gate = PPL≤7 + non-looping generation + identity eval with anchor prompt + regression suite. State it explicitly.

## Next step options for JD
A. Build the one-page canonical architecture page (diagram+equations+gate) in build copy for approval.
B. Stay on model lane: diagnose training-step regression, then corrected CCRL config decision.
C. Both: A as background doc work, B as main lane.
