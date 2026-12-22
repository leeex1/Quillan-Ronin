# Quillan Mini + Flagship Finish Plan — Full
JD direction 2026-12-18. Donors = pretrained substrate bypass (4→2→1 knowledge transfer, Quillan architecture only). Hand-write Quillan behavior. Fine-tune, reasoning on. Mini first, Flagship second, Dragon after. No added parameters. Dense-pull all 34 experts every token. 2M context target. Full system prompt. No fake/sidecar. Benchmarks parked until models done; never train on test sets.

## Current measured state (2026-12-18)
- Mini 0.6B (599,064,677 canonical / 596,237,755 live unique), hidden 896, 24 layers, FFN 4864, vocab 200,005, 34 experts rank 4. Held-out CE 5.5117 / PPL 247.6. Generation loops. Answer letter-collapse: predicts " A" 130/130 MMLU-val prompts, letter mass 3.2%.
- Flagship 1.47B, CE 3.66983 / PPL 39.2453. Target 3B when compute allows.
- Target both: PPL ≤7, non-looping generation, identity anchor holds, pull entropy healthy (effective experts ~23, max pull share <25%).
- Known defects: moe_gate shipped exactly 0.0 all 24 layers (experts dead, zero gradient); answer-only loader bug (51.8% chars, no prompt conditioning) fixed build-copy; fresh AdamW no warmup; aux gradient 12–20% CE partly conflicting; eval CE included aux (re-baseline required); train/eval expert-output mismatch flagged.
- Done hand-written: #1 moe_gate (expert grad 0→7.28, gate mean 0.041, entropy 3.132→3.135, CE 5.6527→5.5308 single text), #2 format circuit (letter mass 3.2%→61.3%, argmax-letter 0%→96%).
- Data ready: cleaned SFT 28,082 rows ~26.4M tokens; text 12,830 rows ~122.8M tokens; cleaned v2 reasoning 25,393 rows sha 6f11e83c. HF upload pending JD approval (not required for training).
- ABC diagnostic approved/launched: A CE-only LR2e-6, B full-aux LR2e-7, C gate-open CE-only; 20 steps, probe/5, kill >+0.10 CE regression / looping / non-finite.

## Phase 0 — Baseline lock (before any adoption)
1. Re-baseline pure CE (no aux) held-out + anchor + generation sample on fixed loader, gate off/on, format off/on: 4 cells, same prompts/order/seed.
2. Freeze baseline JSON + checkpoint hash. Every later claim compares to this.
Gate: numbers reproduce within noise on rerun. Fail = fix eval before anything else.

## Phase 1 — Hand-written program stack (build copy, flag-off exact parity, ≤200-word spec, evaluator, kill condition each)
Order: 3 council deliberation (building), 4 prism 9-vector, 5 recurrence/depth reasoning-on, 6 E_ICE/CCRL anti-collapse, 7 identity/anchor circuits, 8 ternary/BitNet behavior verification, 9 context/recurrence long-context behavior (2M target architecture check), 10 governance-at-system-level demo circuit.
Per program: written weights in code, no RNG/learned, no added params, dense anti-collapse (no expert zeroed), unit tests + regression suites (gate/format/lock), real-checkpoint evaluator, A/B config launched:false + hash.
Adoption rule: evaluator pass + A/B delta in right direction + JD approval (or pre-approved thresholds if JD grants autonomy scope).
Kill: entropy drop >0.05, max pull >25%, CE regression >+0.05 on evaluator set, parity break.

## Phase 2 — Training-path verdict (ABC)
- A wins → aux was poison; train CE-only, aux scale 0.
- B wins → LR sensitivity; train low-LR full-aux.
- C wins → gate-open required; adopt handwritten gate in training.
- All kill → training step itself broken; halt fine-tune lane, diagnose optimizer/data/mismatch before any new launch. No config improvisation.
Deliverable: abc report with probe tables, verdict, next exact config + hash for JD approval.

## Phase 3 — Mini fine-tune to convergence
1. Short run (100–200 steps) winning config, cleaned v2 SFT, reasoning traces, warmup, probe/5, checkpoint/20, kill criteria armed. Success = CE trending down across probes, no looping.
2. Medium run (1 epoch SFT ~26M tokens) if short run passes. LR schedule + cosine decay, grad clip verified, aux per ABC verdict.
3. Text-corpus phase if CE plateaus above target: cleaned text 122.8M tokens, lower LR.
4. Identity phase: system-prompt-conditioned SFT so identity lives in weights, prompt stays full at deployment.
Checkpoints local only, no push. Every run exact-config hash approved before launch (autonomy scope may pre-approve ranges).
Gate per run: held-out CE improves, anchor holds, generation non-looping on fixed prompt set, pull entropy ≥3.0.
Target exit: PPL ≤7 held-out, generation coherent multi-paragraph, letter-collapse gone without format circuit crutch (circuit may stay if measured better).

## Phase 4 — Mini verification
- Held-out CE/PPL final, generation battery (identity, reasoning, refusal/governance, long-context needle at max feasible length).
- Smoke slices only: MMLU validation, ARC public training — labeled slices, never scores.
- Council behavior: pull entropy/utilization per layer, expert specialization check.
- Regression: all program evaluators rerun on final checkpoint.
Fail any = back to Phase 1/3 targeted fix, not blanket retrain.

## Phase 5 — Flagship repeat
Same stack transferred (programs re-evaluated on Flagship checkpoint, depth-ramp rescaled), ABC-lite diagnostic (winning Mini config first), fine-tune to PPL ≤7, verification identical. 3B scale-up only when compute available + JD call.

## Phase 6 — Dragon
Prompt/context fix (tiered Modelfiles prepared), same program stack, fine-tune, verify. Starts only after Flagship gate passes.

## Phase 7 — Benchmarks (parked until Phase 4/5 gates pass)
Track B native Mini/Flagship/Dragon + Track A rented+harness, legit protocols, raw logs per cell, Big Boy ~75 suite retest, inflated cells corrected (HLE first). GPQA/HLE gated access JD steps. Nothing submitted without JD exact approval on final numbers.

## Papers lane (parallel, does not block model finish)
Phases 5–8 direct implementation one-by-one, no added params/hooks/sidecars; exclusive picks (75 vs 104 etc.) JD decision; GPU A/B exact approval. Programs from papers enter Phase 1 queue only with evaluator + kill condition.

## Autonomy scope requested
Run without JD per-step: build/evaluate hand-written programs; launch fine-tune runs inside JD-approved config hashes/ranges; kill runs hitting kill criteria; adopt programs passing pre-set thresholds; report at phase gates with numbers.
Never without exact approval: push/publish/upload/spend; architecture constraint changes; originals touched; test-set training; config outside approved hash/range; public claims/scores.

## Risks / failure branches
- Training regresses all configs → optimizer/data/mismatch diagnosis lane, hand-written stack continues (does not depend on training).
- PPL plateaus >7 → data scale/quality, LR schedule, donor substrate quality audit, program stack gaps — in that order, measured each.
- Identity drift → identity phase data + anchor circuit, never prompt simplification.
- Compute limits → Colab L4/T4 scheduling, checkpoint resume, smaller micro-batch; no silent config changes.
