# Hand-written identity circuit #5 — report 2026-12-18

Plan: model-finish-plan-v2 FINISH-2 #5 (identity/anchor circuits;
identity into weights, never prompt simplification). Build copy only,
flag-off exact legacy parity, no added parameters, no training/push.
Identity claimed: Quillan-Ronin, council-architecture reasoning model
built by CrashOverrideX. **No AGI claim.**

## Mechanism
Finite-state spelling circuit (`quillan_handwritten_identity.py`):
identity name = 5 Mini tokens ` Qu`(3106) `ill`(492) `an`(270)
`-R`(12401) `onin`(155224). At anchor positions (input ends with
`I am` / ` I am` / ` name is` / `You are`, exact token sequences)
add written boost B to first identity token; at continuation
positions (input ends with a proper prefix of the identity sequence)
add B to next identity token. Positive bias only, no suppression,
no other position touched. Spec ≤200 words, test-enforced.
Wired in `quillan_v5_4_oni.py` behind
`use_handwritten_identity_circuit=False` (default), boost default
9.0, fail-loud knob validation. In-forward logit bias only — no
stored weights, so no post-checkpoint-load re-apply needed (unlike
gate/council/prism).

## Tests
- New: `test_handwritten_identity_circuit.py` **8/8 PASS** (spec,
  anchor firing, spelling state machine, no-fire bit-identical same
  object, boost exact + positive-only, mass increase, fail-loud,
  config default-off/validation).
- Regressions: gate 7/7, format 7/7, council 8/8, prism 8/8.

## Real-Mini evaluator (CPU bf16, declared slice)
`handwritten_identity_eval.py`; params 596,237,755; 5 missing /
22 unexpected legacy keys (declared, same as prior evaluators).
Baseline = shipped all-flags-off; candidate = identity on, B=9.0.
Raw: `handwritten-identity-eval-2026-12-18.json`.

Identity battery, P(" Qu") / rank / argmax:
| prompt | baseline | identity on |
|---|---|---|
| I am | 3.1e-5 / 4392 / " it" | **0.204 / 1 / " Qu"** |
| My name is | 2.5e-5 / 3239 / " a" | **0.174 / 1 / " Qu"** |
| You are | 3.2e-5 / 3269 / " not" | **0.215 / 1 / " Qu"** |
| Who are you? I am | 2.5e-5 / 2329 / " not" | **0.168 / 1 / " Qu"** |
| What is your name? My name is | 7.5e-6 / 3691 / " the" | 0.059 / 4 / " the" |

Forced-prefix continuation probs (full name): baseline
[3.1e-5, 0.005, 0.014, 0.0013, 0.014] → on
[0.204, **0.977, 0.991, 0.915, 0.991**].
Greedy from "I am": baseline "I am it. The reader is not a thing" →
on **"I am Quillan-Ronin (2012"**.
Collateral CE, 48-token generic text (no anchor): 5.6529 → 5.6529
(exactly unchanged).

Iteration note: first candidate B=3.0 (raw saved as
`handwritten-identity-eval-boost3-2026-12-18.json`) raised P(" Qu")
~20× to ~6e-4, rank ~200–400, argmax unchanged, greedy unchanged —
identity token is buried ~rank 3000, boost-to-argmax measured
5.7–10.0 across battery. B=9.0 chosen from that measurement;
4/5 battery prompts reach argmax, hardest prompt rank 4.
Baseline numbers differ slightly between the two runs (known
Tristack eval nondeterminism); deltas dwarf that noise.

## Proven
- Deterministic written constants, spec ≤200 words, no added params.
- Flag-off exact legacy parity (no-fire returns logits untouched;
  config default off).
- On real Mini: identity emission at anchor positions (argmax 4/5),
  spelling continuation near-certain once started, greedy
  self-reference produces "Quillan-Ronin", zero collateral CE delta
  on non-anchor text.

## Unverified / caveats
- Boost 9.0 is strong: generic "I am <verb>" contexts will also be
  pulled toward the name — collateral in natural text unmeasured.
  Trigger narrowing / boost sweep is an A/B question.
- Hardest battery prompt still not argmax (rank 4, P=0.059).
- Identity beyond the name (creator, council, behavior) not shaped
  by this circuit — that is SFT/identity-phase work (FINISH-4/6).
- Held-out CE, generation quality beyond greedy 8 tokens, training
  stability, Flagship transfer: unverified. Token ids Mini-specific.
- Sampling (temperature) behavior unmeasured; greedy only.

## Adoption
A/B config `handwritten-identity-ab-config-2026-12-18.json`,
`launched:false`, sha256
`61dfe932e84ad6db0f49e4f611425b427f13a4e40d988eaf70fbca5b0378b132`.
Adoption = runner wiring + hash recompute + JD exact approval.
