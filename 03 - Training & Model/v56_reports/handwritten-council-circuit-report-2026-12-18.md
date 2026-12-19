# Hand-written council deliberation circuit (program #3) — report 2026-12-18

JD direction: donors supply pretrained substrate (bypass pretraining
cost), hand-write everything Quillan, fine-tune to target, turn
reasoning on. Build copy only (`~/workspace/quillan-build`), originals
untouched, no training launch, nothing pushed/published.

## What was written
- `src/quillan_handwritten_council.py` — deterministic, no RNG, not
  learned. Spec in docstring, ≤200 words (test-enforced).
- Mechanism fits actual code: `PersonaPullGate` computes
  `pull = softmax(gate(x)/tau + log(prior))`, all 34 every token.
  Two written halves:
  1. **Depth-scheduled cluster priors** into the existing `prior`
     buffer: roster clusters cognitive (C1–C8), communication
     (C9–C16), meta (C17–C24), systems (C25–C34) get Gaussian wave
     factors over depth d=L/(N−1), centers 0, 1/3, 2/3, 1, width
     0.35, amplitude 0.5. Early layers lean cognitive (parse),
     middle communication/meta (deliberate), deep systems
     (verify/decide). Persona confidences from roster table in the
     module (test asserts match with CANONICAL_ROSTER), renormalized,
     max/min prior ratio <2 every layer — prior alone silences nobody.
  2. **Anti-collapse floor** in `PersonaPullGate.forward`:
     `pull' = (1−eps)·pull + eps/34`, eps=0.10. Hard guarantee:
     every expert ≥0.00294 pull every token; entropy rises by
     concavity; max share capped down. Gradient flows to all logits.
- Config: `use_handwritten_council_circuit=False` (default exact
  legacy parity), `handwritten_council_amplitude=0.5`,
  `handwritten_council_floor=0.10`, validated fail-loud. Prior half
  applied at block construction when on; checkpoint-loaded models
  re-apply via `apply_handwritten_council_circuit(model.h)`
  (idempotent — built from roster table, never compounds) + cfg flag
  for the floor half.
- No added parameters (prior is an existing buffer, eps a constant).
  Dense-pull preserved: no top-k, no token skipping, no expert
  suppressed to zero — floor is the opposite.

## Tests (all run, exact counts)
- `tests/test_handwritten_council_circuit.py`: **8/8 PASS** — spec
  ≤200 words; roster table matches canon; deterministic/idempotent,
  prior bounds + ratio <2, amplitude-0 = legacy roster prior; wave
  ordering (cognitive early, systems deep); floor guarantee +
  entropy increase + max-share reduction on sharp random pulls,
  eps=0 identity; flag-off exact parity (prior + block output
  bit-identical); flag-on writes program, param count unchanged,
  floor live in forward, 34-wide pull; apply-to-loaded idempotent +
  fail-loud knobs/config.
- Regressions: gate **7/7**, format **7/7**, system-prompt lock
  **5/5**.

## Evaluator on REAL Mini checkpoint
Script `handwritten_council_eval.py`, raw JSON
`handwritten-council-eval-2026-12-18.json`. CPU, batch 1×seq 48
fixed text (declared small-batch deviation, same text as gate eval),
eval mode, no optimizer step. Params 596,237,755; 5 missing /
22 unexpected legacy keys declared (same class as gate eval).
Shipped prior verified within 0.0019 of roster confidences.
Baseline = hand-written moe_gate ON, council off. Candidate =
gate ON + council circuit.

| metric | gate-on baseline | + council circuit |
|---|---|---|
| CE (this 48-token text only) | 5.5242 | 5.5272 |
| pull entropy mean | 3.1354 | **3.2005** |
| pull entropy min layer | 2.0566 | **2.3908** |
| effective experts exp(H) | 23.00 | **24.54** |
| max pull share (mean) | 0.1674 | **0.1542** |
| max mean pull | 0.0658 | 0.0609 |
| pull min | 0.00049 | **0.00353** |
| frac pull below floor 0.00294 | 0.89% | **0.0%** |
| cluster shares pooled (cog/comm/meta/sys) | .203/.287/.241/.269 | .197/.290/.253/.260 |
| cluster shares layer 0 | .076/.645/.173/.106 | .085/.564/.196/.156 |
| cluster shares layer 23 | .195/.148/.180/.477 | .163/.131/.177/.529 |

Honest read: floor half does exactly its job (min pull 7× up, zero
below-floor, entropy/effective experts up, worst layer entropy
2.06→2.39). Prior-wave half is modest against shipped gate logits —
layer 0 stays communication-dominated (0.56) despite cognitive prior
lean, because learned gate logits outweigh a ≤1.5× prior factor.
That is a measurement, not a failure: prior shapes, gate decides.
CE +0.003 on one tiny text is noise-class, not a quality claim
either direction.

## Proven vs unverified
PROVEN: deterministic/idempotent written program; flag-off parity
exact; no added params; floor guarantee holds on real Mini (0%
below floor vs 0.89% baseline); pull entropy/effective experts up,
max share down, dense anti-collapse strengthened; wave ordering in
priors as specified.
UNVERIFIED: held-out CE/PPL, generation quality/looping, training
stability with circuit on, whether amplitude 0.5 / eps 0.10 are
optimal (unswept, iteration 1), Flagship transfer, any reasoning
improvement claim. Adoption requires A/B + JD exact approval.

## Adoption A/B (prepared, NOT launched)
`handwritten-council-ab-config-2026-12-18.json`, launched:false,
sha256 `c1203cb84fb3b458c36dd54ed1df81ba8e178c3db427b683a7818043b81c6ebe`.
Arms: gate-on base ± council circuit, on candidate-A CE-only config
(ABC verdict pending). Runner wiring for council keys still needed;
hash recompute after wiring; JD approves exact hash before launch.
Kill: base criteria + entropy drop >0.05 or max mean pull >25%.
