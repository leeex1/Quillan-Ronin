# Hand-written moe_gate program — report 2026-12-18

JD direction: hand-written weights (WSP proper), not donor merge. Build copy
only (`~/workspace/quillan-build`), originals untouched, no training launch,
no GPU, nothing pushed/uploaded/published.

## What was written
- `src/quillan_handwritten_gate.py` — the program. Deterministic, no RNG,
  not learned. Per layer L of N: target gate g_L = 0.05*(0.5+0.5*L/(N-1))
  (0.025 first layer → 0.05 deepest), bias atanh(g_L), ternary Walsh-row
  direction w_j = 0.5*b_L*s_j/sqrt(H), s_j = ±1 by popcount parity of
  (j & (L+1)). Spec in module docstring, ≤200 words (test-enforced).
- Config in `src/quillan_v5_4_oni.py`: `use_handwritten_moe_gate=False`
  (default = exact legacy parity), `handwritten_moe_gate_target=0.05`,
  `handwritten_moe_gate_modulation=0.5`, validated fail-loud. Applied at
  block construction when on; checkpoint-loaded models re-apply via
  `apply_handwritten_moe_gate(model.h)` (load_state_dict overwrites).
- No added parameters: overwrites existing moe_gate [1,H]+[1] in place.
- Anti-collapse: gate is scalar over the whole council sum; it cannot
  select/suppress a single expert. Pull distribution untouched; all 34
  experts every token (pull_min > 0 measured).
- Scaling: target 0.05 = legacy eval constant. `moe_routed_scaling_factor`
  (0.05) exists in config but is NOT applied in forward (grep-verified), so
  the gate is the single council scaling — no double-count. If routed
  scaling is ever wired in, target must be divided by it.

## Tests (all run, exact counts)
- `tests/test_handwritten_moe_gate.py`: **7/7 PASS** — spec ≤200 words;
  deterministic/ternary/depth-ramp/sign-balance; gate distribution on
  RMSNorm-like input (mean on target, <5% non-positive, max <0.2);
  flag-off exact parity; flag-on writes program, param count unchanged;
  zero-gate expert grad exactly 0 vs program-on expert+gate grad >0,
  dense pull min >0; apply-to-loaded + fail-loud knobs.
- Regressions: `test_direct_phase4_structure.py` **7/7 PASS**,
  `test_system_prompt_lock.py` **5/5 pass**.

## Evaluator on REAL Mini checkpoint
Script `handwritten_gate_eval.py`, raw JSON
`handwritten-gate-eval-2026-12-18.json`. CPU, batch 1×seq 48 fixed text
(declared small-batch deviation), eval mode, no optimizer step.
Load: build-copy model, checkpoint `mini_ckpt/model.safetensors`,
params 596,237,755 (live-unique canonical), 5 missing keys
(lm_head tied after load + recurrence iter/gate), 22 unexpected legacy
keys — declared, same class as diagnosis loading.
Shipped gate verified: max|w| = 0.0, max|b| = 0.0, all 24 layers.

| metric | off (shipped zero) | on (program) |
|---|---|---|
| CE (this 48-token text only) | 5.6527 | 5.5308 |
| expert grad norm | **0.0** | **7.2801** |
| gate grad norm | 54.77 | 43.07 |
| pull entropy mean | 3.1320 | 3.1354 |
| effective experts exp(H) | 22.92 | 23.00 |
| max pull share (mean) | 0.1684 | 0.1674 |
| pull min | 0.00062 | 0.00049 |
| gate mean / min / max | 0 / 0 / 0 | 0.0410 / -0.0086 / 0.1311 |
| gate frac ≤ 0 | 1.0 | 0.0087 |

## Proven vs unverified
PROVEN: program deterministic/ternary/readable; flag-off parity exact;
no added params; on real Mini the council now contributes (gate mean
0.041) and experts receive gradient (0 → 7.28) where they received
exactly none; pull entropy/effective experts/max share essentially
unchanged (anti-collapse preserved); gate rarely sign-flips (0.87%).
UNVERIFIED: CE delta is one 48-token text — NOT a held-out quality
claim and NOT PPL evidence. Generation quality, held-out CE/PPL,
training stability with gate on, and Flagship transfer all remain
unmeasured. Adoption requires the A/B below + JD exact approval.

## Adoption A/B (prepared, NOT launched)
`handwritten-gate-ab-config-2026-12-18.json`, launched:false,
sha256 `4ed1012d9ce332b416311f7c769f2d8973e3000d15f6640ccfd563834c524093`.
Arms: candidate-A CE-only base ± program. Runner wiring for the new
keys (apply post-load) still needed; hash must be recomputed after
wiring and JD must approve the exact hash before any launch.
