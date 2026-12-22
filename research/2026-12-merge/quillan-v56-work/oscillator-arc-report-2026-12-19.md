# Oscillator #7 (pre-merge per JD correction) + ARC library #6 — 2026-12-19

Build-copy only. No training, no push, originals untouched.
JD correction applied: **oscillator is PRE-merge** — phases/bands shape
donor projection/merge itself. Post-merge pull coupling kept as A/B
comparator arm, not the design center.

## Built

- `quillan-build/src/quillan_handwritten_oscillator.py` — five-band
  delta/theta/alpha/beta/gamma, written frequencies (band centers/100
  cycles/token), ternary expert phase table, Lee-Mach-6/E_ICE gain
  budget 0.50 fail-loud, specs ≤200 words.
  - Pre-merge: `donor_band_weights` (theta rotates donor dominance
    across depth, alpha sharpens/suppresses weakest, delta slow trend,
    weights sum 1), `smooth_band_weights` (beta across layers),
    `gamma_selection_modulation` (theta-gated gamma burst on neuron/head
    selection scores), `shape_projected_layer` (band-scaled roles,
    Frobenius norm preserved per role = energy bound, merge alpha
    semantics unchanged), `merge_alpha_schedule` (depth-varying alpha,
    mean preserved, clipped [0,1]).
  - Post-merge comparator: `apply_oscillator_pull` (theta binding,
    theta-modulated gamma bursts, alpha inhibition sharpening, beta
    previous-token maintenance, delta EMA consolidation ephemeral state).
- Integration points wired in `quillan-build/donor_projection_fixed.py`:
  `project_layer(osc_gains=None)` default exact legacy; when set, gamma
  shapes FFN neuron + KV head selection, band shaping after projection.
  `merge_embedding(donor_weights=None)` default legacy pair-mean; when
  set, oscillator donor weights replace flat mean. Specials untouched.
- Post arm wired in `quillan_v5_4_oni.py`: `use_handwritten_oscillator`
  default **False** = exact legacy parity, gain config + budget validation
  in `__post_init__`, layer/seq_len threading, delta state plain attribute
  (not parameter/buffer, state_dict unchanged, no added params).
- `quillan-build/src/quillan_handwritten_arc.py` — program #6: 25 base
  grid programs (geometric, crop, upscale, tile, gravity, symmetry
  completion, hole fill, object bbox) + inferred color-map variants;
  selection by exact train-pair fit only.

## Tests

`tests/test_handwritten_oscillator_arc.py` **9/9 PASS**: specs ≤200w,
deterministic, dense (min pull >0), entropy >2.82, zero-gain identity,
budget fail-loud, theta modulates gamma, beta smooths, flag-off exact
parity, flag-on no added params + state_dict unchanged, pre-merge
weights sum 1, alpha mean preserved, norm preservation, projection hook
parity (osc_gains=None identical) + effect (osc on differs, norm kept).
Regression council circuit 8/8 PASS.

## Evaluator — real Mini CPU (post arm)

1×48 bf16 declared deviation, gate+council on, params 596,237,755.
`oscillator-eval-2026-12-19.json`:

| arm | CE (tiny text) | pull entropy | eff. experts | max pull |
|---|---|---|---|---|
| osc off baseline | 5.5310 | 3.200 | 24.54 | 0.154 |
| osc on default gains | 5.5308 | 3.124 | 22.74 | 0.176 |

Honest read: post-merge oscillator concentrates pull (alpha sharpening
dominates), CE delta −0.0002 = noise on one tiny text. No gain claimed.
Half-gains arm OOM-killed under parallel merge-lane memory pressure,
not retried; warm-delta unmeasured (state reset before second pass).
Held-out CE, generation/looping, training stability unverified.

## ARC library evaluator

ARC-AGI-1 public **training** 400 tasks only (visible set; evaluation
untouched). Train-fit selection, test outputs score only.
`arc-library-eval-2026-12-19.json`: **solved 21/400 (5.25%)**,
false-fit 2, no-fit 377. Solved by colormap 4, largest_object 2,
rot180 2, transpose 2, others 1 each. Honest ceiling of current
25-program library; composition depth-2 and object-relation programs
are the next expansion, not claimed now.

## A/B configs (launched:false, JD exact-hash approval required)

- Pre-merge: `oscillator-premerge-ab-config-2026-12-19.json`
  sha256 `2602eae1864e49bbed2cca444f1bbab907cc0239867851896c0eb6d228935f71`
- Post-merge: `oscillator-postmerge-ab-config-2026-12-19.json`
  sha256 `f27571e53c94ed8ba694bf40824e501afda094b93e685440c022a6ec1202efa9`
- Pre+post: `oscillator-both-ab-config-2026-12-19.json`
  sha256 `add6a0cb4239a705b179a1680fba8d0b8a18eaf15d9807b4f6db5d74b13d42fa`
- ARC: `arc-library-ab-config-2026-12-19.json`
  sha256 `8eeceaaa654b1c3ba86f48370c6d98977829efb6ea9dc0ee1a85f75d55e48a71`

Kill criteria all arms: held-out CE Δ>+0.05 vs 5.5782, anchor Δ>+0.10
vs 5.4497, looping, pull entropy <2.82, max mean pull >0.25, param
count ≠599,064,677, specials changed, gain sum >0.50 budget.

Pre-merge arm depends on corrected merge alpha sweep (3b306326):
oscillator shapes merge at chosen alpha; do not launch merge variant
without JD exact-hash approval of that config.
