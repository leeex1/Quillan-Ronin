# Falcon Fix + Modular 4-Donor Training-Bind Prep — 2026-12-19

No training launch, no push, no adoption. Prep only.
Config `modular-4donor-training-bind-config-2026-12-19.json`
sha256 `7501b6045e332a019f26e239ce5fc6eb71367a0338c681601b4fa8812f2d4a99`,
`launched:false`. JD exact-hash approval required before any launch.

## JD correction (saved to memory Dec 19 6:54 PM EST)
Four donors combine into a single modular Quillan starting point; donor
geometries are mismatched and the job is to make geometry match Quillan
geometry. Donor knowledge is transplanted into Quillan geometry
internally, NOT taking donor base/shape. Llama-geometry adoption is
proof pattern only, not final shape.

Proof pattern retained: exact-shape Llama body + identity-at-init
council graft + bounded prism/gate gains measured held CE 3.8842 slice,
non-looping — geometry was the blocker. Final shape: Quillan Mini
24L/896/4864, vocab 200005, tied head, dense-pull 34.

## Falcon root cause (measured)
Falcon3-1B is untied: embed median row norm 2.2977, lm_head median
3.5549, embed↔head row cosine mean **0.0053** (orthogonal). The
donor-geometry run averaged embed+lm_head into the tied Quillan head,
corrupting both input embedding and output head — CE 9.3014 looping
commas. Exact token overlap is only 77,988/200,000 (39%); 122,012 rows
need subword fill. Averaging orthogonal knowledge is the bug, in any
geometry.

## Falcon fix, reframed into Quillan geometry (run today)
Runner `falcon_mini_geometry_run.py`, raw `falcon-mini-geometry.jsonl`.
Falcon embed and lm_head each alignment-projected separately
(ridge fit on 24k exact rows, holdout alignment cos embed 0.7852 /
head 0.8367) into Mini wte space; unmatched rows = Falcon-subword-mean
donor row projected; per-row delta norm capped 0.35× owner row
(cap binding: median delta_rel 0.35); tied head stays tied, no added
params (live 596,237,755). Gate: frozen slice seq512, 2 held/2 anchor
(497/465 tok), declared CPU deviation vs 32/32 protocol.

| arm | held CE | anchor CE | looping |
|---|---|---|---|
| baseline owner | 5.9394 | 5.5617 | no |
| falcon embed α0.1 | 5.9406 | 5.6002 | no |
| falcon embed α0.25 | 6.0268 | 5.7606 | no |
| falcon head α0.1 | 5.9472 | 5.5967 | no |
| falcon embed+head α0.05 ea | 5.9401 | 5.5958 | no |
| falcon embed+head α0.1 ea | 5.9645 | 5.6530 | no |

Verdict: separate capped deltas fix the destruction (non-looping,
Δheld ≤+0.008 at α≤0.1) but buy **no CE gain alone**. Falcon value
must come through council seats + training bind, not a wte delta.
α0.25 fails gate. Exact untied head in Falcon body was not run as a
final-shape arm per JD correction (it would also add 409,610,240
params vs tied); root-cause stats above stand as the diagnostic.

## Modular 4-donor design (config)
Per-module transplant, not flat donor mean: donor backbone direction
cos≈0 vs owner at 9.21× (attn) / 20.75× (FFN) norm — averaging or
unscaled blending destroys (measured α0.02 → CE 8.82 looping;
norm-rescaled α0.02 first nonzero pass). Each donor keeps its own
direction in its assigned Quillan module; council dense-pull mixes at
runtime, not in weight space.

Assignment proposal (JD approval owed): Phi-4 embed primary + FFN
reasoning neurons + council seats 0–8; Llama attention (head_dim 64
matches Quillan) + instruction FFN + seats 9–17; BitNet ternary/STE
expert knowledge + seats 18–25 (effective weight = ternary /
weight_scale, divide verified); Falcon seats 26–33 + separate capped
embed/head deltas α≤0.1.

Mandatory: per-tensor norm-match to owner before blend; per-layer
activation Procrustes, calibration ≥512 sentences seq≥128; RoPE-pair
and SwiGLU-neuron pairing preserved; backbone α≤0.02, embed α≤0.1;
no oscillator pre-shaping at approved gains (+0.332 CE in proof body).
Council bounded: lora_B=0 identity, handwritten gate target 0.05,
prism w_gate ×0.002 (×0.05 destroyed CE to 12.88), prism RMS ≤0.1×
residual.

Training bind stages: gate0 (full 32/32 seq512 on GPU) → experts-only
lr2e-6 → bounded gain ramp → backbone unfreeze only on separate
exact-hash approval (backbone gate-open looped by step 25 in prior
recipes). Kill: looping, ΔCE>+0.10 either, nonfinite, specials
changed, params mismatch, max pull >0.25, entropy drop >0.05.
Pass: ΔCE ≤+0.05 both vs 5.5782/5.4497, non-looping, finite.

## Param reconcile: unreconciled on VM
Llama-geometry proof body reproduced exactly by meta-construct:
1,559,257,179 (wte 409,610,240; FFN 805,306,368; attn 167,772,160;
prism 76,546,048; council experts 26,741,408; aux 70,577,579).
Flagship header 1,574,105,845; diff 14,848,666 (0.94%). No flagship
header/config on VM (audit item 12). pocket_dfa buffer 4,194,304 is a
plausible part; 10,654,362 unexplained; no flag/aux subset in current
code sums to the diff. Cross-check: same method at Mini geometry =
596,237,755 live-unique exact, so counting method is sound. Proof body
is a distinct measured body — no identity/adoption claim. Detail:
`param-reconcile-training-bind-draft.json` sha256 `43786968…`.

## Open / JD decisions
1. Per-module donor assignment approval.
2. Falcon Base vs Instruct confirm (still owed).
3. Exact-hash approval of config `7501b604…` before any training.
4. Flagship header tensor table from PC only if reconcile required.
