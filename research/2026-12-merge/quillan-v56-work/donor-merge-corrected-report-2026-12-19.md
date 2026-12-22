# Corrected Donor Merge Report — 2026-12-19

Config `donor-merge-corrected-config-2026-12-19.json` sha256 verified exact
before anything: `3b306326bc96a6f37677f0c7b1dcfa430cf7b954e47e36669ee9691b99c8f0ea`.
JD approved Dec 19 ~13:34 EST. Build copy only, originals untouched, no
push/publish/training. **Oscillator note (JD correction Dec 19): oscillator
is pre-merge, not post. This approved config has no oscillator; it was
finished as the approved baseline unchanged. Oscillator-pre-merge is the
next variant and requires a new config + exact-hash approval.**

## Preflight
- BitNet weight_scale direction: **divide is correct.** Transformers
  BitLinear `post_quant_process` divides output by `input_scale *
  weight_scale`; effective weight = ternary / weight_scale (fixed
  projection). BDC multiply was wrong. Scales measured ~0.96–2.16.
- Llama = Llama-3.2-1B-Instruct, sha256 `1ff795ff…` verified in VM.
- Falcon = Falcon3-1B-Base (JD confirm still owed; shapes identical).
- Alignment cos (eval rows): phi4 0.9993 (coverage 200000), bitnet 0.6957
  (103245), llama 0.6853 (103245), falcon 0.7585 (77988).
- Substrate (backbone α=1, embed capped α=1):
  `donors/quillan_mini_donor_substrate_a1.safetensors`, 1,198,931,130 B,
  sha256 `afbc3b1b1e62d1f7bdd3ec6f40639f219cf9b6a5adc71d2e75d7d3ce9b979a3f`,
  params **599,064,677 exact**, specials preserved, sovereign tensors
  asserted unchanged by `assemble`.
- Bug fixed in build copy during run: `assemble` sovereign-hash crashed on
  bf16/scalar tensors (`.numpy()`); patched to uint8 view. Two phase-1
  attempts lost to this, third saved. Sweep OOMs on 6GB VM: rerun per-alpha
  fresh processes, chunked interpolation; no gate skipped.

## Gate protocol + declared deviation
Frozen hash split (seed 20261216), seq512, pure CE, prefix masking,
greedy gen 16 "The council decides". **Deviation:** CPU slice held-out
first 2 records (497 target tokens) / anchor first 2 (465 tokens), batch1,
vs ABC GPU re-baseline 32 records seq512 (held 5.5782 / anchor 5.4497).
Alpha-0/embed-0 slice CE 5.9394/5.5617 — slice offset, deltas within this
harness are the gate. Selection: highest α with Δheld ≤+0.05 AND
Δanchor ≤+0.05 AND non-looping AND finite.

## Backbone sweep (embed α=0.04)
| backbone α | held CE | PPL | anchor CE | looping | generation |
|---|---|---|---|---|---|
| 0.0 | 5.9359 | 378.4 | 5.5657 | no | " to the same case. The reader is not a good, and the reader is" |
| 0.02 | 8.8160 | 6741.5 | 8.5490 | yes | ",-- and and and and and and and and and and and and and" |
| 0.05 | 8.6171 | 5525.4 | 8.5791 | yes | " ..,,.,......" |
| 0.1 | 8.6981 | 5991.7 | 8.6625 | yes | ":." |
| 0.2 | 8.6319 | 5607.5 | 8.4257 | no | " and and and and and. (. and and.....," |
| 0.35 | 8.5838 | 5344.5 | 8.3879 | yes | " ( ( ( ( ( ( ( ( ( (. ( ( ( (." |
| 0.5 | 8.7220 | 6136.7 | 8.5334 | yes | " ( (,,,,, ( ( ( ( ( ( ( ( and" |
| 1.0 | 9.1968 | 9865.3 | 8.9737 | yes | "                " (spaces) |

**Every nonzero backbone α destroys CE (+2.65 to +3.26) and mostly loops.
Chosen backbone α = 0.0 — the only passing arm.** Exact-map donor-mean
backbone is not a usable substrate at any tested blend, even 2%. This is
far worse than BDC α=0.02 pair1 (ΔCE −0.10 in llama space): projection
into 896-wide Mini geometry (3072/2560/2048→896, head/neuron selection)
produces weights incompatible with owner residual stream/council.

## Embed sweep (backbone α=0)
| embed α | held CE | PPL | anchor CE | looping | generation |
|---|---|---|---|---|---|
| 0.0 | 5.9394 | 379.7 | 5.5617 | no | " to the same case. The reader is not a good, and the reader is" |
| 0.04 | 5.9359 | 378.4 | 5.5657 | no | same |
| 0.1 | 5.9316 | 376.8 | 5.5813 | no | " to the same case. The reader is not a good, and the reader will" |
| 0.25 | 5.9679 | 390.7 | 5.6554 | no | " to the same case.\n\n**The question is the right question.** The question" |
| 0.5 | 6.1224 | 455.9 | 5.8837 | yes | " to the economic policy, economic policy, economic policy, …" |

Chosen embed α = **0.1** (held Δ−0.0078, anchor Δ+0.0196, non-looping;
0.25 fails anchor gate +0.0937).

## Final artifact + verdict
`donors/quillan_mini_donor_corrected.safetensors` — owner backbone +
embed α0.1, 1,198,931,058 B, sha256
`8787cc8d0cb9670c94f4d8037ad27155d6f0cc7c088e38e119198cbaab991bb8`,
params 599,064,677 exact, specials exact.
Slice CE 5.9316/PPL 376.8 vs shipped Mini slice 5.9394 (embed-0 arm);
vs ABC re-baseline 5.5782 and shipped CE ~5.51 on full pipeline — not
comparable slice, no convergence claim. Vs gate0 42.88: substrate α=1
slice CE 9.1968, far below 42.88 but still destroyed vs owner.
**Verdict: corrected merge as designed does NOT produce a donor-knowledge
substrate. Backbone donor contribution = 0 by gate; embed donor blend
buys −0.008 CE slice. Adoption: none without JD decision. Next variant
per JD: oscillator pre-merge, new config/hash approval required.**
Raw sweep: `donor-merge-sweep.jsonl`; logs `donor-merge-phase1.log`,
`donor-merge-sweep.log`; runners `donor_merge_corrected_run.py`,
`donor_merge_sweep.py`.
