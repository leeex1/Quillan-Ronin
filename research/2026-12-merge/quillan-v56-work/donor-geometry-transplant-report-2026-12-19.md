# Donor-Geometry Brain Transplant Report — 2026-12-19

Config `transplant-donor-geometry-config-2026-12-19.json` sha256 verified exact
`40131f1340b63a7aab4cfab03e651d9e55e5c9c85777693844bc9b4d0e7ef4bb`, JD approved 16:43 EST.
No training, no push, no adoption, originals untouched. Runner
`donor_geometry_transplant_run.py`, raw `donor-geometry-transplant.jsonl`.

## Method
Body shaped for the brain, no width crush: donor tensors copied exact-shape into
Quillan architecture at donor geometry (q/k/v stacked into c_attn, gate/up into
c_fc, down into c_proj, norms direct). Oscillator pre-transplant =
`shape_projected_layer` band scaling before copy, Frobenius norm preserved per
role (mandatory norm-match: max norm-ratio deviation 0.00066, bf16 rounding).
Vocab frozen 200005: exact token-string rows copied (Llama 103,245/200,000,
Falcon 77,988), unmatched rows donor-subword-mean norm-matched to median donor
row norm. Council/prism/handwritten grafted identity-at-init (lora_B=0, pull
gate=0, handwritten gate target 0.05, oscillator pull on, prism w_gate bounded
×0.002 — see ablation). Graft params deterministic init, STE pack off.

Gate deviation declared: config 32 held/32 anchor seq512 not runnable CPU 6GB
(OOM at seq512 eval for most arms); ran frozen-split slice 2 held/2 anchor,
seq512 where it fit, seq384 Llama arms, seq256 Falcon. Slice baselines: Mini
owner seq512 slice held 5.9394/anchor 5.5617 (497/465 tok); ABC full
5.5782/5.4497 not directly comparable.

## Results
| arm | seq | held CE/PPL | anchor CE | loop | params |
|---|---|---|---|---|---|
| llama_gate0 (Flagship body, council off) | 512 | **3.8842/48.6** | **2.5928** | no | 1,559,257,179 |
| llama_gate0 | 384 | 4.0088/55.1 | 2.7099 | no | 1,559,257,179 |
| llama_osc_gate0 (oscillator pre-transplant) | 384 | 4.3407/76.8 | 2.8972 | no | 1,559,257,179 |
| llama_osc_council (Mini-variant graft) | 384 | 4.3116/74.6 | 2.8688 | no | 1,559,257,179 |
| falcon_gate0 (Dragon body) | 256 | 9.3014/10953 | 8.5791 | **yes** | 1,731,912,115 |

Raw generation (all Llama arms, prompt "The council decides"):
" to establish a new department within the Ministry of Education, which will be responsible for"
Falcon: " , , , , , , , , , , , , , , , ," (looping, kill criteria fail).

## Findings
1. **Donor-geometry transplant works for Llama.** Held CE 3.884 vs Mini slice
   5.939 (−2.06), anchor 2.593 vs 5.562 (−2.97), coherent non-looping
   generation at gate0. Geometry was the blocker, as diagnosed. This is the
   first successful knowledge-transfer base measured.
2. **Oscillator pre-transplant shaping hurts at approved gains**: +0.332 held /
   +0.187 anchor vs exact copy (seq384). Band scaling redistributes donor
   energy but degrades the transplanted brain. Lower gains or post-bind
   oscillator recommended; do not shape at these gains.
3. **Council graft is safe only bounded**: prism w_gate ×0.05 destroyed CE
   (12.88; prism out RMS 0.043 vs residual RMS ~0.02, ablation prism_zero
   4.2986). ×0.002 bound: 4.3116, slightly better than osc_gate0 4.3407
   (noise-level). Experts are identity at init (lora_B=0) — council
   contribution is zero until training binds it. No council gain claimed.
4. **Falcon/Dragon transplant fails**: CE 9.30 looping. Suspects: only 39%
   embed string overlap (122k subword-filled rows), untied lm_head averaged
   into tied Quillan head, median row norm 2.30 vs Llama 0.93. Needs
   embed/head treatment before council graft; not run to completion.
5. Params exact per body above; Flagship body 1,559,257,179 differs from
   header 1,574,105,845 by config-flag/aux differences — reconcile before
   any adoption claim.
6. Donor model-card bar: **not beaten, not tested** — CE gate only, benchmark
   testing parked per JD order (models first, testing last). No 100%
   knowledge-transfer claim: embed rows 48% subword-filled, CE far from donor
   native quality. Successful base, not finished model.

## Artifact
`donors/quillan_llama_geometry_council_transplant.safetensors` (3.0GB, 4,959
tensors, metadata config hash + arm), sha256
`7a545a22d2406d38f5d0db3b3d728ecca4f1289dce47dc144041e00a4bd04de2`.
Not adopted, not pushed. Falcon artifact not saved (gate fail).

## Next (JD approval required)
- Adopt Llama-geometry body as Mini-variant/Flagship base (exact copy, no
  oscillator shaping or reduced gains), then training bind council/prism.
- Falcon embed/head fix arm before Dragon graft.
- Full 32-record gate on GPU before any adoption claim.
