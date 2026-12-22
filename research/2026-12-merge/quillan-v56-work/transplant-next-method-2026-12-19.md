# Brain Transplant — Next Method — 2026-12-19

No training/push/adoption. Build-copy configs `launched:false`, JD exact-hash approval required.

## Why oscillator pre-merge failed
Oscillator report: backbone α0 CE5.9342 slice, α0.02 8.6873 looping, all nonzero ~8.6-9.1. Band shaping cannot fix projection incompatibility.

## Root cause measured today
Geometry stats owner Mini vs donor substrate (`transplant-geometry-stats.json`):
- embed cos 0.9673, norm ratio 0.94, delta_rel 0.20 — compatible, embed α0.1 worked.
- attn cos -0.0001, **norm ratio 9.21×**, delta_rel 9.26
- FFN cos 0.0001, **norm ratio 20.75×**, delta_rel 20.90
- norms cos -0.008, norm ratio 0.72, delta_rel 1.24

Donor backbone is orthogonal direction at 9-21× owner scale. α0.02 blend = 18-42% owner-norm perturbation in random direction per tensor, compounding 24 layers. That is destruction, not knowledge transfer.

## Flagship vs Mini
Flagship 16L/2048/8192 = exact Llama geometry, direct copy, zero projection, gate0 CE7.17. Mini 24L/896/4864 crushes Phi4 3072→896 (3.43×), 32→24 layers, heads 24→14/kv8→2, head_dim slice breaks RoPE pairs, FFN neuron select, calibration ≤384 tokens, double ternary. Gate0 42.88. Geometry, not donor quality.

## Arms tested today (CPU slice seq256, 1 held/1 anchor record; deltas only, not comparable full 5.5782)
Baseline held 3.7399 anchor 8.7261 non-loop.
- embed+norms α0.1: 3.8281/8.1512 non-loop
- norms only α1: 6.9875/10.4674 loop — norms transplant alone destroys
- residual delta α0.001: 3.786/8.6696 non-loop; α0.01: 7.6303 loop
- FFN only α0.02: 8.2893 loop; attn only α0.02: 7.2326 loop
- layers0-5 α0.02: 7.9495 loop; layers18-23 α0.02: 5.3861 loop (late less bad)
- single layer12 α1: 8.4797
- **norm-rescaled backbone α0.02: 3.7337/8.4927 non-loop — first nonzero backbone pass, held -0.006 anchor -0.233**
- norm-rescaled α0.1: 6.585 loop — direction cos≈0 caps blend near 0.02
Raw `transplant-arms-test.jsonl`, script `transplant_arms_test.py`. α0.5/1.0 norm-rescale not run (α0.1 fail predicts kill).

## Next method ranked
1. **Donor-geometry bodies first** `40131f13…`: Flagship exact Llama, Dragon exact Falcon, Mini-variant H2048 body; graft council/prism/handwritten, no width crush. Highest evidence (CE7.17 precedent).
2. **Per-layer Procrustes + large calibration** `47396692…`: ≥512 sentences seq≥128 (≥65k tokens vs ≤384), activation-matched basis, pair-preserving head_dim, mandatory per-tensor norm match, α sweep. Fixes direction, not just scale.
3. **Norm-matched residual delta** `62a1c9da…`: α0.001-0.02, delta norm cap 1%/layer. Safe incremental, slow knowledge.
4. **Staged layer transplant** `c7a9f01b…`: late layers first (measured less bad), each group gated, cumulative only passing.
5. **Expert-only transplant** `e55b405d…`: donor FFN into 34 rank-4 experts, backbone untouched. Knowledge in council, body safe.
6. **Embed+norms** `f04eb7fd…`: embed α0.1 proven small gain; norms α small only (α1 destroys).

All configs mandatory norm-match.

## Gates / kill
Frozen split seq512, 32 held/32 anchor, baseline 5.5782/5.4497. Pass ΔCE≤+0.05 both, non-looping, finite, params exact, specials exact. Kill looping, ΔCE>+0.10, nonfinite, specials changed. Full sweep table, raw generations, no skipped gates.

## Recommendation
Approve donor-geometry `40131f1340b63a7aab4cfab03e651d9e55e5c9c85777693844bc9b4d0e7ef4bb` first — transplant brain into body shaped for it, stop crushing into 896. Parallel Procrustes `47396692…` if Mini 896 body must stay.
