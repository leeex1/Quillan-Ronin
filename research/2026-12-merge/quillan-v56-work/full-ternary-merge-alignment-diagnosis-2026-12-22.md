# Alignment diagnosis — 8055bb17 full ternary merge (2026-12-22)

Prep only. No launch, no training, no adoption/push/publish/upload, no Colab.
Read-only measurements on cached artifacts/logs/contributions only.

Artifact: `full-ternary-merge-embed-head-fix/quillan_mini_full_ternary_merge_embed_head_fix_8055bb17.safetensors`
SHA256 `a7f13570f4d8b5fcf69d049165742a2d61807c3b49d111e2d713dee2d08d5e66`,
7,481 tensors, 665,048,805 params. Config canonical SHA256
`8055bb17e08a6e950129868b4bfea5257b1047a338dfd32f7e8337aa016d68f2` (recomputed, matches).

## Verdict (plain language)

The embed/logit scale catastrophe is fixed (pooled union CE 73.94 → 12.5017),
but what remains is near-uniform noise: uniform is ln(273648)=12.5196, so the
merged backbone buys only 0.0179 nat. The four donors' backbone matrices are
uncorrelated with each other in destination space (cosine ≈ 0), so the
4→2→1 vote averages four unrelated noise matrices and renormalizes the result
back up to full target scale. No weighting scheme can recover signal that is
not aligned. Alignment — not scale, not ternary, not alpha — is the core
problem. Proper-merge claim withheld, core bind blocked: correct.

## What "cos ~0" actually measured (reconciled from runner code)

- `cos_pre` = donor contribution vs leave-one-out (LOO) consensus of the other
  three donors, per layer/kind. Means: phi4 −0.000053, llama −0.000105,
  falcon +0.000043, bitnet +0.000309. This is the honest alignment number.
- `cos_post` = same after windowed-Hungarian neuron/head permutation. Means:
  phi4 0.003984, llama 0.003972, falcon 0.004180, bitnet 0.004112. Permutation
  matching bought ~0.004 — Hungarian optimization bias on noise, not signal
  (null SD for a random matrix cosine is 1/√N: gate ≈0.00048, q ≈0.00112,
  k/v ≈0.00295; observed post means sit at optimization-bias scale).
- `dest_cos` 0.346/0.323/0.375/0.392 and `dest_sign` 0.59–0.62 are
  SELF-INCLUSION artifacts: the final matrix contains the donor's own
  contribution. Four independent equal contributions give dest_cos = 0.5 by
  construction; observed q/o/gate/up/down dest_cos means 0.425–0.485 are
  exactly the independent-noise expectation, slightly reduced by ternary
  requantization and unequal weights. They prove nothing about alignment and
  must never be quoted as retention.
- k/v dest_cos means are 0.088/0.104 with range −0.974…+0.974: sign flips plus
  one donor dominating the |cos| weight makes the final k/v ≈ ± a single donor.

## Gates verbatim (gates.json / summary.md)

G0 PASS, G1 FAIL, G2 PASS, G3 PASS, G4 FAIL, G5 FAIL, G6 FAIL.
CE: like_held 12.2105, like_anchor 12.1705, union_held 12.5133,
union_anchor 12.4891, pooled_union 12.5017 (uniform 12.5196; like-vocab
uniform ln(200005)=12.206, so like_held is at uniform).
Logit std mean 0.3668, max mean 2.0312 (scale fixed).
wte row-norm p95/p5 1.7533 (pass ≤3.0) but coverage-class means
1:0.4553 / 2:0.3459 / 3:0.3190 / 4:0.2925, ratio 1.5567 > 1.5 (G1 fail reason).
Max hidden RMS 0.6023 ≤1.852. Ternary audit 5,594 matrices bad 0.
Quantization retention backbone/pooled %: phi4 94.20/92.37, llama 93.57/93.46,
falcon 96.95/96.81, bitnet 100/97.32 (donor vs own ternary_deq — not merge proof).
Corrected LODO ΔCE pooled: phi4 −0.01389, llama +0.20415, falcon +0.13337,
bitnet +0.07611. Looping 9/9, OOD 0/50 correct, 0/50 nonlooping.
Ledger 1,047 rows (phi4 194, llama 146, falcon 165, bitnet 542), unread [].

## Candidate causes, tested

### 1. PCA-896 + Procrustes embed basis assumed = residual basis, all layers — PROVEN primary
- Basis construction (d45 runner): top-896 eigenvectors of each donor's embed
  covariance (32,768-row stride sample), then one orthogonal Procrustes rotation
  fit on 58,896 shared-token embed projections to a self-inclusive consensus.
  Same basis then applied to every layer and kind (read side W@Q, write side Qᵀ@W).
  Bases are orthonormal (max |QᵀQ−I| ≈ 2.9e-6) — not a numerical bug.
- Embed energy retained by the 896 basis (8,192 shared rows/donor, measured):
  phi4 0.8697, llama 0.5679, falcon 0.6355, bitnet 0.5690 — well above the
  isotropic fraction 896/hidden (0.2917/0.4375/0.4375/0.35). The basis captures embeds.
- Backbone energy retained (mid layer, q/gate/down/o, measured): phi4
  0.2876–0.2946, llama 0.4280–0.4474, falcon 0.4353–0.4392, bitnet
  0.3273–0.3478 — i.e. EXACTLY the isotropic fraction 896/hidden. Backbone
  weights are spread uniformly over all residual directions; the embed-PCA
  subspace is an arbitrary slice of them, discarding 56–71% of backbone energy,
  and the retained slice's coordinates correspond across donors only as far as
  the embed fit forces them to.
- Embeds do partially align: pairwise per-row cosine on shared tokens
  0.2407–0.5521 (mean ≈0.36), Frobenius cos 0.2422–0.5715, centered Frobenius
  0.2103–0.4566. Note: shared_cos 0.616–0.677 quoted in gates is cos to the
  SELF-INCLUSIVE consensus, in-sample (fit and evaluated on the same shared
  tokens); LOO consensus cos measured 0.347–0.592, centered LOO 0.291–0.496.
- Residual-axis test that is invariant to neuron/head permutation (Gram
  off-diagonal cosine, AᵀA for read kinds / AAᵀ for write kinds, cached
  contributions): cross-donor mean at layer 11 ≈ −0.0004 (q) / −0.0004 (gate),
  all kinds ≈0 at layers 11; layer 0 q/o ≈ +0.11, gate +0.037; layer 23
  gate/up/down +0.009…+0.018, rest ≈0. References: same donor layer11-vs-17
  Gram off-diag 0.111–0.201 (q), 0.182–0.385 (gate); random-rotation null
  +0.0013. So the residual coordinates themselves do not correspond across
  donors beyond a shared variance profile (sorted norm-profile correlation
  0.87–0.99 — PC variance ordering only), with weak early-layer alignment
  decaying with depth — consistent with an embed-space basis drifting away
  from deeper residual-stream geometry. Raw Gram cos 0.10–0.77 is diagonal
  (variance profile) only; off-diagonal is the content, and it is ~0.

### 2. Neuron/head pairing + fold averaging — PROVEN contributor, not sole cause
- FFN neurons sorted by norm signature, contiguous fold-average 8192→4864
  (gate/up avg, down sum); heads norm-sorted and fold-averaged to 14 q/o, 2 k/v.
  Elementwise cosine needs BOTH axes to correspond; unmatched neuron order
  alone forces cos ≈0 for gate/up/down even if the residual axis were perfect.
- 8055bb17's fix — windowed Hungarian (window 64 by norm-signature rank,
  48-d random-projection features) — cannot find true matches: a neuron's
  counterpart is almost never within the same rank-64 window of 4,864 unless
  norm rank already encodes identity. Measured gain: cos_pre ≈0.000 →
  cos_post ≈0.004. Matching must be global and feature-based (activation
  correlation), or seats must be copied without cross-donor averaging.
- But pairing is not the whole story: the permutation-invariant Gram test
  above is also ~0, so fixing permutation alone will not align the residual axis.

### 3. Head-dim fold (i, i+64)/√2 — PROVEN correctness bug, secondary for cos
`dim_fold_rows/cols` averages RoPE quadrature halves (hd128→64; falcon
256→128→64) instead of splitting into subheads. This collapses the cos/sin
coordinate pair attention depends on. It is a linear map applied to all
donors, so it does not by itself zero cross-donor cosine, but it destroys
attention geometry and plausibly contributes to k/v chaos (dest_cos ±0.97)
and looping. Replace with split-to-64 subheads, no averaging; RoPE pairs intact.

### 4. Unit-RMS vote + renormalize — PROVEN noise amplifier
Each donor matrix unit-RMS normalized, pair vote divided by rms(acc) and
rescaled to target_rms, stage-3 same again. With pairwise ρ≈0, acc RMS shrinks
by √(Σw²) and renormalization multiplies pure noise back to full native scale
(~1.4× per stage at equal weights). Output magnitude looks native; content is
normalized noise. Vote weights ws=|cos_post| chase noise: measured weight
mean 0.500, SD 0.148, p5 0.225, p95 0.775, range 0.026–0.974; sign flips on
cos_post<0 in 70/672 layer-kind-donor cases (10.4%), flipping a donor's whole
matrix on a cosine of magnitude ~0.004. Stage-3 pair_cos vs self-inclusive
consensus: mean +0.046, 11.6% negative — also noise. Equal weights and no
sign flips unless cos clears a declared signal threshold; renormalization
only after an alignment gate passes.

### 5. Layer banding — hypothesis, contributor at most
Dest layer = 0.5·primary ±1 neighbors (renormalized); llama 16→24 repeats
source layers (adjacent dest contributions identical, cos 1.0 at layer 0–1),
phi4 32→24 compresses. Depth-fraction correspondence across donors is assumed,
never measured. Banding is smoothing — if aligned signal existed it would
raise, not zero, cosine (same-donor adjacent dest cos 0.66 is band overlap
artifact). Not primary; keep only with per-layer alignment proof, or replace
with single primary layer per dest layer in the pilot to remove the confound.

### 6. Alpha floor-clamp 0.15 all layers — PROVEN contributor to CE/looping, not to cos
All 24 layers floor-clamped: ratio_at_floor 0.2156–4.2015, every layer above
the 0.20 increment/xin target (layer 0: xin RMS 0.01284, ratio_at_1 28.42).
Alpha never solved; it clamped and the run continued. Branch increments
therefore dominate the residual (hidden RMS trace 0.0468 → 0.6023) and wash
out the embed signal. Alpha is a scale, so it cannot cause cos≈0. Fix: bake
branch scale into o/down gamma from a branch budget so increment/xin ≤0.20
holds at alpha ≥0.15; floor-clamp on any layer = kill, not clamp-and-continue.

### 7. Ternary vote destroying sign structure — DISPROVEN as primary
cos_pre ≈0 is measured on contributions BEFORE vote requantization. Donor
ternary_deq vs FP cosine 0.961–0.987 (quantization retention 92.4–97.3%
pooled). Ternary quantization preserves each donor; it cannot explain
cross-donor cos ≈0. Separate defect: final assembly `quant_put` writes
single-level T·γ and discards the LittleBit residual (two-level ternary_deq
was used in pair stage only) — violates γ+LittleBit lossless-pack method and
shrinks wte row norms (coverage-1 mean 0.4553 vs target 0.5987). Fix in config.

### 8. Embed coverage norm decay — PROVEN, G1 fail
Voted rows are means of unit-target-norm donor rows; with per-row pairwise
cos ≈0.36 the mean's norm decays with coverage (0.4553/0.3459/0.3190/0.2925),
ratio 1.5567 > 1.5 gate. Renormalize voted direction to common target norm
for every coverage class; unique rows exact direction at common norm (already).

## Why Phi4 hurts (−0.01389) while others help
Corrected LODO holds denominators/scales/embed exact, so removing a donor
shrinks branch magnitude. Llama/falcon/bitnet removal worsening CE
(+0.204/+0.133/+0.076) is consistent with magnitude/logit-std effect plus
whatever weak early-layer/embed-aligned signal exists — not proof of
load-bearing knowledge at CE 0.018 nat below uniform. Phi4 removal improving
CE says its contribution is net noise in dest space (largest hidden 3072,
lowest backbone energy retention 0.29, most discarded). No donor is proven
load-bearing; that claim needs aligned signal first.

## What would actually fix it (basis for the fix config)
1. Pilot FIRST, 3 layers (0/11/23), kill before full build: per-layer
   activation-based residual alignment (forward-only calibration on shared
   prompts, hand-coded WSP, no gradients/training) + global Hungarian neuron/
   head matching on activation correlation. Gates: LOO cos_post mean ≥0.10,
   Gram off-diag ≥0.05, held-out shared-token embed per-row cos ≥0.25.
   Current values 0.004 / ~0.000 / in-sample only — pilot would have killed
   8055bb17 before assembly.
2. If pilot fails: STOP, report verbatim, new exact hash. Candidate next
   design (not silently substituted): seat-partition copy — dest neurons/heads
   partitioned among donors, within-donor pairing copied exact, no averaging
   of uncorrelated matrices.
3. No noise-chasing weights/sign flips; no renormalize-to-target until
   alignment gate passes; split-to-64 subheads (no RoPE-half averaging);
   γ+LittleBit residual pack in final assembly; embed row renorm by coverage;
   alpha floor-clamp = kill; LOO cos is the alignment ruler, dest_cos demoted
   to labeled artifact.

## Honest limits
- Weight-space-only alignment of independently trained donors may be
  fundamentally insufficient; activation calibration is the unproven lever.
  Pilot gates exist precisely to fail cheap if so.
- Calibration requires correct forward passes for all 4 donors (incl. BitNet
  sub-norms/relu², Falcon head-dim 256) — implementation risk, declared.
- Even aligned, 665M ternary cold start retaining 4 donors' knowledge is
  unproven; retention/ablation/CE gates decide, claim withheld until all pass.
- Measurements above are from cached fp16 contributions and 8,192-row embed
  sample; full-matrix values may differ in the third decimal, not in verdict.
