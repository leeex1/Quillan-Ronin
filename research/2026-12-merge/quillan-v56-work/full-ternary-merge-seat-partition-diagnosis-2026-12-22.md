<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: top-k routing (dense-pull all-34 canonical).

# Seat-partition diagnosis — after 5b3c36a5 pilot GP FAIL (2026-12-22)

Prep only. No launch, no training, no assembly, no adoption/push/publish/upload, no Colab.
Sources read: alignment-pilot-fix summary.md / gates.json / pilot_alignment.json,
alignment diagnosis 2026-12-22, 5b3c36a5 config. Dest geometry verified from
8055bb17 artifact header: hidden 896, 24 layers, c_attn [1152,896]
(q 14x64 + k 2x64 + v 2x64), c_proj [896,896], moe c_fc [9728,896]
(gate+up, 4864 neurons), c_proj [896,4864], 7,481 tensors, 665,048,805 params.

## Pilot verdict verbatim (5b3c36a5, GP FAIL, stopped before full build)

- LOO cos_post mean (gate >=0.10): phi4 0.000873, llama 0.000545,
  falcon 0.000428, bitnet 0.000341. Fail by ~115-290x, every donor,
  every layer/kind (per-cell range approx -0.007..+0.005 = noise).
- Gram off-diag mean (gate >=0.05): phi4 0.01483, llama 0.01401,
  falcon 0.01222, bitnet 0.02108. Fail; small positive = shared variance
  profile / weak early-layer structure, not coordinate correspondence.
- Held-out shared-token embed per-row cos mean 0.4346 (gate >=0.25) PASS:
  phi4 0.3537, llama 0.4166, falcon 0.4057, bitnet 0.5624.
- Control embed-basis cos mean 0.00052-0.00124: activation alignment bought
  nothing over the embed basis for backbone matrices.
- Donor forward sanity CE (natural/shared): phi4 5.906/6.217,
  llama 3.346/3.865, falcon 3.221/3.749, bitnet 2.970/3.567.
  Phi4 forward carries declared risk (factual-text CE 2.530, rotate_half
  RoPE retained; simple-sentence CE anomalous vs other donors).
- No artifact assembled. Proper-merge claim withheld, core bind blocked.
  The pilot gate did its job: it killed the design cheap.

## Why embeds align but backbone matrices do not

1. Embeds have an anchor; backbone units do not. The same token is the same
   row in every donor, so shared-token rows give 58,896 labeled correspondences.
   Procrustes fit on half generalizes to the held-out half (cos 0.435) because
   token semantics impose a genuinely shared, low-rank geometry. Backbone
   neurons/heads have no labels: permutation symmetry means neuron i in one
   donor has no counterpart identity in another, and residual coordinates are
   an arbitrary rotation per donor (rotation symmetry of the residual stream).
   Nothing in independently trained weights breaks those symmetries the same way.
2. Backbone energy is isotropic in residual space (8055 diagnosis: retained
   fraction = exactly 896/hidden), while embed energy concentrates in the
   top-896 PCA subspace (0.57-0.87 retained). Any 896-dim slice of a donor's
   backbone is an arbitrary slice; coordinates of that slice correspond across
   donors only where the embed fit forces them, and the backbone does not live
   in embed geometry, especially deeper (Gram off-diag ~0 at layer 11, weak
   +0.11 q/o at layer 0 decaying with depth).
3. Activation alignment cannot manufacture correspondence. Fit on 1,024
   calibration positions, per-layer Procrustes + global Hungarian matching on
   activation correlation still produced LOO cos ~0.0005 and Gram 0.012-0.021.
   Matching optimizes over noise (null SD 1/sqrt(N)); Hungarian gain in 8055
   was 0.000 -> 0.004, optimization bias scale. If a shared backbone coordinate
   system existed at usable strength, activation matching is the method that
   would have found some of it; it found none. Conclusion: cross-donor backbone
   averaging/voting is averaging uncorrelated matrices. Disproven as primary
   mechanism, twice (weight-space 8055, activation-space 5b3c36a5).
4. What remains true: each donor internally is coherent. Its gate/up/down
   neuron triples, q/k/v/o head groups, and RoPE pairs work together in its
   own coordinates. Embed/head space is shared enough (0.435 held-out) to serve
   as the common residual coordinate frame. So the merge must copy within-donor
   units exact into partitioned dest seats and never average across donors:
   correspondence is replaced by partition.

## Seat-partition design (config companion file)

- FFN: 4,864 neurons = 4 donor quarters of 1,216. Stage 4->2: pair A
  (phi4+llama) owns seats 0-2431 (phi4 0-1215, llama 1216-2431), pair B
  (falcon+bitnet) owns 2432-4863 (falcon 2432-3647, bitnet 3648-4863).
  Stage 2->1 concatenates pair seat blocks; no vote, no averaging.
- Attention: dest geometry amended inside this exact hash to 12 q-heads
  (3/donor) + 4 kv-heads (1/donor), head-dim 64, GQA 3:1 within donor.
  c_attn [1280,896], c_proj [896,768]; param delta +128 bias/layer,
  +3,072 total, 665,051,877 <= 700M, tensor count unchanged 7,481.
  Reason: current 14q/2kv forces cross-donor q.k pairs (uncorrelated);
  3q+1kv per donor keeps q/k/v/o grouping exact within donor.
  Stage 4->2: pair A seats q0-5/kv0-1 (phi4 q0-2/kv0, llama q3-5/kv1),
  pair B q6-11/kv2-3 (falcon q6-8/kv2, bitnet q9-11/kv3); 2->1 concatenates.
- Unit selection within donor: hand-coded WSP selection, no training.
  Neurons ranked by calibration contribution energy
  mean|act(gate)*up| * ||down_col|| (donor-native activation: silu,
  bitnet relu2), top 1,216 selected, gate/up rows + down column copied as
  one triple. Heads ranked by calibration attention-output energy,
  top 3 q-heads + their GQA kv-head selected as one group, split to 64-dim
  subheads, RoPE pairs intact, no half averaging. Unselected units are
  ledgered with energy accounted; selected-energy fraction reported per
  donor/layer (100% accounted != 100% seated; honest limit below).
- Residual frame: one orthogonal map per donor from donor residual space to
  dest 896 embed-consensus coords (embed Procrustes, held-out cos 0.435),
  applied read-side W@Q / write-side Q^T@W identically all layers so residual
  coordinates are consistent across depth. No per-layer basis drift, no
  cross-donor matrix averaging anywhere in backbone.
- Embed/head: as 8055 fix + coverage renorm: common target row norm every
  coverage class, unique rows exact direction, falcon lm_head separate,
  tied wte, gamma+LittleBit two-level pack incl wte.
- Alpha/scale: branch scale baked into o/down gamma from calibration branch
  budget, increment/xin <=0.20 every layer at alpha>=0.15, floor-clamp any
  layer = kill. Seat blocks contribute additively; per-donor seat energy
  equalized by gamma scale so no donor dominates by native RMS.
- Pilot first (GP): seat-partition layers 0/11/23 only, inserted into
  8055bb17 artifact (all other tensors exact), eval pooled union CE +
  per-donor seat-zeroing LODO on pilot layers + seat retention cos.
  Pass requires pooled CE <=12.45 (>=0.05 nat better than 8055's 12.5017
  from 3 layers), LODO deltaCE >0 every donor, seat cos >=0.90,
  hidden RMS <=1.852. Any fail = STOP verbatim, no full build.

## Honest limits

- Seat partition keeps 1,216 of ~8,192 FFN neurons and 3 of ~32-48 q-subheads
  per donor per layer. Most donor units are ledgered, not seated. Whether the
  seated fraction carries usable knowledge is exactly what GP + G4/G5 measure;
  no claim before they pass.
- Residual truncation to 896 embed-consensus dims discards isotropic backbone
  energy (retained ~29-44% by donor). Seat copy preserves unit pairing, not
  full donor function.
- Hybrid pilot inserts 3 seat layers into a noise backbone; a pass is evidence
  the mechanism carries signal, not proof the full build reaches CE <=12.0.
  A fail kills cheap, which is the point.
- Phi4 forward sanity anomaly (natural CE 5.906) is unresolved implementation
  risk for calibration-based selection; sanity CE reported before selection
  numbers are trusted, phi4 selection falls back to weight-energy ranking if
  forward sanity fails its declared bound.
- Even seated exact, 665M ternary cold start retaining 4 donors is unproven;
  retention/ablation/CE/looping gates decide, claim withheld until all pass.
