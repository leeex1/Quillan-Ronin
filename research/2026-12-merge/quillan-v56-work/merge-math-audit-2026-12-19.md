<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: top-k routing (dense-pull all-34 canonical).

# Merge-Math Audit — 2026-12-19

JD order: double-check all merge math, diff what was changed vs what it came
with, done right. Read-only audit. No training, no merge run, no push/publish.
Every claim below cites code lines in the VM copies. PC run evidence is JD's
Dec 19 transcript (pairwise BDC ran Dec 12–14 on PC).

Sources read whole:
- BDC builder `~/workspace/user/files/build_quillan_pairwise_bdc_wsp_47_9g8u.py`
  (1853 lines; .bak variants Dec 2 differ, earlier sparse-Q return type)
- Oni original `~/workspace/user/files/oni_four_donor_transfer_185_ta2a.py` (803 lines)
- Fixed projection `~/workspace/quillan-build/donor_projection_fixed.py` (225 lines)
- Fixed runner `~/workspace/quillan-v56-work/donor_build_421.py` (128 lines)
- Donor report `donor-grab-projection-fix-report-2026-12-19.md`

## 0. Headline verdict

Three different merge machines exist, and none has ever run with a measured,
non-skipped CE gate at the final step:

1. **Oni original** — fatally broken (corner-crop). Never produced a usable
   substrate. Correctly diagnosed Dec 19.
2. **BDC builder (what actually ran on PC)** — sophisticated activation-aligned
   transport, but alpha = 0.02 at every fusion step, two of three gates
   skipped/hardcoded, donors pre-ternarized then re-packed (double
   quantization), and Mini then crushed 3072→896 through a PCA basis fit on
   24 sentences × 16 tokens. Effective backbone composition ≈ **96% Phi-4
   (ternarized, projected), ~2% BitNet, ~2% Llama, 0.04% Falcon**. That is
   not "phi4 + llama + bitnet + falcon = Quillan" in any equal sense; it is
   Phi-4 wearing a 4% donor garnish, then compressed 3.43× in width.
3. **Fixed projection (Dec 19, not run)** — exact linear maps, no corner-crop,
   but the opposite extreme: backbone replaced 100% by flat donor mean
   (alpha = 1.0, no blend with owner, no CE gate in runner), embedding
   alpha 0.50/cap 0.35 inherited unmeasured. Config hash `122f7068…` is void
   anyway (Llama base named, donor is Instruct).

Mini gate0 CE 42.88 vs Flagship 7.17 is explained primarily by geometry:
Flagship is an exact-geometry Llama copy (zero projection), Mini is a
3.43× width compression + head truncation + double ternary quantization.
Section 3 ranks the causes.

Alpha 0.02 is **defensible as a measured ceiling for transported deltas**
(pair1 sweep proves ≥0.05 destroys CE) and **indefensible as a hardcoded
constant with skipped gates** (pair2, final 2→1). The corrected config
(Section 5) sweeps backbone alpha against the owner instead of assuming
either 0.02 or 1.0.

---

## 1. BDC builder math walkthrough

File: `build_quillan_pairwise_bdc_wsp_47_9g8u.py`. Zero backprop by design
(L4–20). Donor files F: paths L55–60; Llama tokenizer path is the unsloth
**Instruct** snapshot L52–54 — consistent with JD's hash proof that
F: `llama.safetensors` IS Llama-3.2-1B-Instruct (sha256 `1FF795FF…`).

Donor specs L223–232: llama L16 H2048 F8192 nq32 nkv8 hd64 θ500k llama3-rope;
bitnet L30 H2560 F6912 nq20 nkv5 hd128 relu2; falcon L18 H2048 F8192 nq8
nkv4 hd256 θ1,000,042; phi4 L32 H3072 F8192 nq24 nkv8 hd128 LongRoPE partial
rotary (scaling loaded L233–250). Phi-4 donor file is pre-unfused
("unfused_llama_style", per PC header read), so no fused qkv/gate_up keys.

### 1.1 Seat donors (council)
`SEAT_DONORS` L76–81: phi4 seats 0–8, llama 9–17, bitnet 18–25, falcon
26–33 (9/9/8/8 = 34). Council population L1280–1387: per layer, per donor,
transport donor down/up into Quillan residual space via Q_res (L1321–1324),
randomized sketch `Y = A_down @ (B_up^T @ Ω)`, Ω ~ N(0,1) seeded
20261201 + 37i + seat_start (L1328–1335), QR + SVD of core, each seat gets a
rank-4 slice of singular components scaled `scale_e = 0.25/sqrt(op_norm)`
(L1343–1350), written as direct scaled ternary `round(clamp(w/scale,-1,1))*scale`,
scale = row mean |w| (L117–132). Swarm factors = 0.02 × SVD slices (L1359–1363).
Prism weights re-ternarized in place (L1374–1383). Note: seat slices overlap
cyclically (`sc = (s_idx*rank) % (S.numel()-rank+1)`, L1343) — seats from one
donor are shifted windows of one spectrum, not independent experts. Design,
flagged.

### 1.2 Calibration activations
24 hand-written sentences (L84–109), seq_len 16, token-aligned across donors
via token maps, all-valid mask (L252–283). Each donor streamed layer-by-layer
fp32 (L286–383): residual stream + MLP-mid activations + per-layer act RMS.
BitNet branch uses attn/ffn sub-norms and relu² (L320–342); others SiLU
(L356–363). **Total calibration tokens ≤ 24×16 = 384**, fewer after valid
mask. Every alignment object below — layer P, feature Q, PCA basis U_H —
is fit on ≤384 tokens. This is the single thinnest statistical foundation
in the pipeline.

### 1.3 Layer alignment P (outer OT)
`compute_layer_alignment_P` L416–444: Brownian distance correlation between
target/source layer residual distance matrices (double-centered, L407–413),
`dcor = max(0, val) − 0.12·|depth_t − depth_s|` (L431–434), Sinkhorn OT on
cost `1 − dcor`, eps 0.05, 35 iters (L436), sparsify top-2 source layers per
target, renormalize rows (L438–441). Sinkhorn L389–404: uniform marginals,
final row renormalization (breaks exact column marginal — acceptable for a
row-stochastic blend, noted).

### 1.4 Feature transport Q (inner OT)
`compute_signed_bdcorr_transport_Q` L447–529: signed dependence =
0.5·|dCor| + 0.5·|Pearson| on N ≤ 96 tokens (80 wide), sign from Pearson
(L466–475, L519–520). Wide dims (MLP >2560): top-64 Pearson candidates,
exact 1D dCor on candidates, top-32, weights `softmax(dep/0.06)·sign`
(L484–511). Residual dims: full dCor, Sinkhorn eps 0.06 15 iters, top-32,
renormalize, apply sign (L513–529). Q is therefore a **sparse signed
top-32 approximation** of a feature permutation/rotation — each target
feature is a signed convex-ish combo of ≤32 source features. Applied as
`Q @ W` / `W @ Q^T` via dense scatter (L532–546).

### 1.5 Weight transport + norm rescale
`_transport_linear` L554–561: `Wt = Q_out @ W_s @ Q_in^T`, then **rescaled to
the target tensor's Frobenius norm**: `Wt *= ||W_t_ref|| / ||Wt||`. Direction
comes from transport; amplitude is forced to base-donor amplitude. K/V:
input aligned by Q_res, then head-preserving resize — evenly spaced head
selection + evenly spaced head_dim index selection (L564–575), same norm
rescale (L685–692). Gate/up: Q_mlp out, Q_res in; down: Q_res out, Q_mlp in
(L694–696). Layer blend weighted by P top-2 (L675–698). **Norms (ln1/ln2)
are never transported** — pair merge keeps base donor norms verbatim
(L771, L812, L1574).

### 1.6 Ternary-first donor loading
`compute_donor_layer_dict` L600–652: non-BitNet donors are **ternarized
before transport** — 5-trit PTQTP + Hadamard-64, 3 planes, group 65,
act-RMS-weighted, 5 ITF iters (L578–597), reconstructed to float. BitNet
unpacked native ternary (L167–178): `w = (packed codes − 1) * weight_scale`.
⚠️ **Scale-direction conflict**: fixed projection divides
(`ternary / weight_scale`, donor_projection_fixed.py L214–225, citing
transformers BitLinear). BDC multiplies. One is wrong; if scale ≠ 1 the
error is scale² in effective weight. Must verify against reference before
any rerun (preflight gate in corrected config). BDC comment claims
"verified #1 on 'Paris'" (L168) — a generation check, not a numeric proof.

### 1.7 Alpha blending (the fusion law)
Everywhere: `W_eff = (1−α)·W_base + α·W_transported` (L730, L776–777,
L814, L1576–1578).
- Pair1 llama+falcon: α swept {0.02, 0.05, 0.08, 0.12}, CE gate on plain
  transformer, max ΔCE 0.05 (L1437–1441). PC result: base 6.2025,
  α0.02 → 6.1021, α0.05 → 6.5784, α0.08 → 7.7139, α0.12 → 11.8917.
- Pair2 phi4+bitnet: **no sweep** — hardcoded `0.98·base + 0.02·delta`
  chunkwise (L1574–1579), report `ce_gate: skipped_for_low_memory`
  (L1591–1595). `sweep_alpha_blend_layers(skip_ce=True)` also hardcodes
  0.02 (L766–784).
- Final 2→1: `skip_ce=True`, alphas=(0.02,) (L1698–1701). Hardcoded.
- Selection logic flaw L801–805: if no α improves CE but one is within
  max_delta and best_alpha still 0, it adopts that α anyway — "highest
  non-degrading" per docstring L16, but it can adopt a CE-worsening α.
  Pair1 didn't trigger it (0.02 improved); design risk stands.

Effective Mini backbone (base pair2, source pair1, L1653–1656):
phi4 0.98² = **0.9604**, bitnet 0.98·0.02 = 0.0196, pair1 total 0.02
(llama ≈0.0196, falcon ≈0.0004). Flagship (base pair1, source pair2,
L1657–1660): llama 0.9604, falcon 0.0196, phi4 ≈0.0196, bitnet ≈0.0004.
**The 4→2→1 is nominal; each model is ~96% one donor.** JD's donor law
(phi4+llama+bitnet+falcon = Quillan) is not what the math delivers.

### 1.8 Into Quillan geometry (populate)
`populate_oni_from_layers` L866–1030, three paths:
- **Exact geometry match → direct copy** (L912–927). Flagship: llama
  H2048 F8192 L16 kv512 = Flagship 16L/2048/8192 exactly. Zero projection
  distortion. Then 5-trit packed (L1001–1017).
- **U_H projection (Mini)** L928–980: shared orthonormal PCA basis
  `U_H [3072, 896]` = top-896 eigenvectors of summed residual Gram
  `C = Σ_l X_l^T X_l` over calibration acts (L830–847). ln folded:
  weights pre-multiplied by `ln · sqrt(3072/896)=1.852`, model ln set to
  1.0 (L932–937). Q/K/V heads evenly selected (14/24, 2/8), head_dim
  **leading slice `:64` of 128** (L947–953) — ⚠️ RoPE half-split pairs are
  (i, i+64); keeping dims 0–63 keeps one half of every rotary pair and
  discards the other. Rotation structure is destroyed, not truncated
  gracefully. MLP: top-4864/8192 neurons by `||gate_row||·||up_row||·||down_col||`
  (L962–968), shared index preserves SiLU pairing. o/down via U_H^T.
  Layer count: 32 phi4 layers → 24 via `round(i·31/23)` index selection
  (L1723–1726) — 8 layers dropped, no layer blending at this stage.
- **Dense fallback** L981–999: bilinear interpolate resize, RMS-matched
  (L850–863). Explicitly avoids oni corner-crop. Used only if U_H missing.
- Final pack: every backbone matrix → 5-trit PackedTernaryLinear,
  itf_iters=6 (L1005). Mini donors were already ternarized pre-transport
  (§1.6) → **double quantization** on the Mini path. Biases: donors have
  none (spec bias False all), packed bias zeroed (L1007–1008).

### 1.9 WTE handling
Mini: phi4 anchor projected `emb @ U_H` (L1043–1055), exact token-map rows
where available, subword-mean × 0.55·median-norm otherwise, global mean
fallback (L1060–1078). Specials 200000–200004 copied from phi4 chat specials
(endoftext/system/user/assistant), pad=bos=endoftext (L1080–1092).
ln_f: `sqrt(H_src/H)·(U_H²)^T ln_src` (L1098) — note U_H² elementwise,
not U_H^T; a variance-weighted projection, defensible for RMSNorm gains.
Flagship: llama anchor direct rows (H matches), subword composition,
specials from llama ids 128009/128000/128006 + 0.85/0.15 user/assistant
blends (L1110–1150). Tied lm_head = wte both (L1095, L1149).
Then cross-donor wte blend L1187–1278: per donor, orthogonal Procrustes
`P_d = U V^T` from SVD of normalized embedding cross-covariance on ≤12k
fit rows (L1214–1216), projected rows norm-matched to owner row norms
(L1225–1228), pair averages, 0.5/0.5 pair merge (L1244–1252), α candidates
{0.04, 0.02, 0.015} gated `CE ≤ before + 0.04`, first passing wins, else
revert (L1254–1274). Specials excluded (blend only [:200000]). This is the
one final-stage gate that actually ran — but on gate0 prompts only, and
α ≤ 0.04 means wte stays ≥96% anchor donor.

### 1.10 Stage flow
Stage A acts (cached, L1395–1411) → pair1/pair2 (L1414–1449, L1508–1604)
→ final 2→1 (L1607–1818): backbone populate, stage1 checkpoint save
(L1737–1762), stage2 wte blend + council/prism + bridge calibration +
gate0 CE (L1768–1777), metadata with all reports (L1786–1807). Resume
chunking everywhere; stale chunk reuse is a correctness hazard if donor
files change (delta chunks keyed by name only, L1555–1563, L1682–1685).

---

## 2. Diff table: BDC original vs oni original vs fixed projection

| Aspect | Oni original (185) | BDC builder (47, ran on PC) | Fixed projection (Dec 19) | Verdict |
|---|---|---|---|---|
| Target geometry | mini 6L F1792 H896, main 12L (L80–85) — wrong vs canonical 24L F4864 | canonical via owner_config; Mini 24L/896/4864, Flagship 16L/2048/8192 | canonical Mini hardcoded (L31–33) | Oni bug fatal; BDC/fixed correct |
| Alignment fit | ridge solve vs sliced compiled embedding, ridge 1e-2·mean\|X\| negligible, no centering (L271–277) | activation BDCorr+Sinkhorn Q/P, ≤384 calib tokens | centered ridge 1e-3·trace/D vs canonical Mini wte, 30k rows (L51–63) | Oni bug; BDC design-thin data; fixed sound |
| Matrix resize | lowrank_resize truncates to first 128 rows/cols, zero-pad (L313–338) — 97% zeros | Q-transport + norm rescale; U_H PCA projection; bilinear fallback explicitly anti-corner-crop (L850–863) | exact P^T W Q^T q/o; head/neuron selection (L73–126) | Oni fatal bug; BDC/fixed no corner-crop |
| K/V GQA | target (H,H) MHA assumption (L359–365) shape-fails canonical | head-preserving resize (L564–575); Mini head select + hd leading-slice (L947–953) | kv-head selection, SVD fallback falcon hd256 (L83–98) | Oni bug; BDC hd-slice bug-risk; fixed correct |
| FFN intermediate | unmapped, corner-crop | Q_mlp transport; Mini top-4864 neuron select shared (L962–968) | shared neuron select top-4864 by norm sum (L100–112) | Oni bug; both fixes preserve pairing |
| Norms/biases | dropped | base norms kept, transported norms ignored; ln folded + set 1.0 Mini (L932–937); biases zero (donors none) | mapped via P^T / selection (L113–122) | Oni bug; BDC design choice unmeasured; fixed complete |
| Specials 200000–4 | zeroed/fresh-init | copied from anchor donor chat specials (L1088–1092, L1143–1147) | preserved exact from Mini, asserted (L145–157) | BDC design (donor specials); fixed safest |
| Donor pre-quant | none (fp read; bitnet packed read as float — bug) | non-bitnet ternarized pre-transport, backbone re-packed = double quant (L627–633, L1005) | fp32 projection; bitnet unpack divide-by-scale (L214–225) | Oni bug; BDC design cost unmeasured; scale-direction conflict BDC× vs fixed÷ unresolved |
| Phi-4 fused keys | KeyError (separate keys assumed) | donor file pre-unfused, separate keys OK | runner splits fused qkv/gate_up (donor_build_421 L91–99) | Oni bug; BDC depends on PC unfused file; fixed robust |
| Pair structure | pair-mean of pair-means = flat mean | base+α·transport, α=0.02 → 96% one donor (§1.7) | flat donor mean, backbone α=1.0 replacement (runner L108–122) | Both extremes unmeasured at final step |
| Alpha gates | embed α0.50 cap0.35 frozen (L76–77) | pair1 swept+gated; pair2/final hardcoded 0.02 skipped; wte α≤0.04 gated gate0 | embed α0.50 cap0.35 inherited; backbone no α, no CE gate in runner | Nobody has gated the final backbone blend |
| Layer mapping | round(i·(n_d−1)/(n_o−1)) (L369) | BDCorr P top-2 blend in pairs; final index-select 32→24 / 16→16 (L1723) | round index per donor (L129–130) | BDC richest; final-stage drop unmeasured |
| Council/prism | not in script | seat donors + direct ternary + swarm 0.02 (L1280–1387) | untouched sovereign tensors asserted (L183–205) | BDC only; fixed preserves shipped council |
| Verification | verify strict=False masks keys | ternary audit, gate0 CE in metadata (L1786–1807); chunk resume name-keyed | shape/param/specials/sovereign asserts (L183–208) | Fixed strongest; BDC gate0-only |

What changed Dec 19 vs what it came with, plainly: the fixed projection
replaced oni's broken geometry/corner-crop/MHA/dropped-norms with exact
maps and selection, kept oni's embed α/cap and flat-mean pair structure,
and did **not** adopt BDC's activation transport, ternary-first loading,
seat council, or α=0.02 fusion. It is a third design, not a patch of BDC.
Its unmeasured extremes (backbone α=1.0, embed α=0.50) are exactly what
BDC's pair1 sweep warns against for transported weights — though fixed
projection weights are exact-map, not sparse-transport, so the warning
transfers only partially. That is an empirical question, hence the sweep.

---

## 3. Why Mini gate0 CE 42.88 vs Flagship 7.17 — ranked hypotheses

Evidence anchors: PC cold-start diagnostics gate0_ce mini 42.8842,
flagship 7.1701. Flagship header 1,574,105,845 params 16L/2048/8192;
Mini 599,064,677 verified.

1. **Geometry compression (dominant).** Flagship = llama exact copy path
   (L912–927): same L16 H2048 F8192 kv512, no projection, only 5-trit pack
   + 2% garnish. Mini = phi4 H3072→896 (3.43×), F8192→4864 neuron select,
   L32→24 layer drop, nq24→14, nkv8→2. Every Mini tensor passes through
   U_H rank-896 bottleneck fit on ≤384 tokens. CE 42.88 ≈ near-uniform
   over large vocab (ln 200005 ≈ 12.2; 42.9 is far worse than uniform —
   actively wrong logits, scale/sign damage, not just information loss).
2. **Head_dim leading-slice RoPE breakage.** hd128→64 via `:64` (L947–953)
   destroys rotary pairing (§1.8). Attention positions scramble; Flagship
   hd64 exact. Plausible contributor to worse-than-uniform.
3. **ln folding scale.** ln·sqrt(3072/896)=1.852 folded into q/k/v/gate/up,
   ln set 1.0 (L932–937). If residual RMS after U_H projection doesn't
   shrink by exactly sqrt(H/H_src) — PCA top-896 captures disproportionate
   variance, so it shrinks less — activations overshoot layer after layer.
   Compounding over 24 layers. Unmeasured in code; no RMS check post-fold.
4. **Double ternary quantization.** Phi4 ternarized pre-transport (L627–633)
   then backbone 5-trit packed (L1005). Flagship llama also double-quantized
   though — same treatment, CE 7.17 — so this alone doesn't explain 42.88;
   it amplifies 1–3. Ranked below geometry.
5. **Alpha garnish is not the cause.** 96% phi4 base; α0.02 deltas are
   norm-matched (L554–561) and small. Pair1 sweep shows α0.02 *improved*
   CE in llama space. Mini damage is in populate, not fusion.
6. **WTE anchor projection.** Mini wte = phi4 emb @ U_H (L1051–1055),
   tied head. If U_H basis (residual PCA) misaligns embedding geometry,
   logits inherit the error. Wte blend α≤0.04 can't repair. Flagship wte
   direct llama rows. Contributor, entangled with #1.
7. **Specials from phi4 chat tokens** (L1088–1092): pad=bos=endoftext row.
   Gate0 prompts unlikely to hinge on specials; minor.
8. **Calibration thinness** (≤384 tokens) degrades U_H/Q/P estimates
   globally; Flagship needs none of them for backbone. Amplifier of #1.

Unknowns declared: gate0 prompt set/CE protocol not in VM (quick_gate0_ce
imported L71, defined in build_quillan_oni_wsp_fulldepth, not audited);
whether PC run used exactly this builder revision (chunk resume could mix
revisions); U_H variance-captured fraction unrecorded; post-fold RMS
unrecorded. Hypotheses 2–3 are code-evident mechanisms, magnitudes unmeasured.

---

## 4. Alpha analysis

**Is 0.02 defensible?** As a ceiling for BDC transported deltas: yes,
measured. Pair1: α0.02 ΔCE −0.1004, α0.05 +0.3759, α0.08 +1.5114,
α0.12 +5.6892 — cliff between 0.02 and 0.05. Sparse top-32 signed Q
transport + norm rescale produces directionally-useful but geometrically
distorted weights; small α is a perturbation, large α is corruption.
As a universal constant: no. Pair2 (phi4+bitnet, different geometry gap
3072↔2560, relu2↔silu, ternary-native source) and final 2→1 (cross-pair,
different base) never measured. Hardcoding 0.02 there is schedule pressure
(low memory), not evidence. Also α interacts with base choice: 0.02 of
transported falcon into llama ≠ 0.02 of transported llama into phi4.

**What α should mean in corrected build:** backbone blend vs owner Mini,
`W = (1−α)·W_owner + α·W_donor_mean`, swept {0, 0.02, 0.05, 0.1, 0.2,
0.35, 0.5, 1.0}; embed α swept {0, 0.04, 0.1, 0.25, 0.5} cap 0.35.
Fixed-projection weights are exact-map (not sparse transport), so optimal
α may be far above 0.02 — or projection damage (3072→896 etc.) may cap it
low. Measure, don't inherit.

**CE gate protocol:** frozen held-out split, seq512, pure CE, same pipeline
as re-baseline 5.5782 / anchor 5.4497 (comparable numbers); gate0 reported
separately, never sole gate (24-prompt-class evals are noise); selection =
highest α with held-out ΔCE ≤ +0.05 AND anchor ΔCE ≤ +0.05 AND
non-looping generation AND finite logits; full sweep table published in
report; skipped gate = invalid build, rerun chunked (memory is an
engineering constraint, not a waiver). Kill: non-finite, specials changed,
params ≠ 599,064,677, chosen-α merged CE > best donor + 0.05 (substrate
audit), looping at chosen α.

---

## 5. Corrected merge config proposal

File: `~/workspace/quillan-v56-work/donor-merge-corrected-config-2026-12-19.json`
`launched: false`, **sha256
`3b306326bc96a6f37677f0c7b1dcfa430cf7b954e47e36669ee9691b99c8f0ea`**
Awaiting JD exact-hash approval + Llama-Instruct arrival in VM. No merge run.

Key corrections vs void `122f7068…`: llama = Instruct (hash-proven);
backbone α sweep vs owner (was α=1.0 silent); embed α sweep (was 0.50
frozen); CE gate protocol with kill criteria (was none in runner);
preflight gates — bitnet scale-direction verification, llama header/sha,
falcon variant confirm; no donor pre-ternarization in arm A, 5-trit pack
measured separately arm B; head_dim pair-preserving rule; ln mapped not
folded-to-1 unless A/B; calibration ≥512 sentences seq≥128 if BDC
transport arm ever rerun.

## 6. Declared unknowns

- BitNet weight_scale direction (multiply BDC vs divide fixed) — unresolved,
  preflight-gated.
- Falcon Base vs Instruct — JD confirm owed; shapes identical.
- PC builder revision vs VM copy; chunk-resume mixing possible.
- gate0 protocol/prompts; U_H variance captured; post-fold RMS.
- Whether exact-map projection at α→1 beats BDC α=0.02 substrate — the
  sweep exists to answer this; no claim made here.
- Flagship 1.47B label vs header 1,574,105,845 — label wrong, fix on
  public surfaces separately (not this audit's scope to edit).
