# Full ternary merge 4e8da9a3 — diagnosis v2 + corrected local-first construction
# 2026-12-21, PREP ONLY. No launch/training/Colab/push/publish/upload. Originals untouched.

Supersedes the parallel same-evening diagnosis
(`full-ternary-merge-4e8da9a3-diagnosis-2026-12-21.md`, SHA256
04ddc052bfe000b22d6c5802006f8f5b4d31c6d7dafa166fc9a21488b426856e) and fix config
(`full-ternary-merge-fix-config-2026-12-21.json`, SHA256 a4ce3b7c…): that draft's
BitNet unpack "fix" is wrong-direction (see §3) and it does not cover ledger
falsity, pairing destruction, cross-donor basis misalignment, or local-first
construction. JD: Colab unreliable, merge not right, keeps failing. Verdict:
JD is right on both. Colab lost the artifact; the merge math was not the plan.

Sources read: plan (SHA256 92b8a7d0…c129), runner
`full_ternary_merge_4e8da9a3_run.py` (SHA256
d6397fa11e226f7093ec9ab8502abf9e14124f5f39ea02579e13490f391be466),
merge.log / eval.log / merge_summary.json / ledger.jsonl (1,046 lines on disk;
summary claims ledger_rows 1047 — off by one, trailing newline), union
checkpoint header (7,481 tensors / 665,048,805 params, read locally),
donor tensor stats sampled locally, union tokenizer maps.

## Verbatim failure numbers (from logs/handoff)

- Ledger entered: phi4 3,836,021,760; llama 1,235,814,400; falcon
  1,669,408,768; bitnet 849,787,090 (packed-byte count, not true params).
- Embed missing rows 0. Destination 7,481 tensors, 665,048,805 params ≤700M.
- Ternary audit: 5,594 matrices, 24 bad, all `model.h.N.moe.c_proj.weight`.
- Eval: missing 5 / unexpected 22 keys; CE NaN ×4 (like/union × held/anchor);
  generation looping 6/6 (`!!!!…`); OOD first item looping.
- GPU L4, credits 190.73 → 189.64, usage 0.00/hr after, no active sessions.
- Merged artifact stayed on stopped Colab session, NOT downloaded. Only
  ledger/logs survived. `dest_shapes.json` and the eval code were never saved
  locally, so missing/unexpected key NAMES and the exact eval audit definition
  are unrecoverable from what exists. That is a process failure, not a detail.

## 1. Exact NaN source: RMS-to-1 normalization × fan-in (primary, sufficient alone)

`merged_module`: every aligned donor module forced to RMS exactly 1.0
(`A/(A.pow(2).mean().sqrt()+1e-9)`), then 0.25 vote over triangular layer
weights. Layer-weight row sum-of-squares: phi4 0.0705, llama 0.1411, falcon
0.1254, bitnet 0.0753 (effective layers blurred per destination layer:
14.2 / 7.1 / 8.0 / 13.3). Combined pre-requant RMS ≈ 0.161; requant
γ≈0.173, nonzero fraction ≈0.59, destination backbone RMS ≈ 0.133 for EVERY
module type.

Native scale measured locally (layer 0, sampled): donor q/gate/down RMS
0.011–0.065; existing union checkpoint c_attn RMS 0.0099 (L0) / 0.0153 (L12),
c_fc 0.0047, c_proj 0.0785–0.0970, attn c_proj 0.0875, wte 0.291.
Runner destination ≈0.133 is ~9–13× c_attn native, ~27× c_fc native.

Fan-in arithmetic: projection output RMS ≈ sqrt(fan_in)·W_rms·x_rms.
Attn/FFN-in: sqrt(896)·0.133 ≈ 3.98× input RMS per projection. Q·K logits
RMS ≈ sqrt(64)·(3.98²)/sqrt(64) ≈ 15.8 → saturated softmax. FFN: gate/up
outputs RMS ≈3.98, SiLU(gate)·up product RMS order 10+, down output factor
sqrt(4864)·0.133 ≈ 9.26× that. Residual stream multiplies layer over layer;
bf16 overflow (max ~3.4e38) within the 24-layer stack → inf−inf → NaN CE,
`!` looping (argmax collapse). No other bug is needed to explain NaN.

Embeddings same bug: each donor embed RMS-normalized to 1 before vote
(native embed RMS: phi4 0.172, llama 0.021, falcon 0.0041, bitnet 0.880 —
a 215× spread erased), coverage-weighted 0.25 per donor (coverage dist:
126,303 rows 1 donor, 39,621 rows 2, 48,828 rows 3, 58,896 rows 4), requant
per row. Tied head then multiplies exploded hidden by ~0.4-RMS rows.

Norms: donor ln gains RMS 0.018–0.215 (final norm 0.10–2.37), projected
through PCA basis as if gain vectors were activations, eigenvector signs
arbitrary per donor (votes can cancel), then mean-abs normalized to 1.
Direction is noise even where magnitude lands near destination ln RMS ~1.0.

## 2. Ledger is false: 61 tensors / 268.7M params never read

Ledger claims every tensor `entered_params = params, folded_params = 0`,
destination generic string `surgical_merge_or_residual` for all 1,047 rows.
Cross-checking runner code paths: 61 tensors are never read —
Falcon `lm_head.weight` (131,072×2,048 = 268,435,456 params, the untied head
the plan explicitly routes to residual seats; runner comment says "Falcon head
residual later", never done) and all 60 BitNet sub-norm tensors
(attn_sub_norm + ffn_sub_norm ×30 layers, 284,160 params; plan: transplant,
never silu-substitute silently). Total unread 268,719,616 params.
BitNet ledger total 849,787,090 counts packed bytes (4 trits/byte) as params.
"100% accounted/entered" was asserted, not proven. FAIL by plan's own gate.

## 3. BitNet unpack row-scramble (parallel draft's fix is wrong)

Packed shape is (out/4, in): e.g. q_proj (640, 2560), true (2560, 2560).
Proven unpack (donor_projection_fixed.py, Dec 19): byte row r holds rows
r, r+640, r+1280, r+1920 at shifts 0,2,4,6 → `out[i*rows:(i+1)*rows] =
((packed>>(2i))&3)-1`, effective = trit / weight_scale.
Runner instead stacks planes per packed row and reshapes: rows become
[plane0 r0, plane1 r0, plane2 r0, plane3 r0, plane0 r1, …] — a row
permutation of the true matrix. Gate/up share the permutation (both 1728
packed rows) but down_proj columns are not permuted to match, and q (640)
vs k/v (160) permutations differ → head and neuron pairing broken for BitNet.
The parallel diagnosis proposed stacking on last dim / reshape(rows,
packed_cols*4) — that treats packing as along columns, which is false for
this checkpoint. Do not use that fix.

## 4. Pairing destruction in group_sum (all donors)

`group_sum` sorts rows (or columns) by norm descending and round-robin
averages into destination bins — independently per module. Gate rows, up
rows, and down columns get three different permutations: FFN neuron identity
(gate_i, up_i, down_:,i) is destroyed. Same for q/k/v rows vs o columns and
RoPE pair structure. Averaging norm-sorted unrelated neurons is extraction-
grade folding, not surgical matching. WSP4 Hungarian matching does not exist
in the runner. Layer map is all-to-all triangular blur (floor 0.02, every
source layer into every destination layer): depth specialization averaged
away before the vote even starts.

## 5. No cross-donor basis alignment

Basis per donor = top-896 eigenvectors of its own embed covariance
(merge.log eig top/bottom: phi4 6.573/0.00350, llama 0.00489/0.000259,
falcon 0.0215/0.00170, bitnet 16.61/0.336). PC axes of different donors are
not the same semantic directions, signs arbitrary, no Procrustes, no shared-
token anchoring, no calibration activations. The 0.25 vote averages matrices
expressed in four unrelated coordinate systems. Even with scale fixed, this
is noise averaging, not knowledge transfer. WSP3 as planned (Procrustes)
was not implemented; PCA was labeled as it.

## 6. WSP verdict: labels vs written weights

Runner is hand-written code and did write destination weights — but program
by program against plan:
- WSP0 ledger: written, false (§2).
- WSP1 quantize: quantize→immediately dequantize; all merging in FP.
  "Quantized ternary first" is a roundtrip, not a ternary merge substrate.
  No native shock gate run.
- WSP2 LittleBit: absent. Comment only; scaffold is hash-seeded randn.
- WSP3 basis align: PCA, no Procrustes (§5).
- WSP4 match: absent; norm-sort folding (§4).
- WSP5 trit-vote: absent; FP vote of RMS-normalized dequantized matrices,
  requantized at destination.
- WSP6 scaffold: 7,335 of 7,481 tensors (62,033,637 params beyond
  embed+attn+moe backbone 603,015,168) filled hash-random randn·0.02
  requantized, constants, or zeros. moe_gate.weight constant 0.05/896 →
  requantizes to all-+γ (γ≈7.5e-5); pull_gate.prior 0.05; router/pull_gate/
  experts/prism random, not donor-seeded; oscillator/prism/swarm claims
  unimplemented. Biases zero (correct per plan).
- WSP7 retention/ablation: absent; never reached, CE NaN first.

## 7. 24 moe.c_proj ternary flags: audit-definition mismatch, unprovable either way

Runner construction requantizes per row, so every requantized matrix is
{-γ_r,0,+γ_r} per row by construction in FP; bf16 storage keeps exactly
those three values per row. Runner's own audit (global unique count >10000)
cannot flag c_proj (896 rows → ≤2,688 uniques) and would flag c_fc
(9,728 rows → up to 29,184); it reported bad=24 anyway, and eval's separate
per-row audit flagged the 24 c_proj. Eval audit code was not saved and the
artifact was not downloaded, so the flags cannot be reproduced or refuted.
Conclusion: audit definition was not pinned in config, artifact lost —
ternary claim unproven. Corrected design pins audit definition + γ sidecar.

## 8. Missing 5 / unexpected 22 keys

Names unrecoverable (eval code + dest_shapes.json not saved). Destination
shapes evidently derived from union checkpoint header (7,481 keys /
665,048,805 params verified locally from header). Eval model presumably
defines buffers/tied head (lm_head tied to wte) and possibly renamed aux
modules. Corrected design: key-set equality gate with names printed, before
any construction spend.

## Corrected construction — local VM first, Colab only where proven necessary

VM facts: 4 CPU, 7.8GiB RAM, 45GB disk free, donors already local (14GB),
numpy 1.26.4 + scipy 1.11.4 present, torch/safetensors NOT installed.
Construction is matrix algebra, not training: numpy-only, streaming,
checkpointed per gate. Estimated projection FLOPs order 10–20 TFLOP fp32 →
tens of minutes on 4-core BLAS (estimate, not a promise), resumable shards.
Colab is not needed for construction and must not hold the only artifact.
GPU is justified only for donor-native shock + retention/ablation forwards
(4 donors ~7.6B params × ≥200 probes), as a separate exact-hash stage after
the local artifact exists and is hashed; upload is a copy, results download,
local original never leaves.

Binding order preserved: hand-code WSP → FP donors quantized BitNet ternary
native first → scaffold fixes pre-merge → surgical map → single ternary-only
cold start, 100% each donor → ledger/retention/ablation proof → core bind
only after merge proof. No slice/garnish, no training incomplete merge.
Mini cap 700,000,000; target 665,048,805; union vocab 273,648.

### Gates (kill = stop, report verbatim, new exact hash; no push-through)

- G0 keys/shapes: dest_shapes.json derived from union header, saved + hashed
  locally; destination key set == eval model key set exactly (missing 0,
  unexpected 0, names printed on failure). Eval/audit code saved + hashed.
- G1 ledger truth: every donor tensor classified with real destination +
  transform; entered+folded = total with folded energy quantified; Falcon
  lm_head and BitNet sub-norms explicitly routed; BitNet true param count
  (unpacked) reported alongside packed bytes. Unread tensor = kill.
- G2 donor ternary native: per-row γ×1.35 trits, unique ⊆{-1,0,1}, γ finite;
  BitNet unpack block-plane order (§3) with shape asserts per module and
  unit check vs proven unpack on one matrix (max abs diff reported).
  Native shock ≤1.0 nat is a GPU-stage gate; construction does not claim it.
- G3 basis alignment: shared-token anchor (58,896 tokens in all 4 donors)
  Procrustes rotation of each donor PC basis into consensus basis, sign
  canonicalized; alignment residual per donor logged; residual above
  predeclared bound = kill, not vote-anyway.
- G4 pairing-preserving map: one neuron permutation per donor layer applied
  identically to gate rows, up rows, down columns; one head permutation for
  q/k/v rows + o columns, RoPE pairs intact; matching by weight-signature
  greedy (Hungarian 8192×4864 per layer is not CPU-feasible; method declared,
  unmatched neurons folded to expert residual seats with captured-energy
  logged per layer). Layer map banded: each source layer → primary dest
  layer ±1 only, weights sum 1 per source layer, no all-to-all blur.
- G5 scale preservation (the NaN fix): NO RMS-to-1 anywhere. Destination
  module RMS target = donor native RMS × sqrt(src_fan_in/dst_fan_in),
  vote in γ-normalized trit space, then rescale to target RMS before
  requant; embed row norms preserved per coverage class; ln gains by
  quantile-mapped donor gain distribution (positive, distribution logged),
  never PCA-projected; biases zero; moe_gate/pull/router donor-seeded.
  Per-layer pilot first (layers 0, 12, 23): module output RMS on sampled
  embed-row hidden vectors within [0.5, 2.0]× native donor output RMS,
  finite, ternary per-row exact — pilot fail = kill before full build.
- G6 scaffold donor-seeded: expert lora/swarm + prism seats from SVD of
  per-layer donor residuals (merged − donor-aligned), LittleBit dual-sign
  latent factors requantized ternary; hash-random forbidden. Aux matrices
  either donor-derived or declared OFF-zero with forward-path audit listing;
  OFF modules are labeled inert, never claimed implemented.
- G7 artifact preservation: shard per destination layer written locally as
  built, SHA256 manifest updated per shard, resume from manifest; final
  artifact + γ sidecar + ledger + logs local and hashed before any eval.
  Nothing exists only on a remote session, ever again.
- G8 finite/ternary/scale audit on local artifact: per-row values exactly
  {-γ_r,0,+γ_r} vs stored γ sidecar (bad rows reported by name), all finite,
  params ≤700M, per-module RMS vs G5 targets within predeclared tolerance,
  hidden-RMS-per-layer probe finite and ≤10× embed RMS before CE.
- G9 retention/ablation (separate GPU exact-hash stage, design only here):
  per-donor ≥200 probes, overlap-0 vs training/OOD asserted; score FP donor,
  ternary-native donor, merged; retention ≥90% of ternary-native each donor;
  ablation = rebuild locally with that donor neutral-voted (construction is
  local and repeatable), ΔCE ≥0.02 nat worsening each donor; merged CE
  finite and better than Phi-slice baseline ~5.84 like-for-like, OOD-50 >0,
  48-token non-looping ≥2/3. Any fail = not a proper merge, labeled FAIL.
  No retention proof = no proper-merge claim, regardless of construction.

### Honest limits

Lossless 4-donor storage in 0.7B remains impossible; 100% = accounted +
entered + load-bearing + retention per plan. FFN folding 8192→4864 and
expert-seat capacity (34×rank4/layer) bound residual capture; G4 energy
logs + G9 retention decide, not adjectives. Weight-signature matching is
weaker than activation matching; if G9 fails, next lever is calibration-
activation matching on GPU under new hash — not training around it.

Config draft: `full-ternary-merge-fix-v2-config-2026-12-21.json`
(canonical JSON, SHA256 in report-back). Launch requires JD exact-hash
approval. Nothing launched, no Colab, no credits, originals untouched.
