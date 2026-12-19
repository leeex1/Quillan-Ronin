# Donor Grab + Projection Fix Report — 2026-12-19

JD direction 10:47 AM EST: grab four donors, fix broken projection, move fast.
No Colab/training touched. No merge build run. Originals untouched.

## Donors (HF API verified 2026-12-19)

| Donor | Repo | Revision | License | Weights | Geometry |
|---|---|---|---|---|---|
| phi4 | microsoft/Phi-4-mini-reasoning | 0e3b1e2d02ee478a3743abe3f629e9c0cb722e0a | MIT | 7,672,066,216 B (2 shards) | H3072 F8192 L32 heads24 kv8 head_dim128 vocab200064 |
| llama | meta-llama/Llama-3.2-1B | 4e20de362430cd3b72f300e6b0f18e50e7166e08 | Llama 3.2 Community | 2,471,645,608 B | H2048 F8192 L16 (gated) |
| bitnet | microsoft/bitnet-b1.58-2B-4T | 04c3b9ad9361b824064a1f25ea60a8be9599b127 | MIT | 1,178,623,988 B | H2560 F6912 L30 heads20 kv5 head_dim128 vocab128256, relu2 |
| falcon | tiiuae/Falcon3-1B-Base | cb37ef3559b157b5c9d9226296ba01a5162da1f7 | other (Falcon LLM License) | 3,338,836,632 B | H2048 F8192 L18 heads8 kv4 head_dim256 vocab131072 |

- **Llama BLOCKED in VM (checked twice)**: gated=manual, resolve HTTP 401.
  No HF_TOKEN env, no ~/.cache/huggingface/token. A saved huggingface.co
  website login exists in Secure Vault (metadata only, c***ex) but that is
  browser sign-in, not an API token this lane can use. JD says access is
  granted on his account — unblock is one of: (a) JD creates HF read token
  and supplies via secure API-access flow, (b) browser lane signs in with
  saved login and creates token (account action, JD approval), or
  (c) copy F:\quillan_cache\donors\llama.safetensors into workspace.
  No mirror used.
- **Falcon variant**: Base chosen — no Instruct mention in JD records, Dragon
  is Falcon3 base. Shapes identical either way; JD confirm before build.
- Total all four = 14.66 GB (JD estimate ~10 GB was low; phi4 alone 7.67 GB).
  Downloading phi4+bitnet+falcon = 12.19 GB to donors/. VM bandwidth measured
  ~2.3 MB/s aggregate cap (single range 2.56 MB/s; 8 parallel ranges worse,
  2.07 MB/s; hf_transfer/xet stalled anonymous). Sequential single-stream is
  fastest here: ETA ~90–110 min from 10:56 AM EST. sha256 recorded on completion
  (section below, filled when download lands).
- Tokenizer coverage (exact string match vs Mini reachable ids <200000):
  phi4 200,000/200,000 = 100% (Mini tokenizer IS the Phi union), bitnet
  103,245 = 51.6%, falcon 77,988 = 39.0%. Token maps rebuilt from vocabs;
  PC union maps not needed.

## What was broken in projection math (beyond 6L/FFN1792 geometry)

Script: ~/workspace/user/files/oni_four_donor_transfer_185_ta2a.py
1. **Corner-crop SVD (fatal)**: `lowrank_resize` truncated every matrix to its
   first 128 rows AND cols before SVD, then zero-padded. Gate (4864×896) came
   out nonzero only in a 128×128 corner; ~97% of FFN/attn weights zero. This
   alone explains "didn't exactly work."
2. **MHA assumption**: c_attn sliced H/H/H (2688 rows) vs canonical GQA
   896+128+128=1152. Copy would shape-fail against shipped Mini.
3. **FFN intermediate space unmapped**: gate/up output (8192) and down input
   had no projection; fell into corner-crop. SwiGLU neuron pairing destroyed.
4. **k/v output space unmapped**: out_d≠donor_dim ⇒ no P map, corner-crop to
   (896,896) instead of GQA (128,896).
5. **Alignment target wrong space**: first-896 slice of a wider compiled
   embedding, not canonical Mini wte coordinates.
6. **Ridge dimensionally negligible + no centering**: 1e-2·mean|X| ≈ 1e-4 vs
   XTX entries ~1e2. Embedding means unmodeled.
7. **Norms/biases dropped**: donor ln/bias never mapped; fresh-init kept.
8. **Specials zeroed then fresh-init** instead of preserving Mini rows.
9. **Pair merge = flat mean** when all donors present (pair-mean of pair-means);
   4→2→1 is nominal, not weighted. Kept, flagged.
10. **Embedding double-dilution**: cap 0.35 then alpha 0.50 ⇒ max move
    0.175× owner row norm. Alphas frozen per instructions; JD may raise.
11. **BitNet packed ternary unread**: gate is uint8 (1728,2560)=6912/4 packed
    2-bit + weight_scale; script would read packed bytes as float weights.
    Fixed: unpack_bitnet (transformers pack order), effective W=ternary/scale,
    roundtrip-tested. Sub-norms (attn/ffn) exist; not mapped, flagged.
12. **Phi-4 fused tensors**: qkv_proj (5120,3072) + gate_up_proj (16384,3072);
    script's separate q/k/v/gate/up keys would KeyError. Runner splits fused.
13. verify() strict=False masks missing/unexpected keys; read_rows silently
    substitutes row 0 for invalid ids; rotary mismatch (phi partial-rotary
    0.75, falcon rope_theta 1e6, bitnet relu2 vs Mini silu) unaddressed —
    inherent to weight projection, audit CE will show cost.

## Fixes (build copy only)

- `~/workspace/quillan-build/donor_projection_fixed.py`: canonical geometry
  H896 F4864 L24 kv128 vocab200005 params 599,064,677; q/o exact PᵀWQᵀ;
  k/v kv-head selection (SVD fallback falcon head_dim256); gate/up/down
  shared SwiGLU neuron selection top-4864; norms/biases mapped; centered
  ridge 1e-3·trace/D (flagged change); alignment vs canonical Mini wte;
  specials preserved exact; assemble() asserts writable shapes, sovereign
  tensors unchanged (sha), total params exact.
- `~/workspace/quillan-v56-work/donor_build_421.py`: ready-to-fire runner
  (token maps from vocabs, align 30k, pair merge, assemble, save safetensors).
  Refuses unapproved config; llama missing = hard stop unless explicit
  --allow-missing-llama degraded flag.
- Tests `~/workspace/quillan-build/tests/test_donor_projection_fixed.py`:
  **PASS** — alignment recovers linear map; all 4 donor geometries project to
  exact target shapes with >99% nonzero rows/cols (corner-crop regression);
  embedding specials exact + alpha/cap bound; canonical Mini ckpt shapes and
  599,064,677 params verified against real safetensors header.

## Build config (awaiting JD exact-hash approval)

`donor-build-421-config-2026-12-19.json`, launched:false
**sha256 122f70685ffd05eb3f437c4f2b25d9555207391a8d205ef3ddffb4d8bb39a6a1**
Pairs phi4+bitnet / llama+falcon, alphas frozen 0.50/0.35, ridge change flagged,
allow_missing_llama=false. Approving this hash fires merge only — no training.

## Download sha256 (complete 2026-12-19 12:36 EST, sizes exact vs HF API)

- phi4/model-00001-of-00002.safetensors 4,903,637,712 B
  sha256 a0c24f128e33afb9e406915229af56171e0a2353bc78c1ea1b5260a36b3e6707
- phi4/model-00002-of-00002.safetensors 2,768,428,504 B
  sha256 b4bfcc826b3c637333c6bd24b0dfe38fffd45eff7f4718df454366e875a12415
- bitnet/model.safetensors 1,178,623,988 B
  sha256 8143ae115ed6babe5e5ada8fb8c5b769d8f417802b2db042ad98b4f7ed73975b
- falcon/model.safetensors 3,338,836,632 B
  sha256 9c2c3117923ab2e22e8d07a92cd8fd069ce70a8b1c8557894194bbfd8fcee196
- llama: not downloaded (gated, above). Config/tokenizer for all three
  downloaded donors present in donors/{phi4,bitnet,falcon}/.
- Real layer-0 dry projection for phi4/bitnet/falcon through fixed module:
  exact target shapes (q 896x896, k/v 128x896, gate/up 4864x896,
  down 896x4864). BitNet ternary magnitude (~1/scale) is far larger than
  bf16 donor weights; build must log per-role norms vs Mini originals and
  audit CE before any adoption — alignment P/Q scaling should absorb most,
  unverified until build.

## Honest time estimate once approved (+ llama supplied)

- Merge build CPU: alignment 4×(30k×D solves) ~2–5 min; projection
  24 layers × 4 donors, largest matmuls 8192×3072×896-class ~24×4×~10 GFLOP
  ≈ 1 TFLOP total ⇒ ~10–25 min on this VM (shared CPU). Assemble+save ~2 min.
- CE audit (merged vs best donor, held-out slice, CPU): donors bf16 1–3.8B
  forward on slice ~15–40 min; merged Mini ~5 min. GPU would cut to minutes
  but Colab lane is busy/forbidden here.
- Total: **~30–70 min** merge+audit after llama lands. Download is the long pole.
