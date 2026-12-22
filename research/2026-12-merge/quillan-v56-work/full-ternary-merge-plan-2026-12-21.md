# Full Ternary Merge Plan — REVISED 2026-12-21 (hand-coded WSP lead)

**PREP ONLY. No launch/training/Colab/credits/push/publish/adoption.**
JD Dec21: hand-code weights. WSP programs lead — deterministic hand-written
weight-space programs construct cold start; training only binds after merge
gates pass. FP donors quantized BitNet ternary first, surgical map not
extraction, single ternary-only cold start, ledger/probes written, scaffold
fixed pre-merge, BitNet + LittleBit used right per papers corpus.

## Hand-coded WSP programs (write + hash before any launch)

| Program | Hand-written function | Inputs → outputs | Proof |
|---|---|---|---|
| WSP0 ledger | `ledger(donor)->rows` iterate safetensors, classify layer/module | donor files → JSONL 100% tensors | entered+folded=total, unmapped=fail |
| WSP1 BitLinear quantize | `gamma=1.35*mean(abs(W),row); T=clip(round(W/gamma),-1,1)`; INT8 per-token act `round(x*127/maxabs)` | FP donor native → trits+gamma | unique⊆{-1,0,1}, shock≤1.0 nat |
| WSP2 LittleBit residual | SVD latent factorization minority/residual: `R≈U diag(s) V^T`, dual sign vectors latent factors, requantized residual seats | merge residual → council expert seats | residual energy captured logged, ablation Δ>0 |
| WSP3 basis align | orthogonal Procrustes `min_Q ||XQ-Y||, Q=UV^T` covariance whitening, RoPE pair-blocks preserved | donor basis → hidden896 | reconstruction error/module logged |
| WSP4 match | Hungarian head/neuron matching activation correlation; unmatched→residual seats | heads/neurons → destination+seats | zero dropped heads/neurons |
| WSP5 trit-vote merge | `T=requantize(sum_d w_d * W_d_aligned/gamma_d)`, w_d>0 every donor/module, sum=1 | 4 ternary donors → single ternary cold start | ternary audit 100%, ablation each donor |
| WSP6 scaffold init | moe_gate dense 0.05 floor, biases zero, prism 9-bucket multi-membership, swarm distinct donor-seeded, oscillator pre-merge phase weights | scaffold → cold-start tensors | scaffold probes fail-if-inert |
| WSP7 retention/ablation | per-donor probes + neutral-vote donor removal | merged → retention/ΔCE | ≥90% ternary-native, ΔCE≥0.02 each |

Code specs: pure functions, typed signatures, deterministic seeds, no
training loop, no optimizer, CPU tiny tests + fail-if-inert test per program,
SHA256 each file in config approval. LittleBit role is residual/minority
preservation inside ternary seats — not fp sidecar, not extraction.
BitNet donor native trits divide weight_scale, relu²/sub-norms transplanted.

## Honest definition of "100% contributed"

Four donors total several B params; Mini cap 0.7B. Lossless storage of every
donor weight inside Mini is mathematically impossible. "100% contributed"
therefore must mean, measurably:

- **100% accounted:** every donor tensor, layer, head, FFN neuron, norm,
  embedding/head row appears in ledger with destination + transform; zero
  silently dropped. Dropped-by-selection = FAIL.
- **100% entered:** every donor module influences destination weights through
  surgical combiner (no α0.02 garnish, no absent BitNet backbone).
- **Load-bearing:** removing/replacing each donor contribution measurably
  worsens retention/CE/OOD (ablation gate below).
- **Retention:** per-donor probe performance retained vs that donor's own
  ternary-native baseline within predeclared bound.

Anything weaker is slice/garnish and must be labeled FAIL, not merge.

## Destination geometry / caps

| Model | Geometry | Cap | Rule |
|---|---|---:|---|
| Mini | 24L hidden896 FFN4864 vocab273,648 tied head, 34 council dense-pull | **700,000,000 abs** | target 665,048,805; header assert ≤cap pre-launch |
| Flagship | Quillan geometry TBD reconciled | **1,470,000,000 abs** | header 1,574,105,845 is +104,105,845 over; cut/rebuild, no launch until ≤cap |
| Dragon | Falcon3 geometry retained | Falcon native | custom first, longest, after Mini/Flagship |

Ternary-only cold start: every claimed weight matrix exactly {-γ,0,+γ},
packed trits+γ. Norms/biases/gates are not weight matrices; they must be
declared separately, never used to smuggle fp backbone. Embed/head, prism,
expert factors included in ternary audit — stage-1 53.8% exemption does NOT
satisfy this plan.

## Stage A — Quantize each donor first (native geometry)

Per donor, build-copy only, originals untouched:

| Donor | Native geometry | Quantization |
|---|---|---|
| Phi-4 reasoning | 32L h3072 FFN8192 vocab200,064 cfg / 200,029 tok, 24q/8kv | per-row absmean γ×1.35 trits, INT8 per-token activations |
| Llama-3.2-1B-Instruct | 16L h2048 FFN8192 vocab128,256, 32q/8kv head64 tied | same |
| Falcon3-1B | 18L h2048 FFN8192 vocab131,072, 8q/4kv head256 untied | same; embed and head quantized separately, never averaged |
| BitNet-b1.58-2B-4T | 30L h2560 FFN6912 vocab128,256, 20q/5kv relu² sub-norms | native trits unpacked, effective = trit / weight_scale (divide proven), re-audit |

Proof gates per donor, before merge:
- Tensor audit: 100% matrices unique ⊆{-1,0,1}, γ finite >0, zero-fraction logged.
- Native shock: ternary donor CE − fp donor CE ≤1.0 nat same held set/protocol;
  pooled metrics, pull rows ≥1000, no last-token ruler.
- Generation: 48-token non-looping report raw; looping donor = stop, fix quant
  (γ sweep predeclared) not merge around it.
- Packed export reconstruction exact; INT8 activation hook counter >0.
- Falcon identity Base vs Instruct hash-confirmed; unconfirmed = Falcon stage blocked.

Kill: shock >1.0 after predeclared γ arms {1.0,1.2,1.35,1.5} → stop-report,
new exact hash. No silent annealing/KD substitution.

## Stage B — Pre-merge scaffold fixes (destination, before merge)

Fixes happen pre-merge per JD, in new cold-start scaffold, not trained around:

- **moe_gate:** never zero. Init handwritten dense-pull 0.05 floor all 34,
  gate tensor present in checkpoint, drift/ablation test fails if inert.
- **Bias dominance:** donor models bias-free; destination attn/FFN biases
  zero-init in cold start (no inherited RMS 2.39 constants). Bias RMS logged
  gate; >0.05 pre-bind = FAIL.
- **Norms:** ln_1/ln_2/ln_f from merged donor norm gains (Stage C map), not
  init RMS~1. LN deviation from init asserted.
- **Prism:** 9 buckets, multi-membership matrix, Quillan assigns council
  members, in-bucket consensus counter, ablation changes output. Averaging
  9 projections alone = FAIL.
- **Swarm:** per-council distinct state seeded from assigned donor module
  statistics; identical RMS across experts = FAIL. Design 9.52B virtual vs
  executed params labeled separately, never conflated.
- **recirc_proj / aux:** zero/init tensors declared OFF or wired+activation
  proven; registry presence ≠ implementation.
- **Oscillator:** pre-merge full spectrum bands enter merge weighting/phase;
  hook counter + on/off tensor diff; OFF = claim forbidden.

## Stage C — Surgical module-by-module map

Alignment method (no simple extraction):
1. Calibration activations per donor-ternary model on same corpus slices.
2. Layer alignment: all donor layers mapped to 24 Mini layers by relative
   depth + activation similarity; many-to-one weights sum to 1 per donor
   layer — **no layer dropped** (Phi 32→24, BitNet 30→24, Falcon 18→24,
   Llama 16→24 all contribute).
3. Basis alignment: orthogonal Procrustes / covariance whitening per module
   into hidden896 basis; RoPE pairs preserved as pairs, never leading-slice
   head_dim (Phi 128/Falcon 256 → 64 by pair-block projection).
4. Head/neuron matching: Hungarian matching on activation correlation;
   unmatched heads/neurons folded into council expert residual seats, not dropped.
5. Combiner: γ-normalized aligned trit vote
   `T = requantize(Σ_d w_d · γ_d^-1 W_d_aligned)` with module weights w_d
   predeclared per module (sum 1, each donor >0 every backbone module),
   minority signal preserved in expert residual seats below.
6. Requantize destination per-row γ×1.35; ternary audit 100% claimed scope.

### Every donor module → destination

| Donor module (all 4 donors, every layer) | Quillan destination | Transform |
|---|---|---|
| embed_tokens rows | union wte 273,648×896 ternary | exact token-ID rows aligned; donor-only rows primary+co-donor vote; no norm-forced synthetic magnitude |
| lm_head (Falcon untied separate; others tied) | tied head = wte + head-residual expert seats | Falcon head knowledge to residual seats, never averaged with embed |
| attn q_proj (all heads) | Mini attn q 896×896 + council seats for unmatched heads | head matching, pair-preserving projection, trit vote |
| attn k/v_proj (all kv heads) | Mini k/v + residual seats | kv matching, GQA ratio declared |
| attn o_proj | Mini attn out | basis-aligned vote |
| FFN gate_proj (all neurons) | Mini moe gate FFN4864 + expert seats unmatched | neuron matching, no top-k drop |
| FFN up_proj | Mini moe up | paired with gate neuron map |
| FFN down_proj | Mini moe down | paired inverse map |
| input/post attn norms | ln_1/ln_2 | aligned gain vote, eps declared |
| BitNet attn/ffn sub-norms, relu² | sub-norm slots + activation declared | transplanted, not silu-substituted silently |
| final norm | ln_f | 4-donor vote |
| rotary/LongRoPE params | Mini RoPE config | pair frequencies reconciled, logged |
| tokenizer merges/specials | union 273,648 | coverage 100%, roundtrip, encoding emits donor tokens asserted |
| council seat seeds | 34 experts assigned by module strength | donor-derived distinct A/B, not α0.02 seed garnish |

Flagship: same map at reconciled Flagship geometry ≤1.47B.
Dragon: Falcon geometry destination, other donors surgically mapped in,
untied head housed separately.

## Stage D — Ledger + retention probes to write (code specs)

New code to write before any launch (prep artifacts, hashed):
- `donor_ledger.py`: iterate every donor safetensors tensor; emit JSONL
  {donor,tensor,shape,params,layer,module,destination,transform,weight,
  entered_params,folded_to_residual_params}; assert entered+folded=total
  per donor, 100.0%; fail on unmapped tensor.
- `ternary_audit.py`: every destination matrix unique⊆{-1,0,1}, γ stats,
  zero fraction, packed reconstruction exact, exempt list must be empty
  for ternary-only claim.
- `retention_probes.py`: per donor ≥200 prompts (factual/reasoning/code/
  multilingual/donor-strength), overlap-0 vs training/OOD-50 asserted;
  score fp donor, ternary donor, merged; retention = merged/ternary-donor.
- `donor_ablation.py`: replace each donor contribution with neutral trit
  vote renormalized; ΔCE/ΔOOD/Δretention pooled, same protocol.
- `scaffold_probes.py`: moe_gate nonzero+drift, bias RMS, LN≠init, prism
  bucket occupancy/multi-membership/consensus counter, swarm RMS distinct,
  oscillator on/off diff, dense-pull 34>0 every token.
- Tests fail-if-inert for each; CPU tiny dry verify before GPU config.

## Gates / kill conditions

PASS requires all:
- Ledger 100% each donor; zero dropped tensors/layers/heads/neurons/rows.
- Ternary audit 100% claimed scope; params Mini ≤700M, Flagship ≤1.47B.
- Each donor ablation ΔCE ≥0.02 nat worsening OR retention drop ≥2pts
  (load-bearing); Δ≈0 = garnish FAIL for that donor.
- Retention each donor ≥90% of its ternary-native probe score (predeclared;
  JD may tighten in approval, never loosen silently).
- Merged CE better than Phi-slice baseline CE~5.84 like-for-like, OOD-50
  >0 and rising, 48tok non-looping ≥2/3 both encodings; looping 9/9 = FAIL.
- Scaffold probes pass; pooled pull floors; raw generations printed.

Kill: any gate fail → stop, report verbatim, no α escalation, no training
around failed merge, no adoption. Next lever = new exact-hash config.

## Exact-hash config draft (JD approval required, not launched)

Canonical JSON SHA-256:
`4e8da9a37f420af57e77eb9ebd1bc599881fb51ea2a9b838d96c3ddedd3fabe2`

```json
{"date":"2026-12-21","destination":{"ffn":4864,"flagship_params_max":1470000000,"hidden":896,"layers":24,"mini_params_max":700000000,"mini_params_target":665048805,"vocab":273648},"donors":["phi4_reasoning","llama_3_2_1b_instruct","falcon3_1b_identity_confirm_required","bitnet_b158_2b4t"],"gates":{"ablation_each_donor_delta_ce_min":0.02,"ledger_reconcile_pct":100,"looping_9of9_fail":true,"retention_each_donor_min_pct_ternary_native":90,"ternary_audit_pct_claimed_scope":100},"launch":"JD exact-hash approval required; prep only","merge":{"all_layers_mapped":true,"all_tensors_ledgered":true,"alpha_garnish_forbidden":true,"combiner":"handcoded_wsp_trit_vote_plus_littlebit_residual_requantize","simple_extraction":false,"slice_garnish":false},"name":"full-ternary-merge-mini-v2-handcoded-wsp","order":["handcode_wsp_programs","quantize_each_fp_donor_bitnet_ternary_native","premerge_scaffold_fixes_moe_gate_bias_prism_swarm","surgical_map_all_tensors","wsp_merge_single_ternary_only_cold_start","ledger_retention_ablation_gates"],"quantization":{"activations":"int8_per_token","bitnet":"native_trits_divide_weight_scale","littlebit":"svd_latent_dual_sign_residual_seats","native_shock_max_nat":1.0,"weights":"per_row_absmean_gamma_x1.35_trits_-1_0_1"},"wsp_programs":["WSP0_ledger","WSP1_bitlinear_quantize","WSP2_littlebit_latent_residual","WSP3_basis_align_procrustes","WSP4_head_neuron_match","WSP5_trit_vote_merge","WSP6_scaffold_init","WSP7_retention_ablation"]}
```

Approval phrase if JD chooses: **Approve full ternary merge 4e8da9a3**
(approval covers this config only; code/lib hashes verified before step 0).

## What proves / fails 100%

Proves: ledger 100% + ternary 100% + each donor ablation load-bearing +
retention ≥ bound + CE/OOD/non-looping gates, all same protocol, raw logs.
Fails: slice alignment ~0.999 one donor, α garnish, absent module, dropped
layer/neuron, synthetic rows, zero gate, identical swarm, exempt fp matrices,
ablation Δ≈0, retention collapse, looping 9/9. Any one = not merged.

Sources: merge-completeness-audit-2026-12-21.md; spec-vs-code-checklist-
2026-12-20.md; inventory v3 §§1-2,7,13 (BitNet paper 61, ternary, donor
transplant, oscillator pre-merge, WSP after merge).
