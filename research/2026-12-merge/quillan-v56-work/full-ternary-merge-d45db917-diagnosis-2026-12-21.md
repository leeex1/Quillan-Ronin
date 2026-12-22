# d45db917 hidden-RMS FAIL diagnosis (2026-12-21, prep only, no launch)

Artifact SHA 38e41295bcde8ceeefac8e115a2ea69c84b0f3afa6d65b88cc74110d5da99ce2, 665,048,805 params.
Gate: max_hidden_rms 36.136 vs embed_rms 0.18524858922799498, limit 10x = 1.852. Ratio 195x embed, 19.5x over limit.
Note embed discrepancy: summary embed_rms 0.18525; assembled wte RMS measured 0.16462. Either way FAIL.

## Layerwise trace (prompt 1204,374,279, step0; audit hidden_rms_first)
L0 1.055, L1 1.406, L2 1.729, L3 2.154, L4 2.549, L5 3.032, L6 3.512, L7 3.956, L8 4.503, L9 5.024, L10 5.628, L11 6.313, L12 7.139, L13 8.311, L14 10.150, L15 12.529, L16 15.603, L17 19.020, L18 21.892, L19 24.920, L20 29.352, L21 31.960, L22 34.246, L23 36.136.
Smooth compounding ~1.10-1.23x/layer, no single-layer blowup, finite, non-looping. Not NaN/overflow; systematic branch-gain excess.

## Decomposition (single-token trace, same artifact)
- MLP increment dominates: dmlp/xin ~0.35-0.50/layer deep (L23 dmlp 14.75 vs xin 29.78; L15 4.66 vs 8.69). dattn/xin ~0.10.
- Correlations corr(x,dmlp) mostly +0.03..+0.21 early/mid, near 0 deep: growth is mostly quadrature addition of oversized increments, not coherent alignment alone. sqrt(1+0.45^2+0.1^2)=1.105/layer matches observed.
- SwiGLU quadratic: h2 RMS 0.564 (L0) -> 2.340 (L23); g RMS 0.834 -> 3.342; act RMS 0.301 -> 6.636 (22x). act ~ silu(g)*u grows ~quadratically in h2 once g>1.

## Root causes (proven)
1. **Norm-gain pooling across incompatible conventions (primary).** Artifact ln_1 RMS by layer 0.13 -> 1.95, ln_2 0.55 -> 2.47 (monotone depth growth).
   Donor native deep gains: phi4 ln1/ln2 ~0.44/0.29, llama 0.51/0.50, falcon 0.36/0.40 — but bitnet post_attention ~1.29-1.38, attn_sub_norm up to 2.40, ffn_sub_norm up to 2.52, input_ln ~0.012-0.018.
   Runner quantile_vec pooled ALL donors' input/post norms PLUS bitnet sub_norms into ln_1/ln_2 (2 bitnet vectors per band vs 1 per other donor). BitNet sub-norm architecture scale convention is not a pre-norm gain; pooling it inflated deep ln gains ~4-5x vs phi/llama/falcon native.
2. **target_rms global-mean + fan scaling, no branch budget.** Stage3 targets q 0.0595 k 0.0673 v 0.0552 o 0.0537 gate 0.0565 up 0.0542 down 0.0403.
   Each matrix scaled sqrt(src_fan/dst_fan) preserves single-matrix output RMS only if input RMS and independence hold; chained v->o and gate/up->down with SwiGLU quadratic and inflated ln gains compound. No per-layer increment/residual budget existed.
3. **Pilot gate blind to residual.** G5 probe input Gaussian RMS 0.1 (not RMSNorm output h~0.13-2.34), checked q/gate/up ratios ~0.998-1.002 vs its own target formula; down_out_rms 0.039-0.042 at act_rms 0.014. Real act_rms reaches 6.636. Pilot PASS was formula-self-consistent, not evidence of residual stability.
4. **Falcon native_rms sample bug.** native_rms.json counts: phi4 32, llama 16, bitnet 30, falcon only 2 of 18 layers. target_rms falcon term (highest RMS donor, q 0.0551) computed from 2 layers. Also bitnet excluded from stage3 target (len>2 rule) while pair B content entered unit-normalized — scale convention inconsistent across stages.
5. Gate calibration note: 10x embed (1.852) is strict vs pre-norm residual conventions (donor ln_f gains phi 0.964, llama 2.367, falcon 0.890, bitnet 0.102 imply very different native residual scales). Gate should not be silently relaxed; fix must hit it or JD approves new gate with donor-native hidden measurements.

## Counterfactuals (diagnostic simulation on artifact, not a launch)
base L23 36.14; branch(o+down)x0.5 -> 18.65; x0.35 -> 13.95; x0.25 -> 11.23; ln cap 1.0 -> 13.50; ln cap 0.7 -> 8.66; branch0.5+lncap1.0 -> 6.99; lncap0.6+branch0.5 -> 3.67; lncap0.6+branch0.35 -> 2.62; lncap0.5+branch0.5 -> 2.98.
Neither lever alone suffices; combined norm-pool fix + branch calibration can plausibly reach <=1.852 with per-layer alpha solving (alpha floor kill if <0.2).

## Fix design (exact-hash config prep, no launch)
- Norm pool: phi/llama/falcon pre-norm gains only, depth-fraction matched; bitnet sub_norms routed to aux/scaffold ledger, never ln_1/ln_2; bitnet input/post excluded from gain pool (incompatible convention), recorded in ledger. Assert ln RMS per layer <=0.65.
- native_rms: per-layer depth-fraction targets; assert sample count == donor layers for every donor/kind (falcon 18/18 kill otherwise).
- Branch calibration WSP (hand-coded weights): per-layer gamma scale alpha_l on o_proj+down_proj solved on calibration prompts so combined increment RMS / xin <=0.20 and final hidden <=10x embed; alpha in [0.2,1.0], kill if alpha<0.2 required; alpha ledger published.
- Pilot replaced: real RMSNorm-input residual probe layers 0/12/23 + full 24-layer hidden trace gate before assembly; q/gate/up formula ratios demoted to info.
- Keep 4->2->1, ternary-first, copy-unique, ledger 1047/1047, audit bad 0, retention/ablation separate GPU hash, no adoption/push/publish without JD.
