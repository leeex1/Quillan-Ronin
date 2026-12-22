# Mini true-ternary prep — 2026-12-20 (NO launch)

**Approval phrase: Approve Mini ternary 9c9c5e1c**
Config: `union-mini-ternary-config-2026-12-20.json`
SHA-256 `9c9c5e1c0afd00a7a373ef3b1b65b20d951c1102222971c491cdf883f4630620`

## Audit verdict
Checkpoint 100% BF16 (7,481 tensors, 665,048,805 params, header-measured).
`use_packed_ternary=false`; backbone `nn.Linear`; runner bf16 default.
BitLinear exists in code, never wired to backbone training forward.
Ternary was a label, not execution. JD right.

## Design
- `bitlinear_ternary_lib.py` (f2616864): BitLinearSTE, per-tensor absmean
  gamma, Wq exactly {-gamma,0,+gamma}, per-token INT8 activations,
  clipped STE, export trits+gamma only.
- fp32 shadow = STE latent master only; forward never uses it directly;
  deployed artifact ternary. No-fp32-in-training claim would be fake.
- Ternary: backbone attn+MoE linears, 357,826,560 params (53.8%),
  backbone 100%. Exempt declared: tied embed/head 36.87%, prism 3.83%
  (stage-2), expert rank-4 factors 2.64%, router/gate, bias, LN;
  aux OFF 2.57%. Whole-model strict-ternary claim forbidden stage-1.
- Conversion: shadow = fp32 copy of union bf16; sample quant rel-err
  0.33–0.72, so PTQ shock real. Stage-0 gate0-only measures CE shock
  vs bf16 5.8431/6.1559 before any training; >1.0 nat degradation
  stop-report. Retention via frozen bf16 teacher logit KD + additive
  dataset, measured on anchor CE/OOD.
- Gates: pooled pull, CE every probe, OOD-50, 48tok non-looping,
  ternary audit every tensor, core/shadow drift + trit flip-rate
  (zero flips = fake training kill), params exact, spec-vs-code
  checklist in config.

## CPU proof PASS
`test_bitlinear_ternary_lib.py` (0fbb1dd2): audit unique {-1,0,1},
forward == manual ternary+INT8 (no shadow leak), STE grad flows,
shadow drift 0.00143/10 steps, export trits-only exact recon.

## Blockers
JD exact-hash approval; runner fork + tiny full-model dry verify;
gate0 shock unknown; modules OFF declared; bf16 v2 run must pause.
Nothing launched, originals untouched.
