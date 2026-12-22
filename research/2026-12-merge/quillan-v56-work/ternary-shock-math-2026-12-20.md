# Why ternary conversion shocked 2.9638 nat — simple terms (2026-12-20, NO launch)

## Short answer
Not one bug. Three math facts stack:
1. **Per-tensor gamma shrinks every layer's signal ~30%.** gamma=absmean,
   zero-frac 0.28, so Wq RMS = gamma*sqrt(0.72)=0.85*gamma, but real W RMS
   is ~1.2*gamma. Every one of 96 matrices outputs too small. 24 layers
   compound it. MSE-optimal gamma is consistently **1.35-1.40x absmean**
   (measured all 96 tensors) — absmean is BitNet's choice for models
   *trained* ternary from scratch, wrong scale for cold PTQ conversion.
2. **Rows have wildly different scales, one gamma crushes them.**
   Row absmean CV avg 0.256, c_attn up to 0.99 (h0). Per-tensor rel-err
   avg **0.363** (c_attn 0.424, h0.c_attn 0.715, h23.c_attn 0.589,
   h23.c_fc 0.531). Per-row gamma: avg **0.271**, c_attn 0.424->0.267.
   Per-row + optimal scale est. ~0.19. Quadratic CE approx:
   shock ~2.96*(0.19/0.36)^2 ≈ **0.8 nat** — inside bound, testable gate0.
3. **Bias already dominates; shrinking weights kills context.**
   Bias/signal RMS ratio: c_attn 3.9x, c_fc 2.1x (h23: 12.3x/7.1x).
   Weight signal shrinks 30%, bias unchanged => output = constant.
   Proof in ledger: every generation collapsed to token 199999 from
   step 0, all prompts. That's bias-domination + shrinkage, not looping.

## Secondary / ruled out
- Zero-frac 0.2797: normal for ternary, not the problem.
- INT8 activations: synthetic rel-err ~0.5% gaussian, few % with 10x
  outlier channel. Minor vs 36% weight error — but must ablate, not assume.
- Exempt embed/head (36.9% FP): mismatch is real (hidden state drifts,
  tied head reads it) but secondary; head didn't cause shrinkage.
- STE dead zone: 65.3% of weights have |W/gamma|>1 => clipped STE
  leak=0 gives them **zero gradient**. KD recovery from shock would
  train only 35% of weights. Any recovery needs leak>0 or larger gamma.

## Options compared (predicted CE, kill conditions)
| Path | Predicted | Risk / kill |
|---|---|---|
| Per-row gamma + learnable/opt scale (1.35x init), gate0 only | shock ~0.7-1.2 nat | gate0 >1.0 stop; deviation from canonical b1.58 declared (per-row gamma still ternary {-g_row,0,+g_row}, packed cost +896 floats/tensor, negligible) |
| Gradual annealing alpha 0->1 blend + KD each stage | smooth, CE tracks teacher | blend is NOT ternary until alpha=1; claim forbidden mid-anneal; kill if stage CE jump >0.5 |
| KD recovery despite shock (per-tensor, leak0) | slow/partial, 65% grad-dead | kill: flip-rate low, CE plateau >7 after 500 steps |
| Layerwise gradual (convert 6 layers/stage + KD) | shock/stage ~0.7 nat | 4 stages compute; kill if cumulative CE > bf16+1.0 |

## Recommended sequence (no skipping)
1. Gate0 ablation arms (no training): A per-row+opt-scale weight-only,
   B A+INT8, C per-row absmean. Pick winner by CE, declare deviation.
2. If shock <=1.0: KD+SFT, STE leak 0.1, flip-rate + pooled gates.
3. If >1.0: annealing alpha schedule with KD, alpha=1 final audit.
