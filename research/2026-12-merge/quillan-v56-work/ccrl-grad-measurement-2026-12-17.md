# CCRL gradient measurement — Dec 17, 2026 (measurement only, no training)

## Headline
JD's hypothesis is **not supported as wired**: CCRL's weighted gradient is negligible
(mean ratio ‖0.01·g_CCRL‖/‖g_CE‖ = **8.3e-5**, range 2.3e-5–1.7e-4), and in the actual
approved probe CCRL contributed **exactly zero gradient** — it was never connected.

## Wiring findings (read from code, verified live)
1. **Runner never sets the weight on the model.** `colab_runner.train_segment` does
   `setattr(model.cfg, "ccrl_reward_weight", ...)` guarded by `hasattr(model,"cfg")`.
   The HF wrapper has no `.cfg` (verified `wrapper_has_cfg=False`); the core
   (`model.model.cfg`) kept `ccrl_reward_weight=0.0` (verified before measurement).
   So `aux["ccrl_value"]` was never even created in the probe.
2. **Train-mode loss is pure CE anyway.** Native forward defaults `return_aux=True`,
   returning `(logits, ce, aux)`; wrapper sets `loss=ce`. `total_aux_loss` is only
   added when `return_aux=False` (eval path). Training backward never sees any aux term.
3. **If it were connected via total_aux, CCRL double-counts:** explicit
   `ccrl_reward_weight * aux["ccrl_value"]` plus a second loop adding it again at the
   same weight → effective 0.02, not 0.01 (ratio still only 1.7e-4 mean).
4. **Formula** (`quillan_p1_losses.ccrl_components`, row49 V-Omega):
   `loss = λ_vir·C_VIR + λ_ice·E_ICE − β·H(pull)`, β=0.01, λ=1/1.
   In the model, C_VIR and E_ICE are the **same detached scalar**
   (`e_ice_out["constrained"].detach().mean()`, broadcast to all tokens) — identical,
   gradient-free. The per-expert-cost form `ccrl_loss_from_expert_costs` exists but is
   **not used**. So the only CCRL gradient path is `−0.01·∇H(router pull entropy)`,
   then ×0.01 weight → effective `−0.0001·∇H`. That is why it is negligible.

## Measurement
- Config reproduced exactly: hash `78c12b4c…` matches approved probe; 148 paper flags
  present, **0 enabled** (remote script passed no flag args; hooks enabled = []).
- Real Mini checkpoint + real staged data (train split, seed 20261216), backbone_no_wte
  scope (417,033,275 grad params), train mode, core ccrl weight set to 0.01 manually
  for measurement. CPU bf16, micro-batch 1, seq ≤256 (deviation from probe micro2/seq1024
  due to 6GB VM OOM; 8 batches). No optimizer step, no weight change.
- Checkpoint: hidden 896 / 24 layers / vocab 200,005 ✓. Unique params via runner loader
  596,237,755 vs canonical 599,064,677 (diff 2,826,922; 5 missing keys: tied lm_head by
  design + recurrence iter_embed/gate_in/gate_out; 21 unexpected). Flagged, not hidden.

| metric | mean | std | range |
|---|---|---|---|
| CE | 6.823 | 0.883 | 5.97–9.04 |
| CCRL raw loss | 1.024 | 0.133 | 0.82–1.28 |
| ‖g_CE‖ | 180.9 | 218.3 | 72.2–754.9 |
| ‖g_CCRL raw‖ | 0.941 | 0.387 | 0.47–1.71 |
| ‖0.01·g_CCRL‖ | 0.0094 | 0.0039 | 0.0047–0.0171 |
| ratio weighted | 8.3e-5 | 4.4e-5 | 2.3e-5–1.7e-4 |
| cosine(g_CE,g_CCRL) | −0.110 | 0.104 | −0.298–0.024 |

Combined hypothetical ‖g_CE+0.01·g_CCRL‖ ≈ ‖g_CE‖ (180.934 vs 180.936).
Group ratios all ~1e-4 or less (routers highest, ~2e-4 in the seq-512 spot check).
Raw numbers: ccrl-grad-measurement-2026-12-17.json.

## Interpretation / recommendation (no training launched)
- CCRL cannot explain LR feeling hot or the probe regression (CE 5.5117→5.8280):
  it was disconnected, and even connected at 0.01 it is ~1/12,000 of CE gradient.
  Normalizing/cutting CCRL weight would change nothing measurable.
- The hot element is CE itself: backbone grad norm 72–755 per micro-batch, clipped to
  1.0 every step, AdamW over 417M backbone params at LR 1e-5. Direction is dominated
  by huge, high-variance CE gradients (one 1-token batch: 755).
- Recommended next config (needs JD exact-hash approval): first fix wiring honestly —
  set weight on core cfg, add aux to train loss single-count, real per-expert costs —
  then A/B CCRL 0 vs 0.01 at a lower LR (e.g. 2e-6) and/or narrower scope, 20-step
  probe, same kill criteria. Expect CCRL A/B delta ≈ 0 until per-expert costs are real;
  the lever that matters is LR/scope vs CE gradient scale.
