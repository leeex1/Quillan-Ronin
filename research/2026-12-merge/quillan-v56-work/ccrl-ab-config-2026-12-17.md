# CCRL wiring fix + A/B configs for JD approval — Dec 17, 2026

Build copy only (`~/workspace/quillan-build/`), originals untouched.
**Nothing launched.** Exact-config approval by hash required before any run.

## What was broken / fixed

1. **Config never reached the core** — runner set `ccrl_reward_weight` on
   `model.cfg`; HF wrapper had no `.cfg`, core stayed 0.0.
   Fix: wrapper `cfg` property passthrough to core cfg
   (`src/modeling_quillan_oni.py`); runner now sets fields on the native
   core cfg explicitly and asserts CCRL weight/beta/lambdas landed, else
   refuses the segment (`training/colab_runner.py`).
2. **Train loss was pure CE** — native train forward returns
   `(logits, ce, aux)`; `total_aux_loss` only applied on eval path.
   Fix: wrapper train loss = `ce + total_aux_loss(aux)`
   (`src/modeling_quillan_oni.py`). Eval already returned ce+total_aux.
   Note: this means held-out "CE" from the runner has always included aux
   terms; both A/B arms share that, kill criteria unchanged.
3. **Double-count** — `ccrl_value` was added explicitly in
   `total_aux_loss` and again in the generic loop (effective 2× weight).
   Fix: removed from loop (`src/quillan_v5_4_oni.py`).
4. **Detached broadcast costs** — C_VIR = E_ICE = same detached scalar.
   Fix: real per-expert costs. Last block captures stacked expert outputs
   `[34, BT, H]`; existing E_ICE heads score each expert state per token:
   `C_VIR[e] = P(violation classes | expert e)`,
   `E_ICE[e] = C_VIR[e]·(1 − 0.3·energy_e)`. Costs enter as
   `E_alpha[cost]` over all 34 dense pulls
   (`ccrl_loss_from_expert_costs`), differentiable wrt pulls, expert
   outputs, E_ICE heads. No new parameters. Last block runs
   uncheckpointed when CCRL on so the capture keeps its graph.
   Declared fallback (EvoMoE path, no capture): per-token constrained
   cost, not detached, recorded as degradation + `cost_source` telemetry.
5. **Paper hooks never attached via runner** — wrapper lacked
   `attach_paper_hooks`, runner's `hasattr` guard skipped silently.
   Fix: wrapper delegates to core; runner logs flags-enabled vs attached.

## Verification (real Mini checkpoint + real batches, 8 batches, CPU bf16,
## micro 1, seq ≤256 — same method/deviation as measurement)
- `wrapper.cfg is core.cfg` ✓; setting weight through wrapper lands on
  core (0.01) ✓; hooks all-flags-off attach = `[]` ✓
- Identity at weight 0: `ccrl_value` absent from aux ✓ (telemetry only,
  cost_source `per_expert_eice_heads`); loss diff weight 0.01 − weight 0
  = 0.010376 = exactly the single-count CCRL contribution
  (expected 0.010391, bf16 rounding) ✓ — no double-count
- CCRL components batch 0: loss 1.040, entropy 3.058, E_alpha[C_VIR]
  0.580, E_alpha[E_ICE] 0.491
- Gradient: ‖g_CE‖ mean 180.8 (72–754, same as before);
  **‖g_CCRL raw‖ mean 41.7** (34.5–71.4) vs 0.94 before the fix (~44×);
  **ratio at w=0.01 mean 0.00362** (0.00095–0.00512) vs 8.3e-5 before
  (~44×); cosine mean −0.092. Router-only CCRL grad 0.070, E_ICE-head
  grad 8.52 — most CCRL gradient flows through expert outputs/E_ICE
  heads, not the pull gate.
- Weight for ratio ≈0.01: mean 0.036 (0.020–0.106, batch-0 outlier);
  ratio ≈0.1: mean 0.36.
- Raw: `ccrl-wiring-verify-2026-12-17.json`, script
  `ccrl_wiring_verify.py`, log `ccrl_wiring_verify.log` (OOM hit during
  the post-measurement all-flags attach test on this 6GB VM; all 8 batch
  rows + checks were logged first, JSON reconstructed from log).
- Unit tests: `test_p1_losses.py` 14/14, `test_gap_colab_runner.py` 8/8.

## Flags (148)
- Probe ran 0 enabled; A/B keeps **0 enabled** to isolate CCRL (same as
  probe). Enabling all would add **233,628,263 random-init hook params**
  not in the checkpoint (measured per-flag on meta: 146/148 build;
  #39 fails meta-only, #97 GQA head-count mismatch at n_head=14) and
  all-on attach OOMs this VM. That is a separate activation probe on GPU,
  not this A/B. Hooks now actually attach when flagged (delegation fix).

## Checkpoint accounting (missing/unexpected keys)
- Checkpoint tensor total = **599,064,677 = canonical number exactly**.
- Model unique params = 596,237,755. Reconciliation:
  599,064,677 − 802,816 (`model.pocket_dfa.B`, declared migration drop)
  − 2,045,706 (21 unexpected keys, removed modules: covenant, humility,
  paradox, mistral_gqa, prompt_ware, gumbel_router)
  + 22,416 (recurrence gate_in/gate_out/iter_embed, missing from ckpt —
  reset-init at load, NOT trained weights; declared known-missing)
  − 816 (buffers) = 596,237,755 ✓
- `model.lm_head.weight` missing = tied to wte by design.
- Honest statement: canonical 599,064,677 counts dead/unexpected tensors;
  live unique params are 596,237,755, and the recurrence gates run on
  reset init, not checkpoint weights.

## A/B configs (ready for JD approve/deny — NOT launched)
Both: Mini, lane `gradient` (no ES confound), L4, seq 1024, micro 2 ×
accum 16, backbone_no_wte, **LR peak 2e-6** (5× below the regressing
1e-5), beta 0.01, lambda_vir/ice 1.0, 148 flags all OFF,
probe every 5 steps, checkpoint every 20, **20 steps** (`--max-steps 20`,
CLI arg outside config hash; approval binds run_id + hash below).
Arms differ ONLY in `run_id` + `ccrl_reward_weight` (verified diff).

| arm | run_id | ccrl weight | config hash |
|---|---|---|---|
| A off | `v56-mini-ccrl-ab-a-off` | 0.0 | `adefb05d579f8dc92c7409b1f25f82b202d1049724f1b920a51f5bfd001c93df` |
| B on | `v56-mini-ccrl-ab-b-on` | **0.03** | `cd1fedc48c9990a4972b6efabb9fdbe4c817a22d67c907347364603c16027f0b` |

Arm B weight 0.03 = clean value nearest measured ratio-0.01 point
(0.036); predicted gradient ratio ≈0.011. Full configs + approval
templates: `ccrl-ab-configs-2026-12-17.json`, generator
`ccrl_ab_configs.py`. Hash computed same way as 78c12b4c
(`colab_runner.config_hash`, sha256 of sorted-keys JSON).

Kill criteria (runner defaults, both arms): gen looping → kill;
non-finite held-out CE → kill; CE < floor → kill (leakage anomaly);
anchor CE regression > 0.10 → kill; plateau 5 probes < 0.01 CE delta →
kill; CE ≤ target (PPL ≤7) → target_met. Eval: held-out + anchor CE/PPL
+ gen check every 5 steps; checkpoint at step 20 (final), no push
without JD direction.

## Still not real / declared
- Recurrence gates: reset-init, not checkpoint weights (above).
- 148 paper hooks: implemented, flag-off; all-on activation unproven
  (233.6M added params, #97 mismatch, VM OOM) — separate GPU probe.
- EvoMoE path: CCRL falls back to declared per-token costs (no capture).
- CCRL gradient mostly bypasses the pull gate (router grad 0.070 of
  41.7 raw) — it will mainly train expert outputs + E_ICE heads at
  weight 0.03; pull-entropy/cost tradeoff is a small part of the signal.
- Held-out CE includes aux terms (pre-existing eval path), both arms.
