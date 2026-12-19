# Training-regression diagnosis — Dec 18, 2026

Scope: diagnosis + fix preparation only. **No training launched** (local or
Colab), nothing pushed/uploaded, originals untouched. Code fixes are in the
build copy `~/workspace/quillan-build` only. Corrected CCRL config
`c5dd58a5…` remains **NOT launched**; JD's "keep working on the models" was
not treated as its approval. Note: the new config keys below change config
hashes, so `c5dd58a5…` must be recomputed and re-approved before any use.

Phenomenon: both CCRL A/B arms, LR 2e-6, `backbone_no_wte`, micro2×accum16,
seq1024, 5 steps: heldout CE 5.578 → A 6.061 / B 6.087, generation looping.
CCRL already ruled out (A arm had it off; A/B delta inside eval noise).

## Headline

The training step was optimizing the wrong thing through a partly dead
architecture, at peak LR from step 1, with a large conflicting aux gradient:
**(1) the data pipeline silently dropped system+user+think and trained on
answer-only text; (2) every council expert is gated off by an exactly-zero
`moe_gate`, so experts/pull receive no CE gradient at all; (3) fresh AdamW
hit peak LR immediately over 417M params with grad norm ~80–90× the clip;
(4) aux losses add a 12–20%-of-CE gradient, partly anti-aligned with CE.**
Any one of (1)/(3)/(4) can regress a fragile checkpoint; together they make
the 5-step collapse unsurprising. LR 2e-6 is not "small" under fresh AdamW:
the first-step update is sign-like with RMS ≈ LR on *every* trainable
parameter, regardless of gradient scale or clipping.

## Ranked causes, with evidence

### 1. BUG (proven): answer-only training text — user/think/system dropped
- v2 schema is `system/user/think/answer` (all 25,393 rows).
  `colab_runner.record_text` matched `TEXT_FIELDS=(text,prompt,instruction,
  question,input)` + `TARGET_FIELDS=(response,completion,answer,output,
  target)` — only `answer` matched.
- Measured on v2: system 1.74M chars, user 10.56M, think 33.08M, answer
  48.80M; `record_text` kept exactly the 48.80M answer chars = **51.8%** of
  system+user+think+answer. The reasoning the dataset was cleaned for never
  reached the model; neither did the prompt it answers.
- Labels were all-token (`labels=ids`), no prefix masking (moot while the
  prefix was dropped). Truncation is from the end at seq1024: sampled
  (n=300) answer mean 517 tokens, 17.7% >1024; full text mean 951, 36.3%
  >1024 — with the fix, long records lose think/answer tail unless packing/
  truncation policy changes (declared, not silently changed here).
- Effect: gradient steps taught unconditional answer-token distribution,
  directly against prompt-conditioned generation ("The council decides" →
  looping). Heldout was scored on the same answer-only text, so this alone
  does not explain heldout CE rising — it compounds causes 3–4.

### 2. BUG (proven): council experts are dead — `moe_gate` exactly zero
- Checkpoint audit: `model.h.{0..23}.moe.moe_gate.weight` and `.bias` are
  **exactly 0.0 in all 24 layers** (98 zero tensors total; the rest are
  mostly biases). Forward: `out = h_dense + tanh(moe_gate(x)) * moe_out`
  ⇒ expert contribution is exactly 0, train and eval.
- Measured (real Mini, CPU, below): expert/LoRA/swarm parameter group
  (17.55M params) CE gradient norm **0.0**, aux gradient **0.0**, both
  batches. Pull gate gets no CE gradient either (only aux balance/z/
  entropy/CCRL terms move it — consistent with Dec 17 `g_ce_router=0.0`).
- This also explains the Dec 16 LoRA-only segment being flat: LoRA scope
  gradient is identically zero while the gate is zero. It was never a
  learning-rate problem for that scope.
- History: Phase-1 unified train/eval gate semantics (was tanh train vs
  fixed 0.05 eval; `PHASE1-REPORT.md:36`). With zero gate weights that
  unification set eval expert contribution from `0.05·delta` to 0.
  `moe_routed_scaling_factor=0.05` in checkpoint config is the fossil.
- Latent mismatch if the gate opens: training expert output ≈ `x+delta+
  swarm terms` (residual duplicated, plus randn noise), eval output =
  `delta·scaling` only. Opening the gate without addressing this trains a
  different function than generation uses. Flagged for JD decision; not
  changed here.
- Dense-pull therefore currently routes a contribution of zero. No top-k/
  skipping is involved; the pull math runs, the gate multiplies it away.

### 3. Fresh AdamW at peak LR from step 1, 417M params, clip always active
- `lr_at`: warmup = `max(1, int(20·0.03)) = 1` for the 20-step segment ⇒
  step 1 already at peak 2e-6, then cosine anneals over the probe length.
  The probe schedule is not the schedule a long segment would see.
- Optimizer is fresh every segment (no `resume_from` in either arm):
  AdamW betas (0.9, 0.95), wd 0.01, eps default. First update per
  parameter ≈ LR·sign(g) (bias-corrected m̂/√v̂), RMS update ≈ 2e-6 across
  all 417,033,275 trainable params; total update norm ≈ 0.041/step.
  Relative to group weight RMS (attention 0.055, moe c_fc/c_proj 0.053,
  gates 0.029, experts 0.0022) that is ~4e-5–1e-3 RMS/step — small per
  weight, but applied coherently to the whole backbone with no warmup and
  no gradient-noise averaging benefit at step 1.
- Measured micro-batch (micro2, seq≤256, answer-only as trained) CE grad
  norm 88.1 and 82.5 — vs clip 1.0. Accumulation (16×) averages direction
  but Adam is scale-invariant, so clipping does not soften the step; it
  only reweights micro-batches. Prior measurements agree (72–755).
- Scope: `backbone_no_wte` = everything except `.wte.`/`lm_head`
  (417.0M of 596.2M live). Tied embedding/lm_head correctly frozen
  (single shared tensor, excluded). Norms, biases, gates, prism, E_ICE
  heads, recurrence — all train at the same LR as the backbone.

### 4. Aux-loss gradient is large and partly anti-aligned
- Current-build measurement (2 real batches, details below): total_aux
  value 0.154 / 0.181; ‖g_aux‖/‖g_CE‖ = **0.201 / 0.119**; cosine(g_CE,
  g_aux) = +0.016 / **−0.224**. Consistent with the reported ~13%.
- Dominant term: load_balance 3.39 / 3.72 (Switch form, weight 0.05 ⇒
  ~0.17–0.19 of loss) — mean pull is concentrated (balance 3.7 ≈ 9
  effective experts by mean pull) and the balance gradient fights CE on
  gates/attention (aux norm: attention 14.5/7.5, gates 6.9/4.2).
  Entropy bonus −0.01·H with H≈5.9 (summed form) also pushes pulls.
  Caveat: balance_mode=switch is the current build pick; diag aux from the
  A/B run showed load_balance 0.53, so A/B-era aux composition differed.
  The 12–20% share is a current-build measurement, not an A/B replay.
- Aux terms were never A/B'd; they entered training loss when the CCRL
  wiring fix made train loss `ce + total_aux_loss` (before that, training
  was pure CE and aux was eval-only). The A/B arms were the first gradient
  runs carrying the full aux stack at backbone scope.

### 5. Measurement distortion: "heldout CE" included aux loss
- `eval_ce` used `model_logits_loss` loss = CE + total_aux, then reported
  it as CE (inflated by ~0.04–0.18, and aux drift counted as CE drift).
  Not a cause of looping, but baseline/probe numbers are not pure CE.
  Re-baselining is required after the fix below; old/new CE not comparable.

## CPU measurement (real Mini checkpoint, no updates)
Script `training_regression_measure.py`, log beside it. Deviation declared:
micro2, seq capped 256 (batch widths 98/256), bf16 autocast, gradient
checkpointing, answer-only text exactly as the A/B arms trained. Two
batches completed (~170s each; remaining batches stopped — CPU cost, not
hidden). No optimizer step; no weights persisted.

| batch | CE | total_aux | ‖g_CE‖ | ‖g_aux‖ | aux/CE | cos |
|---|---|---|---|---|---|---|
| 0 | 6.555 | 0.154 | 88.09 | 17.72 | 0.201 | +0.016 |
| 1 | 6.709 | 0.181 | 82.45 | 9.83 | 0.119 | −0.224 |

Group CE grad norms (batch0/batch1): attention 66.9/68.4, moe c_fc+c_proj
45.2/34.8, gates+routers 32.7/28.6, other 13.1/9.6, norms+biases 2.5/2.4,
**experts/LoRA/swarm 0.0/0.0**. Weight RMS: attention 0.055, moe_other
0.053, gates 0.029, experts 0.0022, norms+biases 1.08.

## Ruled out
- **CCRL**: off in arm A, same regression; A/B delta inside noise.
- **Weight decay**: AdamW wd 0.01 at LR 2e-6 ⇒ per-step decay factor
  2e-8·w. Negligible.
- **CE normalization**: per-token mean over valid tokens, correct shift.
  Loss/accum averaging correct. Tokens/step accounting correct (163,840).
- **Dropout**: cfg dropout 0.0. Train-mode noise exists (swarm randn —
  gated to zero contribution; deliberation Langevin — eval-deterministic)
  but is not the driver.
- **bf16 master weights**: checkpoint tensors are BF16, but the runner
  constructs the model in fp32 and `load_state_dict` copies into fp32
  params; bf16 is autocast compute only. Update-underflow ruled out.
- **STE/ternary flip amplification on the backbone**: main attention/FFN
  linears are plain `nn.Linear` in this build (`use_packed_ternary=false`);
  BitLinear sites are prism/finalizer only. Not the main path.
- **Optimizer resume corruption**: no resume; fresh state both arms.
- **Embedding training**: tied wte/lm_head excluded and frozen, verified
  by scope patterns + param count.
- **Padding labels**: pad labels are −100 (attention mask is not passed —
  pad tokens are attended; micro2 width=max length keeps this minor).
- **Paper flags**: 148 flags OFF in both arms; hooks not the cause.

## Fixes applied in build copy (bug-proven only, tests pass)
`training/colab_runner.py`, `src/quillan_v5_4_oni.py`;
tests `tests/test_training_regression_fixes.py` **5/5 PASS**.
1. `record_text` keeps system/user/think/answer in order.
2. `make_batch` masks system/user prefix labels (−100); think+answer
   supervised; legacy records unchanged.
3. `eval_ce` reports pure CE (logits cross-entropy), not CE+aux.
4. `lr_at` warmup floor 10 steps (20-step probe no longer peaks at step 1).
5. `aux_loss_scale` config (default 1.0 parity; 0.0 = CE-only isolation),
   bound into core cfg, in config hash, CLI `--aux-loss-scale`.
6. `moe_gate_bias_init` config (default 0.0 parity; 0.05004 ⇒ g=0.05),
   applied to all 24 gates with loud count/gate error, CLI flag.
7. Probe ledger now records `lr` and pre-clip `grad_norm_pre_clip`
   (previously discarded — the clip was invisible in ledgers).

Not changed (JD decision): expert train/eval output mismatch; truncation/
packing policy for >1024-token records; aux term weights themselves;
corrected CCRL config (hash invalidated by new keys — recompute + re-approve).

## Candidate next configs — ALL PENDING JD EXACT APPROVAL
Common: Mini, gradient lane, L4, micro2×accum16, seq1024, probe every 5,
checkpoint every 20, max-steps 20, no push, fresh tarball from build copy,
**re-baseline pure CE + generation on fixed data pipeline before step 1**
(old baseline numbers are not comparable). Kill criteria for all: probe
heldout pure-CE regression > +0.10 vs re-baselined, anchor CE > +0.10,
generation looping, or non-finite loss ⇒ kill at that probe, no continuation.
Approval JSON must name run_id + hash exactly; CLI below is the train
command once JD approves that exact hash.

### A. CE-only isolation (does aux cause it?)
- run_id `v56-mini-diag-ceonly`, aux_loss_scale 0.0, LR peak 2e-6,
  backbone_no_wte, CCRL off. Hash
  `1a178648f611f6bc24f175403b3e6ee999ba6e7fd0db90a5981ad5c37f2320db`
- Predicted aux/CE gradient ratio: **0.0** (by construction); CE grad norm
  still ~80× clip; warmup floor gives LR 2e-7→2e-6 over steps 1–10.
- Proves: if this still regresses >0.10 by step 5–10, aux is exonerated and
  LR/scope/fresh-Adam is the binding constraint. If it holds/improves, aux
  stack is the poison and gets term-by-term A/B.
- CLI: `python3 training/colab_runner.py --train-segment --model mini
  --lane gradient --run-id v56-mini-diag-ceonly --gradient-scope
  backbone_no_wte --gradient-lr-peak 2e-6 --aux-loss-scale 0.0
  --micro-batch 2 --grad-accum 16 --gpu-class L4 --checkpoint-every-steps 20
  --probe-every-steps 5 --max-steps 20 --approval <approval.json>
  --checkpoint-dir <mini_ckpt> --data-path <samurai_clean_reasoning_v2.jsonl>
  --workdir <work> --skip-probe`

### B. Low-LR full-aux (is 2e-6 simply hot for this checkpoint?)
- run_id `v56-mini-diag-lowlr`, aux_loss_scale 1.0, LR peak 2e-7,
  backbone_no_wte, CCRL off. Hash
  `dd3936e2a275d0c3e7a5312a487ec06fd6a86720234f709755e4efa93a0f3302`
- Predicted aux/CE ratio 0.12–0.20 (unchanged), Adam update RMS 10×
  smaller (2e-8→2e-7 warmup). Proves LR sensitivity: stability here +
  regression in A ⇒ LR/scope; regression here too ⇒ data/architecture.
- CLI: as A with `--run-id v56-mini-diag-lowlr --gradient-lr-peak 2e-7
  --aux-loss-scale 1.0`.

### C. Gate-open CE-only (are experts trainable at all?)
- run_id `v56-mini-diag-gateopen-ceonly`, aux 0.0, moe_gate_bias_init
  0.05004 (g=0.05 both modes), LR 2e-6, backbone_no_wte, CCRL off. Hash
  `6eee9160dbb325748b191af525b52d0fa05abf113ff140c160b341c4f03e58b8`
- Predicted: expert gradient nonzero for the first time (scaled by g=0.05
  and pull weights); aux/CE ratio 0.0. Extra kill criterion: pull entropy
  drop >0.05 or max mean pull >25% at any probe. Proves whether opening
  the council helps or destabilizes, isolated from aux. Caveat declared:
  train/eval expert-output mismatch (residual duplication in train) is
  still present in this arm — a negative result does not separate gate
  opening from that mismatch.
- CLI: as A with `--run-id v56-mini-diag-gateopen-ceonly
  --moe-gate-bias-init 0.05004`.

Recommended order if JD approves one: **A first** (single-variable isolation
against the exact A/B conditions, modulo the data/eval/warmup fixes which
are bug fixes, not variables). B/C only on A's result.
