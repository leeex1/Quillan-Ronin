# Mini ternary core v3 — next lever prep — 2026-12-21
PREP ONLY. No launch/training/Colab/adoption/push/publish. JD exact-hash approval required.
Config: `union-mini-ternary-core-v3-config-2026-12-21.json`
SHA-256 `ed42b82cbd149e22ff1fb81f049d561ccde7077bec40b9f4c6a0b8e0470ffca1`
**Approval phrase: Approve Mini ternary core v3 ed42b82c**
Runner fork: `union_mini_ternary_core_v3_run.py` SHA-256 `4b549a35874f8d7441deb193e84df2623037fc4f61884b3e46876a7ec2e538f6` (fork of v2 runner b256faa5; libs unchanged: bitlinear_ternary_v2_lib 45d24bc9, union_mini_core_sft_v2_lib)

## Diagnosis — why fa4c0edf KD Stage A is not moving capability
Interim evidence (step 350/500): shock solved 0.0761 nat (arm B per-row γ×1.35+INT8, CE 5.9148 vs bf16 5.8431); CE like-held 6.0092 (+0.094 vs gate0, worsening: step300 +0.061); union-held 6.2455; looping 9/9 mini + 6/6 union; OOD 0% (0/46); pooled CE pull 3.1347 (drop 0.0116, floor −0.05), gen pull 3.1729 — diversity holding, capability flat; ternary audit pass every probe; core drift norm 0.0266; trit flips 1,153 in 75 steps.

1. **KD teacher is the broken model.** Teacher = frozen bf16 union step90: CE 5.8431, looping 9/9, OOD 0%. KD w0.5 T2 pulls the student toward that looping distribution on every microbatch, directly fighting the additive SFT CE that is supposed to teach escape. Distilling from yourself when yourself loops is an anchor, not a teacher.
2. **Core LR nominal.** Core fp32 deltas (LN/bias/moe_gate, 369,560 params) at LR 5e-7: drift RMS = 0.0266/√369560 ≈ 4.4e-5, vs bias RMS up to 2.39 and LN ~1.0 (core-audit: LN at init, moe_gate zero in checkpoint, late layers bias-dominated). Movement is real (audit fix works) but ~4 orders below the quantities it must correct. Max cumulative Adam delta at 5e-7 over 500 steps ≈1.8e-4.
3. **Shadow LR highest, churn without gain.** Ternary shadow LR 2e-5 (40× core): 1,153 trit flips/75 steps while CE worsens — backbone flipping, nothing learned.
4. **LoRA small + narrower than config text.** LR 1e-6, layers 16–23, targets attn.c_attn/c_proj + moe.c_proj only — moe.c_fc (the bias-dominated FFN) has no LoRA in the v2 runner despite "q/v/o/down" config language. Declared honestly in v3; targets unchanged to keep one-variable discipline per group.
Pooled pull holding rules out diversity collapse as the current failure. This is an objective/LR-allocation failure, not a ternary failure — conversion is proven.

## Design — what changes vs fa4c0edf (and only this)
- **KD OFF.** Teacher not loaded; loss = additive CE only (60% SFT completion-masked / 20% text / 20% union replay, unchanged). Side benefit: −1.33GB bf16 teacher + no teacher forward/step → less host-RAM death pressure (5 deaths in v2). Declared risk: weaker donor-retention anchor; monitored by CE like/union gates + replay mix.
- **Core LR 5e-7 → 1e-5** peak, warmup 25, cosine →5e-6 (×20). Max cumulative delta ≈3.7e-3, still ≪ drift bounds (LN max 0.05, bias RMS 0.05). Step-1 drift assertion retained.
- **Shadow LR 2e-5 → 5e-6** cosine →1e-6. Backbone stability; flip-rate >0/100 steps still required (fake-training kill).
- **LoRA LR 1e-6 → 5e-6** warmup 25 cosine →2.5e-6.
- Unchanged: experts 5e-6→2e-6 wd0.01, new rows 5e-6, loop rows 1e-5→5e-6, seq512 batch1×accum8, 500 steps, STE leak 0.1, per-row γ1.35 + INT8, dense-pull 34, modules OFF declared, no unlikelihood, Mini 665,048,805 ≤0.7B, stage-1 ternary 53.8% declared exempt (no whole-model claim).

## Starting checkpoint branch (predeclared, approval covers the rule)
- **If fa4c0edf final gate PASSES:** start from ternary v2 bound artifact; hash recorded at gate0; gate0 re-baselines pooled pull/CE/OOD/looping, floors locked from measured gate0. Runner gap declared: bound-artifact load path must be dry-verified gate0-only before any training step in this branch (fork currently merges step90/resume checkpoint).
- **If fa4c0edf final gate FAILS (expected on trend):** start FRESH ternary conversion from union base 487e3db4 + step90 floor 29d4f36a — gate0-equivalent CE 5.9148 — NOT the KD-degraded step350/500 checkpoint. Gate0 arm B only; shock must reproduce ≤0.15 nat or stop-report. Runner as forked executes this branch.
- Never: intermediate KD checkpoint start, silent substitution.

## Gates / kills (predeclared)
Probe every 25: CE like/union held+anchor EVERY probe; pooled CE pull + pooled gen pull (gate0 rows ≥1000 assert, floors = measured −0.05, sanity 2.5<baseline≤3.526); 48-token looping primary+secondary both encodings; ternary audit 96 tensors; core drift (norm/nonzero/LNmax/biasRMS/gatemax); LoRA F-norm; trit flips; loop-row drift. OOD-50 (bf6bbef7, overlap-0 assert) at gate0/100/200/300/400/500.
Kills: gate0 shock >0.15/audit fail/rows<1000/baseline sanity; step1 core norm==0; nonfinite; max pull >0.25; pooled pull drop >0.05 either ruler; LN>0.05; bias RMS>0.05; LoRA>2.0; loop L2>0.10/cos<0.998; **CE like-held >gate0+0.15 two consecutive probes** (new KD-off divergence guard; resume-branch guard inactive — declared in runner); flips==0/100 steps; OOD regress >10pts ×2 probes.
Final pass: primary non-looping ≥2/3 both encodings AND secondary ≥2/3 AND OOD >gate0 AND CE ≤gate0+0.05 all four AND pull in floors AND audit pass AND params exact AND specials exact. Bound artifact only on pass; no adoption/push without JD. Any fail = NO PASS report, no improvisation.

## Rejected levers (evidence-killed)
Unlikelihood (980b7d6d/89cd2ad3: fell while greedy looped). Bias damping WSP (4dd15c0f A1–A4: looping unmoved/CE regression). Loop-row shrink (4dd15c0f B1: 12/15 only, bugged ruler). Annealing (unnecessary: shock 0.0761; arm C absmean 2.6738 proves γ was the fix). Donor teacher swap (no donor in Quillan geometry/vocab; donor-shape adoption forbidden). More KD steps (CE worsening trend).

## Venue / credits estimate
Colab T4 credits first: 260.91 units at Dec 21 08:51 EST, 1.32/hr. A100/L4/G4 refused Dec 21 while T4 active — retry better GPU only with no session active, 1 bounded try/class. Estimate (not measured): no-teacher step 20–25s (vs 34.3s) ×500 + probes ~6min×20 ≈ 4.5–5.5h uninterrupted, ~6–7.5 units; deaths/resumes add. Sequential bundle upload; checkpoint every 25, keep 2. VM CPU fallback only if credits gone, per JD.

## Dry-verify done in prep (honest limits)
- Runner fork diff vs v2: config path/hash, ledger/checkpoint/bound names, teacher block removed (TEACHER[0]=None → train_batch loss=CE only, kd_val=0), 3 LR groups + schedules, CE guard. `py_compile` PASS.
- Adam cumulative-delta arithmetic (numpy): core max delta 1.8e-4 (old) vs 3.7e-3 (v3), both ≪0.05 bounds.
- NOT run: torch tiny tests — no torch on this VM (`ModuleNotFoundError`); lib tests not re-run in prep. Gate0-only dry verify on Colab required before training steps under approval. Full-model CPU dry verify not claimed.

## What this lever does NOT prove
Core capability or done-definition (Quillan-style reasoning + near-100% OOD talking = final bar across stages); whole-model ternary (stage-1 53.8%); donor full-memory transplant; modules/prism/oscillator/swarm/governance (OFF declared, inventory v3 ~13,178 named parts upper bound — not everything, not active); Flagship cap reconciliation; Dragon; benchmarks (testing last). Full prompt untouched; nothing removed/shortened.
