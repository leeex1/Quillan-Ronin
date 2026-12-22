# Gate Sweep Prep Report — 2026-12-18

Per finish2-adoption-report recommendation. Prep only: NO training
launched, no push/publish, originals untouched, build copy only.
JD exact-hash approval required per launch.

Context: FINISH-2 gate@0.05 step5 heldout 5.4857/anchor 5.3726
(−0.084/−0.070 vs control) but KILLED generation looping; control
non-looping 20/20 (5.5701→5.5730). Question: lower cap keeps CE gain
without looping? And is train/eval expert mismatch the looping cause?

## Configs (launched:false, jd_approved:false)
Base = ABC-B/FINISH-2 recipe unchanged: LR peak 2e-7, aux 1.0,
backbone_no_wte, L4 micro2×accum16, seq1024, probe/5, ckpt/20,
max_steps 20, cleaned v2, Mini ckpt 26e0866b…a8943.
Hashes computed by runner `--print-config` (torch + PYTHONPATH=src);
g025 hash recomputed in a second independent run — identical.
Config diff vs FINISH-2 gate arm verified programmatically: exactly
{gate target, new parity key, run_id}, nothing else.

| arm | run_id | config_hash (JD approves this) | proves |
|---|---|---|---|
| g010 | v56-mini-gatesweep-g010 | `f560ab02cc4ba626e3f69f3c0d2b29c9e392f93e50d6c1c0a5d36fcad3d3e71d` | 5× lower cap (ramp 0.005→0.01): CE gain survives? looping gone? |
| g025 | v56-mini-gatesweep-g025 | `e6805bef6f268472ce23e9ae3881de319eb4a2dc3f33746842d9bd1cb973dc86` | 2× lower cap (ramp 0.0125→0.025): same question |
| g025-parity (optional) | v56-mini-gatesweep-g025-parity | `3ebdd2b4eb3357f3205552c61df87f65d513d56c281bbc7266a35ce5b17738c0` | same cap + parity fix: mismatch = looping cause? |

Files: gate-sweep-{g010,g025,g025-parity}-config-2026-12-18.json —
full config, launch command, approval template, thresholds, kill,
doc_sha256 each. Note: new `expert_train_eval_parity` key entered the
config hash (default false), so sweep hashes differ from FINISH-2 set
by design; recipe otherwise identical.

Kill (same as FINISH-2): probe heldout > rebaseline(5.5782)+0.10,
anchor > 5.4497+0.10, looping, non-finite, entropy drop >0.05,
max pull >25% ⇒ kill arm, no continuation.
Adopt: step20 heldout ≤ control+0.05, anchor ≤ control+0.05,
entropy ≥2.82 & drop ≤0.05, max pull ≤25%, non-looping.

Suggested order: g025 → g010 → g025-parity only if both loop
(parity arm then isolates mismatch vs cap; if g025 passes clean,
parity still worth one run before longer training — D9).

## Expert train/eval mismatch — investigation + fix (build copy)
Root cause, exact call sites (`quillan-build/src/quillan_v5_4_oni.py`):
- `CouncilExpert.forward`: train → `swarm(x+delta)` — residual x
  duplicated, swarm var/world terms, randn noise, 1 swarm step;
  eval → `delta` only. Batched path identical split
  (`BatchedCouncilCompute.__call__` eval short-circuit returns
  delta·SCAL; train returns h+var·0.25+(world−h)·0.1, h=x+delta).
- EvoMoE path has no train/eval split but is opt-in
  (`use_evo_moe=False` canonical), not the Mini path.
- Consequence: with gate open, training optimizes
  h_dense + g·(x+delta+swarm+noise); generation computes
  h_dense + g·delta. Consistent with FINISH-2/ABC-C: CE improves
  (train function) while generation loops (eval function).

Fix implemented, flag-gated, default OFF = exact legacy parity:
- cfg `expert_train_eval_parity: bool = False`; True ⇒ training
  returns delta only (eval semantics, plan D9 recommendation),
  both loop and batched paths. No added parameters.
- Runner: key in default_config + hash, CLI
  `--expert-train-eval-parity`, core-cfg binding list. Experts hold
  live cfg ref so post-load binding reaches them.
- Declared tradeoff: parity ON ⇒ swarm params get zero CE gradient
  (they already get zero at eval/generation; swarm training would
  need the opposite unification — swarm in eval — which changes the
  generation function and checkpoint behavior; not done, JD call).

Tests: new `tests/test_expert_train_eval_parity.py` 7/7 PASS —
legacy mismatch documented flag-off, train==eval exact flag-on
(loop + batched + cross-path), eval unchanged by flag, LoRA grad
>0 / swarm grad ==0 under parity, no added params.
Regressions: gate 7/7, format 7/7, council 8/8, prompt-lock 5/5,
training-regression-fixes 5/5 PASS.

## Proven / unverified
Proven: configs differ from FINISH-2 gate only as declared; hashes
reproducible; mismatch mechanism exact; parity fix exact in tests.
Unverified: any training outcome (that's the launch), whether cap
or mismatch (or both) causes looping, swarm-gradient tradeoff
impact at longer horizons, Flagship transfer.
Next: JD approves hashes → launch sequentially, kill criteria
enforced, report per-arm probe table vs FINISH-2 control.
