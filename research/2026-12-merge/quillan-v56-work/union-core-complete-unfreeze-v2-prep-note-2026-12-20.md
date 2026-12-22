# Core-complete unfreeze v2 — prep note (2026-12-20)

**Prep only. NOT launched.** No launch, push, or adoption without JD exact-hash approval.

- Successor config: `union-core-complete-unfreeze-v2-config-2026-12-20.json`
- SHA-256: `41a4b647bc94ced46bc07147cab0d092e6a8089b218f524575d261e8008e0fed`
- Hash prefix: `41a4b647`
- Predecessor: `union-core-complete-unfreeze-config-2026-12-20.json`, SHA-256 `16f58f0d1636152ccfdcba727bb0e225fb12e658aef96db2ccf7f28c2b8b2dc9`, KILL at gate0 stop-report, zero training steps (see `union-core-complete-unfreeze-report-2026-12-20.md`).

## Declared change: gen-probe pull baseline re-derived

The predecessor expected a gate0 gen-probe pull baseline of ~3.281. That figure was **invalid as a gate0 baseline**: it came from step-5+ probes in the amended (`980b7d6d`) and loop-token (`89cd2ad3`) runs, i.e. measurements taken **after training had already begun**, not at gate0. The predecessor's own stop rule caught this — measured gate0 gen pull was **3.3057**, diff 0.0247 > 0.01, so the run stopped before any training step, exactly as pre-declared.

- True gate0 offset: CE pull 3.3143 − gen pull 3.3057 = **0.0086** (not the ~0.033–0.036 previously claimed; that compared CE gate0 against post-training gen probes).
- Successor baseline: **3.3057** (measured gate0, zero training steps).
- Successor floor: **3.2557** = 3.3057 − 0.05. **Same 0.05 width** — the bound is not loosened, only the baseline is corrected to the true gate0 measurement.
- Stop rule updated accordingly: at this run's gate0, if measured gen pull differs from 3.3057 by >0.01, STOP and report before training; floor 3.2557 locked, never adjusted mid-run.
- Historical collapses still kill: amended s2-45 gen pull 3.1404 (drop 0.1653) and loop-token s1-25 gen pull 3.1423 (drop 0.1634) are both below floor 3.2557. No past verdict changes.

## Declared correction: LoRA parameter count

- Predecessor estimated 356,352 backbone LoRA params (assumed down_proj in-dim 4864). Gate0 scope check verified actual **307,200** (actual eff_ffn smaller).
- Corrected in `backbone_lora.params` (unmerged total now 665,356,005, still < 0.7B cap; merged total unchanged exactly 665,048,805) and `trainable_scope.backbone_lora` 356352 → 307200, with `trainable_scope.total_trainable` 72237952 → 72188800 (sum of listed scope; plus core_unfreeze 369,560 = 72,558,360, matching the verified runner total in the predecessor report).

## Exact diff vs 16f58f0d

Scope/design otherwise identical. Only these fields changed:

1. `name`: `union-core-complete-unfreeze-config-2026-12-20` → `union-core-complete-unfreeze-v2-config-2026-12-20`
2. `backbone_lora.params`: 356,352 estimate → 307,200 actual (text above); unmerged 665,405,157 → 665,356,005
3. `kill_criteria[0]`: gen baseline reference 3.281 → 3.3057
4. `kill_criteria[1]`: "gen pull drop>0.05 vs locked gate0 gen baseline" → "gen pull drop>0.05 vs 3.3057 (floor 3.2557)"
5. `prior_runs`: appended predecessor entry `16f58f0d…` gate0 KILL verdict
6. `pull_bound_rederivation_DECLARED.data.gen_probe_pull_early`: declared invalid (step-5 post-training probes), measured gate0 3.3057
7. `pull_bound_rederivation_DECLARED.data.measurement_offset`: ~0.033–0.036 → true 0.0086
8. `pull_bound_rederivation_DECLARED.gate0_gen_baseline_rule`: baseline 3.3057, floor locked 3.2557, stop if gate0 differs >0.01 from 3.3057
9. `pull_bound_rederivation_DECLARED.new_bound`: gen floor ~3.231 (expected) → baseline 3.3057, floor 3.2557
10. `pull_bound_rederivation_DECLARED.not_loosening_proof`: drops recomputed vs 3.3057 (0.1653/0.1634), still kill
11. `start_point.gate0`: gen pull "baseline measured+locked" → "3.3057+/-0.01 with floor locked 3.2557"
12. `trainable_scope.backbone_lora`: 356352 → 307200
13. `trainable_scope.total_trainable`: 72237952 → 72188800

Everything else — start point, core unfreeze scope/LR/drift kills, LoRA scope/rank/LR, experts/new-rows/loop-rows, mix, steps, probes, CE bounds, final gate, binding constraints, venue — byte-identical to predecessor.

## Gate for JD

Approve exact hash `41a4b647…` to launch. Until then: prep only, originals untouched, nothing pushed or adopted.
