<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: fixed swarm rank (rank tunable).

# Missing Pieces Audit — Mini vs Quillan-Ronin Architecture
2026-12-16, evidence only. Sources: probe_report.json, checkpoint safetensors header (7,481 tensors, 599,064,677 params), colab_runner.py, quillan_v5_4_oni.py, GAPS-CLOSED-REPORT.md, PHASE reports, paper-map-v2 SYNTHESIS.

## Verdict up front
JD's instinct is correct: a lot is missing/inert. But the missing pieces are mostly NOT why CE is 5.51. The backbone itself is undertrained (Stage2 stopped descending, never converged). Missing modules explain capability ceiling; undertraining explains current floor. Both must be fixed, in that order of measurement.

## 1. CCRL
- **In model code:** `CCRLFramework` (oni:2201) = one Linear value head (hidden→1) + router entropy. Checkpoint has `ccrl` tensors: 2 tensors, 897 params — it was saved, i.e. present but trivially small.
- **In training loop:** runner has ZERO CCRL references. It enters training only indirectly: model forward computes `aux["ccrl_value"] = -value.mean()` (oni:6980) and `total_aux_loss` adds it at weight **0.005** (oni:7515-66 list). So CCRL's entire training effect today = maximizing a random-ish value head's output at 0.005 weight, with no reward signal, no advantage, no council-agreement target. Paper-map v2 verdict: "CCRL two non-CCRL stubs (48/49)".
- **Pack:** paper_86_90 pack has `CouncilCalibratedReward` (reward×agreement×ethics_gate) — not wired into runner loss.
- **"100x faster" plausible?** No mechanism in current code could produce it: a value head cannot accelerate CE descent 100x; at best a real CCRL (calibrated reward shaping / curriculum / advantage-weighted updates) improves sample efficiency — literature-scale gains are 1.2–3x, not 100x. 100x would require it to replace gradient steps (e.g. closed-form WSP-style updates), which is a different claim needing its own proof.
- **Measurable test:** A/B 20-step probes, identical config ± real CCRL reward term (agreement-weighted advantage from council pulls + held-out CE delta as reward), compare CE slope/step and tokens-to-CE-5.0. If slope ratio <1.2x, CCRL-as-accelerator is dead; keep as governance telemetry.

## 2. Missing / random-init modules (checkpoint header + probe P1)
Probe missing keys: 19, all declared. Header confirms zero tensors for: abductive_jump, diverse_moe, mod_routers, mixture_of_recursions, ste_pack, recurrence (gate/iter_embed random-init at load).
- **abductive_jump** (14 tensors random): capability-relevant if its output feeds hidden state — currently random noise injected or gated off; either way not trained. Impact: unknown until ablation.
- **recurrence gate/iter_embed** (4 tensors random): GRT R=2 measured −0.021 CE despite random gate — trained gate could add more. Impact: moderate, measurable.
- **diverse_moe / mod_routers / mixture_of_recursions:** config-forced OFF by JD binding (no token skipping) — absence is by design, not a gap. Checkpoint config had them true; runner forces false.
- **grt_core:** 9 grt tensors present (3.24M params) — partially there.
- **ste_pack.dfa.B:** declared migration drop, designed absence.
- **lm_head:** tied to wte, not missing.
- **Council:** 0 tensors named council; experts 6,528 tensors / 17.55M params present. Prism 456 tensors / 25.46M present.

## 3. Paper packs
31 paper_*.py pack files; 33/33 packs import (Phase 1). Paper-map v2 (160 docs): packs exist for nearly all, but fidelity is the issue — sidecar blends at 0.005–0.05 aux weights, several inverted mechanisms (DGPO critic, MOPD KL), fake metrics found and removed, inert RL wiring. Prior audit: 0 faithful in-model packs in Formal Papers map; six-pack deep check 5 improper / 1 partial / 0 faithful. Packs are telemetry/aux-loss seasoning, not load-bearing architecture, until each is wired into the residual stream or loss with a measured CE delta.

## 4. Training lanes NOT running
Runner lanes: only `wsp`, `gradient`, `wsp+gradient` (AdamW CE + EGGROLL-ES on adapters).
- **CCRL:** not a lane; 0.005 aux stub only (above).
- **GRPO/DAPO:** aux terms exist but inert — self-ratio `grpo(log_p, log_p.detach())` (oni:7217), ratio=1 by construction, 0.01 blend. No rollouts, no reward, no group baseline.
- **DGPO/DPGO:** aux term gated on `_last_dgpo_adv` which nothing sets in runner; pack adds critic the paper eliminates.
- **Continual (WikiSkill):** Phase 6 built harness-side (hash-chain, rollback) — not connected to weight updates in runner.
- **DPO/preference:** not in runner at all.

## Ranked fix list
| # | Fix | Impact | Effort | Measurable test |
|---|---|---|---|---|
| 1 | LR sweep backbone (5e-6/1e-5/2e-5, 20-step probes) then full epoch at winning LR | Highest — only path to PPL≤7 | Low (configs cut) | CE slope/step, gen not looping |
| 2 | Ablate random-init modules (abductive_jump, recurrence gate): zero/gate-off vs random | Medium — removes noise or proves value | Low | Held-out CE delta identical batches |
| 3 | Real CCRL reward term A/B (agreement-weighted) | Unknown — test before believing | Medium | CE slope ratio vs baseline probe |
| 4 | Fix GRPO wiring (rollouts + reward + group baseline) or delete aux stub | Medium for reasoning post-training | High | Reward/CE on held-out reasoning set |
| 5 | Train recurrence gate (unfreeze in scope) | Low-medium (−0.021 already random) | Low | R2 CE delta before/after |
| 6 | Pack-by-pack CE-delta gate: any pack claiming capability must show delta or be labeled telemetry | High for honesty, low for CE | Medium | Per-pack ablation table |
| 7 | Continual lane hookup (WikiSkill → weight update with rollback) | Long-term goal | High | Accept/rollback rate + CE retention |
| 8 | .qlon prism rank-16 spec/engine extension | Shipping, not training | Medium | Parity Δlogit ~3e-07 on real Mini |

## Bottom line
Missing: real CCRL, real RL lanes, trained abductive/recurrence modules, faithful packs, continual weight updates. Not missing: council, prism, ternary backbone, dense-pull — those are in the checkpoint. The model isn't fake; it's unfinished and undertrained, and the fastest honest path is fix #1 measurement first, then #2/#3 ablations while it trains.
