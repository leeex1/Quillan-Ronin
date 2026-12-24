<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: fixed swarm rank (rank tunable).

# Audit Fixes Report — 2026-12-19
JD approved fix order 14:10 EST: docs numbers first, then code defaults.

## Phase 1 docs — PUSHED
Commit `361fd5b29efa0edbbcd1a7d40d726dc562558b0e` leeex1/Quillan-Ronin main (README.md + MODEL_CARD.md), connector push_files, read-back verified (12 KiB/token line live).
- Canonical honesty block added both files (wins over older sections): KV corrected Mini 12KiB/tok 24GiB@2M, Flagship 32KiB/64GiB; swarm 9.52B design/virtual vs 516,216 params/expert executed, pop 30; context cap4096/128k finish/2M aspiration; ternary scope backbone BF16; council gate zero default honest; Big Boy/ARC-99s/HLE/Dragon labels; tokenizer id overflow; Flagship residual PC-header-sourced; license NOASSERTION mismatch; rank8/tok/s historical; live unique 596,237,755.
- Swarm canonical line qualified; heading Dec19 audit-corrected.
- Big Boy warning: ALL Track-A cells pending/presentation arithmetic do not quote; ARC-AGI-3 99s unverified/withdrawn (2 locations).
- Dragon row + PPL line labeled historical quick-run unverified.
- MODEL_CARD context row cap4096 (was 2,097,152 current spec).
Historical preserved, minimal diffs. Deep sections still contain design language — honesty block scopes them; full deep rewrite not done (declared remaining).

## Phase 2 code defaults — build copy only, NOT pushed (JD tap needed)
`~/workspace/quillan-build/src/quillan_v5_4_oni.py`, `training/colab_runner.py`, `tests/test_handwritten_moe_gate.py`:
- `use_handwritten_moe_gate` False→True (dataclass + runner default; explicit config hash overrides; flag-off legacy parity retained)
- `expert_train_eval_parity` False→True (both)
- `moe_routed_scaling_factor` 0.05 canonical single source comment; pairwise 0.005 superseded
- `system_prompt_text` empty→non-empty identity lock default (deploy Modelfile overrides)
- CCRL honest label: OFF default, costs detached, w=0.03 no measurable effect
- Tristack honest label: state not threaded, per-token gated MLP resets
- Gate test explicit parity=False (legacy train path); defaults verified True/True/0.05/non-empty
Tests: handwritten gate 7/7 PASS, expert parity 7/7 PASS. No added params.
WARNING: default flips change future config hashes and gate-on backbone training looped in every Dec18-19 recipe — adoption in a training launch still needs exact-hash JD approval + kill criteria. Code push held per task.

## Oscillation architecture gap (JD Dec19 follow-up)
Honest label: **brain-inspired design; 5-band oscillator NOT yet implemented.** Do not claim implemented.
Current code: DQSO Kuramoto phase sync module exists (quillan_v5_4_oni.py:2326), AQCS phase angles theta_i derived from pull probs (:2432), E_ICE analytic bound E=I_s·gamma_max²·k_B·T·ln2 (:2298), e_ice_limit_ms=100. No delta/theta/alpha/beta/gamma band oscillators, no cross-frequency coupling, no phase state threaded across tokens/layers, Lee-Mach-6 governor not a measured runtime bound in forward.
Gap vs spec:
- Delta (0.5-4Hz analog): consolidation — absent; no slow state/consolidation write path.
- Theta (4-8): phase should modulate gamma expert bursts — absent; theta_i is static pull-derived angle, no phase evolution.
- Alpha (8-13): pull gating/inhibition — absent; pull is softmax only.
- Beta (13-30): dense-pull maintenance/status-quo — implicit only (dense-pull always on), no beta gain.
- Gamma (30-100): expert burst binding — absent; experts fire uniformly every token.
- Thermo bounds: E_ICE formula present, not enforced as Lee-Mach-6 latency/energy governor with measured budget + wastegate.
Hand-written program #7 spec outline (≤200-word spec, evaluator, flag-off parity, no added params):
written phase increments per layer (theta slow, gamma fast), pull' = pull·(1+a·cos(theta_phase)) renormalized, alpha gate suppresses low-pull experts, beta gain stabilizes pull vs previous token, delta EMA consolidation of pull prior; E_ICE budget caps a/beta gains, fail-loud if exceeded. Deterministic, ternary phase table.
A/B kill criteria: held-out pure CE Δ>+0.05 vs re-baseline 5.5782 kill; anchor Δ>+0.10 kill; generation looping kill; pull entropy <2.82 or max pull >25% kill; latency >E_ICE budget kill. Adoption only measured gain + JD exact approval.

## Remaining ammo
Deep README design-language sections (scoped by honesty block, not rewritten); HF Flagship card describes Mini; tokenizer specials canonicalization code; Flagship header to VM; backbone BitLinear migration vs claim (claim corrected, migration not done); swarm-at-inference deterministic path; Big Boy re-run; branch cleanup 8 dependabot (JD tap); code defaults push (JD tap).
