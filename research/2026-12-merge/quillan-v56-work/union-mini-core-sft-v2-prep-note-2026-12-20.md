<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: over-cap geometry (Mini 0.6B/Flagship 1.47B caps).

# Mini core SFT v2 prep — FIXED ruler + core (2026-12-20, PREP ONLY)

Config: `union-mini-core-sft-v2-config-2026-12-20.json`
SHA-256: `afb0dec2cd58e41111b2d8f1934bf40d13deccac1471aac71c21f92216e948b4`
Approval phrase: **Approve Mini core SFT v2 afb0dec2**

Runner: `union_mini_core_sft_v2_run.py` sha `ba2ba2e8…`
Lib: `union_mini_core_sft_v2_lib.py` sha `f4e415d2…`
Tests: `test_union_mini_core_sft_v2_lib.py` sha `96f89741…`

## Why v2 (audit mini-core-sft-325d4900-audit-2026-12-20.md)
JD was right: same last-token issue before. 325d4900 kill step25 invalid
as diversity evidence:
- Gen pull was `pulls[-24:]` = final token, last prompt only. Different
  token gate0 vs step25. Same bug every prior pull-collapse kill.
- CE pull second record only, and CE not probed at step25 kill.
- Core bf16 + LR 5e-7: updates ~1000x below bf16 ULP, LN 0/43,904
  changed. "Core unfrozen" nominal only.
- Sound parts kept: OOD 0/46, looping 9/9, CE pipeline, loss jump explained.

## Fixes (same SFT design otherwise)
1. **Pooled pull**: all token rows × 24 layers × all forwards.
   Gen: 3 primary prompts × 48 tok. CE: heldout+anchor seq512 pooled.
   `pull_rows`/`pull_forwards` logged; gate0 asserts rows ≥1000 each.
2. **CE pull every probe** (25 steps), cross-check always present.
3. **fp32 core deltas**: LN/bias/moe_gate delta params via hooks, bf16
   base frozen, delta added alone (representable). Step1 assertion
   `core_delta_norm>0`; drift from fp32 deltas; merge bound only on pass.
4. **Re-baseline gate0**: old 3.3057/3.2557/3.3174 retired. Pooled gen+CE
   baselines measured+locked at gate0, floor = baseline−0.05, sanity
   2.5<baseline≤3.526 else stop-report. Resume needs baselines JSON.

## Tests (CPU tiny slice, PASS)
`~/workspace/.venv-torch/bin/python test_union_mini_core_sft_v2_lib.py`
- Pooled pull 2.3509 (3 rows) vs last-only 0.0 — bug would fail test.
- Tiny bf16 model, 25 steps @ core LR 5e-7: core_delta_norm 0.00020657,
  nonzero 274/306, LN delta max 1.25e-05, base unchanged pre-merge,
  merge zeroes deltas. ALL TESTS PASS.
- Runner+lib+test py_compile OK.

## Design unchanged
Step90 floor union base 665,048,805 (0.7B cap), Stage A 500 steps
seq512 batch2 accum4, mix 60/20/20 additive 149M-token cleaned set,
no unlikelihood, OOD-50 bf6bbef7, Colab credits first (274.82 left).

## Blockers
1. JD exact-hash approval **afb0dec2**.
2. Gate0-only dry verify Colab before training (pooled baselines lock).
3. Architecture modules still OFF in runner — core first, modules next,
   do not claim arch active.
4. Flagship 1.47B vs 1.574B header (not blocking Mini).

Nothing launched/pushed/adopted. Originals untouched.
