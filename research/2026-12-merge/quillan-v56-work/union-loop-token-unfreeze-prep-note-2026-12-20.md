# Bounded loop-token row unfreeze — prep note (2026-12-20)

Config: `union-loop-token-unfreeze-config-2026-12-20.json`
sha256: `89cd2ad3f20960eb457a8d43f4924253803cd8526a3d7d48f11babe50538971b`
Status: PREP ONLY, not launched. JD chose this lever 2026-12-20 13:18 EST;
exact-hash approval of this config required before launch.

## Why this lever

Amended 980b7d6d killed stage2 step45 (pull entropy drop 0.177 > 0.05),
9/9 prompts looping at every probe, unlikelihood 0.367→0.237 while fresh
greedy still cycled — the pre-declared scope-insufficiency criterion met
exactly. Experts+new-rows gradient never touches the cycle tokens' own
rows. This config unfreezes ONLY those rows, bounded.

## Loop token set: 54 rows, cap 64

Enumerated from token IDs in the amended ledger raw generations (19 probes,
153 prompt-generations; mini=union at gate0/CE probes): union of cycle
tokens at gate0 + stage2-step45 across all 9 prompts. Gated subset 46;
reported-general prompts add 8 (484 that, 679 have, 885 's, 1374 real,
2006 way, 2316 own, 2543 line, 2608 state) — disclosed; reported prompts
stay ungated and excluded from training data.

IDs: 8 9 11 13 15 16 17 25 77 87 90 92 261 290 314 316 326 328 350 354
357 382 392 410 413 425 484 548 623 625 672 679 885 976 1243 1374 1655
1682 1890 1899 2006 2316 2381 2543 2608 2684 3204 4061 4435 4745 9186
10958 35280 63757
Strings include the actual cycle material: ` {`, ` "`, `string`, `":`,
`description`, ` \`, `frac`, `{`, `}`, ` =`, `(x`, ` the`, ` a`, ` good`,
` thing`, ` reader`, ` want`, ` be`, ` I`, ` *`, `The`, ` (`, `198`,
` same`, ` state`, ` of`, etc. (full map in config).

54 rows = 48,384 params (0.007% of model), 0.02% of vocab. Cap 64
pre-declared; set never grows mid-run — a substitute-token cycle is
scope-insufficiency evidence, not a widening excuse. Risk declared: set
includes ultra-common tokens (the/a/./is/and/to/I/be/of); bounded by LR,
drift kill, positive-CE pairing, CE kills, rollback.

Tied head verified: amended runner line 106 `m.lm_head.weight=m.wte.weight`
— one row per token, embedding+head move together, zero added params.
Implementation: zero-init 54×896 delta-parameter with embedding/head hooks
(same pattern as new rows); every other existing row provably untouched.

## Start: s1-90 floor, not s2-40

- Chosen: union base `487e3db4…dc92` + stage1-step90 trainable
  `29d4f36ae016b931f1761e21be6b5e2af122bf2ec6aa1a5e7936ac943a4d14a2`
  (hash re-verified on VM at prep). Pull entropy 3.3143, like 5.8431/5.5170,
  union 6.1559/5.6113.
- Rejected s2-40 rollback `f72be47f…15ab` (hash re-verified): inherits 40
  steps of the experts-only recipe that entropy-killed at 45; gen-probe
  pull already ~3.281 (drop ~0.036 of 0.05 bound), like held worse
  (5.8486). Spends headroom, confounds attribution.
- Rejected deterministic re-merge/re-anneal: checkpoint already on VM.

## Recipe (single-variable vs amended stage2)

90 steps, mix 40% code / 40% general / 20% union replay, unlikelihood 0.5
at repeat positions of frozen 6-prompt rollouts — all identical to amended
stage2. Only change: loop-row scope + start point.
LR: loop rows 1e-5→5e-6 cosine wd0; experts 5e-6→2e-6; new rows 5e-6.
Drift kill: any loop row L2 > 0.10 or cosine < 0.998 vs start row.
Trainable total 71,881,600 (experts 5,849,088 + new rows 65,984,128 +
loop rows 48,384). Total params unchanged 665,048,805 ≤ 0.7B, vocab
273,648, coverage 100%, backbone/specials/moe_gate frozen, dense-pull 34.

## Gates / kills (nothing loosened)

- Gate0 reproduction ±0.005 vs s1-90 numbers; baseline looping recorded.
- Pull entropy bound UNCHANGED: drop ≤0.05 vs 3.3174, max pull ≤0.25,
  both CE-probe and gen-probe measurements (amended kill was gen-probe
  3.1404). Headroom restored by start point, not by loosening. Drop
  >0.035 = prominent early-warning in ledger, not a kill.
- CE kills: like dCE >+0.05 vs 5.8460/5.5228, union regress >+0.05 vs
  6.1568/5.6150. Corpus code<500/general<5000 kill. Memorization
  exclusions identical (code 1,861 / general 38,044 expected).
- Final gate: 3/3 primary non-looping 48tok bias0 both encodings, ≥2/3
  secondary, like ≤5.8660/5.5428, union no regression, pull/drift/
  specials/params/coverage pass, raw gens verbatim. Bound artifact only
  on pass; no adoption/push without JD.

## If it fails (pre-declared)

Scope-insufficient if: unlikelihood falls + drift nears bound + greedy
still cycles; substitute-token cycles form; reported prompts still loop;
CE/pull kills hit first; domain-local break only. Next levers, each own
exact-hash approval: low-LR backbone LoRA/late-layer, larger clean SFT,
hand-written WSP anti-loop program. Repetition penalty excluded.

## Venue

Colab T4 remaining credits (JD authorized Dec 20, use before cutoff),
stop session after download. CPU fallback declared slice (2+2 seq512
eval, batch1 seq256 train, seed 20261216).
