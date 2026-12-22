# WSP anti-loop (VM CPU) — prep note (2026-12-20)

Config: `union-wsp-antiloop-vm-config-2026-12-20.json`
sha256: `4dd15c0fed89206e3b345210852bdd3f3acd802d243dbe750d0f6ed6c1ce9ffd`
Status: PREP ONLY, nothing launched/applied. JD exact-hash approval required.
Approval phrase: "Approve WSP anti-loop VM 4dd15c0f".

## Why this lever
41a4b647 (core-complete v2) killed step5: gen pull 3.3057→3.2049 (drop
0.1008) before looping broke — wider training scope collapses pull faster.
Pre-declared next lever: WSP anti-loop or larger SFT. JD chose WSP, faster
in VM if possible. Zero backprop, zero optimizer steps, no scope widening.

## Design (hand-written program, ≤200-word spec in config)
Start: s1-90 floor `29d4f36a…` on union base `487e3db4…` (same clean
floor as 41a4b647 gate0; step5 kill ckpt rejected, pull already dead).
- Arm A (bias damping, alpha 0.02/0.05/0.10/0.20): layers 18–23
  `moe.c_fc.bias` + `attn.c_attn.bias` scaled by (1−alpha·(layer−17)/6).
  Targets audit finding: late-layer bias RMS 1.55–2.66 vs weight RMS
  0.003–0.019 → constant offsets dominate, context-insensitive cycles.
- Arm B (loop-row shrink, beta 0.01/0.02/0.05): tied wte/lm_head rows
  for the 54 enumerated cycle-token IDs scaled by (1−beta).
- Arm C1: smallest passing A + smallest passing B, only if both pass
  pull bounds and reduce looping. Grid frozen; no mid-run extension.
Everything else untouched (backbone, LN, moe_gate override 0.05, experts,
specials). Params unchanged 665,048,805 ≤ 0.7B. Build copy only.

## VM feasibility (measured at prep, honest)
VM: 4 cores, 7.8GiB RAM total, only ~0.6GiB available at prep time,
58G disk free, numpy present, **no torch in system python, none found
under home**.
- Edit step: streaming numpy edit of 12 bias tensors / 54 rows —
  seconds-to-minutes, trivially VM-feasible.
- Probe step blocker: CE/pull/generation need the torch runner. Either
  reuse a prior CPU env if one exists at launch or one-time venv +
  CPU-torch install (declared deviation). Environment gap, not compute.
- Memory: BF16 weights 1.33GB resident, no FP32 master; CE logits
  chunked (unchunked seq512×273648 FP32 = 560MB); peak target ≤3.5GB.
  Preflight: ≥4GiB RAM available or don't start.
- Runtime estimate (not measurement): gen probe 15 encodings×48tok =
  720 decode tokens ≈0.96 TFLOP + custom overhead → 5–20 min/arm;
  CE 2+2 seq512 batched → 2–8 min, survivors only; gate0 10–25 min.
  Full grid worst case ≈1.5–4h wall-clock. First-arm timing reported;
  >2× estimate → stop and re-scope with JD (Colab may then be faster).

## Probes / kills (nothing loosened)
Per arm: gen pull + max pull; 48tok looping 9 mini + 6 union encodings,
raw gens verbatim; CE (like+union) + CE pull for screening survivors,
mandatory before any pass claim.
Kills: gate0 mismatch >0.01 gen baseline = stop-report; gen pull
<3.2557 (locked floor) or CE pull <3.2674 or max pull >0.25 = arm dead;
CE regression >+0.05 (like vs 5.8460/5.5228, union vs 6.1568/5.6150)
= arm dead; looping not reduced vs 9/9+6/6 = not a pass candidate;
any out-of-scope tensor diff = whole run dead.
Pass: 3/3 primary non-looping both encodings, ≥2/3 secondary, CE bounds
held≤5.8660/5.5428 like, ≤6.1568/5.6150 union, pulls in bounds, scope
audit exact. Bound artifact only on pass; no adoption/push without JD.

## If it fails (pre-declared)
No arm reduces looping inside pull/CE bounds → bias-dominance +
loop-row-gain insufficient at safe edit sizes. Next: larger clean SFT,
own exact-hash config. Not bigger alpha/beta, not scope widening, not
repetition penalty.
