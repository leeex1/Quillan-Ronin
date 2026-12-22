# Next Mini lever — prep note (2026-12-20)

Config: `union-backbone-lora-genpull-rederived-config-2026-12-20.json`
sha256: `3961a0f4df322c18df24c42388fe68dd9ee04e18c6aedd0e049dd86b11f98439`
**Not launched. Needs JD exact-hash approval: "Approve backbone LoRA + gen-pull rederive 3961a0f4"**

## Why this lever

Two kills, same signature:
- Amended `980b7d6d`: KILL s2-45, gen-probe pull 3.1404.
- Loop-token `89cd2ad3`: KILL s1-25, gen-probe pull 3.1423, factorial broke, 8/9 looped,
  loop rows used 2% of drift budget (0.00207/0.10).

CE-probe pull never moved (~3.31 both runs); CE held. Scope expansions
(experts → +loop rows) didn't break attractors before pull collapse.

## Pull bound re-derivation (declared, not loosened)

Gen-probe pull reads ~3.281 from the earliest probes in both runs
(amended s2-5/15/25/35 ~3.281; loop-token s1-5 3.2823, s1-15 3.2809) —
a ~0.035 measurement offset below the CE baseline 3.3174. The old
0.05 bound applied to gen measurement left ~0.014 real headroom.

New: each measurement vs its own baseline, same 0.05 width.
CE floor unchanged 3.2674. Gen floor = gate0 gen baseline (measured
pre-training, expected ~3.281 → floor ~3.231; if gate0 gen differs
>0.01 from 3.281, stop and report before training).

Proof it isn't loosening: both historical collapses (3.1404/3.1423)
are ~0.14 below gen baseline and still kill. No past verdict changes.

## Backbone LoRA (the actual new scope)

Layers 16–23, q/v/o/down, rank 4, alpha 8, B zero-init.
356,352 adapter params, merged at checkpoint; merged total exactly
665,048,805 ≤ 0.7B cap. LR 1e-6 peak (warmup 5, cosine →5e-7) —
declared compromise vs historical backbone evidence (2e-6 poison,
2e-7 stable full-FT). Everything else identical to loop-token run
(start s1-90 floor, mix, unlikelihood, experts/loop/new rows, 90
steps, 5-step probes) for attribution.

## Kill conditions

Gate0 reproduction/gen-baseline rule; pull drop >0.05 vs own baseline
either measurement; max pull >0.25; loop-row drift >0.10/cos<0.998;
LoRA layer delta F-norm >2.0; like dCE >+0.05 / union regress >+0.05;
final gate unchanged (3/3 primary + ≥2/3 secondary non-looping 48tok
bias0 both encodings, CE bounds, params/coverage exact).

## Pre-declared failure evidence

- Gen pull collapses again before looping breaks → bound wasn't
  binding; anti-loop pressure itself collapses diversity. Next: WSP
  anti-loop program or larger SFT, not more scope.
- 9/9 looping through step 90, pull/CE healthy → rank-4 late LoRA
  insufficient, attractors deeper.
- CE kills first → backbone LR too hot at 1e-6, poison evidence holds.
- Gated break, reported/substitute cycles persist → prompt-local only.
- Code vs general split → domain-local only.

Venue: Colab T4 remaining credits (JD-authorized), CPU slice fallback.
No adoption/push/originals touched without JD.
