# FINISH-2 Adoption Report — 2026-12-18

JD approved all four exact hashes 2026-12-18. Sequential Colab L4 headless.
No push/publish/upload; checkpoints remote workdir only; originals untouched.
Raw: train_finish2_*.log, finish2_collected.json, collect_finish2.log.

## Pre-launch checks
- ABC arm C verdict (evidence in workspace): KILLED step 5, gen looping
  (gate-open CE-only LR 2e-6). Does not change base recipe; ABC-B low-LR
  full-aux remains winner. Proceeded.
- Hash recompute: all four MATCH approved hashes — but only with torch +
  PYTHONPATH=src (paper_flags import); without torch import fails silently
  to {} and hashes differ. Verified locally and again in-driver on Colab
  (HASH_MATCH each arm) before launch.
- Infra: first Colab session died mid-upload (~part-0283), recreated same
  L4/config, re-uploaded; council arm connection lost once before probe,
  rerun same approved config — both attempts killed step 5 identically
  (heldout 5.4869 / 5.4870), so verdict is not an infra artifact.

## Probe table (heldout pure CE / anchor CE; rebaseline 5.5782 / 5.4497)
| arm | step5 | step10 | step15 | step20 | verdict |
|---|---|---|---|---|---|
| control 6c1cf525 | 5.5701/5.4424 | 5.5604/5.4354 | 5.5663/5.4448 | 5.5730/5.4527 | COMPLETE 20, non-looping |
| gate 0144ab0c | 5.4857/5.3726 | — | — | — | KILL step5 looping |
| gate-format b61f0521 | 5.4857/5.3727 | — | — | — | KILL step5 looping |
| gate-council 1983fc92 | 5.4869/5.3739 (×2) | — | — | — | KILL step5 looping |

Pull (entropy/max mean pull; baseline 3.0370/0.1736):
control 3.0387→3.0484 / 0.1727→0.1679; gate 3.0568/0.1624;
gate-format 3.0567/0.1625; gate-council 3.0732/0.1746. No entropy or
max-pull kill in any arm; all above 2.82 floor, max pull <25%.

Generation step5: control non-looping (repetitive prose, detector pass);
all gate arms identical degenerate loop "1.5% of 5% of 5% of 5%…".

## Adoption verdicts vs thresholds
Thresholds: step20 heldout ≤ control+0.05, anchor ≤ control+0.05,
entropy drop ≤0.05 & ≥2.82, max pull ≤25%, non-looping; format letter
argmax ≥96% slice.
- Gate #1: NOT ADOPTED as-is. CE/anchor/entropy/pull all pass with margin
  (heldout −0.084 vs control step5, anchor −0.070), but generation looping
  kill = threshold fail. No step-20 data.
- Format #2: NOT ADOPTED (inherits gate kill; format itself exact-parity
  vs gate: Δheldout −0.00003; letter-argmax slice not measured — arm died
  before/at probe, no checkpoint eval run).
- Council #3: NOT ADOPTED (inherits gate kill; vs gate Δheldout +0.0012
  noise-class, entropy +0.016, max pull +0.012).

## Proven
- Control replicates ABC-B exactly (same probe numbers): recipe stable,
  non-looping 20 steps at LR 2e-7 full-aux.
- Hand-written gate in training: council contributes, CE improves
  materially at step5 (−0.084 heldout, −0.070 anchor vs control),
  entropy rises, max pull falls. Experts no longer dead.
- Gate-on generation collapses to a numeric loop by step5 at this recipe —
  reproducible across gate/format/council and council rerun. Format and
  council are neutral on top of gate at step5 (deltas ≤0.0012 CE).

## Unverified / next
- Whether lower gate target/modulation, lower LR, or gate ramp-in avoids
  looping while keeping CE gain — needs new configs + JD exact-hash approval.
- Step-20 gate-arm CE, format letter-argmax, Flagship transfer.
- Looping detector is single-prompt; broader generation battery unrun.
Recommendation: gate target sweep (e.g. 0.01/0.025 caps) at LR 2e-7,
20-step probes, same kill criteria; do not adopt current gate config.
