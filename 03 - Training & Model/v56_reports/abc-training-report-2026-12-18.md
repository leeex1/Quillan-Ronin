# ABC training report — Dec 18, 2026 (JD approved all three 12:49 EST)

All three arms ran sequentially A → B → C on Colab L4, exact approved
configs, hash-verified remote before training (print-config + approval
gate), no push, originals untouched, session stopped after collect.
Checkpoints were remote-only (sha256 below); ledgers/reports/pull data
downloaded beside this file (`abc_*_ledger.jsonl`,
`abc_*_segment_report.json`, `abc_*_pull_probes.json`,
`abc_rebaseline.json`, `train_abc_*.log`).

Common: Mini, gradient lane, `backbone_no_wte` (417,033,275 trainable),
micro2×accum16, seq1024, probe every 5, checkpoint every 20, max 20
steps, data `samurai_clean_reasoning_v2.jsonl` (25,393 rows, sha256
`6f11e83c…56d6` verified remote), fresh tarball from build copy
(handwritten gate + format circuit present, flag-off).

Kill enforcement: runner's own anchor/looping/non-finite kills plus
driver-enforced heldout regression > +0.10 vs re-baseline and, for C,
pull entropy drop > 0.05 / max mean pull > 25% (pull captured at each
probe: eval mode, last-block probs, 4 heldout batches micro2 seq512,
rng1234 — identical method baseline and probes).

## Re-baseline (fixed pipeline, before step 1, shared all arms)

Pure CE (`eval_ce` seq512, batch4×8, fixed record_text + prefix
masking), splits train 24,656 / heldout 505 / anchor 232 (split buckets
shifted vs CCRL era because record text now includes
system/user/think — declared):

- Heldout CE **5.5782** (PPL 264.6), anchor CE **5.4497** (PPL 232.7)
- Generation not looping: " to the same case. The reader is not a
  good, and the reader will be a good, and the reader will be a real
  question. The reader is"
- Pull entropy/token **3.0370** (eff. experts 20.84), max mean pull
  **17.36%** (expert 26)
- Load: 5 missing / 21 unexpected / 0 unknown-missing, 596,237,755 params

## Arm A — CE-only isolation (`v56-mini-diag-ceonly`, hash `1a178648…20db`, aux 0.0, LR peak 2e-6)

| step | train loss | LR | grad norm | heldout CE (Δ) | anchor CE (Δ) | gen loop | pull ent | max pull |
|---|---|---|---|---|---|---|---|---|
| 5 | 6.0352 | 1e-6 | 53.4 | 5.6090 (+0.0308) | 5.4958 (+0.0462) | no | 3.0175 | 18.41% |
| 10 | 6.0717 | 2e-6 | 48.6 | 6.1194 (**+0.5412**) | 6.0095 (**+0.5598**) | **yes** | 2.8846 | 24.47% |

**KILLED at step 10** — heldout regression +0.5412 > 0.10 (anchor and
looping also tripped). Gen: "..**1.1.1.1.1.5.5.5.5.5.5.5."
Checkpoint step-000010 sha256
`bd84255aa791f64fe35788b6adad48130564ed294fc50505f40fd67cb3aa290a`.

Verdict: with aux completely off and data/eval/warmup bugs fixed, the
regression still happens as LR reaches peak 2e-6. **Aux is exonerated
as the cause. LR/scope/fresh-Adam is the binding constraint.**

## Arm B — low-LR full-aux (`v56-mini-diag-lowlr`, hash `dd3936e2…ffbc`, aux 1.0, LR peak 2e-7)

| step | train loss | LR | grad norm | heldout CE (Δ) | anchor CE (Δ) | gen loop | pull ent | max pull |
|---|---|---|---|---|---|---|---|---|
| 5 | 6.2797 | 1e-7 | 61.7 | 5.5700 (−0.0082) | 5.4423 (−0.0074) | no | 3.0386 | 17.28% |
| 10 | 6.5643 | 2e-7 | 59.7 | 5.5604 (−0.0178) | 5.4354 (−0.0143) | no | 3.0423 | 17.09% |
| 15 | 6.3755 | 1.38e-7 | 38.6 | 5.5664 (−0.0118) | 5.4448 (−0.0049) | no | 3.0453 | 16.93% |
| 20 | 6.5279 | 2.44e-8 | 38.8 | 5.5730 (−0.0052) | 5.4527 (+0.0030) | no | 3.0483 | 16.80% |

**COMPLETED 20/20 steps, no kill.** Checkpoint step-000020 sha256
`b680c7c91734d42048886cda864b894f051e727987229f563052496d0e4386d3`.

Verdict: at 10× lower LR the same step (full aux stack included) is
stable and mildly improving — heldout −0.018 at step 10, pull entropy
flat-to-up, max pull easing 17.4% → 16.8%, generation never loops.
**LR was the poison; 2e-7 peak is survivable, 2e-6 peak is not.**
Improvement is small and partially gives back by step 20 as LR anneals
— stability proven, meaningful learning rate not yet found.

Declared incidents: B attempt 1 crashed at the step-5 probe
(driver monkeypatch recursion across persistent kernel; no probe
numbers, no checkpoint), attempt 2 OOM'd in step 1 (prior models held
in kernel memory). Kernel restarted, attempt 3 (above) ran clean from
step 0 with the exact approved config. B ledger therefore contains
three `segment_start` lines; probe rows are attempt 3 only.

## Arm C — gate-open CE-only (`v56-mini-diag-gateopen-ceonly`, hash `6eee9160…8b8`, aux 0.0, gate bias 0.05004 on 24 gates, LR peak 2e-6)

| step | train loss | LR | grad norm | heldout CE (Δ) | anchor CE (Δ) | gen loop | pull ent | max pull |
|---|---|---|---|---|---|---|---|---|
| 5 | 6.1011 | 1e-6 | 48.3 | 5.5567 (**−0.0215**) | 5.4593 (+0.0096) | **yes** | 3.0291 | 17.66% |

**KILLED at step 5** — generation looping (" to the same 1.5% of 5% of
5% of 5% of 5% of 5% of 5%"), despite the best heldout CE delta of any
arm at step 5. Pull criteria did not trip (entropy −0.008, max pull
17.7%). Checkpoint step-000005 sha256
`b2b88683cfd733bb87de394bac7952c3622acfd2ece85ce2cc2b839a7f7caa14`.
(Colab connection dropped after segment end; ledger/report/pull files
recovered by download and verified complete.)

Verdict: opening the council gate helps CE immediately (−0.0215 at
step 5 vs A's +0.0308 at same LR/data) but breaks generation into a
percent-loop — consistent with the declared train/eval expert-output
mismatch (residual duplication in train) and/or gate-open at LR 2e-6
warmup. Gate opening is promising and not yet safe; this arm does not
separate gate-opening from the mismatch.

## What this proves / exonerates

- **Aux stack: exonerated** as regression cause (A regressed with aux
  = 0; B stable with aux = 1.0).
- **LR: binding constraint.** Peak 2e-6 fresh-Adam over 417M params
  collapses CE + generation + pull entropy (3.037 → 2.885, max pull
  17.4% → 24.5% in A); peak 2e-7 is stable with full aux.
- **Gate: real effect, unsafe as-is.** Best CE movement, worst
  generation. Needs the train/eval mismatch fixed and/or low LR.
- Data/eval/warmup fixes held: no arm regressed at warmup LR; collapse
  in A arrived exactly at peak LR (step 10), not step 5.

## Proven vs unverified

Proven: exact-hash execution all arms; re-baselined pure CE; A kill,
B completion, C kill with numbers above; pull trajectories measured
identically baseline/probes.
Unverified: any LR between 2e-7 and 2e-6; gate-open at low LR;
gate-open with mismatch fixed; learning beyond 20 steps / CE gains
that persist; Flagship transfer; generation quality beyond the
32-token greedy check. B's −0.018 CE is small — inside plausible eval
noise for 32 heldout records scored (batch4×8); direction consistent
across probes but not a convergence claim.

## Recommended next step (needs JD exact approval, new hashes)

1. **B-recipe longer + LR probe**: peak ~5e-7 (between proven-stable
   2e-7 and proven-lethal 2e-6), full aux, 100+ steps, same kill
   criteria — find the fastest stable LR instead of guessing.
2. **Fix expert train/eval mismatch first, then gate-open at the
   stable LR** — C's CE signal says the council wants to contribute;
   generation says not like this. Handwritten gate program adoption
   A/B belongs after the mismatch fix, at stable LR.
3. Do not re-run 2e-6 peak backbone scope in any configuration until
   scope or optimizer state changes; A/C both died there.
