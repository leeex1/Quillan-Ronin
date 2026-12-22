# Gate ramp-in 100 — report 2026-12-19

Run `v56-mini-structural-gate-ramp100`, JD-approved hash
`5a6f80db8c81818c31700f76cb192854a934da69486f65742af398a7c1ed3334`
verified exact locally (runner --print-config) and in-driver
(`HASH_MATCH 5a6f80db…`) before launch. Colab L4, backbone_no_wte
(417,033,275 trainable), gate target 0.025 ramped over 100 steps,
parity ON, LR peak 1e-7, full aux, 200-step cap, kill criteria per
config. No push/publish, originals untouched, session stopped
(no active sessions). Upload 347 OK / 0 FAIL; assemble sha256-verified
(ckpt tar a9bafd4f…, data 6f11e83c…).

Incident: first exec hit 30s silence timeout; kernel training continued
server-side to its own kill. Ledger/segment/pull-probes downloaded and
verified complete — no relaunch, no duplicate training.

## Probes (rebaseline heldout/anchor 5.5782/5.4497, entropy 3.0370)

| step | gate frac | heldout CE | anchor CE | entropy | max pull | gen |
|---|---|---|---|---|---|---|
| 5 | 0.05 | 5.5700 | 5.4425 | 3.0390 | 0.1725 | non-looping |
| 10 | 0.10 | 5.5588 | 5.4327 | 3.0409 | 0.1715 | non-looping |
| 15 | 0.15 | 5.5503 | 5.4261 | 3.0434 | 0.1702 | non-looping |
| 20 | 0.20 | 5.5491 | 5.4269 | 3.0462 | 0.1687 | non-looping |
| 25 | 0.25 | 5.5546 | 5.4351 | 3.0471 | 0.1684 | **LOOPING kill** |

Gen step 25: "to the same 1.5% of 5% of 5% of 5%…" — identical mode.
No CE/anchor/entropy/pull kill. Checkpoints remote-only step-20
`07530f1c…`, step-25 `8ac3c29b…`, push null.

## Verdict

Ramp delayed looping (step 10 at full gate → step 25 at 25% gate,
effective target ~0.006) but did not prevent it, and CE gain is
smaller than full-gate arms (5.5491 best vs 5.5121 g025 step 10)
because council contribution is ramped down with it. Looping tracks
cumulative gate-open backbone updates, not gate shock: every
backbone-scope gate-open recipe loops by step ≤25 across cap
[0.01,0.05], LR [5e-8,2e-7], ramp, parity. CE slope ~−0.005/5 steps
early, flattening — nowhere near PPL≤7 (CE ≤1.946) trajectory.
Ramp-in exhausted as lever.

## Next proposal (not launched, JD exact-hash approval)

Gen unlikelihood 0.1, pre-hashed
`725ef4a63b17ca8a657eea1fae72327e063d7dcc295d064feabe35c988d7f20d`
(`structural-gen-unlikelihood-config-2026-12-18.json`, launched:false)
— last structural lever prepped; penalizes repeat-token probability
directly in loss. If it also loops, backbone-scope gradient training
on this checkpoint/data is bounded out and finishing needs a
different substrate/scope decision (donor substrate, hand-written
programs only, or generation-aware objective beyond unlikelihood).

Raw: `train_gate_ramp.log`, `gate_ramp_ledger.jsonl`,
`gate_ramp_segment_report.json`, `gate_ramp_pull_probes.json`,
`upload_gate_ramp.log`, `assemble_gate_ramp.log` beside this report.
