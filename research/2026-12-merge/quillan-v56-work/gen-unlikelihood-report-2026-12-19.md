# Gen unlikelihood 0.1 — report 2026-12-19

Run `v56-mini-structural-gen-unlikelihood`, JD-approved hash
`725ef4a63b17ca8a657eea1fae72327e063d7dcc295d064feabe35c988d7f20d`
verified exact locally (runner --print-config) and in-driver
(`HASH_MATCH 725ef4a6…`) before launch. Colab L4, backbone_no_wte
(417,033,275 trainable), gate target 0.025, parity ON, LR peak 1e-7,
full aux, gen_unlikelihood_weight 0.1, 200-step cap, kill criteria
per config. No push/publish, originals untouched, session stopped
(no active sessions). Upload 346 OK + 1 FAIL (abc_sub4/part-0203)
re-uploaded OK; assemble sha256-verified (ckpt tar a9bafd4f…,
data 6f11e83c…, 25,393 rows). Incident: first assemble exec lost
connection in preamble before code ran; re-run clean, ASSEMBLE_OK.
No duplicate training.

## Probes (rebaseline heldout/anchor 5.5782/5.4497, entropy 3.0370)

| step | heldout CE | anchor CE | entropy | max pull | gen |
|---|---|---|---|---|---|
| 5 | 5.5160 | 5.3963 | 3.0498 | 0.1665 | non-looping |
| 10 | 5.5123 | 5.3927 | 3.0514 | 0.1656 | **LOOPING kill** |

Gen step 10: " to the same 1.5% of 5% of 5% of 5% of 5% of 5% of 5%"
— identical mode to every prior gate-open backbone arm. EXIT 3,
end_reason `gen_check looping/degenerate`. No CE/anchor/entropy/pull
kill. Checkpoint remote-only step-000010 weights sha256
`4f918bd2…`, push null.

## Verdict

Unlikelihood 0.1 did not prevent, delay, or change the loop: killed
step 10, same step and same text as finish-200 (gate 0.025, LR 1e-7,
no unlikelihood). CE slope step5→10 −0.0037, matching g025-class
arms — nowhere near PPL≤7 (CE ≤1.946; gap 3.57 nats).

**Backbone-scope gate-open gradient training on this checkpoint/data
is structurally dead.** Every recipe loops ≤step 25: cap
[0.01, 0.05] × LR peak [5e-8, 2e-7] × ramp × parity × unlikelihood.
Gate-closed backbone (ABC-B/control) and experts-only ≤2e-6 are the
only generation-safe gradient scopes measured; both CE-flat.

## Pivot proposal (prep only — no launch without JD exact-hash approval)

1. **Experts-only + handwritten stack** (backbone frozen, gate
   0.025 + council + format circuits, parity, 200-step cap, same
   kills). Hashes prepped via runner --print-config, launched:false:
   - LR 2e-6 (proven generation-safe scope):
     `v56-mini-pivot-experts-stack-lr2e6`
     `c9c0da2d8204abb06b49c991752350eeed37110ddb32ece2f0f9830e7df46831`
     (`pivot-v56-mini-pivot-experts-stack-lr2e6-config-2026-12-19.json`)
   - LR 5e-6 (between safe 2e-6 and looping 2e-5, only if 2e-6
     survives with slope): `v56-mini-pivot-experts-stack-lr5e6`
     `0e34dab307d776219e4ddd735e24defe056b80d5e6011420bbbfc7c46abdb2b0`
     (`pivot-v56-mini-pivot-experts-stack-lr5e6-config-2026-12-19.json`)
   Honest bound: experts-only CE slope was ~−0.001/5 steps at 2e-6 —
   this buys generation-safe council contribution, not PPL≤7.
2. **Handwritten stack adoption** beyond runner keys: identity
   circuit + prism 0.25 need runner wiring + hash recompute + JD
   approval before any A/B (existing A/B configs launched:false).
   ARC library #6 still unbuilt.
3. **Donor substrate 4→2→1** — the only measured-path candidate for
   a PPL≤7-class jump; blocked on PC/F: donor weights, hashes,
   geometry reconciliation (FINISH-1 FAIL/blocked). Needs JD /
   Claude-on-PC supply, then substrate CE audit before any config.

Raw: `train_gen_unlikelihood.log`, `gen_unlikelihood_ledger.jsonl`,
`gen_unlikelihood_segment_report.json`,
`gen_unlikelihood_pull_probes.json`, `upload_gen_unlikelihood.log`,
`assemble_gen_unlikelihood.log` beside this report.
