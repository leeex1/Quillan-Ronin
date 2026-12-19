# Pivot experts+stack LR 2e-6 — report 2026-12-19

Run `v56-mini-pivot-experts-stack-lr2e6`, JD-approved hash
`c9c0da2d8204abb06b49c991752350eeed37110ddb32ece2f0f9830e7df46831`
verified exact locally (runner --print-config, torch venv; note:
system python lacks torch so paper_flags import fails and hash
differs — venv required) and in-driver (`HASH_MATCH c9c0da2d…`)
on every attempt before training. Colab L4, experts_only
(5,849,088 trainable expert LoRA, backbone frozen), handwritten
gate 0.025 + council circuit + format circuit, parity ON,
LR peak 2e-6, full aux, cleaned v2 (sha256 6f11e83c…, 25,393
rows), checkpoint tar sha256 a9bafd4f… assemble-verified,
200-step cap, kill criteria per config. No push/publish,
originals untouched. No active Colab sessions at end.

## Infra: run did NOT reach plateau/segment end (3 attempts + 1 upload death)

- Attempt 1: local runtime restart killed the exec client
  mid-run; remote ledger recovered: probes step 5/10/15,
  non-looping, no checkpoint (died before step 20).
- Attempt 2 (detached remote process): probes to step 20 +
  checkpoint step-000020 weights sha256
  `0c06be7e0489790c5ca2004f9f814c3470c30bcb1af4f4a10158b659c9bc438c`
  (remote-only, lost with VM); Colab session lost (404) before
  step 25 probe.
- Attempt 3 (fresh session, detached): probes to step 20 +
  checkpoint step-000020 weights sha256
  `8c98d71b2cb36bde09c67edcba0a6e5099f1e37c6954b8353dbd7ed18774ad65`
  (remote-only, lost with VM); session lost before step 25.
- Attempt 4: session died during upload (~250/347 files OK,
  rest FAIL). 32MB/8MB part uploads stall/fail (>4MB parts not
  viable); 4MB parts at P8/P24 both ~1.3MB/s aggregate, so
  upload (~17-23 min) + train-to-plateau (~23 min) exceeds
  today's observed ~30-35 min session lifetime. L4 allocation
  also returned HTTP 503 three times before first session.
  Earlier Dec 19 runs (02:12-06:54) completed under the same
  procedure; capacity degraded later in the day.
- No duplicate completed run: each attempt restarted from
  step 0 under the exact approved hash after verified remote
  state (no segment report / no surviving checkpoint), same
  precedent as ABC-B attempts. Attempts 2/3 probes agree to
  ~1e-4 CE (near-deterministic rerun).

## Probes, attempt 3 (rebaseline heldout/anchor 5.5782/5.4497, entropy 3.0370)

| step | LR | heldout CE | PPL | anchor CE | entropy | max pull | gen |
|---|---|---|---|---|---|---|---|
| 5 | 1.0e-6 | 5.5190 | 249.39 | 5.3990 | 3.0664 | 0.1788 | non-looping |
| 10 | 2.0e-6 | 5.5180 | 249.14 | 5.3980 | 3.0673 | 0.1783 | non-looping |
| 15 | 2.0e-6 | 5.5166 | 248.79 | 5.3966 | 3.0689 | 0.1775 | non-looping |
| 20 | 2.0e-6 | 5.5154 | 248.50 | 5.3954 | 3.0698 | 0.1770 | non-looping* |

*gen_looping=false verified in attempt-1 ledger steps 5-15
(gen text " to the same case. The reader is not a good…",
repetitive but below runner looping threshold, same class as
experts-only); attempt 2/3 probe CE/pull match attempt 1 to
~1e-4, no looping kill fired in any attempt. No CE/anchor/
entropy/pull kill. Plateau kill (5 probes <0.01 CE delta)
would have fired at step 30 on this slope, as in experts-only,
but was not reached due to session loss — declared, not assumed
as a measured end state.

## Verdict vs experts-only LR 2e-6 (no stack)

Experts-only probes: step5 5.5182/5.3983, step10 5.5173/5.3973,
step15 5.5158/5.3960, step20 5.5147/5.3947, step30 plateau
5.5131/5.3929, entropy 3.049→3.057, max pull 0.167→0.163.

- **Stack does not improve CE**: at every matched step the
  stack arm is ~0.0007-0.0008 CE *worse* heldout and ~0.0007
  worse anchor than experts-only alone. Slope step5→20:
  stack −0.0036 vs experts-only −0.0035 — same LoRA-flat slope.
- **Council circuit effect is real in pull space**: entropy
  3.066→3.070 vs 3.049→3.055 (floor lifting entropy, as
  designed), but max pull is *higher* (0.179→0.177 vs
  0.167→0.164) — prior wave concentrates expert 26 more than
  the floor disperses it. No collapse either way.
- **Generation-safe** through step 20 in all attempts, same
  as experts-only; backbone-frozen property holds with stack.
- Honest bound stands: this buys generation-safe council
  contribution, not PPL≤7. Heldout 5.5154 at step 20 is
  −0.063 vs rebaseline (mostly gate-open effect) and 3.57
  nats from CE≤1.946. At −0.0012 CE/5 steps, convergence via
  this lane is not a path.

## Next-step recommendation (prep only — no launch without JD exact-hash approval)

1. **Do not spend another launch completing this arm to
   plateau** unless JD wants the formal segment-end record:
   verdict is already determined at step 20 (stack ≤
   experts-only on CE, entropy up, slope flat). If completion
   is wanted, retry when Colab capacity recovers (sessions
   surviving >45 min, as on Dec 19 morning); same approved
   hash `c9c0da2d…` — but JD should re-confirm, since approval
   was for this launch and three attempts already consumed it.
2. **LR 5e-6 stack config already prepped** (`launched:false`):
   `v56-mini-pivot-experts-stack-lr5e6`
   `0e34dab307d776219e4ddd735e24defe056b80d5e6011420bbbfc7c46abdb2b0`
   — not recommended on this evidence: stack adds no CE gain
   at 2e-6, and experts-only at 2e-5 looped; 5e-6 buys slope
   at best ~2.5× a flat slope.
3. **Donor substrate 4→2→1** remains the only PPL≤7-class
   candidate; blocked on PC/F: donor supply + geometry
   reconciliation (FINISH-1). Identity/prism adoption and
   ARC library #6 remain unbuilt/unwired as before.

Raw beside this report: `train_pivot_stack.log` (attempt 1),
`pivot_stack_ledger_attempt1.jsonl`,
`train_pivot_stack_attempt2.log`, `train_pivot_stack_attempt3.log`,
`upload_pivot_stack{,2,3,4,5}.log`, `assemble_pivot_stack{,3}.log`,
`colab_new_pivot_stack.log`, driver `remote_train_pivot_stack.py`,
approval `approval-pivot-stack.json`. Segment report / pull-probes
JSON / checkpoints were remote-only and lost with the VMs;
probe/pull numbers above are from the downloaded logs/ledger.
