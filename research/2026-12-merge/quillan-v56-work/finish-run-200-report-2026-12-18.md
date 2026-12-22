# Finish Run 200 Report — 2026-12-18

JD-approved `v56-mini-finish-g025-parity-lr1e7`, 200-step segment,
hash `253b8090fcd6115671633325066869d153ed2b29146718517bb0771833448d96`.
Colab L4 headless. No push/publish; originals untouched.
Raw: train_finish200.log, finish200_ledger.jsonl,
finish200_pull_probes.json, finish200_segment_report.json.

## Pre-launch / incidents (no training on any failed attempt)
- Hash verified exact locally (`--print-config`) and in-driver
  (`HASH_MATCH 253b8090…`) before launch.
- Session had been stopped after gate sweep; recreated L4, re-uploaded
  build/checkpoint/data parts; assemble verified checkpoint tar sha256
  `a9bafd4f…`, data v2 sha256 `6f11e83c…` rows 25393, NVIDIA L4.
- Attempt 1: Colab connection ReadTimeout before execution (status
  confirmed no run started). Attempt 2: runner gate refused
  `--skip-probe` (fresh workdir, no probe_report.json). Attempt 3
  (probe-first): probe gate FAILED on P1 unexpected_keys (21 legacy
  keys, same declared set as prior runs) — stopped before training,
  exactly as designed. Final attempt replicated the gate-sweep setup
  (prior passing probe_report.json + `--skip-probe`), HASH_MATCH,
  segment_start step 0 max_steps 200, gate applied 24 layers
  target_g 0.0125->0.0250.

## Probes (heldout pure CE / anchor CE; rebaseline 5.5782/5.4497;
## pull baseline entropy 3.0370, max pull 0.1736)
| step | lr | heldout CE | PPL | anchor CE | entropy | eff experts | max pull | generation |
|---|---|---|---|---|---|---|---|---|
| 5 | 5e-8 | 5.5161 | 248.66 | 5.3963 | 3.0495 | 21.11 | 0.1666 (exp26) | non-looping: " to the same case. The reader is not a good, and the reader is not a good. The reader is a real, and the reader is a real" |
| 10 | 1e-7 | 5.5123 | 247.73 | 5.3928 | 3.0513 | 21.14 | 0.1657 (exp26) | LOOPING: " to the same 1.5% of 5% of 5% of 5% of 5% of 5% of 5%" |

Kill fired step 10: `gen_check looping/degenerate` (EXIT 3).
No CE/anchor/entropy/max-pull kill; entropy and pull healthy and
improving vs baseline at both probes. Checkpoint step-000010 remote
only, weights sha256
`0764998c9046de78f5d48eb04439e63fd1e52a5eb620e78e52aaa9e7bd3a7dc1`,
push null. Tokens seen 327,680 of 200-step segment (6.55M planned).

## Verdict vs PPL<=7 trajectory
- NOT on trajectory. PPL<=7 needs CE<=1.946; step10 CE 5.5123,
  gap 3.57 nats. CE gain vs rebaseline is -0.066 at step10, but
  -0.062 of it was already present at step5 (gate-open effect);
  incremental training slope step5->10 is only -0.0038 CE / 5 steps.
  Extrapolated naively that slope needs thousands of steps, and the
  run cannot survive past step10 anyway.
- LR hypothesis from gate sweep is REFUTED as sole cause: halving
  peak LR to 1e-7 (step5 at 5e-8, clean) still loops at step10 with
  the identical "1.5% of 5%…" generation. Looping onset is step-count
  bound for gate-open backbone training (gate@0.05 died step5;
  0.025/0.01 at LR2e-7 died step10; 0.025 at LR1e-7 died step10),
  while gate-closed control ran 20 steps non-looping.
- Proven: gate-open CE/anchor/pull gains are real and repeatable.
  Also proven: this recipe destroys generation by step10 regardless
  of LR peak in [1e-7, 2e-7] and cap in [0.01, 0.05]. Finishing Mini
  needs a generation-preserving lever, not more steps of this recipe.

## Next segment proposal (NOT launched; JD exact-hash approval)
`v56-mini-finish-g010-parity-lr5e8`, config_hash
`726fc7e2c99d36f8282c8e9ccdcdf023320cad823cbbebca616c1e279e9558d3`
Recipe: same base, gate target 0.01, parity ON, LR peak 5e-8
(never above the highest LR at which gate-open generation stayed
clean), aux 1.0, backbone_no_wte, L4 micro2xaccum16, seq1024,
probe/5, ckpt/20, cleaned v2, proposed 200-step segment, same kill
criteria. This is the last pure LR/cap descent worth testing: if it
also loops ~step10, LR/cap is exhausted and the next lever must be
structural (gate ramp-in over steps, experts-only/LoRA scope, or
generation-aware loss), each needing its own build + hash + approval.
