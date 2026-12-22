# Mini core SFT 325d4900 — KILL stage A step 25 (2026-12-20)

JD approved exact hash 325d4900. Config + OOD hashes verified local and remote.
Runner forked: seq512 batch2 accum4, mix 60/20/20 (microbatch slot), no unlikelihood,
core unfrozen + LoRA + experts/loop/new rows, OOD probes. Bundle 1.2GB sha 2cc02133,
sequential upload (100MB chunks degraded at part-ah; remainder re-split 25MB, all uploaded).
Colab T4 credits first: 276.18 -> 274.82 units, session stopped, none billing.

Gate0 dry-verify PASS exact: CE like 5.8431/5.5170, union 6.1559/5.6113,
CE pull 3.3143, gen pull 3.3057, floor 3.2557, params 665,048,805,
specials exact, coverage 100%, OOD overlap training 0 / gate 0 (sft pool 27,291, text pool 12,614).
OOD baseline: 0.0% (0/46 scored), non-looping 1/50. Baseline looping 9/9 mini, 6/6 union.

Stage A: step1 loss 3.5307, step10 6.4277, step25 6.3665 (~16s/step).
Probe step25: gen pull 3.1811 (drop 0.1246 > 0.05 bound, below floor 3.2557),
looping 9/9, core LN/bias drift 0.0 (bf16 rounding at tiny LR), LoRA fnorm max 0.00055,
loop drift L2 max 0.00187. KILL: gen pull entropy drop >0.05.
No CE probe at step25 (CE every 50 per config).

Pre-declared reading: pull collapse without unlikelihood => SFT itself collapses
expert diversity; next lever WSP B1-window program, not LR/scope escalation.

Kill checkpoint stageA-step25 sha b46d8d09...c96bf4 downloaded + verified.
Ledger union-mini-core-sft-gpu.jsonl sha f9645bf7...a2111.
No adoption/push/publish, no bound artifact, originals untouched, step90 floor retained.
