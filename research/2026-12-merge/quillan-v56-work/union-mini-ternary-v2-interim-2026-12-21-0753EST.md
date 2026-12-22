# Mini ternary v2 interim status — 2026-12-21 07:53 EST / 12:53 UTC

Approved config: `union-mini-ternary-v2-config-2026-12-20.json`, SHA-256 `fa4c0edf430777bed34935e985c87da75c5209ce7610c2b2826d9e9363dd305a`.

Training was not interrupted or restarted for this status. Colab session `quillan-ternary-v2` (Tesla T4), PID 125785 alive at 12:53 UTC. Latest logged train step: 300/500. Latest completed probe: step 300 rerun after resume from step 275. Exact in-flight step is not logged between 5-step train records.

## Why it is taking so long

- Stage A is 500 KD steps. Each step runs frozen bf16 teacher + ternary student; after the early CUDA OOM, the declared deviation is batch 1 × accumulation 8, same tokens/step.
- Recent train time: 34.265 sec/step average over last 20 logged steps. Remaining 200 logged steps are about 114 minutes of training alone.
- Probes every 25 steps are expensive: step 275 probe took 233.8 sec; step 300 probes took 345.9–346.4 sec. Eight probes remain (325–500), plus OOD at 400/500 and the final probe/OOD.
- Uninterrupted estimate from step 300: roughly 2.7–3.0 hours. More process deaths would add repeat work.
- The remote process has disappeared 4 times after step 100, forcing checkpoint resumes and duplicated ranges: 100–125, 150–175, 225–250, and 275–300. Earlier there was also a step-2 CUDA OOM restart and a step-3 restart to add eval-only cached ternary weights. One additional resume attempt (PID 68902) was intentionally killed before meaningful progress so the corrected runner could be uploaded.

## Gate0 ablation

bf16 reference CE: like-held 5.8431, union-held 6.1559. Shock below is the larger of like-held and union-held CE increases.

| Arm | INT8 activations | Like-held CE | Union-held CE | Shock |
|---|---:|---:|---:|---:|
| A per-row gamma ×1.35, weight-only | No | 5.9218 | 6.2274 | 0.0787 nat |
| B per-row gamma ×1.35 + INT8 | Yes | 5.9148 | 6.2320 | 0.0761 nat |
| C per-row absmean gamma ×1.0 + INT8 | Yes | 8.5169 | 8.6563 | 2.6738 nat |

Winner: B. Shock 0.0761 ≤ 1.0 nat, so KD with STE leak 0.1 was unlocked under the approved config. Ternary audit passed: 96 tensors, 357,826,560 ternary params, zero fraction 0.2766; stage-1 backbone 100% ternary, 53.8% of whole model ternary, exempt embed/head and other declared FP parts not claimed ternary.

Gate0 pooled baselines: CE pull entropy 3.1463; generation pull entropy 3.1721. Looping baseline 9/9 mini prompts and 6/6 union prompts. OOD-50 baseline 0.0% (0/46 scored, 1/50 non-looping).

## Latest probe: step 300 rerun

- CE: like-held 5.9757, like-anchor 5.6223, union-held 6.2186, union-anchor 5.6947.
- Versus gate0 B: like-held is +0.0609 worse; union-held is −0.0134 better.
- Pooled pull: CE 3.1402 (drop 0.0061 from 3.1463 baseline; kill bound is drop >0.05), generation 3.1743 (+0.0022 vs 3.1721 baseline).
- Looping: still 9/9 mini and 6/6 union.
- Latest OOD is step 200: 0.0%, 0/46 scored, 1/50 non-looping. Next OOD probe is step 400.
- Ternary audit at probe 300: pass, 96 tensors, 357,826,560 params, zero fraction 0.2766.
- Core drift: norm 0.02408687, nonzero 368,663/369,560.
- Trit flips at probe 300 rerun: 21 since the resume snapshot; flip snapshot resets on resume, so this is not a cumulative whole-run flip count.

Plain read: the ternary conversion shock problem is solved by per-row optimal gamma, but capability is not showing improvement yet — OOD remains 0%, looping is unchanged, and like-held CE is worse than gate0 B. This Stage A run is not by itself a finished model.

## Colab credits

At 12:53 UTC: balance 262.23 compute units, usage rate 1.32/hr, 1 active assignment. Balance before session creation was 273.78, so 11.55 units used so far in this session accounting.

## Remaining Stage A

200 logged steps remain to step 500, with probes at 325/350/375/400/425/450/475/500, OOD at 400/500, then final gate. No adoption, push, or publish. Originals untouched.

## Venue upgrade attempt — 2026-12-21 08:24–08:25 EST / 13:24–13:25 UTC

JD authorized trying a better-than-T4 Colab GPU without killing/interrupting the T4 run until a better session was allocated and transfer/resume was hash-verified ready. Bounded attempt: one allocation try per GPU class, in order A100, L4, G4, H100. Credits before attempts: 261.46 compute units, usage rate 1.32/hr, 1 active assignment (T4). Credits after attempts: 261.46, usage rate 1.32/hr, 1 active assignment. No second session was allocated; T4 training was not interrupted.

Exact refusals:

- A100 (`quillan-ternary-v2-a100`): `[colab] Allocation refused (precondition failed). This can mean too many active sessions, or a temporary usage or capacity limit for the requested runtime. Run \`colab stop\` to free up a session, wait and retry, or try a different accelerator.`
- L4 (`quillan-ternary-v2-l4`): same precondition-failed refusal.
- G4 (`quillan-ternary-v2-g4`): same precondition-failed refusal.
- H100 (`quillan-ternary-v2-h100`): `[colab] Backend rejected accelerator 'H100'. You may not have quota or entitlement for this accelerator on your account. Try a different one (e.g. --gpu T4) or omit --gpu/--tpu for a CPU runtime.`

Interpretation limited to evidence: A100/L4/G4 refusal does not distinguish capacity/entitlement from a one-active-session limit while the T4 is running. Because JD's constraint was no gap/no killing T4 before a better GPU is actually allocated and verified ready, the T4 run stays up. No migration, no batch-size change, same approved `fa4c0edf` config/gates.

Updated T4 state after attempts: PID 125785 alive, latest logged train step 325/500, latest completed probe step 300, OOD step 300 now logged at 0.0% (0/46 scored, 0/50 non-looping). Remaining logged steps after step 325: 175.

## Process death and resume — 2026-12-21 08:49–08:51 EST / 13:49–13:51 UTC

PID 125785 disappeared after probe 350; GPU was empty (3 MiB). This is the fifth disappearance after step 100. Latest probe 350: like-held CE 6.0092, union-held CE 6.2455, CE pooled pull 3.1347, generation pull 3.1729, looping 9/9 mini, ternary audit pass, trit flips 1153 since resume-275 snapshot, core drift norm 0.0265507. OOD latest remains step 300 at 0.0% (0/46, 0/50 non-looping).

Checkpoint step 350 existed but ledger had no `trainable_checkpoint` step350 entry, consistent with death during/after save before ledger logging. Verified before resume: 993,767,824 bytes, 1,974 tensors, 496,417,486 params, SHA-256 `daebea50715a4710d0cf605c85cc854d2a10068f961f60f4c373886f0fe23e02`, loadable with same tensor/param counts as step 325.

Resumed from step 350 at 13:51 UTC as PID 145888. Runner SHA verified `b256faa590484f33d595995e02e801bc0a95d693ac1ce8abe9438ec0c5f9a5da`. Credits at resume: 260.91 compute units, usage 1.32/hr, 1 active T4 assignment. Remaining logged steps: 150 to step 500. Data order restarts on resume, declared in ledger deviation note. No adoption/push/publish.

## Process death and resume — 2026-12-21 10:14–10:16 EST / 15:14–15:16 UTC

PID 145888 disappeared after probe 425; GPU empty (3 MiB). Sixth disappearance after step 100. Probe 425: like-held CE 6.0214, union-held CE 6.2502, CE pooled pull 3.1356, generation pull 3.1661, looping 9/9 mini, ternary audit pass, trit flips 440 since resume-350 snapshot, core drift norm 0.02979431. OOD step 400: 0.0% (0/46 scored, 2/50 non-looping).

Checkpoint step 425 existed without ledger `trainable_checkpoint` entry. Verified loadable before resume: 993,767,824 bytes, 1,974 tensors, 496,417,486 params, SHA-256 `c41d34163a789ab48a97403f9b8414cdb44917e931a5357b21e9af575c6567db`.

Resumed from step 425 at 15:16 UTC as PID 166654. Credits 259.04, usage 1.32/hr, 1 active T4. Remaining logged steps: 75 to step 500, probes 450/475/500, OOD 500, final gate. Data order restarts declared. No adoption/push/publish.
