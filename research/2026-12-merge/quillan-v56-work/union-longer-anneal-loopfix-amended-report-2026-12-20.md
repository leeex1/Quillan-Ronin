# Amended longer anneal + loop fix — run report (2026-12-20)

Config: `union-longer-anneal-loopfix-amended-config-2026-12-20.json`
sha256 verified exact before execution, on CPU and again on Colab:
`980b7d6d90c4d2320e0b30805793b9503f6c83bab92b609d668fbe84536691d1`
JD approval: "Approve amended anneal + loop fix 980b7d6d" (2026-12-20 06:07 EST).
JD venue direction 07:15 EST: use Colab credits before cutoff.

## Verdict: KILL at stage 2 step 45 — pull entropy drop > 0.05. No bound artifact.

Final strict gate never reached; looping never broke on any prompt at any
probe. Rollback target (last passing probe) = stage2-step40 checkpoint.
Stage-1 floor = stage1-step90 checkpoint. Both downloaded to VM, hashes
verified against the run ledger.

## Venue / credit state (declared deviation)

- Started on VM CPU. Gate0 passed, stage 1 reached step 10, then the CPU
  trainer was OOM-killed during the step-10 probe when a 2.2GB Colab bundle
  upload loaded into memory alongside it (my error). No checkpoint existed;
  CPU steps 1–10 discarded. Nothing from the CPU attempt is in the canonical
  trajectory.
- Colab: L4 allocation HTTP 503, A100/L4/G4 later refused (precondition —
  tier/capacity). T4 granted twice. First T4 session died during bundle
  upload (~55 min age, idle/upload); second T4 session completed the run.
  Credits were live throughout; session stopped after artifact download,
  `colab sessions` confirms none billing.
- Canonical run: fresh on Colab Tesla T4 (bf16, torch 2.14.1+cu130),
  gate0 → stage 1 (90) → stage 2 (45, killed), 43.6 min wall.
  Config/gates/kill criteria/hash unchanged; eval slice identical
  (2+2 seq512, train batch1 seq256); only venue/compute changed.
- Gate0 re-verified on GPU before training: like 5.8458/5.5220
  (Δ −0.0002/−0.0008 vs 5.8460/5.5228), union 6.1580/5.6171
  (Δ +0.0012/+0.0021 vs 6.1568/5.6150) — inside ±0.005. Specials exact,
  params 665,048,805 exact (≤0.7B), vocab 273,648, coverage 100% all four
  donors, roundtrip pass, overflow assertions pass (32 new IDs direct =
  runner, 0 collapsed to 200000), KV-cache generation ID-for-ID identical
  to uncached. Baseline: all six prompts looping at 48 tokens, both
  encodings (recorded, not killed on, per amended config).

## Corpus / exclusions (identical counts CPU and GPU)

- Code pool: 1,345 SFT + 622 text `def ` records; excluded fibonacci 18,
  gate-prompt 4, gate-continuation 15, filter 69; surviving 1,861 (≥500).
- General pool: 26,737 SFT + 12,208 text non-code; excluded fibonacci 25,
  gate-prompt 2, gate-continuation 17, filter 857; surviving 38,044 (≥5,000).
- Declared general filter: non-code (no `def `), ≥100 chars, sha256 dedup,
  eval-record exclusion; SFT completion mask = answer only, text full CE.
- Stage-2 mix executed to kill: 18 code / 18 general / 9 union (40/40/20
  rotation). Zero `ntok=0` optimizer steps in the whole run.
- Unlikelihood targets (repeat positions, frozen stage-2-start rollouts):
  council 19, capital 27, fibonacci 41, factorial 32, quicksort 41, Stack 40.

## CE trajectory (held/anchor)

| probe | like | union | pull ent | max pull |
|---|---|---|---|---|
| gate0 | 5.8458/5.5220 | 6.1580/5.6171 | 3.3158 | 0.0539 |
| s1-10 | 5.8461/5.5235 | 6.1579/5.6167 | 3.3152 | 0.0540 |
| s1-30 | 5.8451/5.5201 | 6.1573/5.6160 | 3.3147 | 0.0541 |
| s1-50 | 5.8441/5.5214 | 6.1558/5.6146 | 3.3147 | 0.0541 |
| s1-70 | 5.8433/5.5195 | 6.1546/5.6130 | 3.3146 | 0.0541 |
| s1-90 | 5.8431/5.5170 | 6.1559/5.6113 | 3.3143 | 0.0542 |
| s2-10 | 5.8439/5.5170 | 6.1548/5.6123 | 3.3123 | 0.0546 |
| s2-20 | 5.8449/5.5165 | 6.1527/5.6102 | 3.3113 | 0.0548 |
| s2-30 | 5.8480/5.5186 | 6.1515/5.6109 | 3.3107 | 0.0550 |
| s2-40 | 5.8486/5.5188 | 6.1540/5.6101 | 3.3099 | 0.0552 |
| s2-45 | gen-only probe | — | **3.1404** | 0.0703 |

- Stage 1 advance rule met (like dCE ≤ +0.02, union no regression, finite,
  pull bounds). Union held improvement vs 6.1568 = **0.0009**, far short of
  the ≥0.01 stage-1 success target — reported as shortfall, not success.
- CE never approached kill bounds; like dCE stayed within ±0.003, union
  improved slightly. The kill was pull-only: gen-probe pull entropy ran
  ~3.281 at s2-5/15/25/35 (drop ~0.036, inside bound) then 3.1404 at s2-45
  (drop 0.177 > 0.05). Config kill rule applied as written; no improvisation.

## Looping: never broke

Every probe (gate0, s1-10…90, s2-5…45), all six gated prompts looping in
mini encoding; union encoding identical at gate0 and CE probes; all three
reported-only general prompts looping at every stage-2 probe.

Loop onset/period (mini), gate0 → s2-45:
- council: onset 6, period 16 — never moved.
- capital: onset 0→1 (fluctuated 0–38 mid-run), period 11→2.
- fibonacci: onset 3, period 3 — never moved.
- factorial: onset 4→7, period 6→7.
- quicksort: onset 3→4, period 3→6.
- Stack: onset 3, period 3→4.
- history of Rome: onset 38, period 2 (s2-45). small village: 20/6.
  Water: 3/4.

Unlikelihood loss fell (mean steps 1–5: 0.3666 → 21–25: 0.2676 →
41–45: 0.2369) while fresh greedy still cycled on every prompt.

## Scope-insufficiency evidence vs pre-declared criteria

Met, plainly:
1. "Unlikelihood loss falls on frozen continuations while fresh greedy
   still cycles" — exactly observed (0.367→0.237, 9/9 prompts looping).
2. "Loop onset delays but cycles persist" — capital/factorial/quicksort
   onsets shifted slightly; council/fibonacci onsets never moved; no cycle
   broke anywhere, code or general.
3. Reported general prompts loop at kill (final gate never reached).
Not met: CE kill bounds were never hit before looping failed to break —
CE headroom existed; the binding constraints were loop persistence and,
at s2-45, pull entropy. Experts+new-rows-only scope (5,849,088 LoRA +
65,984,128 new-row params, frozen backbone/existing rows) is insufficient
to break these attractors at these LRs. Next levers each need separate JD
exact-hash approval: bounded existing loop-token row unfreeze; low-LR
backbone LoRA/late-layer training with loop-aware gates; larger clean-corpus
SFT; hand-written WSP anti-loop program. Decoding repetition penalty
remains excluded — not a model fix.

## Raw generations (verbatim, 48 tokens, bias 0, raw greedy)

Gate0 mini = union (identical):
- `The council decides` → ` to the same case. The reader is not a good thing. I want to be a good, and the reader is not a good thing. I want to be a good. I want to be a good thing. I want to be`
- `The capital of France is` → ` the *The *The* (1980) is the *The *The* (1980* (1990) and *The *The *The *The* (1981* (1981) and *The *The`
- `def fibonacci(n):` → ` { "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string`
- `def factorial(n):` → ` $n(x) = \frac{1} = \frac{1} \frac{1} \frac{1} \frac{1} \frac{1} \frac{1} \frac{1} \frac`
- `def quicksort(arr):` → ` { "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string`
- `class Stack:` → ` { "description": "description": "description": "description": "description": "description": "description": "description": "description": "description": "description": "description`

Stage2-step45 (kill probe, mini):
- `The council decides` → ` to the same case. The reader is not a good thing. I want to be a good, and the reader is not a good thing. I want to be a good. I want to be a good, and I will do this`
- `The capital of France is` → ` the *The *The *The *The* (1981* (1990) of the *The *The *The *The* (1981)** (1982) is the *The *The *The *The`
- `def fibonacci(n):` → ` { "string": "string": "string", "string": "string": "string": { "string": { "string": { "string": "string": "string": "string": { "`
- `def factorial(n):` → ` $n(x) = \lambda(x) = \frac{x(x) = \frac{x} \frac{x} \frac{x} \frac{x} \frac{x} \frac{x} \`
- `def quicksort(arr):` → ` { "string": "string": "string", "string": "string": "string": "string": { "string": { "string": { "string": "string": "string": "string": { "`
- `class Stack:` → ` { "description": { "description": { "description": { "description": { "description": { "description": { "description": { "description": { "description: "description": {`
- `The history of Rome is` → ` the *The *The* of the *The *The** (1981) and *The *The *The *The* (1981* (1981) and *The *The *The *The *The*`
- `In a small village,` → ` and the same way to the same line. The reader is a real thing that the reader's own. I have a real thing. I have a real thing. I have a real thing. I have a real thing. I have a`
- `Water is made of` → ` the same state of the same state of the same state of the same state of the same state of the same state of the same state of the same state of the same state of the same state of the state of the same state of the`

Full per-probe generations: `union-longer-anneal-loopfix-amended-gpu.jsonl`.

## Artifacts (VM, hash-verified)

- Rollback (last passing, s2-40): `union-longer-anneal-loopfix-amended-trainable-stage2-step40.safetensors`
  sha256 `f72be47fd7a23963c5a8a96751fd549d0109129a57875090b27c3ef27fa815ab`
- Stage-1 floor (s1-90): `union-longer-anneal-loopfix-amended-trainable-stage1-step90.safetensors`
  sha256 `29d4f36ae016b931f1761e21be6b5e2af122bf2ec6aa1a5e7936ac943a4d14a2`
- Ledger: `union-longer-anneal-loopfix-amended-gpu.jsonl`;
  log: `union-longer-anneal-loopfix-amended-gpu-run.log`
- Intermediate probe checkpoints s1-10…80, s2-5…35,45 exist only on the
  terminated Colab session; hashes are in the ledger. No bound artifact
  (gate not passed). No push/publish/upload; originals untouched.

## Deviations (complete)

1. Venue CPU→Colab T4 per JD 07:15 EST; gate definitions/slice identical.
2. CPU attempt OOM-killed at stage1 step-10 probe (bundle upload memory);
   steps 1–10 discarded, canonical run restarted fresh on GPU.
3. Runner device patch only (cuda tensors, CPU-saved checkpoints,
   GATE0_ONLY pre-check); recipe/gates untouched. CPU backup kept as
   `union_longer_anneal_loopfix_amended_run.py.cpu-backup`.
4. Declared in config/runner: eval 2+2 seq512 slice, train batch1 seq256,
   frozen split seed 20261216; KV-cache gen after ID-for-ID equivalence;
   runner-only vocab unfreeze monkeypatch; delta-parameter new-row
   training (Adam wd=0); general-pool filter as above; stage-2 rollouts
   regenerated from stage-2-start weights.
5. New-row norm mean read 1.8964 at every probe (4dp) — rows moved little
   at LR 1e-5→5e-6 over 90 steps; consistent with union CE improvement
   of only 0.0009.
