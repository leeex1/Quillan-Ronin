# Core-complete unfreeze v2 — report (2026-12-20)

**Verdict: KILL at stage1 step 5.** Gen-probe pull entropy 3.2049, drop 0.1008 from approved baseline 3.3057, below locked floor 3.2557. No bound artifact, no adoption/push/publish, originals untouched. Colab stopped, none billing (balance 277.47 compute units, usage rate 0.00/hr, no active sessions).

- Config: `union-core-complete-unfreeze-v2-config-2026-12-20.json`, SHA-256 `41a4b647bc94ced46bc07147cab0d092e6a8089b218f524575d261e8008e0fed`, verified exact on VM and on Colab before launch. JD approved exact hash 2026-12-20 15:50 EST.
- Runner: `union_core_complete_unfreeze_v2_run.py` — v1 runner with only the approved gen-baseline constant updated (baseline 3.3057, stop if gate0 differs >0.01, floor locked 3.2557 never adjusted mid-run) plus v2 config/ledger/checkpoint identifiers.
- Venue: Colab Tesla T4, remaining credits. Bundle `corebundle_v2.tar.zst` SHA-256 `c6e80558352c7a9e113e99c7193cfc89a8e4c5cb8c83b78edab6b22837dcc3a0` verified on Colab.
- Ledger: `union-core-complete-unfreeze-v2-gpu.jsonl` (SHA-256 `d654be09a93cf8f3b09aba47a50767662e994278aa3563b44aab5fbce618c21a`); run log `union-core-complete-unfreeze-v2-gpu-run.log`.

## Gate0 — PASS exact
- CE like-for-like held/anchor 5.8431/5.5170; union 6.1559/5.6113 (Δ0.0000 vs references).
- CE-probe pull 3.3143 (max mean pull 0.0542); gen-probe pull 3.3057 (max 0.0451), exactly the approved baseline; floor locked 3.2557.
- Params 665,048,805 merged (under 0.7B cap), vocab 273,648, specials exact, coverage assertions pass, corpus code 1,861 / general 38,044, KV-cache ID-for-ID identical to uncached.
- Scope verified: core unfreeze 369,560 params / 193 tensors; backbone LoRA 307,200 (layers 16–23); total trainable 72,558,360.
- Baseline looping 48tok greedy bias0: 9/9 mini encoding, 6/6 union encoding.

## Training trajectory
Steps 1–5 only (probe every 5; CE probe every 10, so no step-5 CE measurement exists — CE trajectory is gate0 only).
- Train loss: s1 6.6141 (code), s2 5.6943 (code), s3 5.8435 (general), s4 6.6945 (general), s5 6.8702 (union). Unlikelihood 0.3849 → 0.3501.
- Step-5 probe: gen pull 3.2049 (max mean pull 0.0581), drop 0.1008 > 0.05 bound → KILL. Early-warning threshold also crossed.
- Comparison: prior runs' gen pull at step 5 was ~3.281; core-unfreeze + LoRA scope collapsed gen-probe pull roughly twice as fast, before any looping broke. This matches the config's pre-declared failure evidence: anti-loop pressure collapses expert diversity on generated text; bound was not the binding constraint.
- Looping step 5: 9/9 mini encoding still looping (union encoding not probed at step probes per runner design; gate0 union was 6/6).
- Drift at kill, all far inside bounds: loop-row L2 max 0.00044 / 0.10, cosine min 1.0; core LN delta max 0.0 (rounded), bias delta RMS max 0.0 (rounded); LoRA layer F-norm max 0.00018 / 2.0.

## Raw generations verbatim — gate0 (mini; union identical on gated 6)
- council: ` to the same case. The reader is not a good thing. I want to be a good, and the reader is not a good thing. I want to be a good. I want to be a good thing. I want to be`
- capital: ` the *The *The* (1980) is the *The *The *The* (1980* (1980) is the *The *The *The* (1981* (1981) and *The *`
- fibonacci: ` { "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string`
- factorial: ` $n(x) = \\frac{1} = \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac`
- quicksort: ` { "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string`
- Stack: ` { "description": "description": "description": { "description": "description": "description": "description": "description": "description": "description": "description": "description": "description": "`
- Rome: ` the *The *The* of the *The* (1981) is the *The *The* (1981) is the *The *The* (1981) is the *The *The* (1981)`
- village: ` and the same way to the same line. The reader is a real thing that the reader's own. The reader is not a way to the reader. I have a way to be a way to be a way to be a way.`
- Water: ` the same state of the same state of the same state of the same state of the same state of the same state of the same state of the same state of the state of the state of the state of the field (`

## Raw generations verbatim — step 5 kill probe (mini, 9/9 looping)
- council: ` to the same case. The reader is not a good thing. I want to be a good, and the reader is not a good thing. I want to be a good. I want to be a good. I want to be a`
- capital: ` the *The *The* (1980) is the *The *The* (1980) is the *The *The *The* (1981)** (1981) is the *The *The *The*`
- fibonacci: ` 1 = 1.2 = 1.0 = 0.0 = 0.0 = 0.0 = 0.0 = 0.0 = 0.0.0 = 0.`
- factorial: ` $n(x) = \\frac{1} = \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac`
- quicksort: ` { "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": { "string": "string": "string": "string": "string": "`
- Stack: ` { "description": { "description": "description": { "description": { "description": { "description": { "description": { "description": { "description": { "description": "`
- Rome: ` the *The *The* of the *The* (1981) is the *The *The* (1981) is the *The *The* (1981) is the *The *The* (1981)`
- village: ` and the same way to the same line. The reader is a real thing that the reader's own. The reader is not a way to the reader. I have a real thing. I have a real thing. I have a real thing`
- Water: ` the same state of the same state of the same state of the same state of the same state of the same state of the same state of the same state of the same state of the state of the state of the state of the state`

## Artifacts (VM-verified)
- Kill checkpoint step 5: `union-core-complete-unfreeze-v2-trainable-stage1-step5.safetensors`, SHA-256 `ee806f47296a2940d43f4e942c69b985efffb147d5fc4b69901ee7ccbae9427d` (matches Colab ledger hash). Rollback floor s1-90 `29d4f36a…` retained. No bound artifact (pass-only).

## Deviations
- First Colab T4 session died during parallel chunk upload (10/30 chunks landed, nothing trained); second T4 session canonical, sequential upload 30/30.
- First remote exec hit the CLI 30s output-silence timeout client-side while the kernel kept running the runner; training itself was unaffected, ledger/log/checkpoint downloaded and hash-verified after kill.
- Runner venue deviations as declared in ledger: CUDA eval 2+2 seq512 slice, batch1 seq256 train, delta-parameter new-row training, KV-cache generation only after ID-for-ID gate0 equivalence.

## Next (per config pre-declared failure evidence)
Gen pull collapsed again before looping broke, faster with wider scope — next lever is WSP anti-loop program or larger SFT, not more scope. Any successor needs a new config and JD exact-hash approval.
