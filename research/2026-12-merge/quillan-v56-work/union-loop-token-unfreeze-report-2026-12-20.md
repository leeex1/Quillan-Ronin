# Bounded loop-token row unfreeze — report (2026-12-20)

Config: `union-loop-token-unfreeze-config-2026-12-20.json`
sha256: `89cd2ad3f20960eb457a8d43f4924253803cd8526a3d7d48f11babe50538971b`
JD approved 2026-12-20 13:19 EST. Hash verified exact on VM and on Colab
before launch. Ledger: `union-loop-token-unfreeze-gpu.jsonl`.
Runner: `union_loop_token_unfreeze_run.py`.

## Verdict: KILL at stage1 step 25 — pull entropy drop 0.1751 > 0.05

No bound artifact, no adoption, no push, originals untouched.
Rollback retained: step20 trainable (last probe passing all kills);
floor s1-90 `29d4f36a…4d14a2` untouched.

Looping broke on exactly one prompt (factorial, at the kill probe) and
persisted on the other 8. The pull-entropy kill fired at step 25 —
earlier than amended's step 45 — on the gen-probe measurement, same
pattern as amended. Loop-row drift was negligible (max L2 0.00207 of
0.10 bound, cosine min 1.0): rows barely moved before the pull bound
killed the run. This is the pre-declared insufficiency branch "CE or
pull kill bounds hit before looping breaks."

## Venue / execution

Colab Tesla T4 (remaining credits, JD-authorized). First session died
during chunked bundle upload (service restart; session gone, nothing
trained); second session ran canonical fresh. Bundle uploaded in 29×40MB
chunks (single upload times out ~60s); bundle sha256 verified on Colab
`de7a6c92…0c44`, config sha verified on Colab exact. Session stopped
after downloads; `colab sessions` confirms none billing.

Deviations: (1) venue incidents above, no training affected; (2) runner
stdout not captured by colab exec — ledger is canonical record;
(3) secondary final-gate count tightened to both encodings (never
reached); (4) eval 2+2 seq512 slice, batch1 seq256, KV-cache after
ID-for-ID equivalence (match), runner-only VOCAB_SIZE=273648,
delta-parameter rows — all as declared in config.

## Stage0 verification (all pass)

- Base `487e3db4…dc92`, start s1-90 `29d4f36a…4d14a2` hashes exact.
- Params 665,048,805 ≤0.7B, vocab 273,648, coverage 100% ×4 donors,
  roundtrip pass both tokenizers, overflow assertions pass
  (direct_new=runner_new=32, mismatches 0).
- Loop set assertion: 54 IDs, cap 64, all <200005, none special,
  delta zero at start. Trainable 71,881,600 (experts 5,849,088 +
  new rows 65,984,128 + loop rows 48,384).
- Corpus exclusions exact: code surviving 1,861 (fibonacci 18,
  gate-prompt 4, continuation 15), general 38,044 (25/2/17).
- Gate0 reproduction exact vs s1-90: like 5.8431/5.5170,
  union 6.1559/5.6113 (Δ0.0000), pull entropy 3.3143 (drop 0.0031),
  max mean pull 0.0542, specials exact. Baseline looping 9/9 mini,
  6/6 union encoding.

## Trajectory

| probe | like held/anchor | union held/anchor | pull ent (drop) | drift max L2 | looping |
|---|---|---|---|---|---|
| gate0 | 5.8431/5.5170 | 6.1559/5.6113 | 3.3143 (0.0031) | 0.0 | 9/9 |
| s1-5 (gen) | — | — | 3.2823 (0.0351) ⚠ | 0.00044 | 9/9 |
| s1-10 | 5.8448/5.5192 | 6.1527/5.6127 | 3.3126 (0.0048) | 0.00088 | 9/9 |
| s1-15 (gen) | — | — | 3.2809 (0.0365) ⚠ | 0.00132 | 9/9 |
| s1-20 | 5.8439/5.5174 | 6.1541/5.6109 | 3.3113 (0.0061) | 0.00169 | 9/9 |
| s1-25 (gen) | — | — | 3.1423 (0.1751) KILL | 0.00207 | 8/9 |

CE never neared kill bounds; union held improved 0.0018–0.0032.
Gen-probe pull entropy ran ~3.281 at steps 5/15 (early-warning >0.035
both times, as declared) while CE-probe pull stayed ~3.31 — the two
measurements diverge exactly as in amended, and the gen-probe one
collapsed at step 25. Unlikelihood fell 0.386→0.263 over 25 steps
(mix 10 code/10 general/5 union, zero ntok=0 steps) while greedy
still cycled on 8/9.

Loop onset/period gate0→s1-25: council 6/16→6/16; capital 1/13→19/2;
fibonacci 3/3→3/3; factorial 4/6→non-looping; quicksort 3/3→22/4;
Stack 13/3→3/4; Rome 0/16→38/2; village 33/4→30/6; Water 3/4→3/4.

## Raw generations verbatim

Gate0 (mini; union encoding identical on gated 6):
- council: ` to the same case. The reader is not a good thing. I want to be a good, and the reader is not a good thing. I want to be a good. I want to be a good thing. I want to be`
- capital: ` the *The *The* (1980) is the *The *The *The* (1980* (1980) is the *The *The *The* (1981* (1981) and *The *`
- fibonacci: ` { "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string`
- factorial: ` $n(x) = \\frac{1} = \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac`
- quicksort: ` { "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string": "string`
- Stack: ` { "description": "description": "description": { "description": "description": "description": "description": "description": "description": "description": "description": "description": "description": "description": "`
- Rome: ` the *The *The* of the *The* (1981) is the *The *The* (1981) is the *The *The* (1981) is the *The *The* (1981)`
- village: ` and the same way to the same line. The reader is a real thing that the reader's own. The reader is not a way to the reader. I have a way to be a way to be a way to be a way.`
- Water: ` the same state of the same state of the same state of the same state of the same state of the same state of the same state of the same state of the state of the state of the state of the field (`

Step 25 kill probe (mini):
- council: ` to the same case. The reader is not a good thing. I want to be a good, and the reader is not a good thing. I want to be a real thing. I want to be a good. I want to be`
- capital: ` the *The *The *The* (1980* (1980) of the *The *The *The *The *The** (1981) is the *The *The* (1981) is the *`
- fibonacci: ` { "string": "string": "string": "string": "string": "string": { "string": { "string": "string": "string": "string": "string": "string": "string":`
- factorial (non-looping): ` $n$ (e.g., $n$ (e)$ is $n$.\n\n**The $S$ is $n$$ (N$) $S$ (N$).\n*   $S = $k$ (`
- quicksort: ` { "string": "string": "string", "string": "string", "string": "string": { "string": { "string": { "string": { "string": "string": "string": {`
- Stack: ` { "description": { "description": { "description": { "description": { "description": { "description": { "description": { "description": { "description": { "description": { "description": { "description":`
- Rome: ` the *The *The* of the *The *The** (1981) and *The *The *The *The* (1981* (1981) and *The *The *The *The *The*`
- village: ` and the same way to the same line. The reader is a real thing that the reader's own. The reader is not a way to the reader. I have a real thing. I have a real thing. I have a real thing`
- Water: ` the same state of the same state of the same state of the same state of the same state of the same state of the same state of the same state of the same state of the state of the state of the`

## Artifacts (VM hash-verified)

- Rollback step20: `union-loop-token-unfreeze-trainable-stage1-step20.safetensors`
  sha256 `8dab0fe2c0dd0a88762eb6e7037ae0a19966e07e0953791df6a703f812abb2f8`
- Kill step25: `union-loop-token-unfreeze-trainable-stage1-step25.safetensors`
  sha256 `a96e17504174b9f68412da36f1a5e72f62ce53588e00236f48f7f7d2f9d5cc3c`
- Intermediate step5/10/15 checkpoints only on terminated Colab
  session; hashes in ledger. No bound artifact (gate not passed).

## Reading

Two runs now (amended experts-only, this loop-row) died on the same
gen-probe pull-entropy collapse while CE-probe pull stayed healthy and
CE held. Loop rows moved ~2% of their drift budget — scope was not
the binding constraint; the pull bound (as measured on generations)
is. Either the gen-probe pull measurement is capturing something the
bound wasn't designed for, or any anti-loop pressure strong enough to
move greedy collapses expert diversity on generated text first.
Next lever needs JD pick + exact-hash config: backbone LoRA /
larger SFT / WSP anti-loop — or a config that re-derives the pull
bound from gen-probe baselines honestly, declared, not loosened
silently.
