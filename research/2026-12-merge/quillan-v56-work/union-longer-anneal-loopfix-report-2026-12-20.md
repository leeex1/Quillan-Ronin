# Longer anneal + loop fix — execution report (2026-12-20)

Config: `union-longer-anneal-loopfix-config-2026-12-20.json`
sha256 verified exact before execution:
`a8aafa789a2ba7310b4178076eff9bee424511cd77ca916c017a55e4cc649080`
JD approval: "Approve longer anneal + loop fix a8aafa78" (2026-12-20 04:44 EST).

## Verdict: GATE0 KILL — no training run, no bound artifact, no adoption

The config's gate0 reproduction check split in two:

- **CE reproduction: exact.** Merged step90 trainable (`1ba1a560…`) onto the
  union transplant (`487e3db4…`) reproduced all four overflow-fix final
  numbers to the digit: like-for-like held **5.8460** / anchor **5.5228**,
  union held **6.1568** / anchor **5.6150** (Δ 0.0000 each, tolerance ±0.005).
  The deterministic merge is correct; these are the exact final-probe weights.
- **Looping reproduction: failed the config's assumption.** The config
  required council + capital non-looping at gate0 (48-token greedy, config
  loop definition). At 48 tokens **all six prompts loop**, both encodings.
  Per config kill criteria ("gate0 reproduction mismatch … council/capital
  looping") and the hard rule to follow the config exactly, the run was
  killed before any training. Stage 1/2 never ran.

## Why this is a config-calibration failure, not a weights failure

Prior non-looping verdicts for council/capital were at **16 generated
tokens**. The config's loop definition specifies **48 tokens**, calibrated
in prep against the 16-token capital generation ("repetitive below
threshold") without checking the 48-token continuation. Extended to 48,
both prompts fall into cycles. The fibonacci loop is present as expected.
Nothing about the weights changed — CE reproduction is exact — the gate0
baseline assumption was wrong at the config's own horizon.

This also reframes the problem honestly: looping is not fibonacci-only.
At 48 tokens every primary and secondary prompt loops, so the loop-fix
stage would have been fighting a general generation attractor, and the
final strict gate (all 3 primary + ≥2/3 secondary non-looping at 48)
is a substantially harder bar than the prep note implied.

## Gate0 numbers

- Like-for-like CE held 5.8460 / anchor 5.5228 (exact reproduction)
- Union CE held 6.1568 / anchor 5.6150 (exact reproduction)
- Pull entropy 3.3158, max mean pull 0.0539 (bounds pass)
- Finite throughout; specials exact
- Params 665,048,805 exact ≤ 700,000,000 cap; vocab 273,648
- Donor token coverage 100% all four, zero dropped; roundtrip pass
- Runner overflow assertions pass: direct new-row IDs 32 = runner 32,
  token-200000 count 0, mismatches 0
- New-row norm mean/median 1.8964, max 1.8973 (unchanged, as prep noted)
- Code corpus for stage 2: 1,345 SFT + 622 text `def ` records,
  18 fibonacci excluded, 69 filtered, **1,880 surviving** (≥500 required)

## Raw generations, gate0, 48 tokens greedy bias0 (mini encoding; union encoding identical text)

- `The council decides` → " to the same case. The reader is not a good thing. I want to be a good, and the reader is not a good thing. I want to be a good. I want to be a good thing. I want to be" — **looping**
- `The capital of France is` → " the *The *The* (1980) is the *The *The* (1980* (1990) and *The *The *The *The* (1981* (1981) and *The *The" — **looping**
- `def fibonacci(n):` → " { \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string" — **looping**
- `def factorial(n):` → " $n(x) = \\frac{1} = \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac{1} \\frac" — **looping**
- `def quicksort(arr):` → " { \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string\": \"string" — **looping**
- `class Stack:` → " { \"description\": \"description\": \"description\": \"description\": \"description\": \"description\": \"description\": \"description\": \"description\": \"description\": \"description\": \"description" — **looping**

## Artifacts

- No bound artifact saved (gate failed). No trainable checkpoint saved
  (killed before training). Originals untouched; nothing pushed/published.
- Runner: `union_longer_anneal_loopfix_run.py`
- Log: `union-longer-anneal-loopfix.jsonl`
  sha256 `66eb4f33d7b5968832f819e0a0af77e7a79ec7aa01f5d1c836eaf42e5dfc74ce`

## Declared deviations

1. **Attempt 1 killed by runtime restart** during the gate0 probe
   (~30 min in, no training had occurred, no checkpoint). Restarted from
   scratch; attempt-2 log is the record above.
2. **KV-cache generation**, enabled only after an exact-equivalence check:
   uncached vs cached greedy on `def fibonacci(n):` matched ID-for-ID over
   48 tokens (uncached 323.8s, cached 166.9s). All probe gens used cache.
   No repetition penalty or decoding trick anywhere.
3. **CPU slice**: eval 2+2 seq512 batch1, train batch1 seq256 (config
   declared this deviation if no GPU). Gate0 probe took 2,268.5s.
4. Runner-only vocab unfreeze (`colab_runner.VOCAB_SIZE=273648` +
   `quillan_v5_4_oni.VOCAB_SIZE=273648`), carried over from overflow fix.
5. Delta-parameter new-row training was wired (Adam wd=0, identical
   updates) but never exercised — killed before stage 1.

## Next step (needs JD-approved config amendment, not improvised here)

The stage design itself was never tested. The minimal honest amendment:
gate0 baseline-looping at the 48-token horizon (all six prompts recorded
looping at baseline, like the overflow-fix config handled the fibonacci
loop), kill only on CE reproduction mismatch / specials / params /
coverage, keep the final strict gate unchanged, and widen stage-2
unlikelihood targets beyond code prompts since council/capital loop too.
That is a new config requiring its own exact-hash approval.
