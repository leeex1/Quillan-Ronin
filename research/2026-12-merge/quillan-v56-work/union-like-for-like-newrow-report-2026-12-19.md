# Union like-for-like gate + new-row train report — 2026-12-19

JD approved config sha256 `345ff1d365330603d174c452c3a6057115e513082e0fdf4bb123299a248312e1`, verified exact before execution. No push/publish, originals untouched.

## Stage 0 — verify PASS
- Start artifact `donors/quillan_mini_union273648_modular4donor.safetensors` sha256 `487e3db43d3eaeadb9fb9945a99368651fec325056263d7a4d3f8ec31b99dc92`.
- Union vocab 273,648, coverage 100% all four donors zero dropped, roundtrip pass both tokenizers.
- **Params 665,048,805 exact ≤ 700,000,000** (live 662,221,883).
- Declared deviation: CPU 2+2 seq512 slice vs config 32/32 GPU; runner-only vocab unfreeze.

## Stage 1 — like-for-like gate0: CE PASS, looping KILL, training NOT run

Mini-tokenizer encoding, bias −30 on new rows, same slice:

| metric | result | comparator | Δ | verdict |
|---|---:|---:|---:|---|
| like held CE | **5.8437** | prior bind 5.8444 | −0.0007 | PASS |
| like anchor CE | **5.5294** | prior bind 5.5277 | +0.0017 | PASS |
| union held CE (reported) | 6.3065 | baseline 5.9394 | +0.3671 | not gated |
| union anchor CE (reported) | 5.6653 | baseline 5.5617 | +0.1036 | not gated |

Finite, pull entropy 3.3174, max mean pull 0.0534, new-row norm mean/median 1.8964. **Backbone/transplant intactness proven like-for-like** — CE reproduces prior bind within 0.002.

Raw generations (mini encoding, bias −30):
- "The council decides" → " to the same case. The reader is not a good thing. I want to" (non-looping, identical to prior bind)
- "The capital of France is" → " the *The *The* (1980) is the *The *The" (repetitive, below loop threshold)
- "def fibonacci(n):" → " { \"string\": \"string\": \"string\": \"string\": \"string\":" (**looping, kill**)

Kill criteria triggered: generation looping at probe. Per config, Stage A/B training was **not** run; no bound artifact saved. Note: prior modular bind's non-looping verdict was measured on the council prompt only; the fibonacci loop is pre-existing in the transplant under mini encoding too, not introduced by union rows (bias −30, generated IDs all <200005).

## Runner bug found (affects prior union runs too)
`colab_runner.encode_text` maps any ID ≥ its module `VOCAB_SIZE=200005` to token 200000. The union runners monkeypatched `quillan_v5_4_oni.VOCAB_SIZE` but not `colab_runner.VOCAB_SIZE`, so union-encoded eval batches had new-row IDs (heldout 8+18, anchor 6 by direct encode) silently replaced with 200000 before reaching the model — runner counted 0 new-row input IDs. Consequences:
- Prior union CE values (6.3120 unmasked, 6.3065 masked) were measured with overflow tokens collapsed to 200000, not true new-row inputs; the fix-b diagnosis "new-row input embeddings perturb hidden states" was not actually exercised.
- Had training run under this runner, union training batches would likewise contain no new-row inputs, defeating Stage A. Runner must set `colab_runner.VOCAB_SIZE=273648` (runner-only, originals untouched).

## Verdict
Like-for-like CE gate **PASS** (backbone intact), overall gate **KILL on pre-existing fibonacci looping**, training not run, not adopted, not pushed.

Next exact-hash config needs JD call on: (a) fix `colab_runner.VOCAB_SIZE` monkeypatch so union batches truly carry new-row IDs and union CE is re-measured honestly; (b) looping criterion — baseline-relative/council-prompt at gate0 with all-prompt non-looping required at final, or keep any-prompt kill (which blocks training on a pre-existing loop). Recommendation: (a)+(b baseline-relative gate0, strict final).
