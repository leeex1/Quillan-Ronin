# Union logit-mask anneal (fix-b) report — 2026-12-19

JD approved config sha256 `aecdcab753871e4880cba0269e37e0251a1d45e9487f7c29a69dd337ce8293c4`, verified exact before execution. No push/publish, originals untouched.

## Stage 0 — verify PASS
- Start artifact `donors/quillan_mini_union273648_modular4donor.safetensors` sha256 `487e3db43d3eaeadb9fb9945a99368651fec325056263d7a4d3f8ec31b99dc92`.
- Union vocab 273,648, coverage 100% all four donors, roundtrip pass.
- **Params 665,048,805 exact ≤ 700,000,000** (live 662,221,883, dead-param gap as prior).
- Declared deviation: CPU 2+2 seq512 slice vs config 32/32; runner-only vocab unfreeze monkeypatch, originals untouched.

## Gate0 masked (bias −30) — FAIL, killed per config, bind NOT run
Slice baseline held 5.9394 / anchor 5.5617; prior modular bind 5.8444 / 5.5277; unmasked union gate0 was 6.3120 / 5.6715 looping.

| probe | bias | held CE | anchor | Δheld | Δanchor | looping | pull ent | max pull |
|---|---|---|---|---|---|---|---|---|
| gate0 | −30 | **6.3065** | **5.6653** | +0.3671 | +0.1036 | yes (fibonacci) | 3.3134 | 0.0538 |

Kill criteria triggered: ΔCE > +0.10 held and anchor, generation looping, masked gate0 failed to reproduce prior bind within +0.05. Per config the anneal bind was **not** run; no bound artifact saved.

Raw generations identical to unmasked union run (all generated IDs < 200005):
- "The council decides" → " to the same case. The reader is not a good thing. I want to"
- "The capital of France is" → " the *The *The* (1980) is the *The *The"
- "def fibonacci(n):" → " { \"string\": \"string\": …" (looping)

## Diagnosis (measured)
Bias −30 moved CE only 6.3120→6.3065 held, 5.6715→5.6653 anchor. New-row softmax steal is **not** the main cause. Measured confound: union tokenizer re-tokenizes the eval records vs the mini tokenizer used for the prior-bind CE — heldout0 207→199 tokens (8 new-row IDs), heldout1 512→512 (18 new), anchor1 488→482 (6 new), first token divergence at positions 31–58. So (1) CE denominators/labels differ from the 5.8444 comparison, (2) new-row tokens appear as **inputs**, whose embeddings perturb hidden states regardless of logit mask, and (3) new-row labels are unreachable under mask. The gate as configured compares unlike tokenizations.

Fix candidates for next exact-hash config (JD call): (a) gate on mini-tokenizer encoding (IDs <200005 only) for like-for-like CE vs prior bind, plus separate union-encoding CE reported not gated; (b) train new-row input embeddings first (experts+new rows, masked logits) before anneal; (c) low-norm new rows (fix-a) to reduce input-side perturbation. No fix run without new approval.

## Verdict
Fix-b gate0 **FAIL, killed per config, not adopted, not pushed.** Mask alone does not restore prior CE; tokenization change is the dominant measured factor.
