# Quillan-Ronin — Status, 2026-12-24 (evening)

Honest status as of the evening of December 24, 2026. Prove it or don't claim it:
nothing below is a capability claim beyond what was measured. Note: the
correspondence verdict and converter-audit-v2 state below are newer than the
repo system model (which still lists the correspondence experiment as
running) — bringing the record current is the point of this update.

## The three models

**None of the three is done or talking properly yet. All three are blocked at
the same gate: the merge/converter mismatch.**

- **Mini — first in line.** 665M parameters with the union tokenizer, inside
  cap. Generation loops, out-of-domain talking **0%**. This is the model the
  converter work is trying to unlock first.
  - **Perplexity discrepancy, unresolved — both figures on record, neither
    picked silently:** repo README/AGENTS canonical (measured 2026-12-16,
    held-out) CE **5.5117** / PPL **247.6**, lm-eval 0.128; internal
    model-audit record (also dated 2026-12-16) CE **5.611** / PPL **273.4**,
    same lm-eval 0.128. Same date and lm-eval suggest the same checkpoint
    under different probes/splits, but the sources do not establish that, so
    which figure is the canonical current-Mini PPL stays flagged open until
    re-measured on one declared probe. Either way: not converged, target
    PPL ≤7 unmet by a wide margin.
- **Flagship — second.** Perplexity **39.2453** (CE 3.66983, 2026-12-16;
  repo and audit records agree), repetitive generation, not
  converged. Size conflict unresolved: header count **1.574B** vs the
  **1.47B cap**.
- **Dragon — last.** Falcon3-geometry body, longest fix. Serves as basically
  blank state; system prompt not sticking. Custom models first, Dragon after.

Finish order: **Mini → Flagship → Dragon, testing last.**

## The binding problem: mismatch, measured

The four donors alone run cross-entropy **2.4–3.9**. The merged seat model
runs pooled CE **11.9489** — near random for the 273,648-token union vocab
(ln 273648 ≈ 12.52). That roughly 4x jump is the mismatch: donor knowledge is
present, the wiring into Quillan geometry is wrong, and the signal comes out
as static. Fixing the routing — not the quantizer, not more training on a
broken merge — is the binding problem.

## Correspondence experiment 0ca9f829 — complete, no rule fired

Completed December 24, 2026. **No predeclared decision rule fired. Evidence
quality 100/100, hard kills none. Proper-merge claim withheld, core bind
blocked.**

Pooled CE by arm (lower is better):

| Arm | Method | Pooled CE |
|-----|--------|-----------|
| S | Seat-partition baseline | 11.9489 |
| O | Partial-OT soft matching | 11.9474 |
| H | Hard activation matching | 12.0661 |
| P | Orthogonal Procrustes | 12.0688 |
| R | Random-permutation control | 12.0573 |
| D2 | Best-method FP diagnostic | 11.9466 |

- Soft routing (O) ties baseline and beats random clean — but its gain over
  baseline is only **+0.0015**, far under the predeclared **>0.05** bar, and
  the bootstrap confidence interval includes 0. Not a merge.
- Hard permutation (H) and rotation (P) damage the model about as much as
  random rewiring (R). Forced pin-swapping is the wrong shape.
- The FP diagnostic (D2) shows ternarization is not eating a gain — the gain
  is not there to eat. Correspondence/routing is binding.

## Design decisions locked December 24

- **Universal slot = B: Quillan geometry defines the universal code.** All
  four donors convert *into* Quillan tensors; Quillan's geometry is the
  reference, not any donor's. (JD's call: "for quillan hihat is hihat" —
  making donor knowledge actually usable inside Quillan.)
- **Coverage denominator corrected:** each donor contributes **100% of its
  knowledge**, and that full contribution is roughly **25% of Quillan** (four
  donors, split even). Coverage means completeness per donor, not soldering
  some fraction of channels and discarding the rest. Unsoldered wires are
  unmapped knowledge, not acceptable losses; conflicts are information that
  reveals the wiring.

## Converter audit v2 (f5ce7e9f) — running, no verdict yet

Approved and running at time of writing. It aligns embedding spaces before
measuring shape, uses rotation-invariant neighborhood overlap, requires a
larger activation ("sound") corpus with a predeclared stability gate, and
accounts for 100% of channels per donor/layer/class.

Early partial read (phi4–llama MLP cells only — **not a verdict**): agreement
counts near random, split-half stability **0.13–0.20** against the **20%**
gate. If that holds across pairs, the tells as currently measured are not
strong enough to solder a converter from, and the tell gets rethought rather
than forced.

## Sequence from here

1. Converter audit v2 verdict.
2. Converter build config — exact-hash approval before anything launches.
3. CE test: does converted routing pull pooled CE back toward the donor
   range (3–4)?
4. Merge proof (ledger / retention / ablation).
5. Only then core bind and training.

No training on an unproven merge. No proper-merge claim until the numbers
earn it.
