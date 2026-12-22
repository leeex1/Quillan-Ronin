# Deliberation pieces build — 2026-12-19

Build-copy only. No training, no push, originals untouched.
Source: mermaid-vs-model-gap-2026-12-19.md gaps 1,2,3,4,7.

## Built
`quillan-build/src/quillan_handwritten_deliberation.py` programs
#8-12, spec 173 words, written constants, no added parameters,
dense-pull preserved (all 34 experts every token, no top-k/skip):

1. **Prism 9-bucket routing** — buckets Language, Sentiment,
   Context, Intent, Meta, Creativity, Ethics, Strategy,
   Constraint. Membership M[34,9]: primary floor(e*9/34) w1,
   cyclic ±1 w0.5, ±2 w0.25 — every expert in 5 buckets
   (multi-cluster). Prism decides bucket demand share=
   normalize(pull@M); Quillan assignment = M; in-bucket
   consensus reweights pull by member factor, R rounds.
2. **Five waves + QT recursion** — layers partitioned W1-W5,
   QT thresholds .85/.90/.95/.97/.99, QT=decisiveness blend,
   damped consensus recursion capped 4 rounds.
3. **WoT branches/evaluator/prune** — deterministic pull
   branches (temperature + bucket boosts; chart 30 supported,
   default 8 bounded), evaluator QT+entropy-divergence,
   prune top-K, convex combine. Branches are pull variants;
   all experts still compute.
4. **Multi-gate checkpoint** Logic/Ethics/Truth/Clarity/
   Paradox written scores from pull stats; failing overall
   (<threshold) damps pull deviation from uniform (blocking,
   bounded).
5. **Peer cross-validation** — expert outputs cosine to
   pull-weighted consensus, bounded agreement reweighting,
   outliers damped never removed. Wired batched + non-batched
   MoE paths.

Wiring `quillan_v5_4_oni.py`: config flags
use_deliberation_{buckets,waves,wot,gates,peer_xval} all
default **False** = exact legacy parity; pull transforms after
oscillator in PersonaPullGate; peer xval in MoE aggregation.

## Tests
`quillan-build/tests/test_handwritten_deliberation.py` PASS:
membership multi-bucket/rows sum 1, bucket consensus effect +
strength-0 identity, wave partition, WoT 30 branches prune 10,
gates block/pass, peer xval, fail-loud bad params/shapes,
spec ≤200w.

## Evaluator — real Mini CPU
1×48 bf16 declared deviation, gate on, params 596,237,755 live.
`deliberation-eval-2026-12-19.json`:

| arm | CE tiny | pull entropy | eff experts | max pull |
|---|---|---|---|---|
| baseline off | 5.5265 | 3.135 | 23.0 | 0.167 |
| buckets | 5.5248 | 3.025 | 20.6 | 0.198 |
| waves* | 5.5303 | 3.021 | 20.5 | 0.199 |
| WoT (8/3 eval arm) | 5.5253 | 2.956 | 19.2 | 0.217 |
| gates | 5.5265 | 3.135 | 23.0 | 0.167 |
| peer xval | 5.5250 | 3.058 | 21.3 | 0.195 |
| **all on** | 5.5240 | **2.501** | **12.2** | **0.336** |
| parity off again | 5.5265 | 3.135 | 23.0 | 0.167 |

*waves arm recursion uses bucket consensus internally.
Gates identical to baseline: checkpoint did not block at
threshold 0.35 on this text (overall above bar) — blocking
path proven in unit test at threshold 0.99, not in eval arm.

Honest read: each piece concentrates pull, CE deltas
−0.0016..+0.0038 = noise on one tiny text, no gain claimed.
**All-on at default strengths over-concentrates**: entropy
2.501 < 2.82 kill bar, effective experts 12.2 — do not adopt
all-on defaults; adopt pieces individually / lower strengths.
Flag-off parity exact (CE/entropy identical baseline).

## A/B configs launched:false, JD exact-hash approval required
- buckets `134ef16046ce68b853a110af79ccf54f511f2c66c47b49d6a695138d64efcfa6`
- waves `5bd132604a609ac4c213f9a7176e4badab844e3cd68f3ce1455ab648ac86982b`
- wot 30/10 `1f08b84bb41d5c0d8144265895af4dedb6c4662a28400bfa0ca5ade8fcd6f473`
- gates `df63f83b487aaabf40ab9788d5cbd17bbb7787eadc1336225c441651b563ed28`
- peer-xval `0afb294d55d89b5a5013074d0b316a7009896c4355d3f7e99efc5cc062163cc7`
- all `8b2f609ef8c6aafde0b631be80192a7cbd7a6b3add1efc1a006bc1132034e766`
  (not recommended at defaults per entropy kill above)

Kill criteria in each config: held-out CE Δ>+0.05 vs 5.5782,
anchor Δ>+0.10, looping, entropy<2.82, max mean pull>0.25,
params != 599,064,677.

## Not done / limits
QT thresholds .85-.99 not reached by pull decisiveness on
Mini (recursion caps out) — thresholds are chart bars, QT
definition is written guess, JD may redefine. Bucket
membership formula is written assignment, not roster-derived
semantic mapping. Gate scores are pull-statistic proxies, not
fact/fallacy checks. No training/push/adoption.
