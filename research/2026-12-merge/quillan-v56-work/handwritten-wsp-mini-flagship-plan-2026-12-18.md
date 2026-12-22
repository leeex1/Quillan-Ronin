# Hand-written WSP for Mini + Flagship — JD direction 2026-12-18

JD: hand-written weights is what he asked for; agents kept pushing donor merge. Microsoft iWSP (arXiv:2611.18114, Nov 13) proves the loop: agent writes weights in code, no backprop, fixed evaluator scores, revise. JD's WSP paper Nov 4 predates it.

## What hand-writing can and cannot do at our scale
- CAN: algorithmic components with known correct behavior — council pull gates (moe_gate currently exactly 0.0 in all 24 layers = dead experts), prism sharding, E_ICE/CCRL anti-collapse behavior, recurrence/depth control, identity/behavior circuits, ternary quantizer behavior. Each gets: written weights in code + evaluator + pass/fail test + readable spec (iWSP rebuild test: describe in <=200 words, rebuild matches).
- CANNOT honestly: hand-write 599M language weights token by token. Language knowledge still comes from data — but through the corrected training path (fixed loader/masking/eval) OR written programs that shape how existing substrate weights are used. No donor-merge steering; substrate choice is JD's call, stated plainly when it matters.

## Order (Mini first, then Flagship, Dragon after)
1. moe_gate hand-written program: per-layer gate values written intentionally (not zero, not random), evaluator = expert contribution nonzero, pull entropy/effective experts, held-out CE vs zero-gate baseline, generation non-looping. Build copy only, flag-off default parity, A/B on real Mini before adoption.
2. Pull/CCRL behavior program: anti-collapse written directly into pull computation; evaluator = max pull share, entropy, CE delta.
3. Prism + recurrence programs with unit evaluators.
4. Identity circuits: written behavior tests (anchor prompt eval) before any claim.
5. Each adopted program: spec + evaluator + measured delta logged; nothing claimed without the test.

## Gates
- No training launch without JD exact config approval (hash). Hand-written program adoption = measured A/B + JD approval.
- No added parameters. Dense-pull all 34. Ternary/scale-in held.
- Originals untouched; build copy only until JD approves promotion.
