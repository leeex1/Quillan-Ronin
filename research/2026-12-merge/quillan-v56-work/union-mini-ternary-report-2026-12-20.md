# Mini ternary 9c9c5e1c — gate0 STOP (2026-12-20)
Verdict: STOP at gate0 shock bound. No training.
- Config hash verified exact 9c9c5e1c; checklist 37ca71fa; runner 0a504c4d; lib bdd5d97f (dtype cast fix after first crash, tiny test PASS remote).
- Conversion audit PASS: 96 tensors, 357,826,560 params ternary, zero_frac 0.2797, INT8 act forwards 178,112. Stage1 53.8% ternary, exempt declared.
- Gate0 CE: like held 8.8069 vs bf16 5.8431; union held 8.9127 vs 6.1559; shock 2.9638 nat > 1.0 bound.
- Pooled pull baselines: gen 3.2359 (7038 rows), CE 3.2307 (57178 rows). Looping 9/9 mini, 6/6 union. Specials exact.
- Deviations: first Colab session died in setup extract (in-RAM), terminated; second session streaming extract OK. First gate0 crash dtype in BitLinear, fixed cast, rerun.
- No KD/SFT (bound), no adoption/push/publish, originals untouched.
- Ledger union-mini-ternary.jsonl sha256 96e666a9; log union-mini-ternary-gate0.log.
Next lever needs JD/new config: gradual ternary annealing / per-row gamma / KD-first recovery despite shock — not silent escalation.
