# Core-complete unfreeze — report (2026-12-20)
Config sha256 16f58f0d1636152ccfdcba727bb0e225fb12e658aef96db2ccf7f28c2b8b2dc9 verified exact VM+Colab. JD approved.
Verdict: KILL gate0 stop-report, zero training steps. Gen-probe pull baseline measured 3.3057 vs config expected 3.281, diff 0.0247 >0.01 rule. No bound artifact/adoption/push, originals untouched, Colab stopped, none billing.
Gate0 otherwise exact: like 5.8431/5.5170 union 6.1559/5.6113, CE pull 3.3143, gen pull 3.3057, max pull CE 0.0542 gen 0.0451, specials exact, params 665048805, corpus 1861/38044, looping 9/9 mini 6/6 union. Drift all zero (pre-training).
Scope verified: core 369560 params/193 tensors, LoRA 307200 (config estimated 356352; actual eff_ffn smaller), total trainable 72558360.
Deviations: two Colab sessions died during bundle upload (nothing trained), third canonical; bundle zstd 1.17GiB sha 3f9c94bc verified Colab; runner adapted from loop-token runner implementing config scope (c_attn=q+v, attn.c_proj=o, moe.c_proj=down), both pull measurements, drift kills.
Reading: expected gen baseline 3.281 came from step-5 probes after training began, not gate0; true gate0 gen pull 3.3057, offset vs CE only 0.0086. Bound derivation invalid as config pre-declared. Next config must re-derive from 3.3057 openly, JD exact-hash.
Ledger union-core-complete-unfreeze-gpu.jsonl raw gens verbatim therein.
