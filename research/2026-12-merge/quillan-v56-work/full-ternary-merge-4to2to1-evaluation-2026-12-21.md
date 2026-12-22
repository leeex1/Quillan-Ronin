# Full ternary merge — JD 4→2→1 direction vs fdef11c7 run (2026-12-21)

## Verdict: DEVIATION — fdef11c7 run STOPPED, amendment prepared

JD clarified intended method: ternary before merge, lossless ternary compress
each donor with bitnet.cpp or llama.cpp whichever needed, then merge 4→2→1.
Quillan speaks all four; copy unique tensors, map matching properly, absorb all.

## What fdef11c7 was actually doing

- Ternary before merge: PARTIAL. Each donor matrix single-plane per-row
  gamma ternary-dequantized (`quant_rows`, gamma=1.35*mean|x|) before basis
  projection. BitNet native unpack exact (G2 max_abs_diff 0.0).
- Lossless ternary compress via bitnet.cpp/llama.cpp: NO. No I2_S/TQ2_0
  packing, no residual trit plane. Single-plane quantization loss unmeasured
  per donor (shock gate was GPU stage).
- Merge 4→2→1: NO. 4-way simultaneous trit-space vote into dest layers,
  banded layer map, all donors at once.
- Copy unique tensors: PARTIAL. Embed vote averaged by coverage (single-
  coverage rows effectively copied after norm rescale); norms quantile-pooled;
  no exact-copy route declared for unique tensors.

Continuing would silently deviate from JD direction. Stopped.

## Stop state (verbatim)

- Run8 stopped at llama layer 15, done 47 donor-layers (phi4 31 + llama 16).
- Checkpoint preserved: `full-ternary-merge-fdef11c7/rest_ckpt.npz` 1.2G +
  `rest_ckpt.json`; pilot/basis/shared-proj/embed caches preserved.
- Gates PASS at stop: config_hash fdef11c7…, G0_keys (7481 tensors,
  665,048,805 params), G2_bitnet_unpack (max_abs_diff 0.0),
  G3_procrustes (phi4 0.8531, llama 0.8683, falcon 0.8765, bitnet 0.8033,
  bound 1.0, shared 58,896), G4_pairing_bands, G5_pilot (ratios ~1.00,
  finite). No artifact produced. No adoption/push/publish.

## Speed optimization applied (measured)

Bottleneck profiled: reference-BLAS projections, not folding
(fold vectorized, exact maxdiff 0.0, minor).
- Matmul 8192x3072x896: 17.98s (system numpy/reference BLAS) → 0.93s
  (OpenBLAS numpy wheel at /tmp/npblas), ~19x.
- phi4 layer: ~90s → ~10-11s. llama layer: ~60-140s → ~6-7s.
- phi4 fused qkv/gate_up cached per layer (read+quantize once, not 3x/2x).
- Acc checkpoint every 4 donor-layers + donor end (1.2GB write throttled;
  every-layer checkpoint dominated at ~20s/layer).
- Proven gates/caches reused, not recomputed. Config/hash/gates preserved
  during fdef run; BLAS change is fp-associativity only, gates re-verified.

## Amendment prepared (exact hash, NOT launched)

Config: `full-ternary-merge-4to2to1-amendment-config-2026-12-21.json`
Canonical SHA256: d45db917df13467c5191dca13f46a0aee833814e8c73cec14d5a5ae748b24b96
Approval phrase: **Approve full ternary merge d45db917**

Method: hand-code WSP → stage1 each donor to Quillan-native ternary
(per-row gamma + LittleBit residual trit plane, pack bitnet.cpp I2_S or
llama.cpp TQ2_0 whichever needed, pack-unpack exact trit equality, donor
shock measured) → stage2 pair merge 4→2 (A phi4+llama, B falcon+bitnet;
Procrustes align, pairing-preserving surgical map, copy unique tensors
exact, trit vote, requantize+residual, per-pair ledger/retention) →
stage3 final 2→1 single ternary-only cold start 665,048,805 ≤700M →
ledger/retention ≥90% + ablation ΔCE ≥0.02 each donor → core bind →
testing last. Gates/kills/forbidden carried over; 4-way simultaneous vote
forbidden as final method.

Honest limit stated in config: FP→ternary quantization is lossy; lossless
= trit packing exact + residual plane bounding reconstruction error.
Shock/retention gates measure the loss. No FP-lossless claim.

Nothing launched under amendment. JD exact-hash approval required.
