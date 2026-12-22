# Full ternary merge 4e8da9a3 — failure diagnosis (2026-12-21, prep only, no launch)

Gate result already reported: construction done (7,481 tensors, 665,048,805 params,
ledger 4 donors entered, embed missing 0), eval CE NaN x4, looping 6/6,
ternary audit 24 bad (all moe.c_proj), missing 5 / unexpected 22 keys.
Credits 190.73 -> 189.64, nothing billing, artifact not downloaded.

Diagnosis from reading `full_ternary_merge_4e8da9a3_run.py` line by line
against `full-ternary-merge-4e8da9a3/merge.log` + `eval.log`. Ranked causes:

## 1. Scale destruction — RMS normalized to 1 (NaN cause, primary)
- `merged_module`: every donor module `A = A/(A.pow(2).mean().sqrt()+1e-9)`
  forces RMS = 1.0 for q/k/v/o/gate/up/down, then 0.25-weighted vote.
  Native transformer module RMS is ~0.01-0.05. Destination weights land
  ~10-50x too large; residual stream compounds over 24 layers -> bf16
  overflow -> NaN CE, `!!!!` generation.
- Same bug on embeddings: `X = X/(X.pow(2).mean().sqrt()+1e-9)` RMS=1 rows.
- Norms: `acc/(acc.abs().mean())` mean-abs 1, plus eigenvector sign of each
  donor basis is arbitrary, so donor norm votes can cancel/flip per donor.

## 2. BitNet unpack scrambles the matrix (knowledge corruption)
- `parts=[((b>>(2*i))&3)-1 ...]; T=torch.stack(parts,1).reshape(-1,x.shape[1])`
  produces (4*rows, packed_cols): each block of 4 rows is the 4 trit planes
  of one original row. `expected_cols` then trims columns to hidden.
  Result is not the donor matrix in any orientation. Correct unpack:
  stack on last dim, reshape(rows, packed_cols*4), trim to true cols.
- Gamma direction itself is right: effective = trit / weight_scale
  (proven Dec 19), so `g = ones/scale` stands.

## 3. Ternary audit is the wrong test (24 "bad" c_proj)
- Audit counts global unique values > 10000. Per-row gamma means a correct
  ternary matrix has up to 3*rows uniques; moe.c_proj (down, wide) crosses
  10000 by construction. Audit must check per row: values subset of
  {-gamma_r, 0, +gamma_r}. The 24 flags do not prove non-ternary weights.

## 4. Scaffold is hash-random, not donor-seeded (plan deviation)
- Remaining matrices: `torch.randn*0.02` from key hash, moe_gate constant.
  Plan said donor-seeded residual/LittleBit seats. Random scaffold at
  0.02 RMS next to RMS~0.25-1 backbone also unbalances expert paths.
- missing 5 / unexpected 22 keys vs eval model: dest_shapes.json was only
  on the Colab session, not saved locally — runner not reproducible as-is.

## 5. No layerwise probe before full eval
- First signal was final CE NaN. A hidden-RMS-per-layer probe on 1 prompt
  would have caught overflow at the layer it starts, cheap.

## Fix shape (config: full-ternary-merge-fix-config-2026-12-21.json)
1. Preserve native scale: no RMS-to-1 anywhere. Project, then rescale each
   donor module to its own native RMS x sqrt(src_dim/dst_dim) fan-in factor;
   embed rows keep native row-norm distribution. Vote weights unchanged.
2. BitNet unpack fixed (rows, packed*4) + shape assert vs config hidden/ffn
   per module before entering ledger vote; unit check vs transformers
   dequant on one matrix, max abs diff reported.
3. Basis sign canonicalization: flip each eigenvector so its largest-abs
   component is positive, same rule all donors, before norm/module votes.
4. Per-row ternary audit {-g,0,+g}; report bad rows, not global uniques.
5. Scaffold donor-seeded: expert/residual seats from donor gate/down SVD
   residual (LittleBit dual-sign) as planned; hash-random forbidden.
6. Key reconciliation gate: dest keys == eval model keys exactly
   (missing 0, unexpected 0) and dest_shapes.json saved locally + hashed
   before any GPU spend.
7. Layerwise hidden-RMS probe gate before CE: kill/report if any layer
   RMS > 10x embed RMS or non-finite; then CE/looping, then
   retention/ablation only if finite.
8. Artifact + ledger + logs downloaded locally before session stop;
   hash reported. No adoption/push/publish/upload without JD approval.

Launch requires JD exact-hash approval of the fix config. Nothing launched.
