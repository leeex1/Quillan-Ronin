# FINISH-1 Donor Audit Report — 2026-12-18
Plan: model-finish-plan-v2 §FINISH-1. Audit/measurement only; no training, no push/publish/upload/download, originals untouched. Entry: FINISH-0 PASS.

## Donor inventory (evidence)
Plan donor set: Phi-4-mini, Llama-3.2-1B, BitNet-2B4T, Falcon3-1B. Topic record (Dec 16): Phi-4-mini-reasoning, Llama-3.2-1B, BitNet-2B4T, Falcon3-1B per Antigravity report — identities not independently re-verified; exact HF revisions/licenses unverifiable from workspace.

Local workspace: NO donor weight files present. Only Mini checkpoint `mini_ckpt/model.safetensors` (1.199GB, sha256 26e0866b…a8943, hidden 896, 24L, vocab 200,005, 34 experts rank 4) + tokenizer. Donor paths in scripts are all PC-side: `F:\quillan_cache\donors\{phi4,llama,bitnet,falcon}.safetensors`, `F:\02_QUILLAN\exports\` (union tokenizer, token maps, oni_transfer outputs), C: HF cache snapshots, E:\source_models\. F: not readable from this session — donor presence/integrity there is unverifiable here.

## Merge recipe — exists in code, execution unverified
`~/workspace/user/files/oni_four_donor_transfer_185_ta2a.py` (803 lines) implements exactly JD's 4→2→1: pairs (phi4,bitnet) + (llama,falcon), then across pairs. Closed-form least-squares projection into ONI geometry (donor hidden 2048–3072 vs ONI mini/main), union-tokenizer direct id maps, 5 sovereign specials 200000–200004 excluded, EMBED_ALPHA 0.50 with per-row delta cap 0.35, SVD rank cap 128, no backprop. Subcommands align/build mini|main/verify.
Geometry mismatch flagged: script GEOMETRY mini hidden 896/ffn 1792/layers 6, main 1152/12L, EXPECTED_PARAMS mini 650,666,808 — vs canonical Mini 599,064,677, 24L, FFN 4864. Script geometry ≠ shipped Mini geometry; recipe as-written targets a different body. Must reconcile before any build.
Older donor scripts also present (tri-donor transplant, trinity merge, quad-donor abliteration with Qwen2.5-0.5B/BitNet-large snapshots) — historical variants, not the 4→2→1 recipe; do not conflate.

## Architecture boundary verdict
By design PASS: not a state-dict transplant, donor tensors projected into Quillan-shaped tensors, no donor blocks, specials excluded, knowledge-only. In fact UNVERIFIED: no merged substrate checkpoint in workspace to test tensor shapes/provenance; shipped Mini provenance is WSP stage1 + BitNet158 stage2 polish (stage2_polish_report.json: 600 steps, val CE 9.56→5.61) — whether donor transfer fed stage1 is not documented in workspace records.

## Substrate quality audit
Cannot run: donors + merged substrate absent locally. Available substrate numbers are Mini only: FINISH-0 pure-CE heldout slice 6.0856 / ABC GPU reference 5.5782. Per-donor CE/generation/letter-collapse and merged-vs-best-donor (exit: merged ≤ best donor +0.05) — all unmeasured. Letter-collapse profile known for Mini (130/130 " A"); donor profiles unknown.

## Exit gate vs plan
- Merged substrate CE ≤ best single donor +0.05: NOT MEASURED — FAIL/blocked.
- Boundary test pass: design pass, artifact unverified — FAIL/blocked.
- Recipe reproducible from spec: code exists, geometry mismatch + PC-only inputs — FAIL/blocked.
FINISH-1 exit: **FAIL — blocked on donor artifacts + geometry reconciliation.** Not a kill (merged-worse-than-donor untested); JD informed per plan.

## Exact gaps — JD / Claude-on-PC must supply from F:/C:
1. `F:\quillan_cache\donors\` listing + sha256 + sizes for phi4/llama/bitnet/falcon safetensors; exact HF repo+revision+license per donor.
2. `F:\02_QUILLAN\exports\oni_transfer\` outputs if build ran (alignment .pt, mini/main checkpoints + metadata) — copy to C: for verification.
3. Union tokenizer + `quillan_token_maps_v55.pt` hashes.
4. Geometry decision: script body (6L/1792) vs canonical Mini (24L/4864) — which body receives transfer.
5. Mini stage1 provenance: did donor transfer feed WSP stage1, yes/no + artifact hash.

## Next-step configs needing JD hash approval
None launchable today. After gaps supplied: (a) substrate audit config (per-donor + merged CE/generation/letter profile, CPU/GPU declared) — measurement, hash for record; (b) 4→2→1 build config (geometry reconciled, pairs/alphas frozen) — exact-hash approval before execution; (c) any donor re-download = exact approval (spend/license) per plan. FINISH-2 program work is not blocked by this gate.
