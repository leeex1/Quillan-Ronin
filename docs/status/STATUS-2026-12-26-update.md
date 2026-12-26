# Status update — December 26, 2026

## Canonical caps

- Mini ≤0.7B parameters, Flagship ≤1.7B parameters. Caps set by local VRAM.
- Mini and Flagship are the same full system (reasoning, diffusion, council, swarms); size only. Mini is the half-size speed variant.
- Ternary weights (~87% smaller than FP peers). Larger tiers are a later chapter.

## Shell source added

- `src/quillan-shell/` now carries the build-copy shell source (136 files), including `quillan_v5_4_oni.py`, council/swarm modules, gates, and paper packs.
- Dec 25 shell fixes are in this tree: equal QKV (Mini 14/14, Flagship 32/32), dense-pull all-34 council, clone gate, bf16 prism, detail-pack, nonzero seed, gates on all generate paths, parent-only swarm mesh (no broadcast/mean), CCRL fixes, packed ternary save/load.
- Test record Dec 25: 98/98 shell, 25/25 oscillator/DQSO/diffusion/expert/CCRL-GRPO, 14/14 P1 losses.
- Known gaps: migration, omnimodal encoders, paper mechanisms direct (not sidecar), DQSO/diffusion state persistence, router anneal, gate calibration, SSM equal-attention seat, vocab slice order. Activation proof remains 0/137 papers. No connected-model proof yet.

## WSP build d359cb55

- Fixed-shell Mini WSP build complete Dec 25, exact hash `d359cb55` (SHA256 `d359cb5538ad93103853ddb5f6d5adf73bc23eb38047aaed93d1948658ddb3a3`).
- Hidden 896, 24 layers, FFN 1024, QKV 14/14, union vocab 273,648, ranks 149/77.
- Arms W1/W1fp/R each 473,604,096 + shared embedding 245,188,608. Union total 718.8M (over 700M cap); owner slice 652.8M. Vocab decision pending.
- Ternary audit: 528 matrices, 0 bad. Donor accounting 1.0, unaccounted 0.
- No training, no core bind, no proper-merge claim. CE unmeasured in the build VM (host memory balloon); measurement package transferred to local PC Dec 26, run pending.
- CE bands for the pending measurement: floor 1.95, sweet 1.4–1.5, decent ≤4.5, broken ≥8.

## Merge analysis (external review, Dec 26)

Independent review of the correspondence/converter records reached the same wall the Dec 22 diagnoses measured:

- Correspondence arms did not move pooled CE toward donor range: seat-partition baseline S 11.9489, partial-OT soft matching O 11.9474 (gain +0.0015, CI includes 0, bar >0.05), hard activation matching H 12.0661 and orthogonal Procrustes P 12.0688 damage like random R 12.0573. FP diagnostic 11.9466 — ternarization is not hiding a gain.
- Dimension obstruction: seat residual R^896 vs donor widths 3072/2048/2048/2560. Any linear map into 896 has kernel dimension ≥ d−896 (2176 Phi-4, 1152 Llama/Falcon, 1664 BitNet). Backbone energy measured isotropic, so the discarded directions are not empty. FFN width 4864 vs donor 8192/6912; layer counts 32/30 vs 24 for Phi-4/BitNet.
- Bits accounting: ternary = log2(3) ≈ 1.585 bits/weight. Seat 665M params ≈ 1.054 Gbit; a quarter ≈ 263.5 Mbit. Donor ternary sizes: Phi-4 ≈ 6.080 Gbit (quarter-seat holds 4.3%), Llama ≈ 1.959 Gbit (13.5%), Falcon ≈ 2.646 Gbit (10.0%), BitNet ≈ 3.824 Gbit (6.9%). "Each donor 100% of its knowledge" is unit coverage/accounting, not lossless weight storage.
- Literature preconditions fail here: Git Re-Basin / ZipIt (same architecture), REPAIR (aligned shape-compatible endpoints), TIES/DARE (same-base fine-tunes). Activation matching already measured and failed.
- Escape routes ranked: (f) widen seat — only exact route, breaks Mini cap; (c) native-width donor experts — preserves function, breaks cap and slot-B execution; (a) trained stitch adapters — crosses widths, still rank-limited, training before merge proof; (b) distillation — retraining, not transplant; (e) sparse seating — Dec 22 partition again, conflicts with coverage rule; (d) named merge methods — preconditions fail.

### Cheapest decisive experiment

Forward-only rank-896 residual bottleneck on Phi-4 (widest donor), same probe, no training: project residual onto Phi-4's own top-896 principal subspace per layer, lift back, score CE. Probe: 2,048 held-out sequences × 512, ≥100,000 scored tokens, paired bootstrap over sequences (1,000 resamples, 95% CI; extend set if CI half-width > 0.02).

- Pass: bottleneck CE − Phi-4 CE ≤ 0.10, CI upper bound ≤ 0.20 → width 896 is not what destroys donor function; stitch/seating approximations stay open; do not widen on dimension grounds.
- Fail: ΔCE ≥ 2.00 or bottleneck CE ≥ 8.00 → rank-896 residual cannot carry Phi-4; fixed-seat compression routes close for this donor; decision is widen vs native experts (architect's call).
- Between: no decision, no converter build.

No launch without exact-hash approval. No proper-merge claim from either outcome.

## Direction alignment signals (Dec 26)

- LWSP — "Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning" (arXiv:2612.41432, submitted Dec 24, 2026): an LLM writes a single algorithmic step into a looped transformer block (~20K weights); Maze-Hard 100% vs gradient descent 0%, generalizes to 100,000×100,000 mazes; eight more benchmarks at 100%. Authored weights + looped computation, same principle family as WSP (which writes donor knowledge into Quillan geometry rather than an algorithm step). WSP priority: Zenodo 23958070, Nov 4, 2026, before Microsoft iWSP Nov 13, 2026.
- NVIDIA Nemotron-Labs Dory 2.0 4B: layer reuse for deeper reasoning at fixed parameter count; reported AIME 2025 74.8% → 94.6%, SWE-bench Verified 47.1% → 65.5%, open weights, local inference. Intelligence per parameter over size — scale-in direction.

Both are citation candidates for the WSP paper canon-update pass. Nothing posted.
