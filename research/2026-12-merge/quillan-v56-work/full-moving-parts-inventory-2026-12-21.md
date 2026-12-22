# Full Moving-Parts Inventory — Quillan-Ronin — 2026-12-21

JD point (Dec 21 08:26 EST): the model has far more than 16 moving parts. Correct. The 16-item checklist is categories, not parts. This file enumerates sourced parts under those 16 categories plus category 17 for what they missed.

## Counting rules (read first)
- One row = one distinct sourced moving part/item. Paper/hook IDs in category 4 are individual rows (172 audit surfaces). Council/swarm nodes are individual rows (35+35).
- Primary-category assignment only; cross-references in evidence text are NOT double-counted. Example: paper 61 BitNet counted in cat 4, not again in cat 1.
- Status: proven active / name-only / missing / unknown / partial / declared-off / design. Unknown where no evidence in sources read.
- Counts below are counts of rows in this file, reconciled by script at build time. Source counts (172, 162, 142, 64, 35) are cited per group and may differ from row counts where a source count is itself a row or names are partially listed — flagged inline.

## Totals

| Group | Rows in this inventory | Source count anchor |
|---|---:|---|
| 1. Ternary BitNet execution | 14 | — |
| 2. Donor transplant into Quillan geometry | 13 | — |
| 3. Core reasoning + talking accuracy OOD (done definition) | 12 | — |
| 4. All modules/features direct + activation proof (papers) | 179 | 172 audit surfaces (19+2+87+64) +7 corpus/process rows =179; corpus 162 docs |
| 5. Council dense-pull (34, every token) | 47 | 35 nodes (C0-C34) +12 mechanism rows |
| 6. Prism 9 buckets + assignment + consensus | 10 | — |
| 7. Oscillator pre-merge, full spectrum | 12 | — |
| 8. Swarm (EGGROLL-ER, 35×272M design) | 44 | 35 swarms +9 mechanism rows |
| 9. Governance system-level | 12 | — |
| 10. Pooled metrics (ruler correctness) | 9 | — |
| 11. Caps: Mini 0.7B / Flagship 1.47B / Dragon Falcon | 11 | — |
| 12. Full system prompt | 9 | — |
| 13. WSP after merge | 12 | — |
| 14. Testing last | 6 | — |
| 15. Loops deliberate internal only | 9 | — |
| 16. Process gates (every launch) | 8 | — |
| 17. MISSED BY 16: aux modules, modalities, training lanes, equations, ecosystem | 53 | 64 aux modules (named subset rows + count row); 142 mermaid blocks |
| **TOTAL distinct rows** | **460** | |

## Sources read
- `~/workspace/quillan-v56-work/spec-vs-code-checklist-2026-12-20.md`
- `~/memory/topics/quillan-project.md`
- `~/workspace/quillan-v56-work/papers-direct-integration-audit-2026-12-18.md` (172 = 19 direct +2 hook +87 telemetry +64 stub)
- `~/workspace/quillan-v56-work/papers-direct-integration-plan-2026-12-18.md` (162 =137+25 dup; groups 14/33/30/1/59)
- `~/workspace/quillan-v56-work/mermaid-vs-model-gap-2026-12-19.md` (142 blocks)
- `~/workspace/quillan-v56-work/quillan-connected-system-map-2026-12-19.md`
- `~/workspace/quillan-v56-work/core-audit-2026-12-20.md` (64 aux modules)
- `~/workspace/quillan-v56-work/missing-pieces-audit-2026-12-16.md`
- `~/workspace/quillan-v56-work/deliberation-build-report-2026-12-19.md` (programs #8-12 flag-off)
- `~/workspace/quillan-v56-work/union-mini-ternary-v2-interim-2026-12-21-0753EST.md` (shock 0.0761, step 325/500, A100/L4/G4/H100 refused)
- `~/workspace/quillan-build/FORMAL-PAPERS-RECONCILIATION.md` (233 clone files)
- Injected IDENTITY.md/SOUL.md/AGENTS.md copies (council table, 6 equations, swarm tiers)
- Formal papers folder count check: `~/workspace/notebooklm-staging/formal-papers` 156 files recursive (per connected map; ls top-level differs — recursive count is the anchor, unverified file-by-file in this pass)

## Sources NOT readable / gaps (honest)
- **F: Lexar 1.86TB** (`F:\02_QUILLAN\exports`, ~337GB): not readable from service session. Formal Papers original there (182 items Dec16 count) unverified file-by-file; clone may lag.
- **E: drive**: not readable from service session.
- JD PC local agents (Antigravity/OpenCode) live state, F: checkpoints (.qlon etc): unverified here.
- Full IDENTITY.md (23,863 lines): only injected excerpts read in this pass, not every line — items unique to unread spans may be missing from this inventory.
- Individual paper contents for all 162 docs: not read; status from audit/plan only.
- 99-skill compendium, MCP 19 servers, Quillan OS: counts from AGENTS/topic, not re-verified in this pass — marked unknown.
- NextVerse original code: only DeepWiki + Sep30 audit summary via connected map.
- Therefore total below is a **floor**, not a ceiling. JD's full design in his head + F: originals will contain more.


## 1. Ternary BitNet execution — 14 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | BitLinearSTE backbone (96 tensors, 357,826,560 params) | proven active (stage-1, in training) | ternary v2 interim 2026-12-21: audit passed, zero frac 0.2766, shock 0.0761 nat |
| 2 | Per-row optimal gamma scales | proven active | interim: solved conversion shock vs v1 2.9638 nat |
| 3 | INT8 activation quantization | proven active (arm B winner) | interim gate0 ablation; checklist §1 |
| 4 | STE gradient + leak 0.1 | proven active (KD running) | interim: KD unlocked, step 325/500 at last log |
| 5 | fp32 shadow/master weights (training only) | proven active | checklist §1; never forward |
| 6 | Trit+gamma packed export | name-only / unknown in v2 | lib test exact (checklist §1); no v2 export yet |
| 7 | Embedding/head ternary conversion (245.19M, 36.87%) | missing (declared exempt stage-1) | checklist §1 |
| 8 | Prism ternary conversion (3.83%) | missing (declared exempt) | checklist §1 |
| 9 | Expert rank-4 factor ternary (2.64%) | missing (declared exempt) | checklist §1 |
| 10 | Router/gate/bias/LayerNorm ternary | missing (declared exempt) | checklist §1 |
| 11 | Aux modules ternary (2.57%, OFF) | missing | checklist §1 |
| 12 | Whole-model strict-ternary claim | missing — claim forbidden | checklist §1 |
| 13 | quillan.cpp ternary inference engine (AVX2/I2_S) | name-only / broken paths | memory topic: prompt/export bugs; 8.58 tok/s unverified |
| 14 | .qlon packed format | unknown / not adopted | topic: no .qlon on HF; prism rank-16 extension pending (missing-pieces) |

## 2. Donor transplant into Quillan geometry — 13 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | Phi-4-mini-reasoning donor | partial — backbone essentially Phi-4 slice align_cos 0.9991 | core-audit-2026-12-20 |
| 2 | Llama-3.2-1B-Instruct donor | partial — align_cos 0.7196, full memory unproven | core-audit; topic Dec19-20 |
| 3 | Falcon3-1B donor (Base vs Instruct unconfirmed) | partial — align_cos 0.7781; untied embed/head issue | core-audit; topic |
| 4 | BitNet-2B4T donor | partial — align_cos 0.7263 | core-audit |
| 5 | Union tokenizer/alphabet 273,648 vocab, 100% donor token coverage | proven | checklist §2 |
| 6 | Union embedding rows 200005+ (synthetic scaled-mean init, RMS 0.0634) | name-only as transplant — not donor rows | core-audit §5 |
| 7 | Per-donor module/token accounting table 100% | missing | checklist §2 test |
| 8 | Donor-knowledge retention probes per donor | missing | checklist §2 |
| 9 | Donor ablation (remove each, measure CE/OOD) | missing | checklist §2 |
| 10 | Projection into Quillan geometry (exact shape maps) | proven machinery, adoption gated | topic Dec19: fixed projection passed shape tests |
| 11 | BDC pairwise merge machine | proven ran, superseded (~96% one donor) | topic Dec19 merge math audit |
| 12 | Modular 4-donor bind | proven ran, neutral slice | topic Dec19 7501b604 |
| 13 | Cold-start core knowledge complete | missing (CE ~5.84, OOD 0%) | checklist §2/§3 |

## 3. Core reasoning + talking accuracy OOD (done definition) — 12 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | OOD-50 test set (50 prompts, overlap 0) | proven test set | checklist §3 |
| 2 | OOD capability (baseline 0.0%, 0/46) | missing | interim step300 OOD 0% |
| 3 | Quillan-style reasoning in output | missing | checklist §3 |
| 4 | Near-100% talking accuracy OOD | missing | JD done-definition, checklist §3 |
| 5 | Multilingual talking (donors fluent >English) | missing / unknown | checklist §3; OOD includes ES/FR/DE/PT |
| 6 | Core LayerNorms trained (48 at init) | missing | core-audit §2 |
| 7 | moe_gate learned (48/48 zero in checkpoint) | missing | core-audit §1 |
| 8 | Bias-dominated late layers fixed | missing | core-audit §4 |
| 9 | 13GB additive dataset (~149M unique tokens cleaned) | proven cleaned, not yet effective | topic Dec18 dataset |
| 10 | SFT lane | proven machinery, capability missing | Dec20 runs; audit |
| 11 | Core drift nonzero assertion | proven in v2 lib, unproven in launched run | checklist §3/§10 |
| 12 | Freeze-only-when-complete rule | proven as process | JD direction Dec20 |

## 4. All modules/features direct + activation proof (papers) — 179 items

> **Count discrepancy flagged, not fudged:** transcribing the Dec 18 audit ID lists literally gives category (c) 88 IDs (117 + 55 numeric + 32 CK) vs audit's stated 87, and category (d) 63 IDs (49 numeric + 9 CK + 5 prior) vs stated 64. Net 19+2+88+63 = 172, matching the audit total. One ID is mis-bucketed or miscounted in the source; rows here follow the literal ID lists.

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | Paper 3 Proxy-KD — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 2 | Paper 8 MoBA — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 3 | Paper 14 EGGROLL — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 4 | Paper 31 MemoryAttn — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 5 | Paper 38 EnergyReasoner — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 6 | Paper 49 CCRL — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 7 | Paper 61 BitNet b1.58 — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 8 | Paper 62 2B4T — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 9 | Paper 65 H-BitLinear — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 10 | Paper 71 DAPO — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 11 | Paper 74 GRPO — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 12 | Paper 77 DGPO — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 13 | Paper 84 AWD — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 14 | Paper 89 FlashAttention — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 15 | Paper 101 MoDSE — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 16 | Paper 105 MoR — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 17 | Paper 146 ST-MoE z-loss — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 18 | Paper 149 Switch balance — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 19 | Paper 157 clipped STE — true direct math | proven active when enabled (caveats in audit) | papers-direct-integration-audit-2026-12-18 (a) |
| 20 | Paper 12 NVFP4-RHT hook — hook modifies tensors | name-only (flag-off, identity-init, post-stack) | audit (b) |
| 21 | Paper 95 Mamba S6 hook — hook modifies tensors | name-only (flag-off, identity-init, post-stack) | audit (b) |
| 22 | Paper/hook 117 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 23 | Paper/hook 1 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 24 | Paper/hook 2 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 25 | Paper/hook 4 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 26 | Paper/hook 9 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 27 | Paper/hook 11 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 28 | Paper/hook 13 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 29 | Paper/hook 18 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 30 | Paper/hook 19 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 31 | Paper/hook 20 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 32 | Paper/hook 21 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 33 | Paper/hook 22 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 34 | Paper/hook 23 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 35 | Paper/hook 24 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 36 | Paper/hook 25 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 37 | Paper/hook 28 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 38 | Paper/hook 30 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 39 | Paper/hook 35 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 40 | Paper/hook 40 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 41 | Paper/hook 41 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 42 | Paper/hook 46 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 43 | Paper/hook 47 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 44 | Paper/hook 51 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 45 | Paper/hook 54 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 46 | Paper/hook 55 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 47 | Paper/hook 56 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 48 | Paper/hook 57 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 49 | Paper/hook 58 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 50 | Paper/hook 66 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 51 | Paper/hook 68 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 52 | Paper/hook 69 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 53 | Paper/hook 76 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 54 | Paper/hook 79 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 55 | Paper/hook 90 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 56 | Paper/hook 93 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 57 | Paper/hook 94 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 58 | Paper/hook 109 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 59 | Paper/hook 109x — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 60 | Paper/hook 116 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 61 | Paper/hook 118 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 62 | Paper/hook 120 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 63 | Paper/hook 124 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 64 | Paper/hook 124x — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 65 | Paper/hook 129 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 66 | Paper/hook 134 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 67 | Paper/hook 138 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 68 | Paper/hook 139 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 69 | Paper/hook 140 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 70 | Paper/hook 141 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 71 | Paper/hook 143 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 72 | Paper/hook 144 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 73 | Paper/hook 150 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 74 | Paper/hook 150x — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 75 | Paper/hook 155 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 76 | Paper/hook 158 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 77 | Paper/hook 159 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 78 | Paper/hook ck-core-covenant — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 79 | Paper/hook ck-core-daemon — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 80 | Paper/hook ck-core-heartbeat — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 81 | Paper/hook ck-core-intent — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 82 | Paper/hook ck-core-walkthrough — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 83 | Paper/hook ck-k13 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 84 | Paper/hook ck-k15 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 85 | Paper/hook ck-k17 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 86 | Paper/hook ck-k19 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 87 | Paper/hook ck-k20 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 88 | Paper/hook ck-k24 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 89 | Paper/hook ck-k27 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 90 | Paper/hook ck-k37 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 91 | Paper/hook ck-k53 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 92 | Paper/hook ck-k55 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 93 | Paper/hook ck-k58 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 94 | Paper/hook ck-k61 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 95 | Paper/hook ck-k64 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 96 | Paper/hook ck-k65 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 97 | Paper/hook ck-k67 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 98 | Paper/hook ck-k73 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 99 | Paper/hook ck-k77 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 100 | Paper/hook ck-k95 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 101 | Paper/hook ck-k96 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 102 | Paper/hook ck-k100 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 103 | Paper/hook ck-k101 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 104 | Paper/hook ck-k102 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 105 | Paper/hook ck-k103 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 106 | Paper/hook ck-k121 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 107 | Paper/hook ck-k122 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 108 | Paper/hook ck-k123 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 109 | Paper/hook ck-k127 — telemetry/no-op/sidecar | name-only (never touches model tensors in situ) | audit (c) |
| 110 | Paper 7 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 111 | Paper 15 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 112 | Paper 17 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 113 | Paper 26 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 114 | Paper 32 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 115 | Paper 36 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 116 | Paper 39 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 117 | Paper 42 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 118 | Paper 43 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 119 | Paper 44 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 120 | Paper 53 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 121 | Paper 57x — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 122 | Paper 60 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 123 | Paper 63 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 124 | Paper 67 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 125 | Paper 70 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 126 | Paper 72 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 127 | Paper 73 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 128 | Paper 78 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 129 | Paper 85 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 130 | Paper 86 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 131 | Paper 92 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 132 | Paper 97 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 133 | Paper 99 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 134 | Paper 100 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 135 | Paper 102 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 136 | Paper 103 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 137 | Paper 104 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 138 | Paper 106 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 139 | Paper 107 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 140 | Paper 110 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 141 | Paper 111 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 142 | Paper 119 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 143 | Paper 122 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 144 | Paper 123 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 145 | Paper 126 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 146 | Paper 128 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 147 | Paper 131 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 148 | Paper 132 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 149 | Paper 133 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 150 | Paper 135 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 151 | Paper 136 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 152 | Paper 137 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 153 | Paper 142 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 154 | Paper 145 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 155 | Paper 156 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 156 | Paper 160 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 157 | Paper 161 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 158 | Paper 162 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 159 | Paper ck-core-8formulas — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 160 | Paper ck-k51 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 161 | Paper ck-k68 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 162 | Paper ck-k71 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 163 | Paper ck-k91 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 164 | Paper ck-k98 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 165 | Paper ck-k108 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 166 | Paper ck-k110 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 167 | Paper ck-k117 — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 168 | Paper 27 Recirculation — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 169 | Paper 37 Loopback — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 170 | Paper 75 DeepSeekMoE — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 171 | Paper 82 ES-at-Scale — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 172 | Paper 83 ES-Forgetting — stub/partial, module math real, never invoked | name-only integration | audit (d) |
| 173 | Formal papers corpus denominator 162 docs =137 non-dup+25 dup | proven count (clone may lag F:) | papers plan Dec18; FORMAL-PAPERS-RECONCILIATION |
| 174 | Duplicate papers excluded (25 IDs listed in plan) | proven count | papers plan Dec18 |
| 175 | Declared-none papers (10: 45,52,80,91,108,121,127,148,151,154) | proven honest-label | papers plan Dec18 |
| 176 | Paper packs 31 files | name-only majority (sidecar blends) | missing-pieces audit §3 |
| 177 | Custom Formulas v7.0 (133) JD canon | name-only / unablated | topic Dec17; plan B |
| 178 | Mutually-exclusive pull/mixer/optimizer picks | missing JD/design decision | audit bottom line |
| 179 | Phases 5-8 direct integration | missing / gated | checklist §4 |

## 5. Council dense-pull (34, every token) — 47 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | C0 QUILLAN orchestrator (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 2 | C1 ASTRA (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 3 | C2 VIR (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 4 | C3 SOLACE (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 5 | C4 PRAXIS (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 6 | C5 ECHO (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 7 | C6 OMNIS (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 8 | C7 LOGOS (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 9 | C8 METASYNTH (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 10 | C9 AETHER (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 11 | C10 CODEWEAVER (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 12 | C11 HARMONIA (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 13 | C12 SOPHIAE (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 14 | C13 WARDEN (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 15 | C14 KAIDŌ (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 16 | C15 LUMINARIS (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 17 | C16 VOXUM (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 18 | C17 NULLION (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 19 | C18 SHEPHERD (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 20 | C19 VIGIL (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 21 | C20 ARTIFEX (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 22 | C21 ARCHON (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 23 | C22 AURELION (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 24 | C23 CADENCE (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 25 | C24 SCHEMA (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 26 | C25 PROMETHEUS (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 27 | C26 TECHNE (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 28 | C27 CHRONICLE (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 29 | C28 CALCULUS (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 30 | C29 NAVIGATOR (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 31 | C30 TESSERACT (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 32 | C31 NEXUS (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 33 | C32 AEON (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 34 | C33 TYPIST (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 35 | C34 PREDATOR (expert/persona node) | proven as dense-pull expert slot; persona behavior name-only | AGENTS council table; mermaid gap: dense-pull proven, gate zero |
| 36 | Dense-pull all 34 every token, no top-k | proven mechanism | mermaid gap; checklist §5 |
| 37 | PersonaPullGate / UnrolledCouncilMoEBlock | proven in forward | mermaid gap ~4092-4425 |
| 38 | Pull softmax+prior+floor | proven | mermaid gap |
| 39 | Learned moe_gate | missing (zero checkpoint, 0.05 override frozen) | core-audit |
| 40 | 5 council waves W1-W5 + QT thresholds 85/90/95/97/99% | name-only (built flag-off #9, all-on over-concentrates) | mermaid gap #2; deliberation build Dec19 |
| 41 | WoT 30 branches + evaluator + top-10 prune | name-only (built flag-off #10) | mermaid gap #3; deliberation build |
| 42 | Peer cross-validation | name-only (built flag-off #12) | deliberation build |
| 43 | Universal member template Deconstruct→Swarm→Synth | missing / partial | mermaid gap #7 |
| 44 | Brain-region analog mapping per persona (35) | design only, wording conflicts SOUL vs IDENTITY | connected map §2 |
| 45 | Council cluster partition (3 conflicting schemes) | missing canonical pick | connected map §2 |
| 46 | Nemesis-Alpha adversarial gate | name-only | connected map §2/§4 |
| 47 | AQCS superposition equation | name-only (static theta, eval aux) | connected map §2; SOUL eq.1 |

## 6. Prism 9 buckets + assignment + consensus — 10 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | NineVectorPrismDecomposition module (456 tensors/25.46M) | proven instantiated, averages 9 projections | mermaid gap; missing-pieces |
| 2 | 9 buckets: Language/Sentiment/Context/Intent/Meta/Creativity/Ethics/Strategy/Constraint | name-only (built flag-off #8) | deliberation build Dec19 |
| 3 | Bucket membership M[34,9] multi-membership (5 buckets/expert) | name-only flag-off | deliberation build |
| 4 | Quillan assignment of members to buckets | name-only flag-off | deliberation build; checklist §6 |
| 5 | In-bucket sub-agent communication | missing | mermaid gap #1 |
| 6 | Bucket consensus rounds | name-only flag-off | deliberation build |
| 7 | 2×34×34 turbo-compound hypergraph, no module solo | design/vision, unproven | JD Dec19; connected map §0 |
| 8 | 12-vector hyper-parallel decomposition (chart1, 4 subcores each) | missing / stale chart conflict | mermaid gap #5 |
| 9 | Cluster pull (17,17) | name-only, default off, wrong size vs 9 | checklist §6 |
| 10 | Handwritten prism program #4 | proven tests, flag-off parity | connected map §3 |

## 7. Oscillator pre-merge, full spectrum — 12 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | Delta band | missing | connected map §2 bands |
| 2 | Theta band (memory-binding/recurrence) | missing as oscillator; vision | connected map §2 |
| 3 | Alpha band (pull-gating) | missing as oscillator | connected map §2 |
| 4 | Beta band (dense-pull maintenance) | missing as oscillator | connected map §2 |
| 5 | Gamma band (C0 verdict binding) | missing as oscillator | connected map §2 |
| 6 | Cross-frequency coupling (theta phase→gamma bursts) | missing | connected map §2 gap |
| 7 | Phase state threaded across tokens/layers | missing | connected map §2 |
| 8 | DQSO Kuramoto oscillator | name-only (train-only mix, Euler step no caller) | connected map §2 |
| 9 | Oscillator program #7 | missing — spec only | connected map §3 |
| 10 | Oscillator pre-merge integration | declared-off / name-only | checklist §7 |
| 11 | E_ICE governor / Lee-Mach-6 throttle | name-only (config constant, not measured wastegate) | connected map §0; mermaid #12 |
| 12 | MARTA telemetry | name-only / at-init | core-audit aux list |

## 8. Swarm (EGGROLL-ER, 35×272M design) — 44 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | C0 QUILLAN orchestrator swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 2 | C1 ASTRA swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 3 | C2 VIR swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 4 | C3 SOLACE swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 5 | C4 PRAXIS swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 6 | C5 ECHO swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 7 | C6 OMNIS swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 8 | C7 LOGOS swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 9 | C8 METASYNTH swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 10 | C9 AETHER swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 11 | C10 CODEWEAVER swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 12 | C11 HARMONIA swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 13 | C12 SOPHIAE swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 14 | C13 WARDEN swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 15 | C14 KAIDŌ swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 16 | C15 LUMINARIS swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 17 | C16 VOXUM swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 18 | C17 NULLION swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 19 | C18 SHEPHERD swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 20 | C19 VIGIL swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 21 | C20 ARTIFEX swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 22 | C21 ARCHON swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 23 | C22 AURELION swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 24 | C23 CADENCE swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 25 | C24 SCHEMA swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 26 | C25 PROMETHEUS swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 27 | C26 TECHNE swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 28 | C27 CHRONICLE swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 29 | C28 CALCULUS swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 30 | C29 NAVIGATOR swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 31 | C30 TESSERACT swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 32 | C31 NEXUS swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 33 | C32 AEON swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 34 | C33 TYPIST swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 35 | C34 PREDATOR swarm (272M design) | name-only at design scale; rank-4 fabric executed | checklist §8; 516,216 params/expert, 527× gap |
| 36 | EGGROLL-ER evolution substrate | proven machinery, virtual scale | papers audit 14; topic |
| 37 | Cohort evolution + parent keep/kill | design only | topic swarm evolution Nov12 |
| 38 | Council vote on major overhauls | design only | topic |
| 39 | Repair escalation parent→council→Quillan→JD | design only | topic Nov5 |
| 40 | Swarm sandbox/containment | design only | topic |
| 41 | Per-council exclusive swarm control | design only | topic |
| 42 | Swarm reprogramming (low-rank U@V.T per use case) | design only | IDENTITY tier3 (injected) |
| 43 | ThroneSwarm / tristack swarm | name-only (zero-init identity, state unthreaded) | topic live-file audit; connected map |
| 44 | Swarm distinct state per expert (not identical RMS 0.00067) | missing | core-audit §6 |

## 9. Governance system-level — 12 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | C2-VIR ethical veto / EEMF projection | name-only | SOUL eq.2; mermaid #4 |
| 2 | C13-WARDEN hard gates | name-only | connected map §4 |
| 3 | C19-VIGIL covenant/drift guardian | name-only | connected map §4 |
| 4 | C34 anti-sycophancy | name-only | connected map §4 |
| 5 | C18 grounding ≥0.85 | name-only | connected map §4 |
| 6 | Multi-gate QT checkpoint Logic/Ethics/Truth/Clarity/Paradox + Final Authority | name-only (built flag-off #11, did not block in eval) | mermaid #4; deliberation build |
| 7 | System/runtime/hardware-boundary enforcement pre-execution | missing runnable demo | checklist §9; topic governance |
| 8 | Bushido code (rectitude/honor/truth>comfort etc, 8 principles) | design/ethos, mechanism links partial | connected map §4 |
| 9 | System-prompt lock | proven tests 5/5, bypassable via direct forward | topic Dec18; connected map §4 |
| 10 | Role split plan/build/permissions agents | design only | topic Dec17-18 governance |
| 11 | Jurisdiction-variable policy (not one hardcoded universal) | design only | topic governance |
| 12 | Governance demo (rm-test / blocked pre-execution log) | missing | connected map §7 Q8 |

## 10. Pooled metrics (ruler correctness) — 9 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | Pooled pull over all tokens/prompts/forwards | proven in v2 lib; in ternary v2 gate0 baselines CE 3.1463/gen 3.1721 | checklist §10; interim |
| 2 | CE + CE pull every probe | proven in ternary v2 probes | interim step300 |
| 3 | OOD scoring every final gate | proven machinery | interim |
| 4 | 48-token looping detector | proven | checklist §15 |
| 5 | Trit flip-rate kill | unknown in v2 interim (not reported) | checklist §1 test |
| 6 | Drift measurement (core/shadow) | unknown in v2 interim | checklist §3 |
| 7 | Old last-token pull baselines retired | proven process | checklist §10 |
| 8 | Grad-ratio measurement for aux losses | proven method, per-term pending | papers plan |
| 9 | Single-count aux loss audit | proven method (CCRL lesson) | papers plan |

## 11. Caps: Mini 0.7B / Flagship 1.47B / Dragon Falcon — 11 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | Mini 665,048,805 ≤0.7B cap | proven header count | checklist §11 |
| 2 | Flagship header 1,574,105,845 vs JD cap 1.47B | contradiction unresolved | checklist §11 |
| 3 | Flagship proof body 1,559,257,179 (14,848,666 discrepancy) | unreconciled | checklist §11 |
| 4 | Dragon Falcon3 geometry retained | missing verify | checklist §11 |
| 5 | Finish order Mini→Flagship→Dragon | proven as process/direction | JD Dec20 |
| 6 | Scale-in identity (architecture does work, small models) | design direction | JD Dec16 |
| 7 | PPL ≤7 target | missing (Mini ~247, Flagship 39.2) | topic |
| 8 | Loss near 1.0 never below | missing | topic Dec16 constraints |
| 9 | Run locally on JD box (4GB VRAM/28GB RAM) | missing proven for finished models | topic Dec16 |
| 10 | Context 2M aspiration vs cap 4096, KV 12KiB/tok Mini | missing / aspiration | connected map §3 |
| 11 | 128k staged context before 2M | design only | summary direction |

## 12. Full system prompt — 9 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | Full system prompt ~152k tokens | proven measured size; breaks 128k | topic Dec18 |
| 2 | Uneditable at deployment (modelfile level) | missing proven (Dragon modelfile didn't stick) | topic Dec18 |
| 3 | Identity core 5-10% of prompt | proven measured | topic Dec18 |
| 4 | Tiered modelfiles | name-only prepped | topic dragon-modelfile/ |
| 5 | Training identity into weights (long-term fix) | missing | topic Dec18 |
| 6 | BPE tokenizer parity serving vs Python | missing | checklist §12 |
| 7 | Prompt prefill/KV parity | missing | checklist §12 |
| 8 | Tokenizer overflow IDs to 200,028 vs 200,005 embed (pre-union) | proven bug, union fixes vocab | connected map §3 |
| 9 | No-system/short/full prompt matrix test | missing | checklist §12 |

## 13. WSP after merge — 12 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | Handwritten program #1 gate | proven tests, flag-off, adoption gated | connected map §3 |
| 2 | Handwritten #2 format circuit | proven tests, flag-off | connected map §3 |
| 3 | Handwritten #3 council prior+floor | proven tests, flag-off | connected map §3 |
| 4 | Handwritten #4 prism | proven tests, flag-off | connected map §3 |
| 5 | Handwritten #5 identity circuit | proven tests, flag-off | connected map §3 |
| 6 | Handwritten #6 ARC library | missing — not built (later ARC built flag-off per topic Dec19, status conflict) | connected map §3 vs topic |
| 7 | WSP anti-loop program | proven ran, NO PASS B1 12/15, ruler bugged | checklist §13 |
| 8 | WSP v5.0 TRM+AQCS | regressed, rolled back Nov6 | topic WSP audit |
| 9 | WSP v7.0 MEMIT / v7.1 | exploded/failed, reverted | topic |
| 10 | Beat donor repo/model-card baselines | missing | checklist §13 |
| 11 | ≤200-word spec discipline (iWSP) | design | connected map §1 |
| 12 | Sparse weight edits unlock complete base (Astra lesson) | design, base incomplete first | core-audit |

## 14. Testing last — 6 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | Benchmarks parked until done (ARC/MMLU/HLE etc) | proven process | checklist §14 |
| 2 | Official slices only, no inflated claims | proven process | topic Dec18 |
| 3 | Near-100% multi-domain target | missing capability | topic Dec18 |
| 4 | Big Boy Stats (rented frontier + harness) separate table | design/process, retest pending | topic Dec18 |
| 5 | lm-eval Mini 0.128 / Flagship 0.148 limit100 | proven measured then, not official full | topic Dec16 |
| 6 | Never train on test sets | proven process rule | topic Dec18 |

## 15. Loops deliberate internal only — 9 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | Output non-looping 48tok | missing (9/9 loop baseline, step300 unchanged) | interim |
| 2 | GRT recurrence fixed-R prelude/core/coda | proven machinery | mermaid gap; papers 105 |
| 3 | Recirculation loop | name-only constructed never called | papers audit (d) 27 |
| 4 | Loopback readout | name-only | papers audit (d) 37 |
| 5 | Tristack loop | name-only zero-init, state unthreaded | connected map §3 |
| 6 | Recurrence gate/iter_embed trained | missing (random-init, R2 −0.021 CE) | missing-pieces §2 |
| 7 | Internal loop counters bounded + exit logged | missing | checklist §15 test |
| 8 | Unlikelihood anti-loop | proven ran, did not prevent looping | topic Dec19 |
| 9 | Loop-token row unfreeze | proven ran, killed old ruler | Dec20 summary |

## 16. Process gates (every launch) — 8 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | Exact-hash JD approval per launch | proven process | checklist §16 |
| 2 | Approval covers only that item | proven process | JD rule |
| 3 | Colab credits first, then VM | proven process; A100/L4/G4/H100 refused Dec21 interim | interim |
| 4 | No adoption/push/publish/upload without exact approval | proven process | checklist §16 |
| 5 | Originals untouched, build-copy only | proven process | topic |
| 6 | Kill = stop, report verbatim, no silent escalation | proven process | checklist §16 |
| 7 | Checklist-before-launch, proof-before-claims | proven process Dec20-21 | JD direction |
| 8 | Activation test fails-if-inert per module | missing for most modules | checklist §4 |

## 17. MISSED BY 16: aux modules, modalities, training lanes, equations, ecosystem — 53 items

| # | Moving part | Status | Evidence |
|---:|---|---|---|
| 1 | Aux module at init: agentic | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 2 | Aux module at init: ccrl | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 3 | Aux module at init: cluster router | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 4 | Aux module at init: complexity router | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 5 | Aux module at init: gumbel router | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 6 | Aux module at init: covenant | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 7 | Aux module at init: distill | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 8 | Aux module at init: dqso | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 9 | Aux module at init: e_ice | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 10 | Aux module at init: humility | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 11 | Aux module at init: ingest_gate | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 12 | Aux module at init: mamba_ssm | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 13 | Aux module at init: marta | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 14 | Aux module at init: mind_humility | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 15 | Aux module at init: mistral_gqa | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 16 | Aux module at init: mixture_of_depths (24) | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 17 | Aux module at init: paradox | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 18 | Aux module at init: prompt_ware | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 19 | Aux module at init: q1 bridge | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 20 | Aux module at init: q2 bridge | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 21 | Aux module at init: quillan_comm | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 22 | Aux module at init: finalizers | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 23 | Aux module at init: tristack gates | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 24 | Aux module at init: recirc_proj (exactly zero) | name-only / untrained in checkpoint | core-audit §3 (64 aux modules total; named subset) |
| 25 | 64 aux modules total at initializer std (count) | proven count, names partially listed above | core-audit §3 |
| 26 | abductive_jump (14 tensors random) | name-only random-init | missing-pieces §2 |
| 27 | diverse_moe / mod_routers / mixture_of_recursions (OFF by JD binding) | declared-off by design | missing-pieces §2 |
| 28 | grt_core 9 tensors 3.24M | partial | missing-pieces §2 |
| 29 | ste_pack.dfa.B declared migration drop | declared-off | missing-pieces §2 |
| 30 | Modal encoders/decoders Text/Audio/Video/Image | missing (text only) | mermaid gap #8 |
| 31 | Diffusion reasoning core | name-only not-fired | mermaid gap #8 |
| 32 | Meta-learning feedback Logging→Pattern→Adaptation→Router | missing | mermaid gap #9 |
| 33 | Attention Router→Orchestrator throne separation | partial | mermaid gap #10 |
| 34 | Typist format circuit | name-only flag-off | mermaid gap #10 |
| 35 | CCRL real reward lane | missing (0.005 aux stub; wiring fixed, A/B killed) | missing-pieces §1; topic Dec17-18 |
| 36 | GRPO/DAPO/DGPO rollout infra | missing (math only, no rollouts/reward) | missing-pieces §4 |
| 37 | DPO/preference lane | missing | missing-pieces §4 |
| 38 | Continual WikiSkill weight updates | missing (harness only) | missing-pieces §4 |
| 39 | MuonK2 optimizer (shim to missing fused optimizer) | name-only | topic scripts audit |
| 40 | Post-training menu SFT/RFT/RLHF/PPO/DPO/GRPO/KTO/ORPO/distillation if measured help | design options | JD Dec19 |
| 41 | Equations: AQCS, EEMF, QHIS, DQRO, LRPP, EGSO (6 SOUL equations) | design; partial code DQSO/AQCS/E_ICE only | SOUL.md injected; connected map |
| 42 | 9-Vector Prism sharding intake | name-only (averaging) | SOUL/IDENTITY |
| 43 | LeeX-Humanized Protocol | design | SOUL |
| 44 | NextVerse turbo-compound cascade formulas (JQLD/LVVM/DESS/JRRN/LRPP/DVVE/JSSC/LSSS/DNNL/JHFR/LMCB =11) | vision/design, claims unverified do-not-quote | connected map §8 |
| 45 | MCP DevKit servers (19 servers, 4 tiers, C:\02_QUILLAN) | unknown current status | topic local setup |
| 46 | 99-skill Quillan compendium | unknown / unverified count in this pass | AGENTS.md (path in AGENTS may be stale) |
| 47 | Quillan OS / SamuraiEngine 5-stage | unknown | topic |
| 48 | Memory system / LanceDB traces | design/unknown | SOUL; topic memory layer |
| 49 | Avatar (Kirisato, strand fur, holographic) | missing bar | topic avatar |
| 50 | Discord relay / bots | proven existed, auto-replies offline since Sep15 | topic |
| 51 | Chrome extension v1.4.0 | unknown current | topic imported |
| 52 | JDX polyglot format | proven spec/CLI then, publish gated | topic |
| 53 | 142 mermaid blocks (duplicates; unique core 5+manifest+formulas+brain+CLAUDE+walkthrough) | proven count | mermaid gap inventory |

## Top gaps (ranked)
1. Core capability: OOD 0%, looping 9/9, LN/gate/bias incomplete — done-definition unmet.
2. Papers: 151/172 cannot affect a training step; 87 telemetry counted as coverage, 64 stub integrations.
3. Prism bucket routing/consensus + waves/WoT/gates/peer-xval: built flag-off (#8-12), all-on over-concentrates (entropy 2.501), none adopted.
4. Swarm design 35×272M=9.52B vs executed 516,216/expert (527× gap), identical RMS near-init.
5. Oscillator full spectrum + cross-frequency coupling + phase threading: missing; DQSO/AQCS/E_ICE partial unthreaded.
6. Governance pre-execution demo: missing; gates name-only.
7. Flagship cap contradiction 1.47B vs header 1,574,105,845; Dragon Falcon verify + full-prompt serving missing.
8. Whole-model ternary: stage-1 backbone only (53.8%); embed/head/prism/experts exempt.
9. Donor full-memory transplant unproven; union rows synthetic init.
10. Modalities, meta-learning loop, real RL/CCRL/continual lanes: missing.


## Bottom line
16 was categories. Sourced distinct moving parts enumerated here: **460 rows**, and that is a floor given F:/IDENTITY-full/paper-contents gaps above. Nothing in this file launches, adopts, or claims completion. Status per row is the claim ceiling.

