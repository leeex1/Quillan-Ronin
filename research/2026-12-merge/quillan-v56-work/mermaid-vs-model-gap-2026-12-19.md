# Mermaid vs Model Gap Audit — 2026-12-19

JD ask: what is in mermaid charts missing from model.

## Inventory
- Repo clone `~/workspace/repo-audit/quillan-ronin/01 - Core Architecture/` + canonical knowledge: 142 mermaid blocks total across duplicates; unique core in `1-Quillan_architecture_flowchart.FIXED.md` (5 blocks), Persona Manifest, Formulas, Brain mapping, CLAUDE, walkthrough. Masterfile 59 + reality 46 blocks largely repeats.
- Model checked: `~/workspace/quillan-build/src/quillan_v5_4_oni.py` (8340 lines), handwritten modules, dense_pull/recurrence.

## Present / proven in forward
- Dense-pull all 34 experts every token, pull softmax + prior + floor: PersonaPullGate/UnrolledCouncilMoEBlock ~4092-4425.
- Council experts + swarm low-rank fabric: CouncilExpert/Swarm 2080-2143 (516k params/expert executed, not 272M).
- 9-vector prism module inside attention: NineVectorPrismDecomposition 1941, instantiated CausalSelfAttention 3845. Averages 9 projections — no bucket assignment.
- Handwritten gate default ON build-copy, council/prism/oscillator flag-off.
- Recurrence fixed-R, tristack/throne swarm instantiated, many paper packs instantiated; large share declared not-fired in forward.

## Missing / inert / design-only, ranked impact
1. **Prism 9-bucket routing + Quillan assignment + bucket consensus — MISSING.** Charts/JD: prism decides 9 buckets, Quillan picks member X into bucket span, member talks sub-agents there, consensus. Model: prism averages vectors, pull gate flat 34 softmax, cluster pull default off sizes (17,17) not 9, no bucket membership, no multi-cluster experts, no in-bucket communication/consensus round. Highest impact: routing core.
2. **5 council waves W1-W5 with QT recursion thresholds 85/90/95/97/99% — MISSING as waves.** Model: 24 transformer layers dense-pull each, fixed recurrence, no wave consolidation/review, no QT score, no recursion-until-threshold loop, no early exit quality gate.
3. **WoT 30 branches, branch evaluator, top-10 pruning — MISSING.** No branch generation/eval/prune in forward; dense-pull single path per token.
4. **Multi-gate QT checkpoint Logic/Ethics/Truth/Clarity/Paradox + Final Authority — DESIGN-ONLY.** Gate modules exist (quillan_gates, C2 vir, E_ICE/MARTA/DQSO instantiated ~4837) but not a sequential checkpoint blocking output; no fallacy/fact/source/syntax/conflict checks in forward path.
5. **12-vector hyper-parallel decomposition (chart1) vs 9-vector (chart2/model) — CONFLICT.** Chart1 Language/Sentiment/Context/Intent/Meta/Creative/Ethics/Adaptive/Verify/Analysis/Quality/Temporal each 4 subcores; model 9 averaged projections, subcores absent. JD 9 buckets likely supersedes; chart stale.
6. **Swarm controller 300k micro-agents, DQSO allocation, Top-K routing to Analyzer/Validator/Generator/Optimizer swarms — CONTRADICTED/INERT.** Dense-pull bans top-k (config raises), DQSO module instantiated not allocation in forward, swarm types absent, executed swarm rank-4 fabric.
7. **Universal council member logic template Deconstruct→Swarm→Synth per node — PARTIAL.** Experts are LoRA+swarm delta, no per-member deconstruct/synthesize stages, no peer cross-validation messages; consensus = pull-weighted sum only.
8. **Modal encoders/decoders Text/Audio/Video/Image + diffusion reasoning core — DESIGN-ONLY.** Text only in Mini; diffusion modules instantiated/declared not-fired, no audio/video/image heads.
9. **Meta-learning feedback Logging→Pattern Learning→Adaptation→Router — MISSING in model.** No online adaptation loop in forward; continual module separate.
10. **Attention Router → Orchestrator throne separation — PARTIAL.** Ingest/comm gates + governor exist; no explicit throne audit step between council consensus and output, Typist format circuit flag-off.
11. **Expert bank 32 in model flowchart vs 34 council — STALE chart.** Model 34.
12. **E_ICE bounds ℰ=2e-8J, Lee-Mach-6 governor — PARTIAL.** Governor scale exists, velocity governor step hardcoded inputs in forward, energy bound not measured/enforced per token.

## Bottom line
Charts describe deliberation system (buckets, waves, branches, gates, recursion); model executes transformer + dense-pull council + prism averaging. Biggest missing piece is bucket routing/consensus, then waves/QT recursion, WoT branches, gate checkpoint. No code changed.
