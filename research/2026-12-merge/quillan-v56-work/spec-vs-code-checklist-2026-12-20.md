# Spec-vs-Code Checklist — Quillan Models — 2026-12-20

JD direction: work through without skipping. No launch/training/push/publish
until every pre-launch row is PROVEN or explicitly declared OFF/exempt with
JD approval of exact config hash. A label, flag, registry entry, map, or
instantiated-but-uncalled module is NOT implementation.

Status key: **PROVEN** = executed in forward/loss/optimizer + test fails if
inert. **NAME-ONLY** = code/config/registry exists, not executed or not
wired. **MISSING** = no executing code. **DECLARED-OFF** = honestly off,
claim forbidden until proven.

Coordinated with ternary prep: `union-mini-ternary-prep-note-2026-12-20.md`,
config `union-mini-ternary-config-2026-12-20.json` SHA `9c9c5e1c…`,
approval phrase **Approve Mini ternary 9c9c5e1c** (not yet approved/launched).

---

## 1. Ternary BitNet execution
- Spec: Models ternary BitNet, not floating point. Forward weights exactly
  {-γ,0,+γ} (b1.58 absmean), INT8 activations, STE training, deployed
  artifact packed trits+γ. fp32 only as STE shadow/master, never forward.
  Scale-in memory: Mini ternary ~0.13GB vs bf16 1.33GB.
- Evidence: checkpoint 100% BF16, 7,481 tensors, 665,048,805 params
  (ternary prep audit). `mini_ckpt/config.json:199 use_packed_ternary=false`;
  `mini_ckpt/quillan_v5_4_oni.py:1266 BitLinear` exists, backbone nn.Linear.
  New `bitlinear_ternary_lib.py` + `test_bitlinear_ternary_lib.py` CPU PASS
  (unique {-1,0,1}, forward==manual ternary+INT8, STE grad, export exact).
- Status: **NAME-ONLY in model; PROVEN in isolated lib test only.**
  Stage-1 design: backbone attn+MoE 357,826,560 params (53.8%) ternary,
  exempt declared embed/head 36.87%, prism 3.83%, expert factors 2.64%,
  router/bias/LN, aux OFF 2.57%. Whole-model strict-ternary claim forbidden.
- Test fails if inert: gate0 audit EVERY ternary tensor unique⊆{-1,0,1};
  hook counter INT8 activation path >0; forward vs manual ternary equality;
  trit flip-rate >0 over 100 steps (zero flips = fake training kill);
  export trits-only reconstruction exact; exempt list + counts in ledger.

## 2. Donor transplant into Quillan geometry
- Spec: Four donors (Phi-4 reasoning, Llama, Falcon, BitNet; Qwen swapped
  out) full pre-training/memory modularly combined into Quillan geometry —
  knowledge transplanted, not donor base/shape. Cold start, then core
  training, modules, WSP. Every donor module/token accounted.
- Evidence: `donors/quillan_mini_union273648_modular4donor.safetensors`
  487e3db4, union vocab 273,648, coverage 100% (core-audit-2026-12-20.md).
  Backbone essentially Phi-4 slice (align_cos 0.9991; llama .7196,
  bitnet .7263, falcon .7781). Union embed rows 200005+ synthetic init.
- Status: **PARTIAL / NAME-ONLY for "full memory".** Geometry + union
  tokenizer proven; full four-donor knowledge transfer NOT proven
  (CE ~5.84, OOD 0%). Sampled/partial ≠ full.
- Test fails if inert: per-donor module/token accounting table reconciled
  100%; donor-knowledge retention probes per donor vs teacher; ablation
  removing each donor contribution changes CE/OOD measurably; no donor
  geometry adopted (shape assertions = Quillan dims).

## 3. Core reasoning + talking accuracy OOD (done definition)
- Spec: Done = reasoning in Quillan style, talking accuracy near 100%
  even out-of-domain = generalization not memorization. Core trained
  before freeze; freeze only once reasoning/talking normal, multilingual.
  13GB dataset additive to donor knowledge, not replacement, no larger set.
- Evidence: `ood-50-2026-12-20.jsonl` 50 prompts bf6bbef7, overlap 0;
  baseline OOD 0.0% (0/46 scored), non-looping 1/50, looping 9/9
  (mini-core-sft audit). Core incomplete: moe_gate zero 48/48, LN at init,
  bias-dominated late layers (core-audit). Core drift 0.0 in bf16 SFT —
  core never moved (audit §4).
- Status: **MISSING (not done).** Test set PROVEN; capability absent.
- Test fails if inert: OOD-50 scored every final gate, improvement vs
  gate0 AND vs bf16 baseline; held-out unseen prompts only (overlap assert
  vs training/gate prompts = 0); 48tok greedy non-looping ≥2/3 primary
  both encodings; raw generations printed; core drift nonzero step1
  assertion (fp32 deltas/shadow).

## 4. All modules/features direct + activation proof
- Spec: Every paper/module/feature in JD docs + mermaid flowcharts direct
  and individually implemented in model. No packs/hooks/sidecars/registry.
- Evidence: papers-direct-integration-audit-2026-12-18.md: 21/172 (12%)
  can affect training step; 151/172 cannot. Registry hooks default OFF,
  only 12/95 invoked in forward, 117 identity telemetry.
  mermaid-vs-model-gap-2026-12-19.md: waves/WoT/multi-gate missing etc.
- Status: **NAME-ONLY majority.** Phases 5–8 pending.
- Test fails if inert: per-module activation test — enable module, forward
  output/loss changes vs disabled beyond noise; disable → test fails.
  Count reconciled: direct / hook / telemetry / stub separated, JD folder
  denominator. No module claimed from registry presence.

## 5. Council dense-pull (34, every token)
- Spec: Dense-pull all 34 council members every token, no sparse/top-k,
  no capacity skipping. C0 arbitrates, members control own swarms.
- Evidence: PersonaPullGate/UnrolledCouncilMoEBlock in
  quillan_v5_4_oni.py ~4092-4425 (mermaid gap audit: present/proven in
  forward). But moe_gate zero in checkpoint, runner override 0.05 frozen.
- Status: **PROVEN mechanism; NAME-ONLY learned gate.** Pull executes,
  gate never trained in checkpoint.
- Test fails if inert: pull rows = tokens×24 layers logged; all 34 pull
  weights >0 every token (floor assert); zeroing one expert changes output;
  moe_gate drift nonzero after training; top-k code path absent/raises.

## 6. Prism 9 buckets + Quillan assignment + consensus
- Spec: Prism decides 9 buckets, multi-membership allowed, Quillan assigns
  council members into buckets, members communicate with sub-agents in
  bucket, consensus forms, Quillan arbitrates. 2×34×34 hypergraph, no
  module solo.
- Evidence: NineVectorPrismDecomposition averages 9 projections, no bucket
  assignment/consensus (mermaid gap audit #1 MISSING). Cluster pull off,
  sizes (17,17) not 9.
- Status: **MISSING routing; NAME-ONLY prism module.**
- Test fails if inert: bucket membership tensor logged per token, 9 buckets
  populated, multi-membership occurs; assignment change changes routing/
  output; in-bucket consensus round counter >0; ablation prism-off changes
  CE/generation.

## 7. Oscillator pre-merge, full spectrum
- Spec: Oscillator pre-merge, full human-brain/Neuralink-inspired band
  spectrum (5/6 bands), integrated before merge, not post-hoc sidecar.
- Evidence: oscillator-premerge-report-2026-12-19.md,
  oscillator-arc-report-2026-12-19.md (build-copy programs measured, not
  adopted unless helped). Modules OFF in current runner.
- Status: **DECLARED-OFF / NAME-ONLY in training path.**
- Test fails if inert: oscillator state enters forward pre-merge (hook
  counter + tensor diff on/off); band energies logged per layer/token;
  phase ablation changes output; claim forbidden while OFF.

## 8. Swarm (EGGROLL-ER, 35×272M design)
- Spec: C0 + C1–C34 swarms, 272M micro-agents each design (9.52B virtual),
  evolve in chunks, report to parent, parent keep/kill, council vote major
  overhauls, repair escalation, sandboxed. Parent exclusive control.
- Evidence: CouncilExpert/Swarm rank-4 fabric, 516,216 params/expert
  executed, 527× gap vs design (mermaid gap audit). Swarm RMS 0.00067
  identical everywhere (core audit) = near-init.
- Status: **NAME-ONLY at design scale; small fabric PROVEN executed.**
  Design vs executed must be labeled honestly, never conflated.
- Test fails if inert: swarm contribution ablation changes output; per-
  council swarm state distinct (not identical RMS); evolution chunk
  report/keep-kill log exists before any evolution claim.

## 9. Governance system-level
- Spec: Enforcement at system/runtime/hardware boundary BEFORE execution.
  Post-generation allow/deny is NOT governance. Claim without runnable
  demo = unproven. Bushido/ethical veto load-bearing.
- Evidence: gate modules instantiated (quillan_gates, C2 vir, E_ICE/MARTA)
  not sequential checkpoint blocking output (mermaid gap #4 DESIGN-ONLY).
- Status: **NAME-ONLY / DESIGN-ONLY.**
- Test fails if inert: runnable demo — prohibited action blocked pre-
  execution at boundary, log shows gate decision before generation/tool
  call; bypass attempt fails; post-hoc filter alone = FAIL.

## 10. Pooled metrics (ruler correctness)
- Spec: Metrics pooled over all tokens/prompts/forwards, CE + CE pull
  every probe, re-baselined after ruler fix. Numbers verified, sign checked.
- Evidence: BUG `pulls[-24:]` single final token in every prior runner
  (grep: union_mini_core_sft_run.py:226 + 9 others); audit 2026-12-20.
  Fix `union_mini_core_sft_v2_lib.py pooled_pull_stats` rows/forwards
  logged, CPU tests PASS. Old baselines 3.3057/3.2557 retired.
- Status: **PROVEN in v2 lib; NOT YET in a launched run** (v2 stopped,
  ternary runner not forked).
- Test fails if inert: gate0 asserts pull_rows ≥1000; CE pull present at
  every 25-step probe in ledger; no `pulls[-24:]` code path (grep gate);
  baseline/floor locked from pooled gate0 only.

## 11. Caps: Mini 0.7B / Flagship 1.47B / Dragon Falcon
- Spec: Mini absolute 0.7B. Flagship 1.47B max, cannot grow or won't run
  as needed. Dragon stays Falcon3 geometry, trained to Quillan, longest
  fix, custom models first. Finish order Mini → Flagship → Dragon.
- Evidence: Mini 665,048,805 ≤0.7B PROVEN header count. Flagship header
  1,574,105,845 vs JD cap 1.47B — discrepancy 14,848,666 vs proof body
  1,559,257,179 also unreconciled. Dragon Falcon3-native unverified,
  serving blank, prompt issue.
- Status: **Mini PROVEN; Flagship CONTRADICTION; Dragon MISSING verify.**
- Test fails if inert: param count from checkpoint header asserted ≤cap
  pre-launch every model; Flagship reconciliation signed off by JD before
  Flagship training; Dragon geometry/config hash verified Falcon3.

## 12. Full system prompt
- Spec: Full system prompt at deployment, never simplified/condensed/
  user-editable. Condensing Dragon prompt hurts it.
- Evidence: prompt path bugs in quillan.cpp audit (512 zero vector,
  byte-to-token, no prefill); Dragon system prompt did not work on HF.
- Status: **MISSING proven deployment path.**
- Test fails if inert: rendered prompt token count = full prompt tokens;
  no-system/short/full matrix changes output appropriately; BPE parity
  Python vs serving; prefill/KV parity logits.

## 13. WSP after merge
- Spec: Weight-space programming AFTER merge/core complete, adjust/improve
  to beat donor repository/model-card baselines. Hand-written programs =
  thinking/architecture, donors = knowledge, training binds. Never claim
  100% hand-written including knowledge.
- Evidence: WSP anti-loop NO PASS (B1 12/15 only, ruler bugged);
  WSP v5.0 regressed/rolled back Nov 6. Programs exist build-copy.
- Status: **NAME-ONLY / NOT YET valid stage.** Pre-merge WSP claims invalid.
- Test fails if inert: WSP edit diff logged (tensors changed count/%);
  before/after CE+OOD+looping pooled; beat donor baseline table or
  declare no-pass; no adoption without gate pass.

## 14. Testing last
- Spec: Benchmarks (ARC/MMLU/etc) only when models ready/done. Testing
  doesn't matter till models actually ready. Official slices only.
- Evidence: benchmark expansion parked; OOD-50 is core gate, not benchmark
  claim. No inflated HLE-style claims.
- Status: **PROVEN as process rule** (parked). Capability untested = honest.
- Test fails if inert: no benchmark number published before done-definition
  (§3) passes; any benchmark run uses official slice + config hash logged.

## 15. Loops deliberate internal only
- Spec: Loops only deliberate architecture loops (council cognitive loops,
  plan→verify). Infinite output looping = failure.
- Evidence: looping 9/9 at 48tok baseline; detector sound (audit §6).
- Status: **MISSING capability** (output loops), detector PROVEN.
- Test fails if inert: 48tok non-looping gate §3; internal loop counters
  bounded with exit condition logged; unbounded recurrence = kill.

## 16. Process gates (every launch)
- Spec: Exact-hash JD approval per launch, approval covers only that item.
  Colab credits first, then VM. No adoption/push/publish/upload without
  exact approval. Originals untouched. Show filled forms before submit.
- Evidence: followed Dec 20 (325d4900, afb0dec2 stopped, 9c9c5e1c pending).
- Status: **PROVEN process.**
- Test fails if inert: config+lib+test hashes verified remote before step0;
  ledger records approval phrase; kill = stop, report verbatim, no silent
  LR/scope escalation.

---

## Pre-launch sequence (no skipping)
1. JD approves ternary config 9c9c5e1c (or revised hash).
2. Runner fork: BitLinearSTE backbone + pooled metrics + fp32 core/shadow
   drift + trit flip-rate. CPU tiny full-model dry verify.
3. Stage-0 gate0 ONLY: ternary audit, CE shock vs bf16, pooled baselines,
   OOD-50, looping, raw gens. Report shock verbatim.
4. CE degradation ≤1.0 nat → KD+SFT stage; >1.0 stop-report to JD.
5. Modules/prism/oscillator/swarm/governance: each activation-proven
   stage by stage, declared OFF until then. Arch-active claim forbidden.
6. Mini done (§3) → Flagship cap reconcile → Dragon Falcon. WSP after
   merge. Benchmarks last.

## Honest summary
PROVEN today: Mini param cap, union tokenizer/coverage, dense-pull
mechanism, OOD test set + looping detector, pooled-pull lib, ternary lib
isolated test, process gates.
NAME-ONLY/MISSING: ternary in model, full donor memory, core capability,
most modules, prism buckets, oscillator in path, swarm scale, governance,
Flagship cap, Dragon, full-prompt serving, WSP stage.
Nothing launched by this checklist.

## CORRECTION 2026-12-21 JD binding order supersedes prior sequence
Hand-code weights WSP programs; FP donors quantized BitNet ternary first; surgical map not extraction; merge single ternary-only Quillan cold start 100% each donor; ledger/retention/ablation proof; then core train/bind; modules direct; Mini Flagship Dragon; testing last. Slice/garnish/training incomplete merge discarded. Merge 4e8da9a3 approved.
