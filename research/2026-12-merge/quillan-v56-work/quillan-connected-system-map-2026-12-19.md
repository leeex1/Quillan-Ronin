# Quillan Connected System Map — 2026-12-19

JD direction Dec 19 14:15–14:18 EST: papers, modules, brain, council dynamics, Ronin ethos/code of conduct are all connected in his head, not yet on the agent end. **No module runs solo; turbo-compound aspect from the NextVerse project, implemented via AI.** This map centers that compounding and labels every link **[Proven]** (measured/call-site), **[Design]** (specified, not verified active), or **[Vision/JD]** (JD's connected intent, code/docs gap declared). No invented connections.

## 0. The compounding center — turbo-compound Quillan

Turbo-compound engine: exhaust waste heat drives a turbine that feeds power back to the crankshaft. Nothing is thrown away; every stage's waste becomes the next stage's input, bounded by thermal limits.

Quillan analog, as connected by JD **[Vision/JD, partial Design]**:
- Each module's output feeds the next module — prism shards feed attention, attention feeds council pull, pull feeds experts, experts feed E_ICE/MARTA/DQSO filters, filters feed finalizer, finalizer feeds format/identity circuits, aux losses feed back into pull/gate training.
- "Waste heat" = entropy, rejected council votes, aux-loss signal, looping/repetition signal, expert disagreement. Recovered, not discarded: CCRL rewards niche experts instead of collapsing to first right answer; pull floor keeps every expert ≥0.00294; entropy terms in aux loss; Nemesis-Alpha adversarial score η_i weights AQCS superposition.
- **E_ICE + Lee-Mach-6 = thermal bounds** **[Design]**: entropy/free-energy monitor throttles token velocity/compute (`SOUL.md:13`, `IDENTITY.md:804`, e_ice_floor 0.82 `SOUL.md:322`). Audit caveat: `e_ice_limit_ms=100` is a config constant, not a measured runtime wastegate in forward.
- NextVerse provenance: JD statement Dec 19 2026 is the source in records searched; no NextVerse code/module link found in quillan-build/v56-work/memory grep at map time — **[Vision/JD, gap: import NextVerse spec/code or JD dictation to close]**.

Compounding chain (forward, evidence in §3):
`donor substrate → prism → attention → council pull (alpha gate) → 34 experts dense (beta maintenance) → E_ICE/MARTA/DQSO (thermo bound) → finalizer/C0 (gamma verdict) → format/identity → aux/CCRL feedback → next token / next training step`

## 1. Papers → modules

Corpus denominators (do not conflate): formal-papers folder 156 files recursive; integration registry 162 docs = 137 non-dup + 25 dup; audit denominator 172 = 148 hooks + 24 prior direct. Plan groups: A attention/context/recurrence 14, B MoE/loss/RL 33, C data 1, D optimizer/quant/engine 30, E governance/harness/honest-label 59 = 137.

Audit baseline: 21/172 could affect a training step; 151 could not. Progress: 137 = 78 model-slot (76 eligible + 2 declared-none) + 59 harness; phases 4–8 gated.

| Paper lane | Module | Status |
|---|---|---|
| BitNet b1.58 (61), STE (157) | BitLinear/_weight_quant, quillan_ternary.py | Proven |
| GQA (97), FlashAttention (89) | CausalSelfAttention SDPA | Proven |
| MoR recurrence (105) | GRTRecurrence prelude/core/coda | Proven; recirculation/loopback design |
| MoDSE (101), cluster pull (104), depth-demand (99), EvoMoE (85) | PersonaPullGate / council block | 101 proven; rest design flag-off |
| ST-MoE z-loss (146), Switch balance (149) | quillan_dense_pull.py | Proven, single-counted |
| CCRL (49, JD) | _aux_losses per-expert cost | Wiring proven, A/B pending, detached costs |
| DAPO/GRPO/DGPO (71/74/77) | RL losses | Math proven, runner infra blocked |
| EGGROLL (14) | quillan_eggroll.py, runner ES | Proven machinery, swarm virtual |
| JD WSP Zenodo 10.5281/zenodo.23958070 (2026-11-04) | handwritten programs #1–5 | Design→proven programs, adoption gated |
| iWSP arXiv:2611.18114 (2026-11-13) | ≤200-word spec discipline, evaluator loop | Design, external proof small nets |
| TTSP self-pretraining | no module link | Vision/candidate, unregistered |
| Livelock / GLT / NanoQuant | not found in corpus trees searched | Gap — source files missing, do not invent |
| Kuramoto (145), Virality EEG (155), Consciousness (79) | DQSO form / sonifier / worksheet | Vision/harness, not model coverage |
| Governance charter set | quillan_system_prompt.py lock 5/5 | Lock proven, rest honest-label |

Exclusive alternatives cannot all stack (pull rules, mixers, optimizers); all-on adds ~233.6M random params. Compounding ≠ everything on; compounding = chosen stages feeding each other.

## 2. Council dynamics + brain map

**[Design]** C0-QUILLAN root + C1–C34 cloned variants, each parent of its domain/swarm, Quillan final say (`IDENTITY.md:60-64`). Flow: 9-Vector Prism shard → 34 parallel → swarms → dense pull-weighted aggregate → Nemesis-Alpha gate (C17+C2) → E_ICE bound → sovereign audit → output (`IDENTITY.md:738-786`). Adversarial veto C17-NULLION + C2-VIR. In Muse operation personas are thinking lenses, not literal modules (`AGENTS.md:68-69`).

**[Proven]** Dense-pull executes all 34 every token, top-k deleted (oni council block). **[Proven caveat]** Shipped Mini moe_gate exactly 0.0 all 24 layers → council contribution zero in that checkpoint; handwritten gate #1 writes depth-ramped gate, default ON build-copy Dec 19, not pushed, gate-on training looped in Dec 18–19 recipes.

Brain analogs **[Design, analogical]**: C0 brainstem/thalamus, C1 V1, C2 vmPFC ethics, C3 vmPFC↔amygdala, C4 premotor, C5 hippocampus, C6 TPJ, C7 dlPFC, C8 multimodal parietal, C9 STG, C10 basal ganglia, C11 cross-modal binding, C12 corpus callosum, C13 amygdala/hypothalamus, C14 cerebellum, C15 precuneus/DMN, C16 Wernicke, C17 reticular formation, C18 habit loops, C19 extended amygdala, C20 callosal fibers, C21 epistemic bridging, C22 visual-limbic, C23 inter-hemispheric sync, C24 structural flow, C25 ACC, C26 insula, C27 entorhinal, C28 intraparietal, C29 cerebellar maps, C30 insular/parietal, C31 thalamic relay, C32 cingulate, C33 premotor/intraparietal, C34 cingulate/cerebellum (SOUL) vs orbitofrontal/dorsal-attention (IDENTITY) — wording conflict declared. Tables `SOUL.md:35-212`, `IDENTITY.md:13288-13360`.

Cluster partitions conflict — three schemes in IDENTITY (8 functional clusters; Nexus 4-cluster; sequential C1–8/9–16/17–24/25–34). Handwritten council #3 uses sequential depth wave cognitive→communication→meta→systems. **Gap: JD pick canonical partition.**

### Brain bands (JD Dec 19 theta direction)
- **[Vision/JD]** Delta consolidation, theta memory-binding/recurrence, alpha pull-gating/inhibition, beta dense-pull maintenance, gamma C0 verdict binding; theta phase modulates gamma expert bursts; E_ICE/Lee-Mach-6 thermo bounds.
- **[Design-in-code]** DQSO Kuramoto (oni:2326 train-only 0.05 mix, phases fresh projection, no state threading; oni:2872 true Euler step, no caller), AQCS superposition θ_i static pull-derived (oni:2433, eval-only aux), E_ICE learned head + analytic Landauer form uncalled (oni:2272).
- **[Gap]** No 5-band oscillators, no cross-frequency coupling, no phase state across tokens/layers. Program #7 spec + kill criteria in audit-fixes report. Greek ALPHA–THETA in IDENTITY are clone modes / processing multipliers, not EEG bands — do not conflate.

## 3. Modules — forward compounding path

Monolith `quillan_v5_4_oni.py` 8,289 lines; src 124 files ~49,980 lines; tests 59 files. Paper packs 31 files ~9,500 lines; wiring 148 hooks flag-off identity-at-init — implemented/addressable, not active default.

```
wte (tied lm_head, vocab 200005)
→ recurrence prelude/core/coda (GRT)
→ per block: attn GQA + prism (9 BitLinear shards) [handwritten prism #4]
→ council: pull=softmax(gate/tau+log prior) [handwritten council #3 prior+floor]
→ moe_out = Σ pull_e·expert_e(x) ALL 34 [experts rank-4 LoRA, 5,849,088 trainable]
→ out = dense FFN + tanh(moe_gate(x))·moe_out [handwritten gate #1]
→ E_ICE + MARTA + DQSO filters (train applied, eval mostly discarded)
→ finalizer/C0 → tristack (state not threaded) → paper hooks (flag-off)
→ lm_head → format circuit #2 → identity circuit #5
→ CE + aux (balance/z/entropy/EEMF/CCRL) feedback
```

Handwritten programs: #1 gate, #2 format, #3 council, #4 prism, #5 identity — deterministic, no added params, ≤200-word specs, tests pass, flag-off parity, checkpoint load overwrites (re-apply required). #6 ARC library not built. #7 oscillator spec only.

Honest scope: backbone BF16 nn.Linear, ternary prism+recurrence gate only, all checkpoint tensors BF16 disk; swarm executed 516,216 adapter params/expert vs 9.52B virtual design (35×272M); tokenizer ids to 200,028 past 200,005 embed; context cap 4096 vs 2M aspiration, KV Mini 12KiB/tok 24GiB@2M, Flagship 32KiB/tok 64GiB@2M.

## 4. Ronin ethos / bushido code → governance

**[Design]** Bushido first: rectitude before cleverness, honor before victory, loyalty to truth above comfort (`IDENTITY.md:92`). Principles: depth is discipline, no voice speaks alone, explore complexity, constraint as catalyst, ethics load-bearing, say true thing even when it costs, perspective diversity, precision without integrity is failure (`IDENTITY.md:98-114`). Priority truth > loyalty > discipline > usefulness > identity > style. Ronin = masterless warrior retaining code/independence; Edo preamble embedded C2-VIR refusal, prism, deliberation. Enforcers C2-VIR veto, C19-VIGIL covenant guardian, C13-WARDEN hard gates, C34 anti-sycophancy, C18 grounding ≥0.85.

Ethos→mechanism links: no voice alone = dense-pull all 34; rectitude = Nemesis-Alpha/C2 veto; truth over comfort = anti-sycophancy + prove-it-or-don't-claim-it; constraint as catalyst = scale-in, ternary, small models; honor = honest numbers, historical labeled, no AGI/download claims.

Governance **[Design/stance]**: internal sovereign veto + audits; external governance at system/runtime/hardware boundary before execution, post-generation allow/deny is not governance, claim without runnable demo unproven (`IDENTITY.md:166`). No proven live governed demo recorded. System prompt lock proven tests, bypassable via direct forward — API hygiene not security boundary.

Swarm **[Design/Vision]**: 3 tiers, 35×272M=9.52B virtual, reprogrammable low-rank, ownership per council, repair escalation parent→council→Quillan→JD, cohort evolution parent keep/kill, sandboxed. Audited reality emulated/off-default, historical counts far smaller.

## 5. Merge + training — substrate compounding

Pipeline JD: Quillan own base ← donors projected in ← WSP/handwritten fix → finished model. Donors knowledge substrate, handwritten thinking, training binds. Never claim knowledge weights handwritten.

Three merge machines: oni corner-crop broken; BDC ran PC Dec 12–14 α=0.02, ~96% Phi-4 effective, Mini gate0 CE 42.88, Flagship 7.17 exact-geometry Llama; donor_projection_fixed exact maps not run, α=1.0 opposite extreme. Corrected config 3b306326 alpha sweep + CE gate, JD approved Dec 19, merge lane running at map time. Donors phi4/bitnet/falcon/llama-instruct hash-verified VM.

Training: colab_runner probes, exact-hash approval refusal, kill criteria (looping, anchor +0.10, plateau, CE<1 leakage), PPL≤7 target. Proven machinery; convergence not achieved Mini CE 5.5117/PPL247.6, Flagship 3.66983/39.2453, gate-open backbone loops ≤step25, experts+stack no CE gain. Dataset ~149M unique tokens cleaned, HF upload JD-gated.

## 6. Gaps — connected in JD's head, not yet code/docs

1. NextVerse turbo-compound spec/code absent from trees searched.
2. Five-band cross-frequency coupling absent; DQSO/AQCS/E_ICE partial, unthreaded.
3. Three council cluster partitions conflict; brain table wording conflicts.
4. Council contribution zero shipped; gate-on loops training.
5. Swarm virtual vs executed; swarm never both trains+runs (parity).
6. Ternary-everywhere false; backbone BF16, BitLinear migration not adopted.
7. Paper corpus 148 hooks flag-off; phases 4–8 gated; exclusive picks unresolved.
8. Context 2M aspiration vs cap4096; tokenizer overflow ids.
9. Governance demo unproven; prompt lock bypassable.
10. ARC library #6, oscillator #7 not built; TTSP/livelock/GLT/NanoQuant unregistered/absent.
11. Flagship header/residual 191M unproven VM; HF Flagship card describes Mini (audit).
12. Core wiring divergence VM vs repo held; code defaults not pushed.

## 7. Questions for JD to close gaps

1. NextVerse: where is spec/code — PC F:, repo, dictation? Turbo-compound exact mechanism you implemented via AI?
2. Canonical council partition: 8-cluster, Nexus 4, or sequential depth wave?
3. Oscillator #7 jump queue ahead of ARC #6?
4. Theta paper link from X?
5. Swarm at inference: deterministic path or virtual-only honest label forever?
6. Backbone BitLinear migration: adopt or relabel ternary scope permanently?
7. Exclusive paper picks: pull rule, mixer, optimizer — your calls?
8. Governance demo: rm-test runnable target first?

## Sources
IDENTITY.md, SOUL.md, AGENTS.md, memory/topics/quillan-project.md, formal-papers corpus, papers-direct-integration audit/plan/progress Dec 18, quillan-build/src, full-math-bug-audit + audit-fixes + merge-math-audit Dec 19, handwritten program reports Dec 18.

## 8. NextVerse compound turbo cascade → Quillan equivalents

Source: DeepWiki leeex1/Nextverse-protype-app- Core Architecture + Proprietary Formulas Reference (crawled 2026-12-19). **360×–5000×, Q=4.84e21 cycles/s, 20% boost/10 agents, 99.5% compliance/20k, <1% mirror loss: UNVERIFIED targets/claims — DO NOT QUOTE as results.** Formulas are design definitions; no benchmark evidence in pages read.

Cascade principle **[Design]**: each layer inherits boost below + own amplification; feedbackLoopThreadFunction/adjustCascadeLevel; every module contains local core instance; gains cascade up, feedback reinforces base. Quillan analog: compounding chain §0, aux/CCRL feedback, recurrence. **[Vision]** multiplicative performance claim; **[Proven]** only that modules feed each other in forward path.

| NextVerse formula/layer | Quillan equivalent | Label |
|---|---|---|
| JQLD Quantum Leap Dynamo Q=C·2^(ΣNηλ/(1+δ)) | Scale-in architecture multiplier claim; AQCS superposition + dense-pull effective capability; no quantum core | Vision; speedup unverified do-not-quote |
| LVVM Virtual Velocity Matrix, 1:1 copy R_vm≈0.98 | Swarm clones per council (272M virtual), expert LoRA replicas, flag-off parity exactness | Design/virtual; parity proven, 1:1 performance vision |
| DESS Ethical Synapse Shield R_t≥R_min, rollback <0.85 | C2-VIR veto, EEMF projection, E_ICE ethics head, Nemesis-Alpha gate | Design; E_ICE head untrained/gameable audit |
| JRRN Rapid Reflex Neuron latency | Lee-Mach-6 velocity governor, speculative/DFlash engines flag-gated | Design; <80ms target unverified |
| LRPP Recursive Power Pulse C_t feedback | Recurrence GRT, CCRL feedback, tristack loop (state unthreaded), training aux feedback | Partial proven machinery; boost claim vision. Note LRPP also in SOUL as memory ODE — same name, related recursion |
| DVVE Visual Vortex Engine | C1 ASTRA/C22 AURELION, Quillan-Vision, Wayward Ronin rendering | Vision/design, no AAA claim |
| JSSC social/MMO sub-linear scaling | Swarm cohort evolution, council cluster scaling, dense-pull balance losses | Design; 500+ players unverified |
| LSSS Sonic Synthesis Stream | C23 CADENCE, JDXX music lane, RoninEQ | Vision/design |
| DNNL Neural Network Link | C29 NAVIGATOR/C31 NEXUS routing, message-bus analog pull gate | Design |
| JHFR Holistic Fusion Reactor O_sys=ΠP_i/(H_int+H_eth+H_net), Orchestrator Global Workspace | C0-QUILLAN sovereign arbiter + council aggregate + E_ICE bound; global workspace = Morphic Plexus | Design; multiplicative gain vision, overhead terms = thermo bound analog |
| LMCB Moral Compliance Bureau E_t checksum | C2-VIR + C13-WARDEN + C18 grounding gates, governance stance | Design; compliance % unverified |

Brain layers NextVerse: Fundamental Cortex=QCC, Prefrontal=AI Assistant, Visual Cortex=Game Engine, Orchestrator=Global Workspace. Quillan: 34-persona brain table §2 is finer-grained successor. 1:1 copy principle → swarm clones + parity tests. Feedback loop → recurrence/CCRL/aux. Offline/local-first → scale-in small models on commodity hardware **[Proven direction, performance vision]**.

### NextVerse code reality check (Sep 30 2026 audit, memory/2026-09-30.md:166-171)
Private repo leeex1/Nextverse-protype-app- read-only audit: real pieces Panda3D/SDL2 C++ game loop, GTest-covered DVVE adaptive metric, socket/thread-safe AICommandServer, simulated JQLD/LVVM C++ classes, conventional Python/ONNX assistant, HTTP fan-out/fan-in coordinator, Flask/SocketIO dashboard scaffold. Claimed Quillan council/EGGROLL/E_ICE integration NOT found in code; llm-training-suite three empty files; claimed speedups generated random.uniform() + simulated sleeps, NOT measured benchmarks. Ranked adaptations: AICommandServer as C20-ARTIFEX bridge, DVVE metric-to-quality-tier as E_ICE/Lee-Mach-6 governor template. No code ported. This supersedes any DeepWiki performance implication: cascade formulas design/vision, DVVE metric + command server proven pieces.
