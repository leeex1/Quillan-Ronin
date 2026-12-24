<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: top-k routing (dense-pull all-34 canonical).

# Papers direct-integration plan — Dec 18, 2026 (plan only, no code edits)

JD direction: ALL formal papers excluding duplicates, implemented as actual
math/technique in the relevant subsystem — attention papers into attention,
efficiency papers measured on the modules/model they claim to help, context
papers into context. Hooks/registry counts are not integration. A paper is
done only when its technique executes at a named call site in
forward/loss/optimizer/engine/data and passes its A/B proof on real Mini
(896 hidden, 24L, vocab 200,005, dense-pull all-34, strict ternary,
no token/KV skipping) or on JD hardware for engine items.

## Count reconciliation (162)
- 162 formal docs = 127 implemented+wired (registry/prior) + 10 declared-none
  + 25 duplicates (COVERAGE-AUDIT.md). Duplicates excluded from this plan,
  canonical ID implements once: 5,6,10,16,29,33,34,48,50,59,64,81,87,88,96,
  98,112,113,114,115,125,130,147,152,153.
- This plan covers 137 non-duplicates, each once by primary subsystem:
  attention/mixer+context/KV/memory+recurrence/depth 14; MoE/router/pull+
  loss/RL 33; optimizer/schedule+quant/ternary+inference/engine 30;
  data/curriculum 1 (22, plus data-layer rows inside harness group);
  data/governance/harness/honest-label 59. 14+33+30+1+59=137; 137+25=162.
- Declared-none rechecked, all 10 confirmed no-mechanism, none upgraded:
  45,52,80,91,108,121,127,148,151,154. They stay honest-label, never model
  coverage. 127/154 rows sit in MoE/engine groups with that verdict.
- Audit baseline: 21/172 registry+prior items can affect training today;
  151 cannot (papers-direct-integration-audit-2026-12-18.md). This plan is
  the integrator step that never happened for 145 of 148 hooks.
- Aux-loss rule (CCRL lesson): every loss term measures grad-ratio
  GR=||grad(w·Laux)||/||grad(LCE)|| on real Mini before training; sweep w to
  GR 0.003–0.03, reject GR>0.1, single-count audit in total_aux_loss.
- Identity rule: flag-off/zero-weight must be exact parity (Δlogit=0 or
  declared), checkpoint loads unchanged; non-identity insertions declare
  migration + param delta. All-on stacking is banned: exclusive groups below
  pick one owner per subsystem slot, others declared superseded.

Insertion-point key: oni=src/quillan_v5_4_oni.py; CausalSelfAttention:3588
forward:3736; RotaryEmbedding:3460; PersonaPullGate:3868 forward:3881;
UnrolledCouncilMoEBlock:3896 forward:3986; CouncilExpert:1944;
UnrolledTransformerBlock:4111; QuillanRoninOni.forward:5071;
_aux_losses:6707; total_aux_loss:7271; generate:7386; BitLinear:1386
forward:1406; PackedTernaryLinear:1417; _weight_quant:1281;
_quantize_act:1295; QuillanMemory:3393. dense_pull=src/quillan_dense_pull.py
losses:45-91. recurrence=src/quillan_recurrence.py GRTRecurrence:81.
runner=training/colab_runner.py. engine=quillan.cpp/src/quillan.cpp.

## A. Attention/mixer, context/KV/memory, recurrence/depth (14)
| ID | Math/technique | Insertion | Replaces/augments | Exclusive pick | Identity/parity | A/B proof | Effort/risk |
|---|---|---|---|---|---|---|---|
| 4 Memo 1M-seq | Skeletal activation checkpointing: retain α of block activations, recompute/async-swap rest; exact α solver unclear, read paper+paper_04_memo.py:103,315 | oni forward:5071 block loop checkpoint boundary | Augments training memory; replaces full activation retention | MEM {4,9,11}: 4 only for long-seq training OOM | α=1 exact; RNG state restored; 0 params | Seq4096 loss+grad Δ≤1e-5 vs no-Memo, VRAM≤4GB where baseline OOMs | M/MED |
| 8 MoBA | Block gate s_b=q·mean(K_b)/√d, attend top-k blocks+current | oni CausalSelfAttention.forward:3736 SDPA branch | Replaces dense span; current zero-gate residual is not MoBA | MIXER {8,15,31,95,97}: REJECT top-k, violates no-KV-skip binding | Param-free but enabled ≠ identity; delete silent fallback | Only under JD waiver: seq≥8192 ΔCE≤+0.01, ≥1.5× attn speedup, needle Δ≤2pts | M/HIGH |
| 15 MLA | Latent KV c=W_DKV x, k=W_UK c, v=W_UV c, decoupled RoPE kR; cache c+kR only (r=64,kR32: 96 vs 256 elems/layer/tok) | oni CausalSelfAttention:3588+forward:3736 cache+Rotary:3460 on Q/kR | Replaces GQA K/V projections+KV format | MIXER/KV: 97 first, 15 second if KV bytes bind; wins bytes, loses migration | No identity from GQA ckpt; low-rank approx Δlogit>0; ternary factors→non-ternary effective W, declare/retrain | ΔCE≤+0.01 matched, KV bytes/tok −≥40%, tok/s gain seq4096, needle Δ≤2pts | M-L/HIGH |
| 26 Dynamic Compression | UNCLEAR: recurrent state revision+selective re-read; equations not in map/audit, read paper+pack:165,250 | recurrence GRTRecurrence:81 blend + oni QuillanMemory:3393 | Augments recurrence+external memory; must not skip KV/tokens | DEPTH {26,27,37,38,43,105}: 105 incumbent, 26 last | Zero-gate residual identity; store non-param | Synthetic K=3 MSE ≥3× below single-pass equal state, then ΔCE≤−0.01 or kill | L/HIGH |
| 27 Recirculation | Deep→shallow leak h+=α·(||h_shallow||/||h_deep||)·h_deep; norm convention unclear, reconcile 2 impls pack:390 | oni forward:5071 between recurrence passes + recurrence blend | Augments GRT; currently constructed-never-called | DEPTH: α-sweep frozen ckpt before 37, cheapest trial | α=0 exact, PPL Δ≤1e-6; 0 params | Best α PPL gain ≥2% rel. cost logged, else α=0+delete | M/MED |
| 31 Memory Attention | Delete W_V; v=k+mem_norm(E[token]) per head, Q/K only | oni CausalSelfAttention:3588/forward:3736 use_ma branch | Replaces V projection+KV value semantics | MIXER/KV: REJECT Mini — tied wte 179.2M double-duty, breaks ternary+GQA | No parity: c_attn shape change, fp branch | Budget-neutral PPL −≥3% rel., NIAH no regression, ternary audit; miss=rejected | L/HIGH |
| 35 Swarm Telepathy KV | Learned Mini→Flagship KV/latent bridge; layer/head mapping+alignment loss unclear, read 2610.15095 | oni CausalSelfAttention.forward:3736 layer_past + generate:7386 prefill; bridge external | Augments cross-model handoff; text fallback retained | HANDOFF {35,text,116}: text until parity proven; pays ≥4K only | Mini ckpt untouched; bridge ternary/low-rank counted | 200 prompts ≥95% greedy agreement vs text, ΔCE≤0.02, TTFT ≥2× at 4K else drop | L/HIGH |
| 37 Loopback | Readout over loop iterations, λ=1/q=0 identity-init; exact readout eq. unclear, read 2611.07226+module | recurrence GRTRecurrence:81 pass outputs + oni forward:5071 readout pre-norm | Augments MoR readout; fixed R all tokens | DEPTH: first trained trial after 27 sweep | λ=1/q=0 step-0 Δlogit≤1e-6; new params zero-effect | Equal depth/tokens ΔCE≤−0.01 surviving ternary, grad>0 every pass | M/MED |
| 38 Energy-Based Reasoners | Fp energy head E(h), fixed-iter descent h−=η∇E, zero-init, no backprop thru dynamics; conditioning unclear, read 2611.08977 | oni forward:5071 post-stack latent; generate:7386 pays iters/token | Augments latent; current zero-gate residual ≠ energy descent | DEPTH: 37 before 38 (latency+2nd loop) | Zero-init identity; fp exception declared | Constraint AUROC≥0.9, ΔCE≤+0.01, latency ≤+20%; fail any=off | M/MED-HIGH |
| 43 Circular Predictive Coding | Equilibrium propagation: fixed-point settling, centered nudging ±β, grad=(f(+β)−f(−β))/2β; topology unclear, read paper | oni UnrolledTransformerBlock.forward:4111 adapter (core frozen) or recurrence settling | Augments adapter credit; replaces BP thru adapter only | DEPTH/CREDIT: last, only grad-estimator change | Zero-init adapter identity; β/sweeps in config hash | EP-vs-true grad cosine≥0.9, ΔCE≤+0.02 vs BP adapter, step ≤2× | L/HIGH |
| 89 FlashAttention | Tiled online softmax, running max/denominator rescale, O(block·d) workspace; folds dup 87, 88 Hadamard→65 | oni CausalSelfAttention.forward:3736 SDPA; CPU tiled kernel engine | Replaces kernel only; math/cache/params unchanged | KERNEL: SDPA GPU now, CPU kernel if decode attn-bound | Exact-math parity ≤1e-4; ckpt untouched | Seq≤4096 parity, no N×N alloc, ≥1.2× naive at 4096 target hw | L/S, LOW-MED |
| 95 Mamba S6 | Input-dependent Δ,B,C; h=exp(ΔA)h+B̄x, y=Ch+Dx, fp32 scan; state ~2.75MB/24L seq-independent | oni UnrolledTransformerBlock:4111 parallel zero-gate channel beside attention (not replacement, not post-stack hook); state thru generate:7386 | Augments mixer; replacing attention banned | MIXER: 97 incumbent, 95 parallel trial JD approval only | Zero gate exact identity; Δ/B/C ternary, A/D/state fp32 declared | Causality Δ=0 past tokens, selective-copy ≥95%, PPL gain ≥2% rel. or kill | L/HIGH |
| 97 Mistral GQA/SWA | 14Q/2KV heads, kv_dim128, 256 vs 1792 elems/tok/layer; SWA local window+global layers; fix repeat-interleave+full-cache waste | oni CausalSelfAttention:3588/forward:3736 native GQA SDPA+rolling buffer; Rotary:3460 absolute offset | Replaces MHA KV geometry (already ckpt geometry); delete mistral_gqa sidecar | MIXER/KV: PICK 97 incumbent baseline; SWA declared hybrid only, never silent | Verify ckpt 14Q/2KV shapes first (mismatch risk); SWA mask ≠ identity | KV bytes/tok exact GQA ratio, buffer constant 4K→16K, needle Δ≤2pts, tok/s gain | M/MED |
| 105 Mixture-of-Recursions | Shared-stack fixed R=2 all tokens, prelude/recurrent/coda, recursion-wise KV slots, copy-gate g≈0.982 init; no depth router | recurrence GRTRecurrence:81 + oni forward:5071 pass loop/cache slots + generate:7386 | Incumbent depth; param-neutral effective depth | DEPTH: PICK 105 incumbent; 37/27 trial on top | Unchanged R/gate full parity; R=1 ≠ identity vs R=2 | Grad>0 every recursion, KV parity Δlogit<1e-3, ΔCE vs R=1 reported | S/LOW-MED |

## B. MoE/router/pull + loss/RL (33)
| ID | Math | Insertion | Replaces/augments | Exclusive pick | Identity/parity | A/B proof | Effort/risk |
|---|---|---|---|---|---|---|---|
| 3 Proxy-KD | L=(1−α)CE+α·Σw_i T²KL(pT‖pS)/Σw_i; exact w_i unclear | oni _aux_losses:6707+total_aux_loss:7271; teacher logits runner | Augments CE when teacher present | DISTILL {3,17}: 3 first, wired, blocked on teacher | α=0/no teacher exact CE | ΔCE≤−0.05 vs hard-NLL equal compute, anchor ≤0.02, GR band | M/MED |
| 17 OPD long-horizon | Reverse KL D_KL(pS‖pT) on student states; cascaded teachers+compat gate | oni _aux_losses+total; rollouts runner | Replaces reversed-KL sidecar | DISTILL: 17 after 3, not full-weight stack | w=0 parity; KL unit 1e-6 | avg@8 +≥5pts, incompatible teacher blocked, GR band | M/MED-HIGH |
| 32 PoEM | logπ=Σα_e logπ_e low-rank heads, α ridge-fit, coverage abstain <0.3; head param unclear | oni CouncilExpert:1944 heads+PersonaPullGate:3868 α; reward _aux_losses | Augments pull composition; absent today | RL-CREDIT: after 74/71 base | α uniform/zero-init Δ<1e-6 | Coverage≥0.5 recovers ≥0.8 gain, <0.3 abstains, GR band | M/HIGH |
| 36 Platonic/JEPA | L=||P(z_ctx)−sg(z_tgt)||²; Procrustes QᵀQ=I expert embeddings; w≤0.05·CE | oni CouncilExpert:1944+_aux_losses/total | Augments CE representation | AUX {36,78,106,133}: 106 first, 36 second, no soup | Q=I,w=0 parity; orth err<1e-5 | R@1 +≥20% rel., adopt ΔCE≤−0.01, GR band | M/MED |
| 49 CCRL | L=Σα_e(λV·CVIR,e+λE·EICE,e)−β·H(α) all-34 pulls | oni _aux_losses+total single-count; α PersonaPullGate forward:3881 | Replaces agreement/value-head form; direct, fixed Dec17 | BALANCE {49,103,146,149,161}: 49+146+149 only with joint entropy target declared | β=λ=0 exact (verified) | H grad rel.err<1e-5, entropy ≥0.8ln34, GR 0.00362@w0.01 measured, adopt ΔCE≤−0.01 | M/MED |
| 53 Assimilated Swarm | No surviving math; invented dynamics deleted | Removal oni UnrolledCouncilMoEBlock:3896 | Sidecar→nothing P0 done | JD-CANON: none, dense-pull+EGGROLL cover | Removal Δlogit=0 | 34/34 pull 10k tokens, CE ±0.01 | S/LOW |
| 69 configuration_quillan.py | No math; asserts experts/token=34 vocab=200005 | Config assert PersonaPullGate construction | Replaces stale top-k config | JD-CANON: assert only | Load parity, fail loud top-k | Assert test passes | S/LOW |
| 71 DAPO | Per-token ratio, asymmetric clip εlow<εhigh, token-mean, dynamic sampling Â=0 groups dropped | oni _aux_losses+total; old-logp+group rewards runner | Replaces mean-ratio; objective over GRPO | RL {71,74,77}: PICK 71 objective+77 credit; never sum 71+74 | π=πold ratio=1 exact; inert case detected | Clip unit test, reward/CE slope beats 74 equal rollouts, GR band | M/MED |
| 74 GRPO | Â=(R−mean)/std group; clipped objective+β KL k3 estimator r−logr−1 | oni _aux_losses+total; group rewards runner | Replaces x.mean proxy; base under 71/77 | RL: verified base/fallback, production 71+77 | β=0,Â=0 zero term; KL unbiased | Ratio≠1 after step, anchor ΔCE≤+0.02, GR band | M/MED |
| 75 DeepSeekMoE | Fine-grained segmentation m sub-experts+shared always-on y=Σα_eE_e+Es dense all-34 Σparams fixed | oni CouncilExpert:1944+UnrolledCouncilMoEBlock forward:3986 | Replaces top-4 sparse sidecar | STRUCTURE {75,85,101,104}: 101 incumbent, 75 param-neutral next; 75 vs 104 exclusive | Shared zero-init, step-0 Δ<1e-4, params exact | 34/34 pull, specialization up, ΔCE≤−0.01 equal params | M/MED-HIGH |
| 77 DGPO | Critic-free token credit d_i,t∈[0,1], Â_i,t=d·Â_i conserved; exact d UNCLEAR verify paper | oni _aux_losses+total atop 71 | Replaces inverted critic deleted | RL: 77 credit over 71; exclusive vs critic credit | d uniform = 71/74 exact | d∈[0,1], credit conserved 1e-6, A/B vs GRPO, GR band | M/MED |
| 78 Dream diffusion | Masked-diffusion aux CE via shared lm_head/CART, ramped w(t) | oni _aux_losses+total; mask runner data | Augments CE; no parallel-gen claim | AUX: last, off-distribution risk | w=0 parity; CART unit exact | Grad nonzero, ΔCE≤−0.01 equal tokens or kill, GR band | M/MED-HIGH |
| 85 EvoMoE | Spawn θ_child=βθ_parent+(1−β)θ_base, 34 rank deltas param-neutral, Prism pull, keep/kill | oni CouncilExpert:1944+PersonaPullGate:3868 | Replaces crude stub; expert diversity | STRUCTURE: init-time only, sequence vs 75 | β=1 parity, params exact | Shuffled pulls CE +≥0.05, expert cosine<0.9, ΔCE≤−0.01 | M/MED |
| 92 Gumbel-Softmax | Train-only α=softmax((logits+g)/τ) g=−log(−log u) dense-34 annealed | oni PersonaPullGate forward:3881 pre-softmax | Replaces GumbelRouter+entropy sidecar | PULL-NOISE {92,103}: pick 103 deterministic anneal | Eval noise-off Δ<1e-5; topk config fails loud | τ=0.1 argmax χ² matches π 100k, ΔCE≤−0.01 or kill | S/MED |
| 99 Mixture-of-Depths | No skipping: router score=depth-demand modulating pull/gov bounded zero-init | oni PersonaPullGate:3868 modulation; BCE _aux_losses | Replaces mask scaler+depth loss | PULL-MOD {99,104,132,142,145}: none till base pull settled | Zero-init Δpull=0 train=infer <1e-5 | FLOPs/KV identical/position audit, BCE beats base, ΔCE≤−0.01 | M/MED |
| 100 modeling_quillan.py | No math; archive, salvage STE pattern parity-checked | None; if revived CouncilExpert:1944 | JD-own archive | JD-CANON: none | [2,16] parity if revived | 34/34 grads>0 or grep no import | S/LOW |
| 101 MoDSE | Heterogeneous ranks Σr fixed; noisy gating α=softmax(logits+ε·Softplus(Wnoise x)) annealed | oni PersonaPullGate:3868+CouncilExpert ranks; balance dense_pull:45-91 | Direct-active incumbent; replaces uniform ranks | STRUCTURE: PICK 101 verify, don't stack 104 | Noise→0 eval parity, step-0 Δ<1e-4, Σrank exact | High-CE tokens pull large-rank, ΔCE≤−0.01 vs uniform, single-count | S/LOW-MED |
| 103 Sparsely-Gated MoE dense form | Wnoise zero-init annealed 0; importance L=0.1·CV²(Σα_e); no top-k/capacity | oni PersonaPullGate:3868+dense_pull CV² via _aux_losses/total | Replaces telemetry flag | BALANCE {103,149,161}+NOISE {92,103}: 149 incumbent OR 103, exclusive; noise pick 103 | Zero-init anneal eval Δ<1e-5 | CV<0.5, no expert <0.2×uniform, ΔCE≤−0.01 vs 149 to switch | S/MED |
| 104 Heterogeneous Grouped Experts | α_e=α_cluster·α_within dense-34, hetero ranks Σ fixed, group aux | oni PersonaPullGate factorization+CouncilExpert ranks; dense_pull group aux | Replaces telemetry stub; replaces flat gate if adopted | STRUCTURE/MOD: 101 incumbent; 104 full-replacement A/B only | Init=flat step-0 Δpull<1e-6, Σrank exact | No cluster <0.2×uniform, ΔCE≤−0.01 vs flat+101 or kill | M/MED-HIGH |
| 106 NITRO-D | Local CE per council block L=CE+Σw_b CE_b w 0-init; amplification rule UNCLEAR verify paper | oni UnrolledCouncilMoEBlock:3896 local heads+_aux_losses/total | Replaces discarded quantizer stub | AUX: PICK 106 first same-distribution | w=0 exact parity | ΔCE≤−0.01 fixed budget, per-block GR band Σ≤0.05 | M/MED |
| 111 Predatory Stacking ALA | Co-activation danger penalty λΣmax(0,coact−τ)² λ0-init; exact formula UNCLEAR JD-own verify | oni _aux_losses+total; coact PersonaPullGate α | Replaces observer/dummy telemetry | DANGER {111 canonical, dups excluded}: none default | λ=0/removal Δ=0 | Clique rate ↓≥10% at ΔCE±0.01 or dropped, GR band | S-M/MED |
| 120 Next Gen Agentic | No math; superseded numbers retired | None claim audit | Replaces stale spec | JD-CANON: none | No graph change | Zero unlabeled numbers, PPL≤7 gate | S/LOW |
| 122 Master Paper | Canon embodied dense-pull+ternary, no new term | Already UnrolledCouncilMoEBlock+dense_pull | Reference spec | JD-CANON: reference not stackable | Train/eval parity <1e-4 | Ternary audit, 34/34 pull | S/LOW |
| 126 v5.4.0-oni HNMoE | Canonical spec embodied pull losses dense_pull | Already PersonaPullGate+dense_pull | Reference; dup 125 excluded | JD-CANON: reference | Params unchanged | Entropy/utilization logged, CE probe | S/LOW |
| 127 HNMoE deck | DECLARED-NONE confirmed; deck allocations retired | NONE-honest-label | Replaces deck claims | JD-CANON: none | n/a-remove | 0 deck allocations in spec | S/LOW |
| 132 Deepdive Audit | Persona-flaw priors logits+log prior_e declared floor, no new params | Already PersonaPullGate:3868 | Canon augment; replaces stub claims | PULL-MOD: priors incumbent, others beat not stack | Uniform prior=flat parity | Min pull >floor 1k tokens, prior on/off ΔCE | S/LOW |
| 133 Custom Formulas v7 | Stacked qhis/qics/EEMF aux; per-term math UNCLEAR prune/ablate | oni _aux_losses+total per-term single-count | Replaces stacked engine aux | AUX: none till per-term ablation, one at a time | Each w=0 parity; unablated=fail | Per-term ΔCE≤−0.01+GR band to keep else remove | M/HIGH |
| 142 Reactive+Swarm HMoE | No specified math; calibrated pull-entropy only if measured | Removal vote stub UnrolledCouncilMoEBlock; signal PersonaPullGate entropy | Replaces arbitration stub | PULL-MOD: none | Removal Δ declared, off=parity | Hallucination n≥200 CI excludes 0 or removed | M/MED |
| 145 Sovereign Cognition | Cluster router removed; Kuramoto form UNCLEAR, dense-pull sole distribution | Removal PersonaPullGate path | Replaces cluster router flat pull | PULL-MOD: flat+132; 104 only cluster A/B | Params drop router size | Removal CE Δ±0.01, 34/34 pull | S/LOW |
| 146 ST-MoE z-loss | Lz=w·mean(logsumexp(logits)²) grad 2·lse·softmax fp32 gate | dense_pull:45-91 via _aux_losses/total; logits PersonaPullGate:3881 | Direct-active stability | BALANCE: 146 always-on complementary 149 | w=0 parity single-count | Grad rel.err<1e-5, max logit bounded 500 steps, GR band | S/LOW |
| 149 Switch | Dense balance L=α·N·Σf_eP_e N=34 uniform⇒L=α; no top-1/capacity | dense_pull via _aux_losses/total single-count | Wired incumbent balance | BALANCE: PICK 149 over 103/161 | α=0 parity, uniform exact | Skew grad→uniform unit, no expert <0.2×uniform, one term audit | S/LOW |
| 161 Seed1.5-VL | Balance aux Var(mean pull 34)+vision token allocator; equations UNCLEAR read paper+seed module; no vision tower | Balance dense_pull via _aux_losses; vision NONE text Mini | Duplicates 149+146; vision inapplicable | BALANCE: pick 149+146, 161 redundant exclusive | w=0 identity 0 params | Only if 149/146 removed: CV<0.5 ΔCE≤−0.01 vs 149 or drop | S/LOW |
| 162 Seed-Thinking-v1.5 | Reward term exact math UNCLEAR extract paper formula first | Proposed oni _aux_losses+total | Augments RL reward if specified | RL: 71+77 base first, 162 shaping atop | w=0 parity | A/B vs 71+77 anchor ΔCE≤+0.02 GR band | M/HIGH |

## C. Data/curriculum (1 primary; data-layer rows also in §E)
| 22 Synthetic Persona | Reflection-annotation data, loss masked persona tokens, 5% replay mix; no model math | Runner data/loss-mask feeding _aux_losses (mask not term) | Replaces invented embedding/gate deleted | DATA: pipeline only, persona-embedding banned | Mask ones+replay0 identical hashes | Equal tokens constitution +≥5pp ΔPPL≤0.1, replay recovers ≥80% | M/LOW-MED |

## D. Optimizer/schedule, quant/ternary, inference/engine (30)
| ID | Math/technique | Insertion | Replaces/augments | Exclusive pick | Identity/parity | A/B proof | Effort/risk |
|---|---|---|---|---|---|---|---|
| 7 GPU+CPU ES workloads | Population-chunk allocator measured ms/member, GPU-only default; cost formula unclear | runner _es_generation member loop | Augments ES execution; replaces inverted claim | ES-EXEC: allocator only stacks 14 or 82 | GPU-only=current parity | N=16–128 split ≤best single+5% wall, reward parity | S/LOW |
| 9 Memory Gap | Measured T(B),L(B) decode curves+bytes/token, max B under SLO | engine generate/forward_token; oni generate:7386 wrapper | Augments decode scheduling | DECODE: 9 first, 11 later, 116 stacks | B=1 token-identical | B=1–8 seq2048 ≥95% max tok/s at SLO, bytes predict ±25% | M/MED |
| 11 APEX | Per-layer CPU/GPU placement, unified-batch linears, CPU cold-KV partial softmax merge; Eq.6 unclear verify | engine forward_token/ternary_linear/attention_tiled/generate | Augments/replaces placement policy | OFFLOAD: defer behind 9+63; one placement owner vs 70/102/107 | All-resident logit parity | 200 tokens ≥10% tok/s parity, Eq.6 sign verified pre-code | L/HIGH |
| 12 NVFP4 | QUARANTINE FP4 weights; extract RHT sign-flips+stochastic rounding E[SR]=x only | Move post-stack hook oni:6607→_weight_quant:1281/_quantize_act:1295/BitLinear:1386; SR runner latent update | Augments ternary quantizer | QUANT-W: 61 ternary pick, 12 quarantined | RHT/SR off exact BitLinear | 0 FP4 exported, SR unbiased 1e6, RHT adopt ΔCE≤−0.01 else remove | M/MED-HIGH |
| 13 xMem | Config→peak VRAM/RAM launch gate declared accounting; trace formula unclear | runner pre-AdamW validation; engine load | Augments launch safety | MEMPLAN: 13+150 cap; 118 search, 4 long-seq | Never mutates model; refused=no partial run | ≥6 configs median err≤10%, zero false fits, oversized refused | M/LOW |
| 14 EGGROLL | Low-rank antithetic ES θ+=(α/N)Σz_iε_i seeded factors; σ schedule declare | runner _es_generation; quillan_eggroll.py | ES-scoped update incumbent | ES-UPDATE: pick 14 over 82 scoped; 83/84 guardrails stack | σ=0 identical, perturb/restore bit-exact | Batched vs naive <1e-5, members/sec+CE logged, non-regression accept | M/MED |
| 40 CompoundingKernel | Kernel search archive/lineage/external-check; search space unclear | engine ternary_gemv/gemm/linear+bench | Challenger kernel vs 63 | KERNEL: 63 incumbent, 40 challenger per shape | Reference path retained parity | 1000 GEMM bit-exact edge shapes AND ≥1.5× tok/s or rejected | L/MED |
| 44 PocketRL ActGRA | Activation-QR grad basis rank≤128+ternary residual accumulator; residual rule unclear | runner clip/step pre-transform; latent beside AdamW | Augments gradient lane, no 16-bit shipped | CREDIT: AdamW+62 first; 44 vs 110 exclusive, trial 44 first | Full basis/coeff0 AdamW parity, ternary audit | Retention ≥35% rank128 vs random, ΔCE≤+0.02 vs Adam or kill | M/HIGH |
| 57 Beyond 1.58 Bits | Fisher/ablation bit-budget over LoRA rank+act bits fixed total; estimator unclear | Config allocation BitLinear/PackedTernary/_quantize_act; ternary audit | Allocator above 60/61/65 | BUDGET: 57 allocator, per-site act exclusive | Current allocation exact parity; realloc declared | Params exact, 34/34 pull, adopt ΔCE≤−0.01 | M/MED |
| 60 BitNet a4.8 | Per-site INT4 absmean act inputs+INT8 intermediates dense no TopK; remove x+0.05 blend | oni _quantize_act:1295/BitLinear.forward:1406; ternary int4 fn; site declaration | Replaces INT8 at declared sites | ACT-SITE: 65 Wo/Wdown, 60 other sites, exclusive/site | INT8 flag parity; toggle must change logits | ΔCE≤+0.02 vs INT8, tok-s/VRAM gain measured | M/MED |
| 61 BitNet b1.58 | Wq=γ·clip(round(W/γ),−1,1) declared γ mode, bias=False, norm pre-act-quant | oni _weight_quant/_quantize_act/BitLinear/PackedTernary; ternary.py | Core incumbent quantizer | QUANT-W: PICK 61 over binary/FP4 | γ mode train/export parity, audit 100% | Ternary audit declared, export ΔCE≤0.01, greedy parity | M/MED |
| 62 2B4T | Two-stage LR/WD WD→0.1→0; SubLN+ReLU² separate A/B; fractions declare hash | runner AdamW lr/wd groups/step | Augments schedule | SCHEDULE: 62 sole WD/LR owner trial | Off=prior AdamW parity, WD logged | WD hits 0.1→0 ±1%, adopt ΔCE≤−0.01 | M/MED |
| 63 bitnet.cpp | TL2_1 LUT+I2_S GEMV/GEMM batched 34-expert dense exact int32 | engine dot/quantize/gemv/gemm/tl2_1_pack/ternary_linear/forward_token | Replaces Python inference GEMM | KERNEL: PICK 63; dup59 excluded, 40 challenger | Exact trit parity, lossy rejected | Int32 parity K%3/K%128, 1000-prompt greedy exact, tok/s+RSS JD hw | L/MED |
| 65 H-BitLinear | Hadamard+INT4 Wo/Wdown only declared block/norm | oni PackedTernaryLinear hadamard+BitLinear/_quantize_act; runner sets block (default0 inert) | Replaces INT8/plain INT4 Wo/Wdown | ACT-SITE: pick 65 Wo/Wdown over 60 | Block0 exact baseline; on changes logits | Outlier ratio ↓≥2×, ΔCE≤+0.02, tok-s not worse | M/MED |
| 70 DALI | Exact expert placement/prefetch all-34 resident-or-streamed; predictor unclear | engine ternary_linear/forward_token expert loop+Engine state | Augments residency | OFFLOAD: resident 63 first; 70/102/107 exclusive owners | Resident logits identical | Tok/s/RAM improves or no-gain off; 34/34 computed audit | L/HIGH |
| 73 Deep Optimizer States | Interleaved subgroups+pinned CPU Adam states; schedule unclear | runner AdamW construction/step+checkpoint save/load | Augments AdamW placement | OPT-PLACE: defer; exclusive vs 160/tensor, 118 selects | GPU path parity; CPU FP32 Δparam=0 100 steps | Fits 4GB OOM config or VRAM↓ declared penalty, loss identical | L/HIGH |
| 76 DFlash | Ternary block-diffusion drafter+KV-inject hiddens+exact verify | oni generate:7386 draft/verify; engine speculative_verify/generate | Augments decode exact | SPEC: pick 76 over 117 commit | Drafter off token-identical; verify never alters target | Greedy identical ≥100 prompts AND ≥1.3× tok/s | L/HIGH |
| 82 ES at Scale | Plain full-θ antithetic ES seeded ε latent master | runner _es_generation alt branch; eggroll plain_es_update (uncalled) | Challenger update scope | ES-UPDATE: 14 incumbent; 82 disjoint/A/B only | σ/α0 parity perturb/restore exact | Synthetic update <1e-6, 20-gen reward↑ CE logged, beat 14 or kill | M/MED |
| 83 ES Forgetting | Prior-probe CE+||Δθ||/sparsity drift+stopping rule; thresholds declare pre-run | runner _es_generation accept/stop gate; eggroll drift | Guardrail 14/82 | ES-GUARD: 83+84 stack either update | Disabled=current trajectory; probe read-only | Flat/growing-norm triggers stop, improving doesn't | S/LOW |
| 84 AWD | Anchor ℓ1 prox diff=sign·max(|diff|−αλ,0) λ high→low | runner _es_generation; eggroll awd | Every ES step incumbent | ES-GUARD: pick 84+83 | λ0 unanchored parity; prox exact | Prior-probe ≥2pts better, target gain ≥90% | S/LOW |
| 102 CPU-GPU MoE Inference | VRAM LRU delta cache+CPU ternary miss compute+async H2D all-34 | engine ternary_linear/forward_token/generate+cache state | Augments residency | OFFLOAD: defer resident 63; exclusive 70/107 | Resident zero misses exact parity | Δlogit<1e-3, forced-miss ≥1.2× stall baseline | L/HIGH |
| 107 OD-MoE | Frozen hot-set predictor+async RAM→VRAM streaming; features unclear | engine prefetch before expert GEMM | Nonresident only | OFFLOAD: defer; exclusive 70/102 | Predictor off/resident parity, never skips | Recall ≥95% top-quartile, parity<1e-3, tok/s≥1.2× or off | L/HIGH |
| 110 PocketNN DFA | Seeded regenerable DFA credit adapters coeff0; feedback distribution unclear; delete dense buffer | runner grad/credit injection pre-AdamW; eggroll seeded credit | Adapter credit challenger | CREDIT: BP incumbent; 110 vs 44 exclusive after 44 | Coeff0 BP parity; 0 DFA ckpt bytes | DFA-BP cosine>0.1 500 steps or kill, ΔCE≤+0.02 | M/HIGH |
| 116 Prompt-Ware | Prompt semver+hash, composition graph, exact-hit prefix KV cache | oni generate:7386 lookup; engine prefill/generate/KVCache | Augments prefill | CACHE: pick 116 stacks 9/63/76 exact-hit only | Miss/off token-identical; hit exact prefix+config | TTFT speedup measured, outputs 100% identical, cache bounded | M/LOW |
| 117 Prophet | Margin=logit1−logit2 telemetry; early-commit=depth skipping banned | oni generate:7386 telemetry; remove probe loss/params | Decode observability | SPEC: 76 exact, 117 telemetry-only | Token-identical, 0 params post-removal | Identical ≥100 prompts; commit only JD waiver ≤1% change ≥1.5× | S/LOW |
| 118 ProTrain | Grid checkpoint granularity×optimizer placement×micro-batch ≤4GB cost pick | runner config selection pre-AdamW; consumes 1+13 | Training planner | MEMPLAN: 118 planner selects 73/160/off, not both decide | Tokens/step parity declared; off=current | Pred vs measured VRAM ≤5%, ≤3.8GB no OOM | M/MED |
| 150 Token Anomaly | Hard commit budget pre-alloc, generated vs simulated counters separate, no mmap spill | oni generate budget; engine generate/load gate; runner accounting | Safety gate | MEMPLAN: 150 cap+13 estimator, 118 inside cap | Under-budget exact baseline; over refused pre-alloc | Refused pre-alloc, generated tok/s baseline branching | M/LOW |
| 154 Cognitive Parliament Codex | DECLARED-NONE: TurboQuant unspecified no error bound | NONE until specified; candidate engine KVCache/attention_tiled | Nothing today | KVQUANT: none/unclear | Absent exact parity | Grep=0 or KV ΔCE tolerance bytes/tok+tok/s | S/LOW |
| 157 Clipped STE | Grad 1 inside clip 0 outside leak0 weights+acts | oni _weight_quant/_quantize_act/BitLinear; ternary clipped fn | Augments 61 backward; dup147 excluded | STE: pick 157 | Forward legacy identical leak0 declared | Grad unit exact, clipped CE ≤identity+0.02 | S/LOW |
| 160 ZeRO-Infinity | Pinned-RAM master/optimizer offload+prefetch gradient lane; schedule unclear | runner AdamW state/step/save-load; ES untouched | Augments placement | OPT-PLACE: defer exclusive 73 via 118 OOM proof | Off AdamW parity FP32 round-trip exact | OOM config enabled or VRAM−30% ≤15% penalty loss identical 100 | M/HIGH |

## E. Data/governance/harness/honest-label (59) — real work, NEVER model coverage
Rules: harness/data/governance math leaves registry/model count; removal
Δlogits=0/state_dict unchanged; governance system-level or lower
(pre-commit/in-loop/write-quarantine/budget refusal), never post-generation
allow/deny. harness/* = proposed home, existing module named where evidenced.
| ID | Technique / verdict | Insertion | Replaces/augments | Exclusive | Proof | Effort/risk |
|---|---|---|---|---|---|---|
| 1 Profiling | Phase ms/VRAM/overhead accounting | harness/profiler.py:StepProfiler (ex paper_01) + runner/engine bench | Replaces hook, augments bench; precedes efficiency trials | G-PROFILE pick 1 | 50 steps phase ±5% wall VRAM ±10% overhead<2% | S/LOW |
| 2 Abduction | Hypothesis ledger {claim,kill-condition,provenance}, no learned head | harness/ledger.py:propose | Replaces deleted head | Ledger w/124 shared schema | Rejects 10/10 no-kill proposals | M/LOW |
| 18 Consciousness steering | Offline vector extract/ablate/α-sweep research only, refusal ablation never shipped | harness/steering.py | Replaces in-graph engine/probe loss | — | α sweep monotonic ΔCE<0.02, no shipped ablation | M/MED |
| 19 ContinualSkillBench | Sequential/Independent/ICL equal tokens, capped store merge/prune | harness/skill_bench.py | Replaces tracker, evals 159 | Eval {19,24,109,144} shared runner | ≥50 subtasks, claim Sequential>ICL+0.02 | M/LOW |
| 20 EvoHarness BPE | Store track/commit/recall/note, policy heads deleted | harness/bpe_store.py | Replaces policy heads | Store {20,21,42,138,159} one write authority | On/off equal budget success↑/tokens↓, empty-store Δ measured | M/LOW |
| 21 Embedder's Dilemma | Small embedder+versioned index, capped rerank, route log; embedder choice JD call | harness/memory.py:hybrid_retrieve | Replaces invented cost model | Store family | Within 2pts nDCG LLM-only ≤20% tokens | M/MED |
| 23 Agents Coordinate | Network metrics real message/file events+token costs | harness/coordination.py | Replaces coordination network, pull metric dropped | — | ≥10 runs/task metrics+variance | S/LOW |
| 24 ASI-Bench | Real runner+sandbox+external scorer B1-B4, fabricated score deleted | harness/asi_bench.py | Replaces stub | Eval family | Scorer 100% 5 known, no score w/o artifact | L/MED |
| 25 ABRA | Tokens/param planning calculator pinned coefficients, toy module deleted; coefficients JD pin | harness/planning.py:abra_tpp | Replaces module/wiring | — | Returns paper TPP map exact, no forward symbol | S/LOW |
| 28 ECDYSIS | Failure group→spec→diff→held-out gate, JD approval pre-commit | harness/ecdysis.py (ex ecdysis_harness.py) | Augments harness evolution | Orchestration {28,30,93,124,144} A/B don't stack | Seeded deficiency separated, fresh held-out improves | M/MED |
| 30 SoL-Pi | Action fusion, obs handles, verified reducer, cost compaction | harness/sol_pi.py | Replaces wrapper | Orchestration alternatives | ≥20% token/KV cut success drop ≤2pts exact retrieval | M/LOW |
| 39 iWSP | Agent authors ternary weight code+≤200w spec, hidden eval, rebuild audit; counts model only if inserted+ablated under model group | harness/wsp_author.py | New, augments 41 | WSP {39,41,42} | Rebuild within 2pp hidden, inserted ΔPPL≤0.01 | M/MED |
| 41 WSP audit | Compile council logic decompilable spec, WARDEN input+shuffle audit in-loop; rule set JD decision | harness/wsp_compile.py | Governance augment | WSP family | Poison detected, decompile ≥99%, shuffle→chance | M/MED |
| 42 WSP fact table | Sparse RAM fact rows Prism-key read vs BM25; gated-residual form = model group separate approval | harness/fact_table.py data layer | Augments memory | Store+WSP families | Fact-QA beats BM25 ≥2pp or off, deletion ≤1% unrelated | M/MED |
| 45 Castle article | DECLARED-NONE confirmed non-ML history | NONE-honest-label | — | — | Zero imports/flags | S/LOW |
| 46 Papers index | Regenerate inventory manifest, stale historical | harness/registry.py | Replaces hand index | — | Count=manifest 0 dangling SHA | S/LOW |
| 47 Prompt-Ware analysis | No distinct mechanism, technique in 116, heads removed | NONE-honest-label | Replaced by 116 | — | No compiler in graph Δ=0 | S/LOW |
| 51 Paywall V3 | Dated TCO calculator docs only | harness/planning.py:tco | Replaces cost router | — | Breakeven exact dated inputs | S/LOW |
| 52 Stack Ascent deck | DECLARED-NONE image deck, primary papers only | NONE-honest-label | — | — | Deck numbers traced or struck | S/LOW |
| 54 FreeLattice | Process checklist one canonical config | harness/registry.py:audit_config | Repo hygiene | — | One def/class 0 placeholders hash round-trip | S/LOW |
| 55 AP-Free/Szemerédi | JD math Erdős only, no loss/scheduler | NONE math lane | — | — | Excluded manifests, sieve before cite | S/LOW |
| 56 Ax-Prover | Prover/critic Lean loop kernel-checked, fake cert deleted; toolchain scope JD call | harness/prover.py (ex ax_prover_engine.py) | Replaces verifier stub | — | 20 false proofs 0 certified, true kernel-checked | M/MED |
| 58 Abstraction Fallacy | Charter no urgency skipping, system test, fast-path removed | harness/governance.py:assert_no_skip | Replaces ReactiveFastPath | Charter {58,80,90,94,128,131} one source | No urgency gate grep+forward audit | S/LOW |
| 66 Chess logs | Transcript quarantine no mechanism | NONE data quarantine | — | — | Excluded manifests, claims need PGN+depth | S/LOW |
| 67 QM textbook | External reference; derived unitary module invented delete | NONE-honest-label | — | — | Δ=0 removal, 0 claims cite | S/LOW |
| 68 CETI | Non-ML external mock telemetry deleted | NONE-honest-label | — | — | No module graph Δ=0 | S/LOW |
| 72 Stepping-Up | JD math Erdős, telemetry removed | NONE math lane | — | — | No bound graph Δ=0 | S/LOW |
| 79 Consciousness Theory | CVV worksheet harness, Φ probe/loss removed never train toward | harness/worksheets.py | Replaces probe | Consciousness {18,79} don't merge | Rank-order reproduces tables Δ=0 | S/LOW |
| 80 Emergent Ethics | DECLARED-NONE image deck, no covenant term invented | NONE-honest-label | Covenant out graph/loss | Charter cite only | No covenant loss term | S/LOW |
| 86 Exec Summary formulas | Reference only, per-formula test if promoted | NONE-honest-label | — | — | Zero model claims cite | S/LOW |
| 90 PWE-RDS ethics | Docs correction counts/% labeled | NONE docs | — | Charter set | Doc lint consistent | S/LOW |
| 91 Genre/Grid/Growth | DECLARED-NONE model; music framework needs dated data | NONE JDXX tooling | — | — | 30/30 claims dated rows or relabel | S/LOW |
| 93 Compositional Harnesses | LID shard, shared handles, surrogate C0 policy interface | harness/compositional.py | New orchestration augments store | Orchestration alternatives | Length-gen 4× beats single equal tokens | L/MED |
| 94 LeeX Protocol | Runbook+transcript schema, PID misname removed | harness/runbook.py | Replaces PID stub | Charter set | 10 stages logged stability ≥0.85/7d or drift | S/LOW |
| 108 Journey deck | DECLARED-NONE image deck | NONE-honest-label | — | — | Zero untraced numbers specs | S/LOW |
| 109 Peer Review prompt | Benchmark/ablation accuracy/identity/latency/robustness, fake 0.985 deleted; item set JD decision | harness/eval.py:run_ablation | Replaces hardcoded metric | Eval family | ≥3 cond n≥100 CIs reproducible logs | M/LOW |
| 119 QM Woit | Notation shelf, derived projection invented delete | NONE-honest-label | — | — | Reference only Δ=0 removal | S/LOW |
| 121 Cognitive Synthesis | DECLARED-NONE vision, stub markers removed | NONE-honest-label | — | — | Grep terms=0 Δ=0 | S/LOW |
| 123 Sovereign Mind | Identity record phenomenology docs naming | NONE docs | — | — | 0 wrapper numbers as base scores | S/LOW |
| 124 Structured Deliberation | Bounded verify/challenge/backtrack state machine+ledger fixed τ/budget in-loop | harness/deliberation.py | New augments ledger | Orchestration alternatives | ≥200 problems matched compute ≥baseline ≤tokens or revise | M/LOW |
| 128 Cognitive Symphony | No calibrated mechanism specified, do not invent | NONE-honest-label | — | Charter set | Grep terms=0 | S/LOW |
| 129 Samurai master | Workflow embodied Tristack/deliberate, trace+annotate numbers | harness/trace.py | Augments loop no new mechanism | Orchestration incumbent | Trace 20 prism→council→gate→collapse RCI≤5 34/token | S/LOW |
| 131 Parliament v4.2 | Lineage, unspecified calculus no dummy vote | NONE-honest-label | — | Charter set | Grep=0 no vote forward | S/LOW |
| 134 Deliverables DeepWiki | Prompt packaging superseded docs | NONE docs | — | — | Params canon/historical lint | S/LOW |
| 135 Architecting Mind | Identity training/priors not elicitation | NONE-honest-label | — | — | Anchor CE tolerance via 109 | S/LOW |
| 136 Next Gen announcement | Unverified/historical till reproduced | NONE docs | — | — | Reproduced ckpt hash or struck | S/LOW |
| 137 Thinking Template | Template; audit Couil sparse pruning vs dense binding remove | harness/governance.py:audit_dense_pull | Replaces template claim | — | All-34 forward, TEMPLATE marked | S/LOW |
| 138 ACE deck | Salvage write-quarantine teach→test→rollback pre-commit | harness/memory.py:quarantine/rollback | Augments 159 gate | Store family one authority | Blocked 100% rollback byte-identical | S/LOW |
| 139 ACE wrapper | Lineage, extrapolated ARC labeled | NONE docs | — | — | Measured ARC rows only | S/LOW |
| 140 Reactive Consciousness | Runtime policy only claim unmeasured | NONE-honest-label | — | — | Eval CIs or preliminary | S/LOW |
| 141 Reactive theory | Offline stability metric, humility heads/aux removed | harness/eval.py:stability | Replaces gate heads | Eval supplier | Δ=0 removal no aux loss | S/LOW |
| 143 README compilation | Honest eval sheet every % ckpt/n/data/date/log | harness/registry.py:eval_sheet | Replaces narrative | Eval reporting | 0 orphan % | S/LOW |
| 144 Recursive Collective | Ladder V(1)/V(n)/T(n) split-fact gated cohort equal tokens | harness/ladder.py | New eval augments 23 | Eval+orchestration | ≥200 tasks Y>T(n) 95%CI excludes | M/LOW |
| 148 Swarms of Thought | DECLARED-NONE positioning narrative | NONE-honest-label | — | — | Cells dated public source | S/LOW |
| 151 Suno manual | DECLARED-NONE model, JDXX tooling | NONE-honest-label | — | — | No Suno/RVC graph | S/LOW |
| 155 Virality EEG | Sonifier JDXX music tool, out model telemetry | harness/music/sonifier.py | Replaces in-model sonifier | — | Δ=0 removal, music tests pass | S/LOW |
| 156 Podcast transcript | Explainer, gain modulator unproven do not implement | NONE-honest-label | — | — | No mechanism graph counts 34+1 | S/LOW |
| 158 Unit distances | External math checker/dummy telemetry removed | NONE math lane | — | — | Δ=0 zero dummy telemetry | S/LOW |
| 159 WikiSkill | Proposer loop store failures first-class gate/rollback pre-commit, legacy compiler retired | harness/skill_store.py (ex quillan_continual.py) | Replaces compiler augments 19/138 | Store family one authority | 3/3 harmful rejected rollback identical anchor CE same | M/MED |

## Phased implementation order (each phase gated, no stacking across exclusive groups)
0. Honesty relabel: §E 59 + declared-none leave model registry/count;
   delete invented modules (67/119 projections, 128/131/136/142/145/156
   stubs); report call sites never registry count. Proof Δlogits=0.
1. Verify incumbents on real Mini: 97 GQA shapes, 105 KV slots, 89 SDPA
   parity, 61/157 ternary/STE audit, 101/146/149 pull single-count,
   49 CCRL A/B (running), 14/83/84 ES guardrails. No new params.
2. Cheap direct wins: 27 α-sweep frozen, 37 loopback readout, 103-vs-149
   balance A/B, 92 rejected if 103 wins, 106 local-CE aux (GR first),
   65 Hadamard block on Wo/Wdown, 60 INT4 declared sites, 62 schedule,
   116 prefix cache, 9 decode scheduler, 13+150 memory gates, 1 profiler.
3. Loss/RL infra: rollout+old-logp+group rewards → 74 base verify →
   71 objective → 77 credit (formula extracted) → 32/162 only specified;
   distill 3 teacher → 17 OPD; aux 36 then 78, 133 per-term, one at a time.
4. Structure trials one at a time equal params/tokens: 75 segmentation vs
   104 cluster-pull vs 101 incumbent; 85 spawn init; 99 demand signal;
   111 danger penalty only formula-verified.
5. Mixer/context surgery one at a time: 97 rolling SWA → 15 MLA migration
   trial → 95 parallel S6 channel; 8/31 rejected unless JD waives bindings;
   26/38/43 depth/credit last, mechanism read first; 4 Memo seq≥4096;
   35 KV bridge long-context only.
6. Optimizer/credit challengers: 44 ActGRA → 110 DFA → 106 credit form,
   exclusive per param set vs AdamW+62; 118 planner → 73 XOR 160 only
   proven OOM regime; 82 ES challenger disjoint scope.
7. Engine: 63 kernel parity/tok-s JD hardware → 40 challenger → 76 drafter
   → residency 70 XOR 102 XOR 107 only if nonresident, 11 placement after
   9 measurement; 57 bit-budget realloc only Fisher inputs real.
8. Harness/data/governance build-out §E + 22 data pipeline: eval family
   shared runner (19/24/109/144), store single authority
   (20/21/42/138/159), orchestration A/B (28/30/93/124/129 incumbent),
   WSP 39/41, prover 56. Never counted as model integration.

## Decisions only JD can make
1. Mixer: 97 incumbent vs 15 MLA migration vs 95 parallel S6 channel;
   waive no-KV-skip for 8 MoBA / SWA window / 117 commit? (recommend no)
2. Pull: balance owner 149 vs 103 vs 161; noise 103 vs 92; structure
   101 vs 75 vs 104; modulation 99/132-priors/142/145 any?
3. RL objective 71+77 vs 74; teacher for 3/17; reward formula 162/32 scope.
4. Quant: NVFP4 quarantine confirm (12 RHT/SR only); γ per-row vs per-tensor
   (61); act sites 60 vs 65 map; 57 realloc authority.
5. Optimizer: gradient lane stays? 44/110/106 credit trial order;
   73 vs 160 vs neither; ES 14 vs 82 scope split.
6. Engine residency: resident-only vs 70/102/107/11 offload owner;
   drafter 76 train budget; KV bridge 35 worth L effort?
7. Harness: embedder 21 learned vs hashing; ABRA coefficients 25;
   Lean scope 56; benchmark items 109; council rules 41; orchestration
   incumbent 129 vs 124/30/93/28 A/B winner-takes-all?
8. JD-own helps boundary: 39/42 inserted/gated forms count model only with
   separate approval; 111/133/142 formula extraction from source papers
   before any code (mechanisms unclear in map/audit, flagged in-row).
9. Unclear-mechanism reads before coding: 4,11,17,26,32,35,37,38,43,44,
   57,73,77,106,110,133,154,160,161,162 — paper text, not pack invention.
