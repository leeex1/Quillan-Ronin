# Merge Completeness Audit — 2026-12-21

**Prep only. No launch, no training, no Colab, no code changes to originals, no
adoption/push/publish/upload was done for this audit.** Read-only reconciliation
of records already in `~/workspace/quillan-v56-work/`.

JD record (Dec 21, 2026): merge only so far, merge not fully right, core never
trained. This file itemizes concretely what "not done right fully" means, then
gives a fix order executable after ternary core v3 (`ed42b82c`) in which every
step carries its own gate/kill condition and exact-hash approval point, so JD
never has to re-explain the design. Approval taps remain JD's; re-explanation
does not.

## Binding spec (the ruler)

- Four donors: **Phi-4 reasoning, Llama, Falcon, BitNet** (Qwen swapped out).
- **Full pre-training/memory modular transplant into Quillan geometry** —
  knowledge transplanted, not donor base/shape. Every donor module/token
  accounted.
- Own **union tokenizer 273,648**. Mini cap **0.7B** (union Mini
  **665,048,805**). Flagship JD cap **1.47B** vs header-verified
  **1,574,105,845** — unresolved. Dragon stays **Falcon3 geometry**, custom
  models first, longest fix.
- **Dense-pull** council, **ternary execution**, modules **direct,
  individually, activation-proven** (no packs/hooks/sidecars/registry claims).
- Done = **Quillan-style reasoning + near-100% out-of-domain talking accuracy**
  (generalization, not memorization). **13GB dataset additive**, not
  replacement, no larger set. **WSP after merge. Testing last.**
- Finish order Mini → Flagship → Dragon. Exact-hash JD approval per launch;
  an approval covers only that item.

Status key: **proven** / **partial** / **missing** / **name-only**.
Severity: **blocker** (done-definition cannot pass while true) / **major** /
**minor**.

## Plain verdict

What exists is **not a four-donor full-memory transplant**. It is an owner
backbone that is essentially a **Phi-4 slice** (alignment cos 0.9991 vs Llama
0.7196, BitNet 0.7263, Falcon 0.7781 — `core-audit-2026-12-20.md:20`), plus
**small capped deltas**: Phi-4 FFN α0.02, Llama attention α0.02, Falcon
embed/head α0.05 each on exact rows only, council-seat `lora_A` direction
seeds α0.02 (`modular-4donor-bind-report-2026-12-19.md:7-10`). BitNet
contributed **no backbone module at all** in the modular bind — only seat
seeds and (later) union-row deltas. Donor norms were never transplanted
(per-layer LayerNorms sit at init), the council gate is exactly zero in the
checkpoint, 64 aux modules sit at init, late layers are bias-dominated, and
the core (LN/bias/gate) was frozen in every run until the Dec 20–21 ternary
work moved it by ~4e-5 RMS. Measured consequence: CE ~5.84 like-for-like,
OOD-50 **0.0%**, looping **9/9** at every probe through ternary v2 step 425
(`union-mini-ternary-v2-interim-2026-12-21-0753EST.md`). Ternary conversion
itself is proven (shock 0.0761 nat, arm B); capability is not. The merge is
the unfinished part, exactly as JD said.

Two merge machines before the modular bind also did not deliver full memory:
BDC (ran on PC) delivered ≈96% Phi-4 / ~2% BitNet / ~2% Llama / 0.04% Falcon
backbone after a 3072→896 crush fit on ≤384 calibration tokens
(`merge-math-audit-2026-12-19.md:27,82`); the corrected exact-map merge found
**every nonzero backbone α destroys CE (+2.65 to +3.26 nat)** and chose
backbone α=0.0 (`donor-merge-corrected-report-2026-12-19.md:51-52,79`).
So "merge" today = owner/Phi-slice backbone + garnish deltas, by measured
gate, not by oversight alone: naive donor-weight blending into 896-wide
geometry is proven destructive. Completing the merge therefore means
module-by-module transplant **plus core training that binds it**, not bigger
alphas.

---

## 1. Per-donor accounting (module/token: accounted or not)

Donor geometries (from `donors/*/config.json` on VM) vs Mini
(24L / hidden 896 / FFN 4864 / vocab 273,648 / tied head):

| Donor | Layers | Hidden | FFN | Vocab | Head | Notes |
|---|---:|---:|---:|---:|---|---|
| Phi-4 reasoning | 32 | 3072 | 8192 | 200,029 | — (chat specials) | partial rotary 0.75, LongRoPE, silu |
| Llama-3.2-1B-Instruct | 16 | 2048 | 8192 | 128,256 | tied | head_dim 64, llama3 RoPE θ500k |
| Falcon3-1B (Base?) | 18 | 2048 | 8192 | 131,072 | **untied** | head_dim 256, θ1,000,042 |
| BitNet-b1.58-2B-4T | 30 | 2560 | 6912 | 128,256 | tied | relu², attn/ffn sub-norms, native ternary |

Every donor is wider and differently deep than Mini; **no donor tensor fits
Mini shape directly**. All transfer is projection/selection/blend, so
"accounted" below means: entered the artifact in some measured form, at what
strength, and what was dropped.

### 1.1 Phi-4 reasoning — partial, dominant by inheritance (blocker for "four-donor" claim)
- **Embeddings/head:** owner wte is Phi-4-tokenizer-identical (vocab 200,029,
  merges 199,742, ID mapping identical — modular bind report, tokenizer
  audit) and backbone align_cos 0.9991. Modular bind added Phi-4 embed delta
  α0.1 capped 0.35× row norm (`modular-4donor-bind-report-2026-12-19.md:7`).
  Status: **proven present, but as inheritance, not as one-of-four transplant.**
- **Layers:** 32 donor layers → 24 Mini layers via index selection in earlier
  machines (8 layers dropped, no blending at populate —
  `merge-math-audit-2026-12-19.md` §1.8); modular bind kept owner layers and
  blended deltas per mapped layer. Dropped-layer knowledge: **missing**,
  never accounted layer-by-layer.
- **FFN:** gate/up/down neuron-selected (top-4864/8192 by norm product in BDC;
  modular bind neuron-selected, norm-matched α0.02). ~40% of FFN neurons
  dropped by selection; α0.02 means 98% owner. Status: **partial**.
- **Attention:** no Phi-4 attention delta in modular bind (Llama got
  attention). Owner attention is Phi-slice-derived (head select 14/24 q,
  2/8 kv, head_dim leading-slice `:64` of 128 — RoPE pair breakage flagged
  `merge-math-audit-2026-12-19.md` §1.8/§3). Status: **partial, damaged
  rotary structure unrepaired**.
- **Norms:** donor RMSNorm gains **not transplanted**; Mini ln_1/ln_2 at init
  (see §3). BDC folded ln into weights ×1.852 and set ln=1.0, unmeasured
  post-fold RMS. Status: **missing**.
- **Tokenizer rows:** 200,029/200,029 covered in union; 24 specials
  (200005–200028) had no embedding rows until union resize. Status: **proven
  coverage; row content for the 24 = projected, norm-forced (see §2).**

### 1.2 Llama-3.2-1B-Instruct — partial (major)
- Identity hash-verified in VM (`1ff795ff…`,
  `donor-merge-corrected-report-2026-12-19.md` preflight). **Proven donor.**
- **Attention:** q/k/v/o projected, kv head-selected, norm-matched α0.02
  (modular bind :8). head_dim 64 matches Quillan — the one clean geometry
  match. 16→24 layer mapping by index. Status: **partial** (α0.02 garnish;
  no per-layer retention probe).
- **FFN:** no Llama FFN delta in modular bind (Phi-4 got FFN). Llama
  instruction FFN knowledge: **missing** from Mini artifact. (In the
  Llama-geometry proof body it was copied exact-shape and CE was 3.8842
  slice — proof pattern only, donor shape adoption forbidden as final.)
- **Embeddings/head:** exact rows 103,245/128,256 in pre-union artifact;
  25,011 donor-only tokens dropped silently by exact-row mapping in modular
  bind (report :40), later given union rows (primary donor for 25,011 new
  rows, §2). Tied head, so no Falcon-style conflict. Status: **partial**.
- **Norms/bias:** norms not transplanted; donor has no biases
  (`attention_bias:false`, `mlp_bias:false`). Status: **missing (norms)**.
- **Council:** seats 9–17 `lora_A` α0.02 seed only; `lora_B` owner.
  Status: **name-only as knowledge** (direction seed, near-init magnitude).

### 1.3 Falcon3-1B — partial, identity unconfirmed (blocker until confirmed)
- **Base vs Instruct unconfirmed:** records say "Falcon = Falcon3-1B-Base
  (JD confirm still owed; shapes identical)"
  (`donor-merge-corrected-report-2026-12-19.md:17`;
  `falcon-fix-training-bind-prep-2026-12-19.md:99`). VM `donors/falcon/
  config.json` shows `tie_word_embeddings:false`, eos 11 — consistent with
  either variant; **config alone does not settle it**. Until JD confirms or
  a hash-vs-HF-revision check is run, every Falcon-derived claim carries an
  identity caveat. Status: **missing verification**.
- **Tied/untied issue (root-caused, fix partial):** Falcon is untied — embed
  median row norm 2.2977, lm_head median 3.5549, embed↔head row cosine mean
  **0.0053 (orthogonal)** (`falcon-fix-training-bind-prep-2026-12-19.md:21-26`).
  Averaging embed+head into Quillan's tied head corrupted both (CE 9.3014,
  looping commas, donor-geometry run). Fix in modular bind: embed and
  lm_head as **separate capped deltas α0.05 each, never averaged, exact rows
  only** (77,988/131,072 = 59% of Falcon vocab; modular bind :9). Measured:
  destruction fixed (Δheld ≤+0.008 at α≤0.1), **no CE gain alone**
  (falcon-fix prep :48-49). But a tied head still cannot hold two orthogonal
  knowledges: input-embedding knowledge and output-head knowledge are forced
  into one matrix at α0.05 each. Status: **partial — bug avoided, knowledge
  not actually housed**. Untying Mini head = +245M params, breaks 0.7B cap;
  not proposed. The honest options are in fix step F4.
- **Layers/FFN/attention:** no Falcon backbone delta in modular bind (18L,
  head_dim 256 vs Mini 64 — worst geometry match). Status: **missing**.
- **Tokenizer rows:** 53,084 donor-only tokens pre-union (largest gap);
  union primary donor for 48,605 new rows + α0.05 co-deltas on 4,479
  (`union-tokenizer-bind-report-2026-12-19.md:14`). Status: **partial**.
- **Council:** seats 26–33 seed only. **Name-only as knowledge.**

### 1.4 BitNet-b1.58-2B-4T — mostly missing from Mini (blocker for "four-donor" claim)
- **Backbone/FFN/attention/embeddings:** **no BitNet module delta in the
  modular bind at all** — assignment gave BitNet "ternary/STE expert
  knowledge + seats 18–25" (falcon-fix prep, modular design), and the run
  list (modular bind :7-10) contains no BitNet backbone item. BitNet's
  pre-training memory is therefore **not in the Mini artifact** except:
  seat `lora_A` α0.02 seeds, union-row co-deltas (primary for only 3 new
  rows; α0.05 capped deltas on 25,008 rows — union report :14), and the
  ternary execution design itself.
- **Scale-direction resolved:** effective weight = ternary / weight_scale
  (divide verified; BDC multiplied — wrong by scale², scales ~0.96–2.16).
  Any future BitNet transplant must use divide. Status: **proven fact,
  unused for transplant**.
- **Activation mismatch unaddressed:** BitNet uses relu² + attn/ffn
  sub-norms; Mini path is silu/SwiGLU-shaped. No record of sub-norm or
  relu² knowledge transfer. Status: **missing**.
- **Tokenizer:** shares Llama vocab (128,256; same 103,245 exact /
  25,011 donor-only). Union coverage proven; row content partial (§2).

### 1.5 Cross-donor accounting gaps
| # | Gap | Spec | Evidence | Status | Severity |
|---|---|---|---|---|---|
| G1 | No per-donor module/token accounting table reconciled 100% | every module/token accounted | checklist §2 test listed as required, not done (`spec-vs-code-checklist-2026-12-20.md:47` PARTIAL) | missing | blocker |
| G2 | No donor-knowledge retention probes per donor vs teacher | full memory transplant | checklist §2; CE 5.84, OOD 0% is the only capability readout | missing | blocker |
| G3 | No donor ablation (remove each contribution, measure ΔCE/OOD) | modular = each donor load-bearing | checklist §2 test; modular bind gate-off probe showed gate, not donors, drove ΔCE | missing | major |
| G4 | Backbone α>0 exact-map blend destroys CE; α=0 chosen | transplant into geometry | corrected merge :51-52 | proven negative | blocker |
| G5 | BDC composition 96/2/2/0.04, ≤384-token calibration, double ternary quant, RoPE slice | equal four-donor knowledge | merge-math audit §0-§1 | proven flawed | major |
| G6 | Oscillator pre-merge: spec'd pre-merge full spectrum; shaping at approved gains hurt (+0.332 CE proof body); OFF in current runner | oscillator pre-merge | checklist §7 DECLARED-OFF; inventory v3 contradiction #6 (`full-moving-parts-inventory-v3-2026-12-21.md:68`) | name-only/OFF | major |

---

## 2. Union tokenizer + synthetic rows

- **Tokenizer itself: proven.** Union vocab 273,648 own Quillan IDs, existing
  0–200,028 preserved, new 200,029–273,647 donor-priority
  (phi4>llama>bitnet>falcon), merges union 431,397, coverage 100% all four
  donors zero dropped, roundtrip pass
  (`union-tokenizer-bind-report-2026-12-19.md:7-8`). Mini params
  665,048,805 ≤ 0.7B proven; headroom 34,951,195.
- **Row-count reconciliation (two numbers, both right):** donor-only tokens
  beyond the Phi-4 tokenizer = 273,648 − 200,029 = **73,619**. Embedding
  rows added = 273,648 − 200,005 = **73,643** (the extra 24 are Phi-4
  specials 200005–200028 that had tokenizer IDs but no rows). Added params
  73,643 × 896 = **65,984,128** = 9.92% of the model. Live-vs-header gap:
  665,048,805 header vs 662,221,883 live (dead-param gap 2,826,922, carried
  from pre-union artifact; union report stage 1).
- **"Synthetic rows" — evidence conflict, reconciled here:** core audit calls
  rows 200005+ "scaled-mean init, not donor rows," RMS exactly 0.0633–0.0634
  every row vs 0.09–0.24 native (`core-audit-2026-12-20.md:45`). The builder
  (`union_tokenizer_bind_run.py:123-181`) shows primary-donor **projected**
  rows (Phi-4 24 / Llama 25,011 / BitNet 3 / Falcon 48,605) + other-donor
  α0.05 capped deltas, then **every row norm-forced to exactly the owner
  median norm 1.8964** (1.8964/√896 = 0.06335 RMS — the uniform RMS is the
  norm-forcing, by construction). Mean-row fallback existed for missing
  rows; missing count was 0 (union report :14). So: **direction is
  donor-derived (alignment cos only 0.72–0.79), magnitude is synthetic and
  uniform, and because the head is tied these 73,643 full-median-norm rows
  compete in every softmax** — measured gate0 regression Δheld +0.3726 CE
  and fibonacci looping at union step0 (union report stage 2); bias −30 mask
  moved CE only 6.3120→6.3065, so softmax steal is not the main cause;
  new-row **input** embeddings perturbing hidden states + unlike
  tokenization confound the comparison (union logit-mask report). New-row
  norm mean stayed 1.8964 at every later probe — rows barely moved in binds.
  Status: **partial** (IDs/coverage proven; row knowledge weak, magnitude
  synthetic, training barely moved them). Severity: **major**.
- **Runner vocab bug (historical, must stay fixed):** `colab_runner.
  VOCAB_SIZE=200005` silently collapsed union IDs ≥200005 to token 200000 in
  prior union evals/training batches (union like-for-like report). Any fix
  step touching union data must assert new-row input IDs >0 in batches.
- **Merges ordering caveat:** some donor-only strings encode as subwords
  where merge order splits (union report stage 0) — every donor token has
  an ID/row, but encoding does not always emit it. Status: **partial**,
  minor.

## 3. Zero / near-init tensors (the untrained core)

All from `core-audit-2026-12-20.md` (union artifact 487e3db4…, 7,481 tensors,
665,048,805 params, hidden 896, 24L), unless noted:

| # | Tensor set | Evidence | Status | Severity |
|---|---|---|---|---|
| Z1 | `moe_gate` weight+bias, 24 layers | **48/48 exactly zero** (max-abs 0); council gate exists only as runner handwritten override 0.05, frozen every run (core-audit :24) | missing (never learned) | blocker |
| Z2 | ln_1/ln_2, 48 tensors | RMS 0.999–1.001, max \|w−1\| ≤0.0156 = init; ln_f RMS 0.645 (trained/sliced) — inconsistent (core-audit :28) | missing (never trained, donor norms absent) | blocker |
| Z3 | 64 aux modules | weights RMS 0.018–0.022 = initializer_range 0.02, zero biases: agentic, ccrl, routers, covenant, distill, dqso, e_ice, humility, ingest_gate, mamba_ssm, marta, mistral_gqa, mixture_of_depths (24), paradox, prompt_ware, bridges, finalizers, tristack gates, etc. (core-audit :31) | name-only (declared, untrained) | major |
| Z4 | `model.recirc_proj.weight` | exactly zero (core-audit :31-37); recirculation also config-OFF in runners | missing | major |
| Z5 | Experts lora_A/B | RMS ~0.003 near-init (core-audit :49); seat seeds α0.02 did not change magnitude class | partial | major |
| Z6 | Swarm A/B + clone_coupling | swarm RMS 0.00067 **identical all experts/layers**, coupling 0.1001 constant (core-audit :49) — no per-council differentiation | name-only | major |
| Z7 | Prism w_gate | RMS 0.0013–0.0018 near-init; prism averages 9 projections, no bucket assignment/consensus (checklist §6 MISSING routing) | name-only | major |
| Z8 | Core drift in bf16 SFT | drift **0.0** — core never moved (bf16 + tiny LR rounded away); ternary v2 core drift norm 0.0298 by step 425 = RMS ~4.8e-5 vs bias RMS up to 2.39 (v3 prep note diagnosis) | proven unmoved/negligible | blocker |

**Bias dominance (attractor mechanism, measured):** attn.c_attn weight RMS
0.010–0.019 (layer 23: 0.0031) vs c_attn.bias RMS 0.44–2.66; moe.c_fc weight
RMS 0.0047–0.0155 vs c_fc.bias RMS 0.19–0.69, layer 22: 1.55, layer 23:
**2.39** (core-audit :38-41). Donors have no such biases (all donor configs
bias-free) — these are owner/sliced-provenance constants. Large constant
offsets + small input-dependent weights → same tokens regardless of context
= looping. Bias-damping WSP was tried and killed (looping unmoved/CE
regression, v3 prep rejected levers) — so the fix is core training at
adequate LR (v3 lever), not another damping edit. Status: **proven defect,
fix in flight via v3, not yet proven fixed**. Severity: **blocker**.

## 4. Geometry mismatches (summary)

- Width crush 3072/2560/2048 → 896; FFN 8192/6912 → 4864 neuron-selected
  (~40% dropped); layers 32/30/18/16 → 24 index-selected (dropped layers
  unaccounted); kv heads selected; Falcon head_dim 256 → 64; Phi-4 partial
  rotary + LongRoPE vs Mini RoPE unreconciled; BitNet relu²/sub-norms vs
  silu path; donor RMSNorm eps 1e-5/1e-6 vs Mini LN at init.
- Exact-map donor-mean backbone at any α≥0.02: CE +2.65…+3.26, looping
  (corrected merge). Donor backbone direction cos≈0 vs owner at 9.21×
  (attn) / 20.75× (FFN) norm (falcon-fix prep, modular design) — averaging
  is mathematically the wrong combiner here; modular assignment + training
  bind is the spec'd path, but bind so far = 10 experts-only steps (CE noise
  −0.0007) and later experts/new-rows/loop-rows-only runs with core frozen.
  **The bind that would make modular knowledge real has never run at scale
  with the core unfrozen.** Status: **partial machinery, missing execution**.
  Severity: **blocker**.

## 5. Flagship cap discrepancy

- JD cap **1.47B**; header-verified **1,574,105,845** = **104,105,845 over
  cap (+7.08%)**. Proof body (Llama-geometry, meta-constructed)
  1,559,257,179; header−proof diff **14,848,666** (0.94%) unreconciled —
  pocket_dfa buffer 4,194,304 is a plausible part, 10,654,362 unexplained,
  no flag/aux subset in current code sums to the diff; no Flagship
  header/config on VM (falcon-fix prep, param reconcile; checklist §11
  CONTRADICTION; inventory v3 :71).
- Flagship backbone is exact-geometry Llama copy (16L/2048/8192) + ~2%
  garnish (merge-math §1.7) — i.e. donor shape, which JD ruled proof-pattern
  only, not final shape. Flagship therefore needs **both** cap reconciliation
  (cut ≥104.1M params or JD revises cap — JD decision, precomputed options
  in F7) **and** the same modular-transplant-into-Quillan-geometry treatment
  as Mini, at Flagship geometry. Status: **contradiction / missing**.
  Severity: **blocker for Flagship lane; does not block Mini**.

## 6. Dragon state

- Spec: Falcon3 geometry retained, trained to Quillan, custom first, longest
  fix. Evidence: Dragon/Falcon-body transplant **failed gate** (CE 9.3014,
  looping commas, 1,731,912,115 params in that body; artifact not saved —
  donor-geometry report :33,53). Falcon3-native Dragon numbers unverified,
  serving blank/prompt issue (checklist §11-§12; full prompt ~152k tokens vs
  deployed context, dragon-modelfile report Dec 18). Falcon identity
  (Base vs Instruct) unconfirmed (§1.3) directly blocks Dragon provenance.
- Status: **missing verify / failed transplant**. Severity: **major**
  (sequenced last by spec; no Mini impact).

## 7. Ternary exemptions

Stage-1 ternary proven in training path: 96 tensors, **357,826,560 params
(53.8%)** backbone attn+MoE exactly {-γ,0,+γ} per-row γ×1.35 + INT8
activations, zero fraction 0.2766, shock 0.0761 nat (ternary v2 interim).
Exempt declared, **307,222,245 params (46.2%) not ternary**:

| Exempt set | Share | Status |
|---|---:|---|
| Tied embed/head 245,188,608 | 36.87% | missing (declared exempt) |
| Prism | 3.83% | missing (declared exempt) |
| Expert rank-4 factors | 2.64% | missing (declared exempt) |
| Aux modules (OFF) | 2.57% | missing |
| Router/gate/bias/LayerNorm | remainder | missing (declared exempt) |

Whole-model strict-ternary claim **forbidden** until exemptions close
(checklist §1; inventory v3 :65). Packed trit+γ export: lib test exact,
no v2 bound export yet — **name-only** at artifact level. Severity:
**major** (spec says ternary execution; stage-1 is honestly half).

## 8. Modules OFF / inert counts

- Papers/modules: **21/172 (12%) can affect a training step; 151/172 (88%)
  cannot** — registry hooks default OFF, only 12/95 invoked in forward, 117
  identity telemetry (checklist §4; inventory v3 :70, with 87/64 vs 88/63
  source count discrepancy flagged, net 172).
- Prism 9-bucket assignment/consensus: **missing routing** (checklist §6).
  Swarm design 35×272M=9.52B virtual vs executed 516,216/expert (**527×
  gap**, checklist §8) and identical-RMS near-init (Z6). Governance
  system-level pre-execution: **name-only**, no runnable demo (checklist
  §9). Oscillator: OFF (G6). Council dense-pull mechanism proven executing,
  learned gate name-only (Z1).
- Inventory v3 total ≈13,178 distinct named parts is an **upper bound by
  name**, not active mechanisms (inventory v3 :19-22); v3 prep note repeats:
  "not everything, not active." Any "architecture active" claim today is
  false. Status: **name-only majority**. Severity: **blocker for
  architecture-complete claim; sequenced after core/merge by spec**
  (modules direct individually, activation-proven, stage by stage).

## 9. Capability readout (why all of the above matters)

OOD-50 baseline 0.0% (0/46 scored), non-looping 1/50 → 0/50 → 2/50 across
ternary v2 probes; looping 9/9 mini + 6/6 union; like-held CE worsened
under KD-from-self (5.9148 gate0 → 6.0214 step 425) while pooled pull held —
objective/LR failure, not diversity collapse (v3 prep diagnosis). Done
definition (Quillan-style reasoning + near-100% OOD talking, multilingual)
is **missing**, test set proven (checklist §3). 13GB additive dataset
(~149M unique tokens cleaned) exists as machinery; it has not yet been
allowed to train an unfrozen core at adequate LR — that is exactly the v3
lever (KD off, core LR 1e-5, shadow 5e-6, LoRA 5e-6).

---

## Fix order after v3 (sequenced; each step gated; no re-explanation needed)

Rules for every step: build copy only, originals untouched; config+lib+test
hashes verified before step 0; **JD exact-hash approval phrase required
before any training/merge execution** (prep/measurement configs also hashed
for record); kill = stop, report verbatim, no silent LR/scope escalation;
no adoption/push/publish/upload without separate exact approval; pooled
metrics only (pull rows ≥1000 assert, no `pulls[-24:]` path); OOD-50
overlap-0 assert; benchmarks last.

**F0 — Read v3 final gate before stacking anything.**
Gate: v3 final pass criteria as predeclared in
`union-mini-ternary-core-v3-prep-note-2026-12-21.md` (non-looping ≥2/3 both
encodings primary+secondary, OOD > gate0, CE ≤ gate0+0.05 all four, pull in
floors, ternary audit pass, params/specials exact).
Kill/branch: PASS → bound artifact is the F2+ starting point, hash recorded.
FAIL → start F2 from fresh ternary conversion of union base 487e3db4 +
step90 floor (gate0 CE 5.9148 must reproduce, shock ≤0.15 nat) — never from
a KD-degraded or intermediate checkpoint. No new approval needed to *read*
the gate; F2 execution needs its own hash.

**F1 — Donor identity + accounting ledger (prep/measurement, no training).**
Build the G1 table: per donor × {embed, head, attn q/k/v/o, FFN gate/up/down,
norms, biases, layers mapped/dropped, tokenizer rows exact/union/dropped,
council seats} × {entered artifact? α/cap/selection rule, params touched,
params dropped}. Resolve Falcon Base-vs-Instruct by hash-vs-HF-revision
check on VM donor files (no download without JD approval); if hash check is
inconclusive, the ledger marks Falcon identity **JD-confirm-owed** and F4
Falcon work stays blocked — everything else proceeds.
Gate: ledger reconciles 100% of donor tensors (entered + dropped = donor
total, per donor); counts script-verified, not hand-typed.
Kill: any donor tensor unaccounted → ledger not done, do not proceed to F3.
Approval point: config hash for record; JD tap only if a donor re-download
is proposed (spend/license).

**F2 — Core completion bind (the never-run training).**
Train with core unfrozen at adequate LR on the 13GB additive mix (60% SFT
completion-masked / 20% text / 20% union replay as in v3), KD off (teacher =
broken self is proven anchor), ternary stage-1 retained, dense-pull 34,
modules OFF declared. Scope must include: ln_1/ln_2/ln_f, attn/FFN biases,
moe_gate (init at handwritten 0.05, then learned), experts, new union rows,
loop rows; LoRA targets must include moe.c_fc (bias-dominated FFN had no
LoRA in v2 — v3 note diagnosis #4) or explicitly declare why not.
Gate/kills: inherit v3 probe/kill set verbatim (CE like-held > gate0+0.15
two consecutive probes = kill; pooled pull drop >0.05 either ruler; LN drift
>0.05; bias RMS drift >0.05; flips =0/100 steps; OOD regress >10pts ×2;
step-1 core drift nonzero assert; new-row input IDs >0 assert in training
batches). Final pass = v3 final criteria. 
Approval point: **exact config hash + approval phrase before launch**;
venue Colab credits first, better-GPU retry only with no session active,
one bounded try/class (v3 prep venue rule).

**F3 — Per-donor retention + ablation probes (measurement).**
For each donor: knowledge-retention probe set (donor-native prompts scored
in union encoding) + ablation arm removing that donor's delta/seat
contribution, ΔCE/ΔOOD measured pooled. This converts G2/G3 from missing to
numbers and tells F4 where transplant is actually load-bearing vs garnish.
Gate: probe sets overlap-0 vs training/gate prompts (assert); ablation
deltas reported with slice-vs-full protocol declared (32/32 seq512 GPU
preferred; CPU 2+2 slice declared deviation, never silently compared to
full-pipeline CE).
Kill: ablation Δ ≈ 0 for a donor → that donor is declared garnish in the
ledger; F4 must fix that donor specifically, not raise global α.
Approval point: hashed measurement config for record.

**F4 — Modular transplant completion, one donor-module at a time.**
Order by measured gap: (a) BitNet backbone module (currently absent —
attention or FFN assignment with divide-by-weight_scale, relu²/sub-norm
handling declared, norm-matched, α swept {0, 0.02, 0.05} with CE gate, not
hardcoded); (b) Llama FFN + Phi-4 attention (the two unassigned backbone
modules); (c) donor norms transplant or trained-norm proof (LN must leave
init by measurement, not assertion); (d) Falcon: separate embed/head deltas
retained, exact+union rows, α sweep, identity confirmed in F1 first;
(e) union-row magnitude: renormalize new rows to a swept fraction of median
norm (0.1–0.35× candidates from union report) **or** keep median norm and
prove by gate — pick by measured gate0, predeclared in config, not by
preference. Each sub-step is its own exact-hash config; backbone α>0.05
requires the sweep to pass ΔCE ≤+0.05 both held/anchor + non-looping first
(corrected-merge cliff is the prior).
Gate per sub-step: Δheld ≤+0.05 AND Δanchor ≤+0.05 AND non-looping AND
finite AND specials/params exact AND pull ≤0.25; then short bind (F2 recipe,
reduced steps) must not regress OOD/looping vs F2 result.
Kill: any sub-step failing gate twice at descending α → that module declared
**not transplantable by weight delta** in ledger; knowledge route becomes
training-data/distillation lane in F5, honestly labeled — no third silent
retry, no α escalation.
Approval point: exact hash per sub-step (a)–(e); JD taps each, design is
already written here.

**F5 — Bind at scale + done-definition climb.**
Longer additive training (13GB, no larger set) on the F4-completed artifact,
core unfrozen, until done-definition gates move: OOD-50 rising toward
near-100%, 48-token non-looping ≥2/3 both encodings as floor not ceiling,
multilingual prompts in OOD set scored separately. Freeze core only when
reasoning/talking normal (JD rule); freeze is a measured event (drift +
OOD + looping logged), not a schedule date.
Gate/kills: F2 kill set + OOD plateau rule predeclared in config (e.g. two
consecutive full probes with OOD Δ=0 and CE Δ≥0 → stop-report, next lever
is a new hashed config, never silent continuation).
Approval point: exact hash per training segment; segment length predeclared.

**F6 — Modules direct, individually, activation-proven (stage by stage).**
Prism 9-bucket assignment/consensus, oscillator pre-merge at re-swept gains
(approved gains proven harmful — gain sweep is part of the step), swarm
per-council differentiation (identical RMS must break), governance
pre-execution demo, then paper/module list in denominator order (172 audit
surfaces first, inventory v3 names after semantic dedupe — 13,178 is an
upper bound, not a worklist). Each module: enable → forward/loss changes
beyond noise; disable → test fails; count reconciled direct/hook/telemetry/
stub. Declared OFF until proven; architecture-active claim forbidden until
then.
Gate per module: activation test + no CE/OOD/looping regression vs F5
artifact at same protocol.
Kill: module inert or regressing → stays OFF, declared, next module; no
bundling modules to hide a failure (all-on over-concentration already
measured, inventory v3 :67).
Approval point: exact hash per module batch (batch = one module unless JD
approves a named set in the hash).

**F7 — Flagship reconcile, then Flagship transplant.**
Precomputed options for JD tap (no re-explanation): (i) cut ≥104,105,845
params to meet 1.47B cap (aux/prism/expert trims itemized in config, header
count asserted ≤cap pre-launch); (ii) JD revises cap to header number with
public surfaces corrected to one canonical number; (iii) rebuild Flagship
geometry to fit 1.47B with modular transplant (F4 recipe at Flagship dims).
Reconcile the 14,848,666 header-vs-proof diff from a Flagship header tensor
table (PC copy to C: if VM lacks it) before any Flagship training.
Gate: param count from checkpoint header asserted ≤ cap; donor-shape
Flagship body not adopted as final (proof pattern only).
Kill: cap unreconciled → Flagship training does not launch; Mini lane
unaffected.
Approval point: JD picks (i)/(ii)/(iii) by tapping the hashed config that
implements it.

**F8 — Dragon (Falcon3 geometry, custom first).**
Prereqs: F1 Falcon identity confirmed; Mini done-definition met (finish
order). Falcon body with untied head housed correctly (Dragon geometry can
hold embed+head separately — the Mini tied-head compromise does not apply),
council/prism graft bounded (prism w_gate ×0.002 lesson), full-prompt
serving proven (rendered token count = full prompt, BPE parity, prefill/KV
parity — checklist §12 tests).
Gate: gate0 CE/looping vs Falcon-native baseline declared in config;
identity eval with minimal anchor prompt if identity-in-weights route taken.
Kill: looping or ΔCE >+0.10 at gate0 → stop-report, no graft stacking on a
failed body (Dec 19 lesson).
Approval point: exact hash; longest fix, sequenced last by spec.

**F9 — WSP after merge, then testing last.**
Only after F4/F5 merge-complete artifact exists: WSP edits logged (tensors
changed count/%), before/after CE+OOD+looping pooled, beat donor
repository/model-card baselines or declare no-pass; no adoption without gate
pass. Benchmarks (ARC/MMLU/etc., official slices, config hash logged) only
after done-definition passes. Ternary exemption closure (embed/head, prism,
experts, aux) is its own hashed stage here or in F6 — whole-model ternary
claim only when audit shows 100% of claimed scope {-γ,0,+γ} + packed export
reconstruction exact.
Approval point: exact hash per WSP edit set and per benchmark run.

## Honest unknowns

- **F:/E: drives unreadable** from service session (Lexar 1.86TB, ~337GB
  exports, Formal Papers originals, PC donor originals/checkpoints/.qlon):
  PC-side merge provenance (exact BDC builder revision, chunk-resume mixing,
  gate0 protocol/prompts, U_H variance captured, post-fold RMS) unverifiable
  here (merge-math §6; inventory v3 :26,83).
- Falcon Base vs Instruct: unconfirmed (§1.3). Phi-4 exact HF revision/
  license and donor revisions generally: not independently re-verified in
  workspace records (finish1 donor audit).
- Flagship header/config absent on VM; 10,654,362 of the 14,848,666 diff
  unexplained (§5). Dragon native numbers unverified (§6).
- Inventory v3: 9 image-only PDFs (OCR needed) + 1 corrupt zero-byte PDF
  unread; ~174k quillan-papers draft files censused not rowed; Masterfile/
  Ultima are early-2025 historical strata, canon wins on conflict
  (inventory v3 :3,24-28). Module denominator beyond the 172 audit surfaces
  is therefore a floor/upper-bound pair, not an exact count.
- Whether modular weight-delta transplant can ever carry "full memory" at
  896 width is **unproven** — F3/F4 are designed to measure it donor by
  donor, with the distillation/data lane as the honest fallback (F4 kill
  rule), not assumed.
- v3 outcome unknown at audit time (ternary v2 interim last probe step 425,
  OOD 0%, looping 9/9); F0 branch covers both outcomes without new design
  work.
- Slice-vs-full CE comparability: many gates ran CPU 2+2 seq512 slices vs
  32/32 GPU protocol (declared deviations); deltas within a harness are
  valid, cross-harness absolutes are not.

## Evidence index (primary)

- `core-audit-2026-12-20.md` — zero gate :24, LN init :28, 64 aux :31,
  bias dominance :38-41, union rows :45, experts/swarm :49, verdict :61.
- `spec-vs-code-checklist-2026-12-20.md` — ternary §1 :30-32, donor §2 :47,
  done §3, modules §4 :75-77, prism §6 :105, swarm §8 :129, caps §11
  :159-167, sequence :232.
- `full-moving-parts-inventory-v3-2026-12-21.md` — header :1-28, totals
  :39-53, contradiction/fix list :62-80, unreadable :82-88.
- `union-mini-ternary-v2-interim-2026-12-21-0753EST.md` — shock 0.0761,
  step 425 probe, OOD 0%, looping 9/9.
- `union-mini-ternary-core-v3-prep-note-2026-12-21.md` — KD-self diagnosis,
  LR allocation, gates/kills, rejected levers.
- `modular-4donor-bind-report-2026-12-19.md` :7-10, :40 — what actually
  entered the artifact; tokenizer gap.
- `union-tokenizer-bind-report-2026-12-19.md` :7-8, :14 — union coverage,
  new-row primary donors, norm-forcing.
- `donor-merge-corrected-report-2026-12-19.md` :17, :51-52, :79 — Falcon
  identity owed; backbone α cliff; merge verdict.
- `merge-math-audit-2026-12-19.md` §0-§6 — BDC 96% composition, calibration,
  RoPE slice, double quantization, unknowns.
- `falcon-fix-training-bind-prep-2026-12-19.md` :21-26, :48-49, :99 —
  untied orthogonal head, fix measured, identity owed, param reconcile.
- `donor-geometry-transplant-report-2026-12-19.md` :33, :53 — Llama proof
  body CE 3.8842; Falcon/Dragon gate fail.
- `finish1-donor-audit-report-2026-12-18.md` — donor provenance gaps, F:
  unverifiable, geometry mismatch of oni script.

*No inflation: Mini cap, union tokenizer/coverage, dense-pull mechanism,
ternary stage-1 conversion, OOD test set, and process gates are proven.
Full four-donor memory transplant, core capability, most modules, Flagship
cap, Dragon, whole-model ternary, WSP stage, and benchmarks are not done.
This audit claims no completion.*
