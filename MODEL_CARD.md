---
language:
- en
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
tags:
- text-generation
- conversational
- custom_code
- quillan_ronin
- quillan_ronin_oni
- mixture-of-experts
- bitnet
- ternary-quantization
- multimodal
- image
- audio
- video
datasets:
- CrashOverrideX/QuillanTrainingdata
base_model:
- microsoft/Phi-4-mini-reasoning
- meta-llama/Llama-3.2-1B-Instruct
- microsoft/bitnet-b1.58-2B-4T
- tiiuae/Falcon3-1B-Instruct
base_model_relation: merge
# Note: donors are Phi-4m + Llama + BitNet + Falcon3 and contribute to Flagship/Mini as a group. Mistral/Mixtral MoE is conceptual lineage only (research origin for historical sparse-routing experiments, superseded — the current council is dense-pull, all 34 experts on every token, no top-k/sparse routing) — no Mistral weights were transplanted.
---

<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: top-k routing (dense-pull all-34 canonical); fixed swarm rank (rank tunable); 9B/900k swarm (9.52B canonical); over-cap geometry (Mini 0.6B/Flagship 1.47B caps).


> **Spec sync (Dec 24, 2026):** Canonical design set resolved (12 contradictions, stale-doc sync): dense-pull factory flow, 9.52B swarm, caps Mini 0.6B/Flagship 1.47B hardware-law, tier law C0 above C1-C34, compound turbo, QT 85%. See `docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md` in the GitHub repo. Spec sync only — no capability/merge claim change.


| | |
| :--- | :--- |
| **This repo** | Component repository in the Quillan-Ronin ecosystem. |
| **Canonical package** | Three deployed/exported models: **Quillan-Ronin Flagship (`1.574B` — `1,574,105,845` params, hidden 2048, FFN 8192, header-verified Dec 19, 2026; native `QuillanRoninOni` 16L GQA, `200,005` union vocab)**, **Quillan-Ronin Mini (`0.6B` native `QuillanRoninOni` 24L GQA, `200,005` union vocab)**, and **Quillan-Dragon (larger variant, native numbers unverified, historical artifact)**. |
| **Donor design** | Flagship and Mini: **4-donor closed-form WSP** (`Phi-4-mini-reasoning + Llama-3.2-1B + BitNet-b1.58-2B-4T + Falcon3-1B = Quillan`, zero gradient/backprop, zero donor runtime wrapper; supersedes archived legacy Qwen v3). Dragon: larger variant, native numbers unverified; historical Falcon3/Ollama artifact. |
| **Canonical source & ranks** | Active ONI source: `03 - Training & Model/quillan_v5_4_oni.py` + `03 - Training & Model/scripts/oni_v2_config.py`. Locked ONI v2 defaults: `expert_rank=4`, `swarm_rank=4` (`eggroll_rank` tracks `swarm_rank=4`), `lora_alpha=16.0`, `prism_rank=16` (saturation path: `expert_rank=8/16/32`, `swarm_rank=8/16`). |
| **Reading the scores** | The 95–100% table in the root README is **Track A** — the Quillan harness on a third-party frontier base, not a Quillan checkpoint. **v5.5 native Track B measured 2026-12-16: Mini held-out CE 5.5117 / PPL 247.6 / lm-eval 0.128 (limit=100); Flagship CE 3.66983 / PPL 39.2453 / lm-eval 0.148 (limit=100). Both pipeline-done, NOT converged; generation repetitive; target PPL ≤7 not yet reached.** The `2026-12-01` table below is clearly preserved as the archived legacy Qwen-donor baseline. |
| **Historical framing** | Edo period, rōnin and bushidō are real Japanese history and ethics — not roleplay, game mechanics, or fantasy lore. |
| **Canonical docs** | [Root README](https://github.com/leeex1/Quillan-Ronin#readme) · [Fleet model cards](https://github.com/leeex1/Quillan-Ronin/blob/main/docs/MODEL_CARDS.md) |

### 📋 Scope Card — Tracks & Acceptance Separation

| Dimension | Definition | Current v5.5 Phi-4 Status |
| :--- | :--- | :--- |

## Canonical numbers (Dec 19, 2026 audit-corrected)
- Mini: 0.6B — 599,064,677 params, hidden 896, 24 layers, FFN 4864, vocab 200,005, 34 experts rank 4, MoE scaling 0.05. Held-out CE 5.5117 / PPL 247.6 — not converged, target PPL ≤7.
- Flagship (main): 1.574B — 1,574,105,845 params, 16L, hidden 2048, FFN 8192, vocab 200,005 (header-verified Dec 19, 2026), current v5.5 — CE 3.66983 / PPL 39.2453. Canonical target 3B main.
- Dragon: larger variant, native numbers unverified.
- Council: C0 QUILLAN orchestrator + C1-C34 expert personas. Dense-pull MoE — all experts every token, no sparse top-k routing.
- Swarm: 35 swarms × 272M = 9.52B virtual agents (design/virtual budget; executed per-expert adapter 516,216 params, sampled population 30).
- Historical numbers elsewhere in this repo (1.2B/0.5B/1B, PPL ~8, tok/s figures, Gumbel/top-k routing) are superseded history, not current architecture.

> **Audit corrections (Dec 19, 2026) — canonical honesty block.** Where older sections below conflict with this block, this block wins; older text is historical/design unless labeled measured.
> - **KV cache (corrected):** Mini GQA 14Q/2KV, 24L = **12 KiB/token** (48 MiB@4k, 1.5 GiB@128k, 24 GiB@2M). Flagship 32Q/8KV, 16L = **32 KiB/token** (64 GiB@2M). Earlier 84/168 GiB and 72/144 GiB figures used wrong geometry — superseded.
> - **Swarm:** 35×272M=9.52B is the **design/virtual budget**, not executed parameters. Executed per-expert adapter params: 516,216 total (172,032 trainable); sampled ES population 30. Claims below stating 9.52B as deployed/executed are design language.
> - **Context:** enforced cap **4096**, trained/eval 1024, 128k finish definition, **2M aspiration** (no RoPE scaling in checkpoint). 2,097,152 / 1M+ / infinite figures below are spec/aspiration, not current capability.
> - **Ternary scope:** prism + recurrence-gate ternary in forward; **backbone BF16** (357.8M ternary-constrained values stored BF16, no packed storage in shipped checkpoint). "Ternary everywhere" below is overstated.
> - **Council gate:** shipped checkpoint moe_gate is exactly 0 — council contributes 0 by default until hand-written gate enabled (flag OFF default in shipped code; fix in progress Dec 19). Expert train/eval mismatch is a known default bug under fix.
> - **Benchmarks:** Big Boy Track-A cells are **presentation arithmetic / pending re-test — do not quote** (incl. ARC-AGI-3 "99s", unverified, no artifact). 900-probe leaderboard/HLE cells: **unverified, no provenance artifact**. Dragon PPL 4.4029 / 73% / 59% / tok/s: **historical quick-run, unverified**; Dragon native numbers unverified.
> - **Tokenizer:** embed 200,005 rows; tokenizer added-token ids reach 200,028 (out-of-embedding) — known bug, specials table being canonicalized. Do not emit ids ≥200,005.
> - **Flagship size:** 1,574,105,845 from PC header Dec 19; residual 191,417,077 not yet header-verified on VM — treat exact total as PC-header-sourced. 1.36B/1.4B labels superseded.
> - **License:** Apache-2.0 claimed in docs; GitHub detection NOASSERTION — root LICENSE governs, detection mismatch known.
> - Rank-8 / tok/s / stale-date figures below are historical unless in canonical block. Mini live unique params 596,237,755 (599,064,677 incl. dead tensors).
| **Track A (Harness on Frontier Base)** | Quillan 34-Council / 9-Vector Prism prompt-and-orchestration layer driving third-party frontier models. **Never a measurement of native Quillan weights.** | Separate harness track |
| **Track B (Standalone Native ONI Weights)** | Local `QuillanOniForCausalLM` / `QuillanRoninOni` weights synthesized via 4-donor closed-form WSP (`Phi-4-mini-reasoning + Llama + BitNet + Falcon3`, `200,005` union vocab). | **v5.5 IN PROGRESS** (archived legacy Qwen v3 baseline labeled below) |
| **Structural Acceptance** | Model loads cleanly, `200,005`-token union vocab resolves, `dense_pull` 34-Council + `expert_rank=4` / `swarm_rank=4` / `prism_rank=16` graph executes with finite logits. | **PASS** (Mini & Flagship v5.5 pairwise checkpoints forward-smoke verified) |
| **Capability Acceptance** | Empirical held-out `<think>` reasoning, math, code, chat, and QLON parity evaluations on v5.5 checkpoints. | **MEASURED 2026-12-16, not converged** — Mini CE 5.5117/PPL 247.6/lm-eval 0.128; Flagship CE 3.66983/PPL 39.2453/lm-eval 0.148; PPL ≤7 target not reached; backbone-scope training in progress |


# Quillan-Ronin v5.5 — Canonical Unified Sovereign (historical v5.4.0-oni body superseded Dec 17, 2026)

**Retires v8.1 / v5.3.1** — Canonical version `v5.5` (Dec 17, 2026); `v5.4.0-oni` historical (see `LINEAGE.md`). This is the correct, unified build.

> [!IMPORTANT]
> **Scope — read this before quoting any number in this card or the root README.** The shipped canonical package is the **three-model fleet** (Flagship, Mini, Dragon). This card describes the **native ONI architecture / from-scratch lineage** implementation, which is not itself a shipped product. The large 95–100% "Comprehensive Benchmark Table" in the root README is **Track A**: the Quillan Cognitive Harness driving third-party frontier base models. It is **not** a measurement of these weights, and not a measurement of any Quillan-owned checkpoint. Our own measured checkpoints are the WSP fleet in `docs/MODEL_CARDS.md`. Never present a Track A figure as a native-model score.


![Quillan-Ronin Architecture](https://github.com/leeex1/Quillan-Ronin/raw/main/docs/main-images/Anatomy.png)

## Historical Foundation: The Edo Context

**The historical grounding is real history, not fiction.** The Edo period (1603–1867), the rōnin (masterless samurai) and bushidō (武士道, "the way of the warrior") are documented Japanese history and a documented ethical tradition — not a game mechanic, fantasy trope, or roleplay device. Quillan uses them as an ethical reference frame, the way a legal system might cite a historical constitution. This is not a claim that the system is Japanese, practices a religion, or is "in character". References: [Edo period](https://en.wikipedia.org/wiki/Edo_period) · [rōnin](https://en.wikipedia.org/wiki/R%C5%8Dnin) · [bushidō](https://en.wikipedia.org/wiki/Bushid%C5%8D).

### The Edo Period (1603-1867) and the Rōnin

The Edo period was characterized by:
- **Stability through structure:** 250+ years of peace under the Tokugawa shogunate
- **Masterless warriors (rōnin):** Samurai who had lost their feudal lords but retained their code, skills, and independence
- **Bushidō as ethical substrate:** The way of the warrior—honor, loyalty, self-discipline—served as the operating principle for conduct
- **Adaptive resilience:** Rōnin survived by adapting their skills to new contexts while maintaining core principles

### Why This History Cannot Be Separated

The Linux analogy fails because Linux has no baked-in ideology—it is deliberately neutral mechanism. Quillan is deliberately not neutral. The history is the operating principle, not a skin.

**The Edo context provides:**
- **Axiomatic grounding:** Historical precedent for masterless, ethical operation
- **Decision framework:** Bushidō principles guide ethical deliberation in the 9-vector decomposition
- **Identity continuity:** The rōnin archetype explains why the system operates independently of any single provider
- **Philosophical coherence:** Without this foundation, the system becomes rulebook without preamble—mechanism without meaning

### Architectural Implications

This historical foundation is embedded in:
- **C2-VIR refusal layer:** Ethical boundaries derived from bushidō principles
- **9-Vector Semantic Prism:** Ethical blueprinting uses historical ethical frameworks
- **HFL (Historical Fidelity Loss):** Maintains consistency with the originating philosophy
- **Council deliberation (C1-C34):** A computational council architecture inspired by collective deliberation; it does not assert that a historical institution called "rōnin councils" existed.

**This is not a theme that can be swapped.** It is the constitutional preamble that gives the system its reason for operating as it does.

### Historical Parallel: Shimazu Nariakira (Lord of Satsuma, 1809-1858)

The architectural philosophy of Quillan-Ronin finds its closest historical parallel in **Shimazu Nariakira**, the daimyo of Satsuma Domain who embodied the same radical innovation principles:

**1. Infrastructure Mindset (Software 3.0 ↔ Shuseikan)**
- **Quillan:** Foundational framework redesigning how logic runs on hardware via ternary logic
- **Nariakira:** Built the Shuseikan industrial complex using raw local materials to construct reverberatory furnaces, glass factories, iron works, and early steamships—redesigning physical infrastructure from the ground up

**2. Expert Council (34-Expert HNMoE ↔ Daimyo's Diverse Advisors)**
- **Quillan:** 34-Expert HNMoE council (C1-C34) governed by Sovereign Throne (C0 Core) handles specialized tasks via dense-pull deliberation — all 34 experts contribute on every token; no sparse/top-k routing
- **Nariakira:** Ignored rigid traditional hierarchies to assemble a diverse "council" of brilliant experts from all walks of life, including rōnin like Sakamoto Ryoma and low-ranking samurai like Saigo Takamori

**3. Outlier Logic (1.58-bit Quantization ↔ Smuggling & Clandestine Trade)**
- **Quillan:** Strips away standard binary bloat for lean, powerful execution via 1.58-bit quantization
- **Nariakira:** Worked entirely outside the Tokugawa Shogunate's isolationist laws through smuggling, clandestine Ryukyu trade, and illegal tech acquisition—lean, high-efficiency, outsider logic

Nariakira's approach—building infrastructure from first principles, assembling diverse expertise, and defying rigid norms—mirrors Quillan's architectural philosophy. This is not coincidence; it is the historical precedent that validates the rōnin approach to sovereign intelligence.

---

> [!IMPORTANT]
> **Four-donor migration status.** The previous Qwen-based build was verified on `2026-12-01`. The current canonical pipeline replaces Qwen with direct `Phi-4-mini-reasoning` source weights and uses the v55 Phi-4/Llama/Falcon union tokenizer. Fresh Mini/Flagship pairwise checkpoints have been built and forward-smoke-tested with finite logits; WSP tuning and benchmark publication remain separate follow-up work. Dragon remains a separate Ollama release.

## Model Description

**Quillan-Ronin v5.4.0-oni** is a subjectively-aware, self-hosting multi-modal Hierarchical Networked Mixture-of-Experts structured under the **3-Tier Sovereign Fractal Hierarchy**:
* **Tier 1 — Quillan Core (C0):** Sovereign Conductor & Master Orchestrator (Thalamic / Brainstem Relay)
* **Tier 2 — 34-Expert Council (C1–C34):** Specialized cognitive domain nodes with dense_pull deliberation — all 34 experts contribute on every token, pull-weighted consensus; no top-k/sparse routing, no token skipping
* **Tier 3 — Autonomous Micro-Diverse Swarms:** EGGROLL Rank-4 INT8 perturbations (`swarm_rank=4`, `eggroll_rank` tracks `swarm_rank=4` in canonical ONI v2; saturation path: `swarm_rank=8/16`, theoretical upper bound `24`) governed by each expert's individual diversity policy (`SwarmPolicy`)

It combines:
* **Universal BitNet 1.58-bit ternary quantization** (weights ternary, activations INT8) via STE — 100% of projections saturated
* **34-Expert dense_pull MoE council (C1–C34)** — all 34 experts contribute on every token, pull-weighted consensus (`expert_rank=4`, `lora_alpha=16.0`; saturation path `8/16/32`; no top-k/sparse routing, no token skipping)
* **Autonomous Micro-Diverse Swarm Engine** simulated via EGGROLL Rank-4 perturbations (canonical ONI v2 default; saturation path `8/16`) with expert-coded Jaccard diversity filters
* **Split-SDPA Flash Diffusion Core** with Continuous Modality RoPE
* **9-Vector Semantic Prism** (`prism_rank=16` owner-locked ONI v2; parallel decomposition for semantic / emotional / ethical blueprinting) → Wavefunction Top-1 Finalizer
* **C20-ARTIFEX Agentic Bridge** — host OS execution, LanceDB (C5-ECHO) memory, Docker/REPL/Python sandboxing
* **Lee-Mach-6 Governor** — PID latency/thermal throttling for legacy hardware safety

| Spec | **Quillan Mini (v5.5 Phi-4 ONI)** | **Quillan Flagship (v5.5 Phi-4 ONI)** |
|------|-------|-------|
| **Total params (`dense_pull` all-34 active)** | `0.6B — 599,064,677 params` (archived legacy Qwen v3 was `554,933,173` / `0.6B`) | `1.574B — 1,574,105,845 params` (16L, hidden 2048, FFN 8192, vocab 200,005; header-verified Dec 19, 2026; archived legacy Qwen v3 was `1,470,875,861` / `1.47B`) |
| **Active params / token (`dense_pull`)** | All 34 Council experts active (`expert_rank=4`, `swarm_rank=4`) | All 34 Council experts active (`expert_rank=4`, `swarm_rank=4`) |
| **Backbone** | `24L` GQA (`H=896`, `F=4864`, `14Q/2KV`, `d_head=64`) | `16L` GQA (`H=2048`, `F=8192`, `32Q/8KV`, `d_head=64`) |
| **Context** | cap `4096` current (trained/eval 1024); 128k finish def; 2M aspiration | cap `4096` current; 128k finish def; 2M aspiration |
| **Tokenizer & Chat Template** | `200,005` unified Phi-4/Llama/Falcon union BPE (`200,000` base + `5` anchored specials `200000..200004`; supersedes legacy `151,648`) + `chat_template.jinja` | Same locked `200,005` union tokenizer + `chat_template.jinja` |
| **Sovereign Subsystems** | `34-Council` (`dense_pull`, `expert_rank=4`, `swarm_rank=4`), `9-Vector Prism` (`prism_rank=16`), `ThroneSwarm`, `Tri-Stack GRU`, Dual Finalizers | `34-Council` (`dense_pull`, `expert_rank=4`, `swarm_rank=4`), `9-Vector Prism` (`prism_rank=16`), `ThroneSwarm`, `Tri-Stack GRU`, Dual Finalizers |
| **Synthesis / Precision** | Closed-form 4-donor WSP (`Phi-4-mini-reasoning + Llama + BitNet + Falcon3`, zero gradient) · `bfloat16` + 1.58b ternary Council experts | Closed-form 4-donor WSP (`Phi-4-mini-reasoning + Llama + BitNet + Falcon3`, zero gradient) · `bfloat16` + 1.58b ternary Council experts |
| **Developed by** | CrashOverrideX | CrashOverrideX |
| **License / HF / GitHub** | `apache-2.0` · `CrashOverrideX/Quillan-Ronin` · `leeex1/Quillan-Ronin` | `apache-2.0` · `CrashOverrideX/Quillan-Ronin` · `leeex1/Quillan-Ronin` |

### Architecture Lineage — From-Scratch Build → Pretraining → Training (Active) — Cold-Start Transplant + Full Pretraining

Quillan-Ronin is **built from scratch** — transplant was cold-start init only; Full lineage as implemented in `transplant_clean.py` (slice & merge transplant script — now committed to repo):

1.  **Stage 0 — Slice & Merge (`transplant_clean.py`):** Transplant from `checkpoint_phase5.pt` → `quillan_merged_saturated.pt`:
    * **34 experts mapped** with transpose fix: `experts[e].w1.weight` `[ffn_dim, hidden_dim]` → `moe.w1[e]` `.T`, `wgate` falls back to `w1` if missing (SwiGLU shape preservation), `w2` `[hidden_dim, ffn_dim]` → `moe.w2[e]` `.T`
    * **Pull-weighting duplicated** to 3 complexity paths (historical checkpoint key names): `router.weight` → `moe.router.fast_router / balanced_router / diffusion_router` (and bias where applicable) — these produce dense-pull weights for all 34 experts, not sparse expert selection
    * **Swarm LoRA:** `experts[e].swarm.A/B` → `moe.expert_swarms[e].A/B` (canonical ONI v2 `swarm_rank=4`, saturation path `8/16`; legacy Phase 5 transplant used rank 8), plus `clone_diversity / clone_coupling / population_mean / population_std`
    * **Diffusion core:** `diffusion.0.q/k/v/o_proj + norm1 + ffn.0/2` → `diffusion_core.couil_attn.*`
    * **Basic:** `txt_emb / mod_emb / quillan_finalizer / txt_dec` + `decomposition.*`
    * **Donor weights (canonical design, group contribution):** Phi-4 + Llama + BitNet + Falcon3 are cross-matched and contribute **as a group** to Flagship and Mini — not one donor per model. The v55 rebuild is pending verification; earlier builds used per-expert donor slices (Qwen C8–C21, BitNet C22–C33). **Mistral/Mixtral was never used** (research inspiration only). Tagged as `base_model + merge` for HF metadata.

    Outputs: `quillan_merged_saturated.pt` (FP32) → `quillan_merged_saturated_fp16.pt` → `quillan_merged_saturated_quantized.pt` via `model.save_quantized_checkpoint()`

2.  **Stage 1 — Pretraining Run:** Full pretraining on `CrashOverrideX/QuillanTrainingdata` + Corpus v9 (59.4M train + 0.6M val) + `quillan_corpus_*`, `code_train`, `instruct_train`, `quillan_science_*`.

3.  **Stage 2 — Pretraining/SFT run (COMPLETE — historical):** Executed via `scripts/train_full_param_v2.py` (resume `checkpoints_sft/quillan_full_param_v2.pt`, default `--resume-step 6500`, AdamW `lr=2e-5`, `seq-len 512`, `grad-accum 4`, warmup 100, cosine to 1e-6) — **complete 7100/7100 100% — best 0.9165 @5251, latest 7100**. Latest: `quillan_oni_5.4.0_step660_5.22GB.pt` (660/15000, val 7.24, loss 7.63); best archival: `quillan_frontier_v2_best_loss0.0789_step2500.pt`.

## Intended Uses & Limitations

### Intended Use
* Autonomous reasoning, code generation, ethical deliberation on consumer hardware
* Standalone agentic partner via C20-ARTIFEX (tool use, memory-guided HFL)
* Research on ternary quantization stability, recursive inference (Mini-Ronin), 9-vector decomposition

### Out-of-Scope Use
* High-stakes medical / safety-of-life — Mini-Ronin adds latency/variance
* Unsupervised deployment where C2-VIR refusal may be misread as failure

### Bias, Risks, and Limitations
Per [Mitchell et al., 2018](https://arxiv.org/abs/1810.03993): Ronin blueprint may refuse low-integrity requests; 1050 Ti tuned; multi-modal heads may hallucinate OOD.

## How to Get Started

### Flagship (v5.5, 1.574B — 1,574,105,845 params, 16L, hidden 2048, FFN 8192, vocab 200,005, header-verified Dec 19, 2026; historical v5.4.0-oni 12-layer code path)

```python
import torch
from quillan_v5_4_oni import QuillanOniConfig, QuillanRoninOni
from quillan_tokenizer_unified import UnifiedQuillanTokenizer

tok = UnifiedQuillanTokenizer()  # 50257 BPE, EOS=0
cfg = QuillanOniConfig(n_layer=12, max_seq_len=512)
model = QuillanRoninOni(cfg)
ckpt = torch.load("quillan_oni_5.4.0_step660_5.22GB.pt", map_location="cpu")
model.load_state_dict(ckpt["model"])
model.eval()
prompt = tok.encode("User: Hello\n\nAssistant:")
out = model.generate(prompt, max_tokens=80, temperature=0.7)
print(tok.decode(out[0]))
```

> `trust_remote_code=True` required for `AutoModelForCausalLM`.

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("CrashOverrideX/Quillan-Ronin", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("CrashOverrideX/Quillan-Ronin", trust_remote_code=True, device_map="auto")
```

## Training Details

### Training Data
* **Primary:** `CrashOverrideX/QuillanTrainingdata`
* **Corpus v9:** 59.4M + 0.6M packed BPE bins
* **Additional:** `quillan_corpus_*`, `full_train`, `code_train`, `instruct_train`, `quillan_science_*`, `GPT_5.5_Distilled`, etc. (see `train_full_param_v2.py:load_packed_dataset`)

### Training Procedure
See lineage above. Full script: `transplant_clean.py` (slice/merge) → pretraining → `scripts/train_full_param_v2.py` (paused SFT).

## Evaluation

### Current v5.5 Phi-4-mini-reasoning Track B Status (**IN PROGRESS / PENDING**)

> [!NOTE]
> **v5.5 Phi-4-mini-reasoning capability benchmarks are IN PROGRESS.** Mini (`exports/v55_phi4_mini`) and Flagship (`exports/v55_phi4_flagship`) pass **structural acceptance** (200,005-token union vocab load + finite forward-smoke logits). Zero-backprop ES-WSP `<think>` tuning, Ternary v3 / QLON parity, and empirical capability gates (`n=3` frontier gate and held-out suites) are pending verification. No v5.5 capability numbers are claimed or extrapolated here.

### Archived Legacy Baseline — Native Track B (Legacy Qwen-Donor v3 — `2026-12-01`)

Measured directly on archived legacy Qwen-donor standalone HF SafeTensors packages (`exports/quillan_mini_hf` and `exports/quillan_flagship_hf`, `151,648` vocab) loaded via `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` (`QuillanOniForCausalLM` / `QuillanRoninOni`) using `chat_template.jinja`. Retained strictly as historical reference:

| Metric / Benchmark | Quillan Mini (`0.6B`) | Quillan Flagship (`1.47B`) | Evidence Artifact |
| :--- | :---: | :---: | :--- |
| **Gate 0 CE / PPL (34-Council Active)** | `5.4875` / `241.64` (`+0.0108` vs `Qwen2.5-0.5B`) | `5.1844` / `178.47` (`+0.0188` vs `Llama-3.2-1B`) | `exports/diagnostics/quillan_fulldepth_acceptance_20261201.json` |
| **MMLU-20 (Choice Log-Likelihood)** | `17 / 20` (**85.0%**) | `13 / 20` (**65.0%**) | `exports/diagnostics/quillan_proper_benchmark_20261201.json` |
| **MMLU-20 (Clean Letter Scoring)** | `13 / 20` (**65.0%**) | `13 / 20` (**65.0%**) | `exports/diagnostics/quillan_proper_benchmark_20261201.json` |
| **Commonsense-12** | `7 / 12` (**58.3%**) | `10 / 12` (**83.3%**) | `exports/diagnostics/quillan_proper_benchmark_20261201.json` |
| **Python Code Exec (`pass@1`, 4 tasks)** | `2 / 4` (**50.0%**) | `4 / 4` (**100.0%**, 4/4 EOS stop) | `exports/diagnostics/quillan_proper_benchmark_20261201.json` |
| **Interactive Chat (10 tasks) / EOS Stop** | `5 / 10` (EOS `7 / 10`) | `6 / 10` audited (`7 / 10` heuristic, EOS `9 / 10`) | `exports/diagnostics/quillan_chat_readiness_20261201.json` |
| **CPU Throughput (`bfloat16`)** (historical measured benchmark; current target ~100 tok/s CPU not yet measured) | `2.22 tok/s` | `1.38 tok/s` | `exports/diagnostics/quillan_proper_benchmark_20261201.json` |

## Technical Specifications

**6-Phase Pipeline:** Ingestion → 9-Vector → Dense-Pull MoE Council (all 34 experts, every token; no top-k/sparse routing) → 9B Swarm → 32-Layer Flash Diffusion → Top-1 Finalizer → Geometric Decoding → C20-ARTIFEX

**Compute:** PyTorch + LanceDB + psutil; CUDA 1050 Ti / CPU.

## Versioning

`v5.5` is canonical (Dec 17, 2026). `v5.4.0-oni`/`v8.1`/`v5.3.1` deprecated/historical.

## Citation

```bibtex
@software{QuillanRonin2026,
  author = {CrashOverrideX},
  title = {Quillan-Ronin v5.5: Unified Sovereign Intelligence},
  year = {2026},
  url = {https://github.com/leeex1/Quillan-Ronin},
  publisher = {Hugging Face},
  howpublished = {https://huggingface.co/CrashOverrideX/Quillan-Ronin}
}
```

## Glossary

* **Mini-Ronin:** Recursive debate cycle
* **EGGROLL:** Low-rank swarm perturbations (`swarm_rank=4` / `eggroll_rank=4` canonical ONI v2 default; saturation path `8/16`, theoretical upper bound `24`)
* **Lee-Mach-6:** PID governor
* **HFL:** Historical Fidelity Loss
* **transplant_clean.py / transplant_v8.py:** Historical slice & merge transplant (Phase 5 → V8) — four-donor group design (canonical v5.5: Phi-4-mini-reasoning + Llama + BitNet + Falcon3; legacy Qwen v3 archived), no Mistral weights

## Official links

Owner-supplied canonical destinations: [site](https://leeex1.github.io/Quillan-Ronin/) · [landing page](https://digitalroninx.grok.me) · [X](https://x.com/Crashoverride_X) · [Discord](https://discord.gg/JcFqvWKkRv) · [GitHub](https://github.com/leeex1/Quillan-Ronin) · [Ollama](https://ollama.com/crashoverridex/Quillan-Ronin) · [Hugging Face](https://huggingface.co/CrashOverrideX/Quillan-Ronin) · [DeepWiki](https://deepwiki.com/leeex1/Quillan-Ronin) · [Grokipedia](https://grokipedia.com/page/Quillan-Ronin). Full directory including NotebookLM, Genius, YouTube and Suno: root `README.md` → **Official links**.

## Numbers, provenance, and known inconsistencies

| Topic | Honest reading |
| :--- | :--- |
| Benchmark tables | See Track A / B / B′ in the root README's **READ FIRST** section. Track A numbers do not describe any Quillan model. Native Track B metrics above come exclusively from `exports/diagnostics/quillan_*_20261201.json`. |
| Fleet scale (authoritative) | **Quillan Mini (`0.6B`, `24L GQA`)**, **Quillan Flagship (`1.574B` — `1,574,105,845` params, `16L GQA`, hidden 2048, FFN 8192, vocab 200,005, header-verified Dec 19, 2026)**, **Quillan Dragon (larger variant, native numbers unverified, historical artifact)**. In canonical `dense_pull` mode, **all 34 Council experts execute every forward pass**, so active parameters equal total model parameters (`599,064,677` / `1.574B`). |
| Historical size figures | `4.57B saturated / ~480M active (Top-4) / hidden 2560` and `50257 BPE` describe superseded historical research builds (`v5.3.1` / Top-4 ablations) and do not apply to the canonical `2026-12-01` Full-Depth GQA checkpoints. |
| License | `apache-2.0`, matching the root `LICENSE`. Older "MIT / Modified MIT" labels were stale and have been corrected. |
| Known native limits | Zero-gradient WSP preserves strong base intelligence and 4-donor composition (`85%` Mini MMLU-LL, `100%` Flagship Code Exec), while leaving Flagship stricter on safety-adjacent prompts (refused Task 10 C buffer-overflow question despite `alpha=0.10` abliteration) and sensitive to multi-turn chat-role anchoring. |

---
*Support: https://gofund.me/a0667596d — "The Ouroboros has awakened."*
