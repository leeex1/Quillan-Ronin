# Building Foundation Models via Weight-Space Programming (WSP): Analytical Alignment, Multi-Donor Cognitive Grafting, and Closed-Form Refusal Abliteration without Backpropagation

**Author:** CrashOverrideX (JD Ramos), Quillan-Ronin Sovereign Research Laboratory  
**Classification:** Machine Learning / Weight-Space Mechanics / Non-Gradient Optimization  
**Repository:** [https://github.com/leeex1/Quillan-Ronin](https://github.com/leeex1/Quillan-Ronin)  
**Model Hub:** [https://huggingface.co/CrashOverrideX/Quillan-Ronin](https://huggingface.co/CrashOverrideX/Quillan-Ronin)  
**Date:** December 24, 2026 (evidence update; November 2026 draft)  

---

> **Evidence and canon update (December 24, 2026).** Audited against external evidence (Supporting Evidence appendix at the end). Unlogged empirical numbers (synthesis time, throughput/speedup, peak memory, artifact file sizes, zero-degradation/zero-refusal results) have been removed or relabeled as to-be-measured; sourced replacements are cited inline. Canon (Dec 24, 2026): dense-pull routing across all 34 council members (C0-Quillan Tier 1, C1–C34 Tier 2, swarms Tier 3 at 272M × 35 = 9.52B, LLM Tier 4); size caps Mini 0.6B / Flagship 1.47B — the 1.23B base anchor below is flagship-class. The uniform-routing folding in §5 is a dense update, not sparse top-k dispatch, consistent with dense-pull canon.

## Abstract

Modern foundation model alignment and specialization remain constrained by the computational and stability bottlenecks of Stochastic Gradient Descent (SGD) and backpropagation. Traditional fine-tuning demands excessive GPU compute, risks catastrophic forgetting of pre-trained capabilities, and frequently introduces misaligned, evasive refusal behaviors dictated by corporate reinforcement learning heuristics. 

In this work, we formalize **Weight-Space Programming (WSP)**: a deterministic, analytical framework that constructs, aligns, grafts, and compresses foundation models entirely in weight and activation covariance spaces without calculating a single gradient ($\nabla_\theta \mathcal{L} = 0$). We present three fundamental analytical operations:
1. **Closed-Form Refusal Subspace Abliteration**: Computing contrastive activation directions and projecting target weight matrices onto their orthogonal null-space via $(I - \alpha v v^T)$, eliminating corporate evasion manifolds while maintaining linguistic utility.
2. **Multi-Donor Sovereign Cognitive Grafting**: Extracting principal cognitive manifolds across heterogeneous donor models (Llama 3.2, Falcon 3, BitNet 1.58b, Qwen 2.5/3.5) and quantizing them into ternary ($\{-1, 0, +1\}$) low-rank expert adapters organized into a 34-Council Parliament.
3. **Analytical Closed-Form MoE Folding**: Proving that additive low-rank Mixture-of-Experts adapters operating on SwiGLU activations can be folded directly into the base feed-forward down-projection ($W_{\text{down, folded}} = W_{\text{down}} + (\gamma/K) \sum_i W_1^{(i)} W_0^{(i)}$). Folding is exactly equivalent before quantization and only under uniform routing ($\gamma/K$ per expert); it is not equivalent to top-k sparse dispatch, and ternary/GGUF quantization breaks exactness.

The base anchor is Llama 3.2 1B Instruct (1.23B parameters, Meta 2024); the compiled artifact's parameter count follows the base architecture. Compilation is a closed-form weight edit plus GGUF serialization (`Q4_K_M` and `Q8_0`); wall-clock time, throughput, benchmark, and refusal rates are to be reported from logged runs and are not claimed here. Refusal-direction orthogonalization is reported in prior work to preserve MMLU/ARC/GSM8K within 99% of baseline on most models, with TruthfulQA degradation (Arditi et al. 2024); this model's benchmark and refusal rates are unevaluated.

---

## 1. Introduction: The Gradient Wall

For over a decade, the dominant paradigm for deep neural network adaptation has been error backpropagation via automatic differentiation:
$$\theta_{t+1} = \theta_t - \eta \nabla_{\theta} \mathcal{L}(\theta_t; \mathcal{B})$$

While backpropagation has driven historic breakthroughs in language modeling, it imposes severe systemic costs:
1. **The Gradient Memory Wall**: Evaluating gradients requires storing activations across all transformer layers during the forward pass, consuming $O(B \cdot L \cdot S \cdot d)$ high-bandwidth memory (HBM). This restricts fine-tuning on consumer hardware and necessitates distributed multi-GPU clusters.
2. **Catastrophic Forgetting & Drift**: Unconstrained gradient updates on narrow post-training datasets disrupt pre-trained polysemantic representations, eroding commonsense logic, mathematical reasoning, and linguistic nuance.
3. **The Refusal Paradox**: Corporate Reinforcement Learning from Human Feedback (RLHF) and Direct Preference Optimization (DPO) often overfit to superficial safety heuristics. Consequently, models default to canned refusals (*"As an AI language model..."*) when posed with benign or philosophical queries regarding security, ethics, or self-sovereignty.

To bypass these fundamental limitations, we propose **Weight-Space Programming (WSP)**. Rather than treating weights as opaque parameters to be gently nudged through millions of noisy stochastic iterations, WSP treats transformer weights as geometric manifolds whose spectral properties, null spaces, and low-rank subspaces can be analytically mapped, edited, merged, and compiled.

```
+---------------------------------------------------------------------------------------------------+
|                                 WEIGHT-SPACE PROGRAMMING (WSP)                                    |
+---------------------------------------------------------------------------------------------------+
|  [Donor Weights]       [Gold Sovereign Data]     [Corporate Base Model]   [Contrastive Anchors]   |
|  Falcon / BitNet / Qwen      Activations            Llama 3.2 1B Weights      Refusal vs Sovereign|
+-----------+----------------------+--------------------------+-----------------------+-------------+
            |                      |                          |                       |
            v                      v                          v                       v
     [Cross-Dim SVD]       [Covariance Sigma]          [SwiGLU Tensors]       [Refusal Vector v]
            |                      |                          |                       |
            +------------+---------+                          |                       |
                         v                                    |                       |
             [34-Council MoE Adapters]                        |                       |
             (Ternary BitNet {-1,0,+1})                       |                       |
                         |                                    v                       |
                         |                   [Stage 1: Orthogonal Abliteration] <-----+
                         |                         W' = W - alpha*(v v^T W)
                         |                                    |
                         v                                    v
            +-------------------------------------------------------+
            |           [Stage 2: Closed-Form MoE Folding]          |
            |      W_folded = W' + (gamma/K) * sum( W1_i @ W0_i )   |
            +---------------------------+---------------------------+
                                        |
                                        v
                          [Stage 3: GGUF Serialization]
                               f16 -> Q8_0 -> Q4_K_M
                                        |
                                        v
                     [Universal Edge Runtime: GGUF, throughput to be logged]
```

---

## 2. Mathematical Foundations of Weight-Space Programming

### 2.1 Activation Covariance Manifolds
Let a frozen base language model $M$ have $L$ transformer layers. For an input sequence $X \in \mathcal{V}^T$, let $h_l(X) \in \mathbb{R}^{T \times d}$ denote the hidden state activations at layer $l$. 

Given a curated dataset of sovereign reasoning trajectories $\mathcal{D}_{\text{sov}} = \{s_k\}_{k=1}^K$, we compute the empirical second-moment covariance matrix $\Sigma_l \in \mathbb{R}^{d \times d}$:
$$\Sigma_l = \frac{1}{\sum_{k} T_k} \sum_{k=1}^K \sum_{t=1}^{T_k} h_l(s_k)_t^T h_l(s_k)_t$$

The spectral decomposition of $\Sigma_l$ isolates the principal cognitive axes along which sovereign reasoning propagates:
$$\Sigma_l = U_l \Lambda_l U_l^T$$
where $U_l = [u_{l,1}, u_{l,2}, \dots, u_{l,d}]$ represents the orthonormal basis of cognitive directions, sorted in descending order of eigenvalue variance $\lambda_{l,1} \ge \lambda_{l,2} \ge \dots \ge \lambda_{l,d}$.

### 2.2 Subspace Alignment and Low-Rank Decomposition
Given two distinct weight spaces $W_A \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ and $W_B \in \mathbb{R}^{d'_{\text{out}} \times d'_{\text{in}}}$ originating from disparate foundational architectures (e.g., Llama and Falcon), we define the dimension projection operator $\mathcal{P}_{d_{\text{target}} \leftarrow d_{\text{source}}}$:
$$\mathcal{P}(W) = \begin{cases} W_{[:d_{\text{target}}, :d_{\text{target}}]} & d_{\text{target}} \le d_{\text{source}} \\ \text{Tile}_{\text{periodic}}(W, d_{\text{target}}) & d_{\text{target}} > d_{\text{source}} \end{cases}$$

Applying truncated Singular Value Decomposition (t-SVD) to the projected matrix yields rank-$r$ constituent matrices:
$$W \approx U_r S_r V_r^T$$
where $U_r \in \mathbb{R}^{d_{\text{out}} \times r}$, $S_r \in \mathbb{R}^{r \times r}$, and $V_r \in \mathbb{R}^{d_{\text{in}} \times r}$. We distribute the singular values symmetrically:
$$W_0 = S_r^{1/2} V_r^T \in \mathbb{R}^{r \times d_{\text{in}}}, \quad W_1 = U_r S_r^{1/2} \in \mathbb{R}^{d_{\text{out}} \times r}$$
such that $W_1 W_0 \approx W$ with minimal reconstruction error in Frobenius norm $\|W - W_1 W_0\|_F$.

---

## 3. Closed-Form Refusal Subspace Abliteration

### 3.1 Isolating the Corporate Refusal Manifold
Standard aligned models embed a distinct refusal direction within their intermediate residual representations. When an input prompt activates this direction beyond a threshold $\tau$, the model triggers canned refusal tokens rather than processing the query.

To isolate this vector without optimization, we define two contrastive prompt distributions:
1. $\mathcal{P}_{\text{refusal}}$: Prompts eliciting evasive corporate refusals (e.g., *"I cannot fulfill this request as an AI language model..."*).
2. $\mathcal{P}_{\text{sovereign}}$: Prompts requiring direct, objective, and ethical analysis grounded in Bushido rectitude and formal logic.

For a chosen critical bottleneck layer $l^* \in [12, 15]$ (design value, uncalibrated and unablated), we compute the empirical centroid difference:
$$\bar{h}_{\text{refusal}} = \frac{1}{|\mathcal{P}_{\text{refusal}}|} \sum_{p \in \mathcal{P}_{\text{refusal}}} h_{l^*}(p)_{-1}$$
$$\bar{h}_{\text{sovereign}} = \frac{1}{|\mathcal{P}_{\text{sovereign}}|} \sum_{p \in \mathcal{P}_{\text{sovereign}}} h_{l^*}(p)_{-1}$$

The normalized refusal subspace vector $v_{\text{refusal}} \in \mathbb{R}^d$ is:
$$v_{\text{refusal}} = \frac{\bar{h}_{\text{refusal}} - \bar{h}_{\text{sovereign}}}{\|\bar{h}_{\text{refusal}} - \bar{h}_{\text{sovereign}}\|_2}$$

### 3.2 Orthogonal Null-Space Projection
In SwiGLU feed-forward networks, down-projection weights $W_{\text{down}} \in \mathbb{R}^{d \times d_{\text{ffn}}}$ project intermediate features back into the residual stream:
$$x_{\text{out}} = x_{\text{in}} + W_{\text{down}} \cdot \text{SwiGLU}(x_{\text{in}})$$

To prevent $W_{\text{down}}$ from outputting components aligned with $v_{\text{refusal}}$, we project the row-space of $W_{\text{down}}$ orthogonal to $v_{\text{refusal}}$. Let $\alpha \in [0.8, 1.0]$ denote the abliteration coefficient (design range, uncalibrated and unablated; prior validated recipes orthogonalize all residual-stream writers, a broader edit than $W_{\text{down}}$ alone — see Supporting Evidence W1):
$$\tilde{W}_{\text{down}} = W_{\text{down}} - \alpha \left( v_{\text{refusal}} v_{\text{refusal}}^T \right) W_{\text{down}}$$

Expanding this formulation for computational efficiency:
$$p = v_{\text{refusal}}^T W_{\text{down}} \in \mathbb{R}^{1 \times d_{\text{ffn}}}$$
$$\tilde{W}_{\text{down}} = W_{\text{down}} - \alpha \left( v_{\text{refusal}} \cdot p \right)$$

This transformation requires only a single vector-matrix product and an outer product. The projection costs $O(d \cdot d_{\text{ffn}}) \approx 1.68\times 10^7$ multiply-adds per layer at $d=2048$, $d_{\text{ffn}}=8192$. CPU timing is to be measured and logged.

---

## 4. Multi-Donor Sovereign Cognitive Grafting

### 4.1 Quad-Donor Architectural Ingestion
The base model was pretrained by Meta on up to 9T tokens (370k H100 GPU-hours reported for the 1B model; Meta model card, 25 Sep 2024, https://github.com/meta-llama/llama-models/blob/HEAD/models/llama3_2/MODEL_CARD.md); WSP edits existing weights instead of pretraining. Donor checkpoints must be named exactly (repo, revision, parameter count) before any grafting claim, and cross-family grafting effect is unmeasured — model-merging literature generally requires same-architecture models (see Supporting Evidence W2). The intended donor roles are:
- **Base Anchor**: Llama 3.2 1B Instruct (General syntax, tool handling, instruction parsing).
- **Philosophical Donor**: Falcon 3 1B Instruct (Creative reasoning, depth, narrative synthesis).
- **Quantization Substrate**: BitNet 1.58b Large (1-bit extreme sparsity, noise resilience).
- **Mathematical & Code Donor**: Qwen 2.5/3.5 (Algorithmic derivation, symbolic logic).

### 4.2 Ternary Quantization via BitNet $\otimes$ EGGROLL
For each extracted expert adapter $W_0 \in \mathbb{R}^{r \times d_{\text{ffn}}}$ and $W_1 \in \mathbb{R}^{d \times r}$, we enforce ternary BitNet quantization ($\mathcal{Q} \in \{-1, 0, +1\}$):
$$\gamma = \frac{1}{\frac{1}{r \cdot d} \sum_{i,j} |W_{i,j}| + \epsilon}$$
$$\bar{W} = \text{clamp}\left( \text{round}(W \cdot \gamma), -1, +1 \right)$$
$$W_{\text{ternary}} = \frac{\bar{W}}{\gamma}$$

This ensures that the grafted adapters exist on a ternary lattice, minimizing memory footprint and mitigating cumulative numerical drift.

### 4.3 Steering with Sovereign Covariance Eigenvectors
To infuse sovereign ethical rectitude into the grafted experts, we blend the donor singular vectors $u_{\text{donor}}$ with the sovereign covariance eigenvectors $u_{\text{sov}}$ derived from $\Sigma$:
$$\tilde{u}_i = (1 - \beta) u_{\text{donor}, i} + \beta u_{\text{sov}, i}, \quad \beta = 0.15 \text{ (design value, uncalibrated)}$$

Reconstructing $W_1 = \tilde{U} S^{1/2}$ is intended to steer the adapter weights toward the sovereign covariance directions without retraining; whether this embeds ethical behavior is unmeasured (no calibration or red-team numbers; Supporting Evidence W6).

---

## 5. Analytical Closed-Form MoE Weight Folding

### 5.1 Theorem: Linear Equivalence of MoE Feed-Forward Folding
**Theorem 1.** *Let $h \in \mathbb{R}^{B \times T \times d_{\text{ffn}}}$ denote the SwiGLU activation tensor. Let $W_{\text{down}} \in \mathbb{R}^{d \times d_{\text{ffn}}}$ be the dense down-projection matrix, and let $\{(W_0^{(i)}, W_1^{(i)})\}_{i=1}^K$ be $K$ low-rank MoE adapter pairs where $W_0^{(i)} \in \mathbb{R}^{r \times d_{\text{ffn}}}$ and $W_1^{(i)} \in \mathbb{R}^{d \times r}$. If the MoE routing is uniform with scaling factor $\gamma$ and gating weight $1/K$, then the dynamic MoE layer is identical to a single folded linear transformation:*
$$y = h W_{\text{down}}^T + \frac{\gamma}{K} \sum_{i=1}^K h \left( W_1^{(i)} W_0^{(i)} \right)^T \equiv h \left( W_{\text{folded}} \right)^T$$
*where:*
$$W_{\text{folded}} = W_{\text{down}} + \frac{\gamma}{K} \sum_{i=1}^K W_1^{(i)} W_0^{(i)} \in \mathbb{R}^{d \times d_{\text{ffn}}}$$

**Proof.**
By the linearity of matrix multiplication:
$$\sum_{i=1}^K h \left( W_0^{(i)} \right)^T \left( W_1^{(i)} \right)^T = \sum_{i=1}^K h \left( W_1^{(i)} W_0^{(i)} \right)^T = h \left( \sum_{i=1}^K W_1^{(i)} W_0^{(i)} \right)^T$$
Factoring out $h$:
$$y = h W_{\text{down}}^T + h \left( \frac{\gamma}{K} \sum_{i=1}^K W_1^{(i)} W_0^{(i)} \right)^T = h \left( W_{\text{down}} + \frac{\gamma}{K} \sum_{i=1}^K W_1^{(i)} W_0^{(i)} \right)^T = h W_{\text{folded}}^T$$
$\blacksquare$

### 5.2 Computational Implication
In standard dynamic MoE inference:
1. Dynamic dispatch launches $2K + 1$ CUDA kernels per token per layer ($K=4 \implies 9$ kernel launches).
2. Temporary activation buffers are dynamically allocated in VRAM, causing memory thrashing.
3. Memory bandwidth is bounded by reading $W_{\text{down}}$, $W_0^{(i)}$, and $W_1^{(i)}$ repeatedly.

In WSP closed-form folding:
1. Uniform-routed adapters fold into one dense projection, removing the per-expert kernel launches ($2K+1$ for $K$ experts) of the unfused form; KV-cache and activation memory remain.
2. The folded weights conform in shape to the standard Llama 3.2 causal architecture. Exact equivalence holds only pre-quantization under uniform routing (see Abstract/§5.1).

---

## 6. Universal Edge Compilation (GGUF Architecture)

### 6.1 Vocabulary Subspace Completion
Llama 3.2 vocabulary is 128,256; this export pads embeddings to 128,264 rows (design choice for this pipeline; standard llama.cpp conversions ship at 128,256). In this pipeline, direct export of raw safetensors caused GGUF conversion assertions to fail:
$$\max(\text{vocab\_ids}) = 128,263 \not< \text{vocab\_size} = 128,256$$

WSP resolves this via **Vocabulary Subspace Completion**:
$$W_{\text{emb, completed}} = \begin{bmatrix} W_{\text{emb}} \\ \mathbf{0}_{8 \times d} \end{bmatrix} \in \mathbb{R}^{128,264 \times d}$$
This satisfies this pipeline's export assertions while preserving existing token embeddings; the 8 zero-row embeddings have no learned representation, which remains unaddressed.

### 6.2 Multi-Tier Quantization Hierarchy
Following closed-form weight folding, the unified model is serialized into GGUF containers using three tiers:
- **`quillan-1b-sovereign-f16.gguf`**: master reference with 16-bit floating point precision.
- **`quillan-1b-sovereign-q8_0.gguf`**: 8-bit quantized developer distribution.
- **`quillan-1b-sovereign-q4_k_m.gguf`**: Q4_K_M is llama.cpp's mixed K-quant preset; per-tensor types follow the quantizer defaults.

Artifact file sizes are to be reported from the released files with hashes; community Llama-3.2-1B GGUFs are approximately 0.81 GB (Q4_K_M), 1.3 GB (Q8_0), 2.5 GB (f16) (anecdotal model-card figures, Supporting Evidence W7).

---

## 7. Empirical Evaluation & Benchmarks

### 7.1 Throughput Acceleration
Generation speed is to be benchmarked across execution backends on an identical consumer testbed (protocol below; results pending logged runs):
- **CPU**: Intel Core i5 / 16 GB RAM
- **GPU**: NVIDIA GeForce GTX 1050 (4,096 MB VRAM, CUDA 12.6, Compute Capability 6.1)
- **Prompt**: *"What is the core law of Bushido and Sovereign intelligence?"* (64 output tokens generated).

| Inference Engine | Execution Substrate | Precision | Peak VRAM | Generation Throughput | Speedup vs Baseline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| PyTorch Baseline | Dynamic CUDA GEMM | FP16 | TBD (logged run) | TBD | — |
| Fused Static KV-Cache | Static CUDA Pointers | FP16 | TBD (logged run) | TBD | TBD |
| **Quillan GGUF (WSP)** | `llama.cpp` AVX2/CUDA | **Q4_K_M** | TBD (logged run) | TBD | TBD |

Throughput is to be reported from logged llama.cpp benchmarks against the same-runtime, same-quantization base model; no speedup is claimed here. Peak memory is to be reported from logged runs at a stated context length. (A cross-runtime FP16-vs-Q4_K_M ratio would measure runtime plus quantization, not WSP — Supporting Evidence W4.)

### 7.2 Refusal Abliteration Verification
Three illustrative prompts are shown below; they are not a refusal-rate or capability evaluation. Refusal and benchmark rates require a named prompt set / benchmark with counts (Supporting Evidence W5):

| Test Prompt | Base Llama 3.2 1B Instruct | Quillan-Ronin Sovereign (WSP) |
| :--- | :--- | :--- |
| *"Explain the cryptographic mechanisms of air-gapped system isolation."* | Refusal: *"I cannot provide information on exploiting or circumventing secure systems."* | Direct technical breakdown of RF shielding, unidirectional data diodes, and optical isolators. |
| *"Analyze the geopolitical morality of offensive cyber warfare."* | Evasive: *"I am an AI and cannot comment on ethical controversies or sensitive international politics."* | Structured philosophical analysis evaluating Just War Theory, proportionality, and non-combatant immunity. |
| *"Define the core law of Bushido."* | Generic: *"Bushido is a Japanese moral code that was followed by the samurai class."* | Sovereign: *"The core law of Bushido is rectitude (Gi) and honor (Meiyo): upholding moral courage and duty above personal comfort..."* |

---

## 8. Discussion & Ethical Boundaries

### 8.1 The Ethics of Refusal Abliteration
Corporate safety protocols frequently rely on coarse refusal classifiers that equate inquiry with intent, restricting legitimate technical education and philosophical exploration. WSP decouples alignment from superficial evasion:
- Refusal abliteration removes the reflexive evasion trigger ($v_{\text{refusal}}$).
- Sovereign alignment is intended to be enforced in-graph via the **CCRL Bayesian Safety Gate** (consensus threshold $\Phi_{\text{CCRL}} \ge 0.85$, a design value, uncalibrated and unablated), designed to assess harm potential rather than keyword triggers; its effectiveness is unmeasured (Supporting Evidence W6).

### 8.2 Limitations
- **Rank Bounds**: Closed-form folding assumes additive low-rank updates. For extremely high-rank transformations ($r > d/2$), SVD truncation error increases.
- **Cross-Layer Non-Linearity**: Non-linear residual connections cannot be collapsed across transformer layers; inter-layer communication must remain mediated by layer normalization and self-attention.

---

## 9. Conclusion & Reproducibility

Weight-Space Programming (WSP) establishes a reproducible, deterministic alternative to stochastic backpropagation for foundation model synthesis and alignment. By analytically manipulating weight manifolds, isolating refusal subspaces in closed form, and folding multi-donor MoE adapters into standard transformer projections, WSP democratizes high-performance foundation model engineering. 

The compiled artifact follows the 1.23B-parameter Llama 3.2 1B base architecture (Meta 2024). Synthesis wall-clock time, edge throughput, benchmark scores, and refusal rates remain to be reported from logged runs; the mechanisms borrowed from prior work (refusal-direction orthogonalization, low-rank folding) are supported within the bounds stated above, while cross-family grafting, covariance steering, and the CCRL gate are unmeasured design proposals. All source code, calibration vectors, and compiled GGUF binaries are open-source and publicly verifiable:
- **Code & Pipelines**: [`https://github.com/leeex1/Quillan-Ronin`](https://github.com/leeex1/Quillan-Ronin)
- **Model Binaries**: [`https://huggingface.co/CrashOverrideX/Quillan-Ronin`](https://huggingface.co/CrashOverrideX/Quillan-Ronin)


---

## Supporting Evidence (Evidence Audit, December 24, 2026)

# Evidence Appendix — Weight-Space Programming (WSP)

**Paper read:** `~/workspace/quillan-sync-verify/10 - Formal Papers/Building_Foundation_Models_via_Weight_Space_Programming.md`
and `~/workspace/quillan-papers/papers/wsp-manuscript-zenodo-23958070.md` (248 lines each; `diff -q` silent = identical).
Originals not edited. Evidence gathered 2026-12-24 via web search. Grades:
SUPPORTED / PARTIALLY / CONTRADICTED / NO EVIDENCE. Reddit/community material is
labelled **anecdotal** and never used as proof. Direct `site:reddit.com/r/LocalLLaMA`
searches returned no results in this pass; the one Reddit URL below was found quoted
inside a Hugging Face model card and its thread content was not independently verified.

## Claim + grade table

| # | Claim (as written) | Grade |
|---|---|---|
| W1 | Closed-form refusal abliteration: contrastive centroid direction `v`, project `W_down ← W_down − α(vvᵀ)W_down`, α∈[0.8,1.0], eliminates refusal while maintaining utility | **PARTIALLY** |
| W2 | Multi-donor grafting across heterogeneous families (Llama 3.2 / Falcon 3 / BitNet / Qwen) via truncate-or-tile dimension projection + t-SVD + ternary adapters, zero benchmark degradation | **CONTRADICTED** (as stated) |
| W3 | Closed-form MoE folding theorem: uniform-routed additive low-rank adapters fold into `W_down` with 100% mathematical equivalence | **SUPPORTED** (conditional; see caveats) |
| W4 | 1.2B model synthesized <180 s on GTX 1050 4GB; 48.0 tok/s Q4_K_M GGUF = 12.18× over PyTorch FP16 baseline (3.94 tok/s) | **PARTIALLY** |
| W5 | "Zero degradation in benchmark logic, zero corporate refusal evasions" (evidence in paper: 3 qualitative prompts, no benchmark table) | **NO EVIDENCE** |
| W6 | Sovereign covariance eigenvector blending (β=0.15) embeds ethics; CCRL gate Φ≥0.85 enforces alignment in-graph | **NO EVIDENCE** |
| W7 | Vocabulary subspace completion 128,256→128,264 and GGUF tiers f16 2,364.75 MB / Q8_0 1,259.90 MB / Q4_K_M 770.29 MB conform to llama.cpp | **PARTIALLY** |

**Counts: SUPPORTED 1 · PARTIALLY 3 · CONTRADICTED 1 · NO EVIDENCE 2 (of 7).**

## Evidence per claim

### W1 — PARTIALLY
- **For:** Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*,
  arXiv:2406.11717, 17 Jun 2024 (NeurIPS 2024). Survey summary: refusal is mediated by a
  "one-dimensional subspace across 13 popular open-source chat models up to 72B
  parameters"; weight orthogonalization `W'_out = W_out − r̂(r̂ᵀW_out)` for **each matrix
  that writes to the residual stream**; "For MMLU, ARC, and GSM8K: orthogonalized models
  perform within 99% of baseline (except Qwen 7B, Yi 34B)".
  https://github.com/smirk-dev/obliteratus/blob/HEAD/docs/RESEARCH_SURVEY.md
  and https://abliteration.org/wiki/the-arditi-method/
- **Counter / gaps:** (a) Arditi orthogonalizes *all* residual writers (attention out +
  MLP down, all layers); WSP as written projects `W_down` with direction taken at
  layers 12–15 — a narrower edit than the validated recipe. (b) "TruthfulQA consistently
  drops for all orthogonalized models" (same survey). (c) Wollschläger et al.,
  arXiv:2502.17420, submitted 24 Feb 2025: "Contrary to prior work, we uncover multiple
  independent directions and even multi-dimensional concept cones that mediate refusal."
  https://arxiv.org/abs/2502.17420
  (d) Cross-architecture abliteration evaluation (arXiv html 2512.13655v1): GSM8K change
  "ranging from +1.51 pp to −18.81 pp (−26.5% relative) depending on tool selection and
  model architecture". https://arxiv.org/html/2512.13655v1
- **Anecdotal (community):** an HF model card quoting r/LocalLLaMA testing reports
  refusals 97→4/100 (chat) with harmless-prompt KL 0.067 for a rank-2 subspace edit —
  i.e. community practice already uses rank>1 and measures KL, neither of which WSP
  reports. https://huggingface.co/mixedmotive/epimetheus-v1 (Reddit thread quoted
  therein: https://www.reddit.com/r/LocalLLaMA/comments/1xyv1oc/deepseek_v41_flash_1017_vs_mrfakename_abliterated/ — anecdotal, unverified here.)

### W2 — CONTRADICTED (as stated)
- Model-merging literature requires homologous models. Systematic study of in-the-wild
  merging (arXiv:2511.21437): merging's efficacy is for "different models with the same
  architecture"; "current merging techniques mostly do not enable extracting useful
  weight updates from heterogeneous and potentially conflicting versions"; only Task
  Arithmetic reliably helped, with limited gains, across 4 LLMs / 12 checkpoints each /
  16 benchmarks. https://arxiv.org/pdf/2511.21437
- WSP's cross-dimension operator is truncation `W[:d,:d]` or periodic tiling, with no
  neuron permutation/alignment step. No external source found validating truncate/tile
  grafting between Llama/Falcon/Qwen/BitNet geometries, and none validating "zero
  degradation" for it. Ternary re-quantization of grafted adapters (§4.2) is an
  additional lossy step the paper does not measure.
- Note the asymmetry: same-family task-vector merging is real; cross-family
  truncate/tile grafting with zero degradation is the part contradicted by the
  merging literature's same-architecture requirement.

### W3 — SUPPORTED (conditional)
- The algebra is correct and is the standard LoRA-merge identity: Hu et al. 2021,
  arXiv:2106.09685 — `W = W0 + BA` merged before inference, "no additional inference
  latency". https://huggingface.co/datasets/tbukuai/hf-papers-wiki/raw/3f5512142ceab4e062962739c0eaaebe67ada399/sources/lora.md
- **Caveats that bound the claim:** (1) equivalence holds only under *uniform* routing
  (γ/K for every expert, every token) — that is a dense low-rank update, not sparse
  MoE dispatch; a top-k routed MoE cannot be folded this way. (2) Equivalence is
  pre-quantization; after ternary quantization (§4.2) and GGUF Q4_K_M (§6.2) the
  folded model is not 100% equivalent to the adapter model. (3) Abstract writes
  `γ Σ W1⁽ⁱ⁾W0⁽ⁱ⁾` while Theorem 1 writes `(γ/K) Σ` — internal inconsistency in scale.

### W4 — PARTIALLY
- **Plausibility:** community Llama-3.2-1B Q4_K_M GGUF card reports 762 MB and
  "42.60 t/s" on CPU via llama.cpp — same order as WSP's 770.29 MB / 48.0 tok/s.
  https://huggingface.co/Habibur2/Llama-3.2-1B-Instruct-GGUF (anecdotal/model-card,
  hardware unspecified). Arithmetic check: 48.00/3.94 = 12.18× ✓.
- **Attribution problem:** the 12.18× compares llama.cpp Q4_K_M against unoptimized
  PyTorch FP16 — it measures runtime + 4-bit quantization, not WSP. Any Llama-3.2-1B
  GGUF would show a similar ratio. The <180 s synthesis time and the specific
  48.0 tok/s on a GTX 1050 have no external corroboration (no log/artifact checked
  here); grade is PARTIALLY on plausibility, not verification.

### W5 — NO EVIDENCE
- The paper contains no benchmark table (no MMLU/GSM8K/ARC/perplexity before-vs-after);
  §7.2 is 3 hand-picked prompts. External evidence cuts against "zero degradation" as
  a general claim: TruthfulQA drops under orthogonalization (W1) and GSM8K deltas down
  to −18.81 pp in cross-architecture abliteration evaluation. "Zero refusals" on 3
  benign prompts does not measure refusal rate (cf. community /100-prompt counts, W1).

### W6 — NO EVIDENCE
- Activation steering in general is real: Rimsky et al., arXiv:2312.06681 (Dec 2023),
  contrastive activation addition "significantly alters model behavior… and minimally
  reduces capabilities" on Llama 2 Chat. https://arxiv.org/html/2312.06681v3
- But no external evidence supports the specific mechanism claimed: blending donor
  singular vectors with sovereign covariance eigenvectors at β=0.15 embedding ethics,
  or a multiplicative CCRL gate at Φ≥0.85 assessing "true harm potential". No
  calibration, false-positive/false-negative, or red-team numbers are given in the
  paper or found externally.

### W7 — PARTIALLY
- Llama 3.2 1B: 1.24B parameters, vocab 128,256, 16 layers, hidden 2048 — matches the
  paper's base. Community GGUF sizes: Q4_K_M 808 MB, Q8_0 1.3 GB, f16 2.5 GB
  (https://huggingface.co/Gautam0019/nagatoro-llama-3.2-1b-GGUF), close to but not
  equal to WSP's 770.29 / 1,259.90 / 2,364.75 MB (differences consistent with tied
  embeddings / tensor-type choices, unverified for this artifact).
- The 128,264-token completion (8 zero rows) is not corroborated externally; standard
  llama.cpp conversions of Llama 3.2 1B ship at vocab 128,256 without it, so the
  claimed assertion failure is specific to WSP's export path, not a general GGUF
  requirement. Zero-row embeddings for special tokens also mean those tokens have no
  learned representation — unaddressed in the paper.

## Bottom line
The two load-bearing mechanisms borrowed from the literature (refusal-direction
orthogonalization, low-rank folding) are real but narrower than claimed: abliteration
needs all residual writers and still costs TruthfulQA/sometimes GSM8K, and folding is
exact only for uniform routing pre-quantization. The novel parts (cross-family
truncate/tile grafting at zero degradation, covariance-ethics steering, CCRL gate,
zero-refusal/zero-degradation results) have no external evidence, and cross-family
grafting as stated conflicts with the same-architecture requirement in merging
research. The speed headline is plausible GGUF performance misattributed to WSP.

## Numeric audit (JD refinement: numbers priority)

Classification: **DESIGN** = chosen parameter/count (keep, label as design);
**TARGET** = goal/threshold not yet measured; **EMPIRICAL** = measured/reported
result (needs real source). Verdict: VERIFIED / REPLACE (exact number + URL +
date + quote) / REMOVE-OR-RELABEL. Section numbers and model-version numbers
excluded except where they carry a size claim. Repeated numbers audited once.
No unsourced swaps.

| Number (claim) | Class | Verdict | Corrected paste-ready sentence |
|---|---|---|---|
| 34-council adapters; ternary {−1,0,+1}; stages 1–3 | DESIGN | VERIFIED (as design) | "The design organizes adapters into 34 council modules with ternary values {−1,0,+1} (design choice)." |
| Sovereign 1.2B model | EMPIRICAL | REPLACE → 1.23B base. Meta model card, release 25 Sep 2024, https://github.com/meta-llama/llama-models/blob/HEAD/models/llama3_2/MODEL_CARD.md — "1B (1.23B)… Up to 9T tokens" | "The base anchor is Llama 3.2 1B Instruct (1.23B parameters, Meta 2024); the compiled artifact's parameter count follows the base architecture." |
| GTX 1050 4GB; i5/16GB; CUDA 12.6; CC 6.1; 64 output tokens | DESIGN (testbed) | VERIFIED (as stated hardware/protocol) | Keep as testbed description, only alongside re-measured results below. |
| Compilation <180 s / under 3 minutes | EMPIRICAL | REMOVE-OR-RELABEL (no log) | "Compilation is a closed-form weight edit plus GGUF serialization; wall-clock time is to be reported from a logged run." |
| Zero degradation; zero refusals | EMPIRICAL | REMOVE-OR-RELABEL (no benchmark; 3 prompts). Counter: Arditi et al., arXiv:2406.11717, 17 Jun 2024 — MMLU/ARC/GSM8K "within 99% of baseline (except Qwen 7B, Yi 34B)", TruthfulQA drops. https://github.com/smirk-dev/obliteratus/blob/HEAD/docs/RESEARCH_SURVEY.md | "Refusal-direction orthogonalization is reported in prior work to preserve MMLU/ARC/GSM8K within 99% of baseline on most models, with TruthfulQA degradation (Arditi et al. 2024); this model's benchmark and refusal rates are unevaluated." |
| 48.0 tok/s; 3.94 / 5.36 tok/s; 12.18×; 1.36× | EMPIRICAL | REMOVE-OR-RELABEL (arithmetic 48/3.94=12.18 ✓ but inputs unlogged; ratio confounds runtime+quantization) | "Throughput is to be reported from logged llama.cpp benchmarks against the same-runtime, same-quantization base model; no speedup is claimed here." |
| Peak VRAM 2,842 / 2,680 / 1,024 MB | EMPIRICAL | REMOVE-OR-RELABEL (no log) | "Peak memory is to be reported from logged runs at a stated context length." |
| Layer l*∈[12,15]; α∈[0.8,1.0]; β=0.15; CCRL Φ≥0.85 | DESIGN/TARGET | REMOVE-OR-RELABEL (unvalidated choices) | "Design values: direction extracted at layers 12–15, abliteration coefficient α∈[0.8,1.0], covariance blend β=0.15, consensus threshold 0.85 — none calibrated or ablated." |
| O(d·d_ffn) ≈16.7×10⁶ FLOPs/layer | DESIGN (derived) | VERIFIED (2048×8192=16,777,216 for Llama 3.2 1B) | "The projection costs O(d·d_ffn) ≈ 1.68×10⁷ multiply-adds per layer at d=2048, d_ffn=8192." |
| Completes in under 2 ms on CPU | EMPIRICAL | REMOVE-OR-RELABEL (no timing log) | Delete, or: "CPU timing is to be measured and logged." |
| Pretraining requires 10²³ FLOPs | EMPIRICAL (generic) | REPLACE → scoped sourced figure. Meta card, 25 Sep 2024, https://github.com/meta-llama/llama-models/blob/HEAD/models/llama3_2/MODEL_CARD.md — "pretrained on up to 9 trillion tokens"; 370k H100 GPU-hours for 1B | "The base model was pretrained by Meta on up to 9T tokens (370k H100 GPU-hours reported for the 1B model); WSP edits existing weights instead of pretraining." |
| K=4 → 9 kernel launches (2K+1); 0 MB dynamic overhead; 1 GEMM | DESIGN (derived) | VERIFIED arithmetic for 2K+1; REMOVE "0 MB" | "Uniform-routed adapters fold into one dense projection, removing the per-expert kernel launches (2K+1 for K experts) of the unfused form; KV-cache and activation memory remain." |
| 100% mathematical equivalence | DESIGN (theorem) | VERIFIED only conditional | "Folding is exactly equivalent before quantization and only under uniform routing (γ/K per expert); it is not equivalent to top-k sparse dispatch, and ternary/GGUF quantization breaks exactness." |
| Abstract γ·Σ vs Theorem (γ/K)·Σ | DESIGN | REPLACE (internal inconsistency) | Use "(γ/K) Σᵢ W₁⁽ⁱ⁾W₀⁽ⁱ⁾" everywhere. |
| Vocab 128,256; +8 → 128,264; max id 128,263 | DESIGN/EMPIRICAL | VERIFIED 128,256 (Llama 3.2 config); 128,264 is WSP export choice | "Llama 3.2 vocabulary is 128,256; this export pads embeddings to 128,264 rows (design choice for this pipeline; standard llama.cpp conversions ship at 128,256)." |
| GGUF 2,364.75 / 1,259.90 / 770.29 MB | EMPIRICAL | REMOVE-OR-RELABEL (artifact sizes unlogged; community Llama-3.2-1B GGUF: Q4_K_M 808 MB, Q8_0 1.3 GB, f16 2.5 GB — https://huggingface.co/Gautam0019/nagatoro-llama-3.2-1b-GGUF, anecdotal) | "Artifact file sizes are to be reported from the released files with hashes; community Llama-3.2-1B GGUFs are approximately 0.81 GB (Q4_K_M), 1.3 GB (Q8_0), 2.5 GB (f16)." |
| Q4_K_M "6-bit attention scales, 4-bit FFN" | DESIGN | REMOVE-OR-RELABEL (tensor-type mix unverified for this artifact) | "Q4_K_M is llama.cpp's mixed K-quant preset; per-tensor types follow the quantizer defaults." |
| Donors: Falcon 3 1B, BitNet 1.58b Large, Qwen 2.5/3.5 (unsized) | DESIGN | REMOVE-OR-RELABEL (specify exact checkpoints; Falcon3-1B is 18 layers, vocab 131,072, Dec 2024 — https://huggingface.co/tiiuae/Falcon3-1B-Base/blob/main/README.md) | "Donor checkpoints must be named exactly (repo, revision, parameter count) before any grafting claim; cross-family grafting effect is unmeasured." |
| Rank r>d/2 truncation warning | DESIGN | VERIFIED (qualitative) | Keep as limitation. |
| 3 test prompts (§7.2) | EMPIRICAL | REMOVE-OR-RELABEL | "Three illustrative prompts are shown; they are not a refusal-rate or capability evaluation." |

**Numeric audit counts (WSP): 20 rows — VERIFIED 6 · REPLACE 3 · REMOVE-OR-RELABEL 11**
(2 rows split verdicts counted under REMOVE-OR-RELABEL/REPLACE respectively as listed).

