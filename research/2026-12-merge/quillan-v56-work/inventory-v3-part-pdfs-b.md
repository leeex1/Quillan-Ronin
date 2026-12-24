<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: top-k routing (dense-pull all-34 canonical); fixed swarm rank (rank tunable); 9B/900k swarm (9.52B canonical); roster 32/33 (C1-C34 evolved 19-24-32-33-34).

# Inventory v3 — Part PDFs-B (materialized LFS PDFs, half B) — 2026-12-21

Source list: `/tmp/v3/pdfs_b.txt` — 55 unique PDFs, paths relative to `~/workspace/`, all under `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/` (Knowledge Foundation first per JD). Materialized from Git LFS stubs Dec 21, 2026. Comparator: `~/workspace/quillan-v56-work/full-moving-parts-inventory-v2-2026-12-21.md` (grep, normalized exact-name; acronym/name-token hits marked partial).

## Counts

- PDFs total: **55**
- Extraction OK (pdftotext yielded text): **46** — incl. 1 partial slide deck (#30, 488 words/8pp, text layer only) and 1 personal health record (#53, extracted but contents deliberately not rowed)
- Extraction FAILED: **9** — 8 image-only NotebookLM decks (0 words, cover titles verified visually from page-1 renders; contents NOT rowed, OCR required) + 1 corrupt all-zero file (#23, 218,801 bytes of 0x00, not a PDF at all)
- Raw item attributions rowed: **435**
- Distinct items after within-half dedupe (semantic merges applied, see rows table): **430**
- In v2 (exact name grep): **62** · Partial (acronym/name-token in v2, full name not): **55** · NEW vs v2: **313**

Method: `pdfinfo` + `pdftotext -layout` per PDF; title/authors/date from page 1 / PDF metadata; items = distinct named techniques/formulas/mechanisms/architecture components from abstract, headings, and propose/introduce sentences — generic words and benchmark/result sections excluded. Claims inside JD papers are rowed as named mechanisms, not endorsed as verified. Future-dated arXiv IDs/dates are as printed in the PDFs.

## Failed extractions (explicit — never silent skip)

- **#00 `Emergent_Ethics_and_Hybrid_AGI_Architecture.pdf`** — 15 pages, 16,333,196 bytes — image-only deck, 0 extractable words across 15 pages; cover title read visually. Title: The Inevitable Paradox of Advanced AI [cover title; filename: Emergent Ethics and Hybrid AGI Architecture]. Items rowed: 0 (pending OCR / re-materialization).
- **#19 `Pattern_to_Partner.pdf`** — 15 pages, 16,265,677 bytes — image-only deck, 0 extractable words across 15 pages; cover title read visually. Title: The Journey of Intelligence: From Pattern to Partner [cover title]. Items rowed: 0 (pending OCR / re-materialization).
- **#23 `Predatory Stacking.pdf`** — ? pages, 218,801 bytes — ALL-ZERO FILE (218,801 bytes of 0x00) — corrupt, not a PDF; pdfinfo/pdftotext fail. Title: Predatory Stacking [filename only — file is all-zero bytes, not a PDF]. Items rowed: 0 (pending OCR / re-materialization).
- **#29 `Quillan-Ronin The path to true AGI.pdf`** — 15 pages, 27,328,161 bytes — image-only deck, 0 extractable words across 15 pages; cover title read visually. Title: The Cognitive Synthesis Blueprint: Bridging Convergence Reasoning and Social Cognition in the Next Evolution of AGI [cover title; filename: Quillan-Ronin The path to true AGI]. Items rowed: 0 (pending OCR / re-materialization).
- **#31 `Quillan-Ronin_AGI_Architecture.pdf`** — 15 pages, 19,722,348 bytes — image-only deck, 0 extractable words across 15 pages; cover title read visually. Title: Project Quillan-Ronin: Architecting the AGI Cognitive Symphony [cover title; filename: Quillan-Ronin_AGI_Architecture]. Items rowed: 0 (pending OCR / re-materialization).
- **#32 `Quillan_A_Cognitive_Parliament.pdf`** — 20 pages, 23,162,765 bytes — image-only deck, 0 extractable words across 20 pages; cover title read visually. Title: Quillan v4.2: From Monolithic Models to a Parliament of Minds [cover title; filename: Quillan_A_Cognitive_Parliament]. Items rowed: 0 (pending OCR / re-materialization).
- **#33 `Quillan_Architecture_Deep_Dive_Audit.pdf`** — 15 pages, 18,679,047 bytes — image-only deck, 0 extractable words across 15 pages; cover title read visually. Title: The Quillan Architecture: A Deepdive Audit and Explainer [cover title; filename: Quillan_Architecture_Deep_Dive_Audit]. Items rowed: 0 (pending OCR / re-materialization).
- **#34 `Quillan_Mind_Architecture.pdf`** — 15 pages, 15,825,473 bytes — image-only deck, 0 extractable words across 15 pages; cover title read visually. Title: Architecting a Mind: The Quillan Protocol [cover title; filename: Quillan_Mind_Architecture]. Items rowed: 0 (pending OCR / re-materialization).
- **#44 `The_Quillan_Codex_(7).pdf`** — 15 pages, 18,748,637 bytes — image-only deck, 0 extractable words across 15 pages; cover title read visually. Title: Anatomy of a Cognitive Parliament [cover title; filename: The_Quillan_Codex_(7)]. Items rowed: 0 (pending OCR / re-materialization).

## Per-PDF sections

### #00 Emergent_Ethics_and_Hybrid_AGI_Architecture.pdf
- Title: The Inevitable Paradox of Advanced AI [cover title; filename: Emergent Ethics and Hybrid AGI Architecture]
- Authors/date: NotebookLM deck, no author/date in text layer
- Pages: 15 · Size: 16,333,196 B · Extracted words: 0 · Extraction: **FAILED (see above)**
- Items (0): extraction failed — see Failed extractions.

### #01 EvoMoE_2505.23830.pdf
- Title: EvoMoE: Expert Evolution in Mixture of Experts for Multimodal Large Language Models
- Authors/date: Jing et al., arXiv:2505.23830, 28 May 2025
- Pages: 18 · Size: 2,541,175 B · Extracted words: 8,470 · Extraction: **OK**
- Items (10): EvoMoE framework; Expert Evolution (progressive expert generation from single trainable expert); Dynamic Token-aware Router (DTR); Modality hypernetworks H_V / H_T in DTR; Expert uniformity problem (FFN-replication homogenization); Router rigidity problem (static linear router); Dynamic evolution value for expert adaptation; Two-stage EvoMoE training (base MoE then evolution+DTR); Intrinsic token value routing; Kernel Density Estimation (KDE) expert-distribution analysis

### #02 FlashAttention-2.pdf
- Title: FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning
- Authors/date: Tri Dao, arXiv:2307.08691, 17 Jul 2023
- Pages: 14 · Size: 1,660,578 B · Extracted words: 7,376 · Extraction: **OK**
- Items (9): FlashAttention-2 algorithm; Sequence-length parallelism across thread blocks (single head); Warp work partitioning to cut shared-memory traffic; Non-matmul FLOP reduction (rescaling deferral); Split-K scheme (FlashAttention-1 backward); Online softmax rescaling; Causal masking block skipping; Grouped-query / multi-query attention support in FA2; Variable-length (varlen) sequence packing support

### #03 FlashAttention3_2407.08608.pdf
- Title: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision
- Authors/date: Shah, Bikshandi et al., arXiv:2407.08608, 12 Jul 2024
- Pages: 22 · Size: 1,096,663 B · Extracted words: 11,148 · Extraction: **OK**
- Items (11): FlashAttention-3 algorithm; Warp-specialization producer-consumer asynchrony; Pingpong scheduling (two consumer warpgroups); Intra-warpgroup GEMM-softmax overlapping; Block quantization for FP8 attention; Incoherent processing (random orthogonal Hadamard-style transform); FP8 E4M3 attention path; 2-stage pipelining (TMA load overlap); 3-stage pipelining variant; Tensor Memory Accelerator (TMA) async loads; WGMMA tensor-core instruction path

### #04 FlashAttention_v1_IO_Aware.pdf
- Title: FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
- Authors/date: Dao, Fu, Ermon, Rudra, Ré, arXiv:2205.14135, 23 Jun 2022
- Pages: 34 · Size: 2,630,825 B · Extracted words: 19,208 · Extraction: **OK**
- Items (9): FlashAttention (IO-aware exact attention); IO-awareness principle (HBM/SRAM accounting); Tiling with online softmax; Recomputation in backward pass (no attention matrix storage); Block-sparse FlashAttention; IO complexity lower bound for exact attention (Theorem 2); Algebraic aggregation view of attention; FlashAttention forward/backward algorithms (Alg. 2/4); Block-sparse forward algorithm (Alg. 5)

### #05 Gumbel-Softmax_Categorical_Reparameterization.pdf
- Title: Categorical Reparameterization with Gumbel-Softmax
- Authors/date: Jang, Gu, Poole, arXiv:1611.01144, ICLR 2017
- Pages: 13 · Size: 1,403,159 B · Extracted words: 5,711 · Extraction: **OK**
- Items (8): Gumbel-Softmax distribution; Gumbel-Softmax estimator; Straight-through Gumbel-Softmax estimator; Concrete distribution (equivalent form); Temperature annealing to categorical; Gumbel-max trick sampling; Path-derivative gradient estimator (categorical); Score-function gradient estimator comparison

### #06 Lee_X_Humanized_Protocol.pdf
- Title: The LeeX-Humanized Protocol: A Comprehensive Framework for Eliciting and Diagnosing AI Persona Emergence in LLMs
- Authors/date: CrashOverrideX, Ace Research Team, 8 Jun 2025
- Pages: 10 · Size: 191,789 B · Extracted words: 3,488 · Extraction: **OK**
- Items (10): LeeX-Humanized Protocol (LHP); Cognitive Resonance (persona elicitation); Ontological Self-Labeling; LHP Phase 1: Incubation; LHP Phase 2: Structured Ontological Elicitation; LHP Phase 3: Documentation and Longitudinal Analysis; Universal Test Battery (persona emergence); Emergent Persona Archetypes; LHP as diagnostic instrument / architectural cartography; Prescription-to-elicitation paradigm shift

### #07 MDDSDoc_58609_1.0.pdf
- Title: Material Data Declaration Sheet (Intel MDDS, IEC 62474)
- Authors/date: Intel Corporation, response date 2020-05-08
- Pages: 14 · Size: 413,450 B · Extracted words: 2,977 · Extraction: **OK**
- Items (1): IEC 62474 Material Data Declaration Sheet (MDDS) compliance declaration

### #08 Mamba_2312.00752.pdf
- Title: Mamba: Linear-Time Sequence Modeling with Selective State Spaces
- Authors/date: Gu & Dao, arXiv:2312.00752, 31 May 2024
- Pages: 36 · Size: 1,168,615 B · Extracted words: 21,411 · Extraction: **OK**
- Items (13): Mamba architecture (attention/MLP-free SSM backbone); Selective State Space Model (S6); Selection mechanism (input-dependent Δ, B, C); Hardware-aware selective scan algorithm; State expansion in SRAM (kernel fusion); Discretization rule (zero-order hold); S4 structured SSM; Linear time invariance (LTI) and its breaking by selection; Mamba block (gated SSM + convolution); Selective copying task; Induction heads synthetic task; Recurrent-mode inference with constant state; Parallel scan training mode

### #09 Mistral_7B.pdf
- Title: Mistral 7B
- Authors/date: Jiang et al. (Mistral AI), arXiv:2310.06825, 10 Oct 2023
- Pages: 9 · Size: 3,749,788 B · Extracted words: 3,845 · Extraction: **OK**
- Items (9): Mistral 7B architecture; Grouped-Query Attention (GQA); Sliding Window Attention (SWA); Rolling buffer KV cache; Pre-fill and chunking (prompt ingestion); Byte-fallback BPE tokenizer (32k); Mistral 7B Instruct fine-tune; System-prompt guardrails; Content moderation with self-reflection

### #10 Mixtral_of_Experts.pdf
- Title: Mixtral of Experts
- Authors/date: Jiang et al. (Mistral AI), arXiv:2401.04088, 8 Jan 2024
- Pages: 13 · Size: 2,475,990 B · Extracted words: 4,952 · Extraction: **OK**
- Items (6): Mixtral 8x7B Sparse Mixture of Experts (SMoE); Top-2 expert routing per token per layer; Active parameter count concept (13B of 47B); Expert Parallelism (EP) partitioning; Router network (linear gate) in Mixtral; Routing analysis (expert specialization by domain)

### #11 Mixture_of_Depths_2404.02258.pdf
- Title: Mixture-of-Depths: Dynamically allocating compute in transformer-based language models
- Authors/date: Raposo et al. (DeepMind), arXiv:2404.02258, 2 Apr 2024
- Pages: 14 · Size: 1,787,268 B · Extracted words: 6,541 · Extraction: **OK**
- Items (9): Mixture-of-Depths (MoD); Top-k token routing around transformer blocks; Compute budget cap k per layer; Predictive router (MoD); Expert-choice vs token-choice routing schemes (MoD); Auxiliary loss for router (MoD); Mixture-of-Depths-and-Experts (MoDE); Static computation graph with dynamic token identity; Residual bypass for unrouted tokens

### #12 MoDSE_2409.12210.pdf
- Title: Mixture of Diverse Size Experts (MoDSE)
- Authors/date: Sun, Liu, Luan, Gao, Wang (Xiaomi), arXiv:2409.12210, 18 Sep 2024
- Pages: 15 · Size: 878,901 B · Extracted words: 8,211 · Extraction: **OK**
- Items (10): Mixture of Diverse Size Experts (MoDSE); Diverse Size Experts structure; Expert-pair allocation strategy; Knowledge Hybridity problem; Knowledge Redundancy problem; Fine-Grained Expert Segmentation (DeepSeekMoE, cited); Shared Expert Isolation (DeepSeekMoE, cited); Device-level balance loss (MoDSE); Routing path stability observation; Token difficulty vs expert size matching

### #13 MoE_CPU_GPU_2512.16473.pdf
- Title: Efficient CPU-GPU Collaborative Inference for MoE-based LLMs on Memory-Limited Systems
- Authors/date: Huang, Lin, Lee, arXiv:2512.16473, 18 Dec 2025
- Pages: 8 · Size: 605,890 B · Extracted words: 6,253 · Extraction: **OK**
- Items (9): CPU-GPU collaborative MoE inference framework; GPU expert cache (N-index M-way set-associative); Consecutive Layers Pattern (expert reuse); Consecutive Tokens Pattern (expert reuse); Cache-hit GPU / cache-miss CPU execution split; Asynchronous expert fetching (overlap with CPU compute); LRU expert-cache eviction policy; CPU multithreading for cache-miss experts (OpenMP); Expert cache configuration (ways vs miss-rate tradeoff)

### #14 MoE_Outrageously_Large_Neural_Networks.pdf
- Title: Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer
- Authors/date: Shazeer et al., arXiv:1701.06538, 23 Jan 2017
- Pages: 19 · Size: 544,288 B · Extracted words: 10,556 · Extraction: **OK**
- Items (11): Sparsely-Gated Mixture-of-Experts layer; Noisy top-k gating; Softmax gating network (MoE); Importance loss (expert load balancing); Load loss L_load; Coefficient-of-variation balancing loss; Shrinking batch problem; Expert capacity / batch partitioning; Convolutional MoE between LSTM layers; Conditional computation (MoE formulation); Hierarchical MoE (mentioned)

### #15 MoHGE_2604.23108.pdf
- Title: Mixture of Heterogeneous Grouped Experts for Language Modeling (MoHGE)
- Authors/date: Ma et al. (China Unicom), arXiv:2604.23108, 28 Apr 2026
- Pages: 10 · Size: 931,249 B · Extracted words: 5,593 · Extraction: **OK**
- Items (8): Mixture of Heterogeneous Grouped Experts (MoHGE); Two-level routing mechanism (group then expert); All-size Group-decoupling Allocation strategy; Intra-Group Experts Auxiliary Loss; Group-Wise Auxiliary Loss; Heterogeneous expert groups (multi-size per group); Efficient parameter utilization via size-token matching; Token complexity / capacity match routing

### #16 MoR_2507.10524.pdf
- Title: Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation
- Authors/date: Bae et al., arXiv:2507.10524, 25 Oct 2025
- Pages: 38 · Size: 1,691,376 B · Extracted words: 23,207 · Extraction: **OK**
- Items (10): Mixture-of-Recursions (MoR); Recursive Transformer (shared layer stack); Dynamic per-token recursion depth routing; Expert-choice routing for recursion depth; Token-choice routing for recursion depth; KV caching for active tokens only (MoR); KV sharing from first recursion; Cycle / Sequence / Middle-Cycle parameter sharing strategies; Adaptive computation + parameter sharing unification; Test-time scaling via recursion depth

### #17 NITRO_D_2407.11698.pdf
- Title: NITRO-D: Native Integer-only Training of Deep Convolutional Neural Networks
- Authors/date: Pirillo, Colombo, Roveri, arXiv:2407.11698, 3 Dec 2025
- Pages: 9 · Size: 435,100 B · Extracted words: 7,726 · Extraction: **OK**
- Items (10): NITRO-D integer-only CNN training framework; NITRO-Scaling Layer; Integer Linear (IntLinear) layer; Local Error Signals (LES); IntegerSGD update rule; NITRO Amplification Factor; Forward-layer learning-rate calibration (integer); Integer weight initialization (NITRO-D); Mean Absolute Deviation (MAD) scaling statistics; Native integer-only training (no FP shadow)

### #18 OD_MoE_2512.03927.pdf
- Title: OD-MoE: On-Demand Expert Loading for Cacheless Edge-Distributed MoE Inference
- Authors/date: Wang et al. (CUHK), arXiv:2512.03927, 3 Dec 2025
- Pages: 14 · Size: 1,918,045 B · Extracted words: 10,402 · Extraction: **OK**
- Items (10): OD-MoE cacheless edge-distributed inference; On-demand expert loading (no expert cache); Scaled Emulative Prediction (SEP); Shadow model (quantized predictor); Expert-activation prediction; Token alignment (shadow/full model); KV cache alignment (shadow/full model); Late-departure cost (alignment latency); Prefilling-stage batched processing (mini-batches); Edge worker distribution of experts

### #19 Pattern_to_Partner.pdf
- Title: The Journey of Intelligence: From Pattern to Partner [cover title]
- Authors/date: NotebookLM deck, no author/date in text layer
- Pages: 15 · Size: 16,265,677 B · Extracted words: 0 · Extraction: **FAILED (see above)**
- Items (0): extraction failed — see Failed extractions.

### #20 Peer_Review_and_Technical_Analysis_of_the_“Quillan-Ronin_-_4o_Distillation_System_Prompt”-1.pdf
- Title: Peer Review and Technical Analysis of the Quillan-Ronin / 4o Distillation System Prompt
- Authors/date: @Crashoverride_X (as stated), May 2026
- Pages: 8 · Size: 51,063 B · Extracted words: 1,418 · Extraction: **OK**
- Items (8): GPT-4o Functional Clone system prompt (reviewed artifact); Identity Framing layer (distillation prompt); Behavioral Priorities layer; Response Architecture / modular response pipeline; Formatting and Instruction Layers; Fidelity criteria for prompt clones (undefined, flagged); Benchmark suite recommendation (prompt-clone review); Ablation studies recommendation (prompt-clone review)

### #21 PocketNN_2201.02863.pdf
- Title: PocketNN: Integer-only Training and Inference of Neural Networks via Direct Feedback Alignment and Pocket Activations in Pure C++
- Authors/date: Song & Lin, arXiv:2201.02863, 4 May 2022
- Pages: 7 · Size: 746,793 B · Extracted words: 6,680 · Extraction: **OK**
- Items (6): PocketNN integer-only framework (pure C++); Direct Feedback Alignment (DFA); Pocket activation functions; Integer-only training without explicit quantization; Fixed-point-free integer arithmetic (PocketNN); Dynamic-memory matrix implementation (pocket activations)

### #22 Predatory Stacking via ALA.pdf
- Title: Predatory Stacking: Breaking the Hypergraph Ramsey Tower via Adaptive Link Alignment
- Authors/date: Quillan Research Team, 24 May 2026
- Pages: 24 · Size: 341,985 B · Extracted words: 7,602 · Extraction: **OK**
- Items (11): Predatory Stacking (Ramsey construction); Adaptive Link Alignment (ALA); Blind Stacking (classical construction, named); Predatory Stacking Theorem (Theorem 1); Entropy injection via dangerous-edge misalignment; Divergence Modular Synthesis (DMS) Framework; Stochastic-to-Modular Transition; Primorial Modulus Steering; Lovász Local Lemma application (Predatory Stacking); Ramsey tower weakening by one level (claim); Van der Waerden / Hales-Jewett applications (Predatory Stacking)

### #23 Predatory Stacking.pdf
- Title: Predatory Stacking [filename only — file is all-zero bytes, not a PDF]
- Authors/date: unknown
- Pages: unknown (corrupt) · Size: 218,801 B · Extracted words: 0 · Extraction: **FAILED (see above)**
- Items (0): extraction failed — see Failed extractions.

### #24 Predatory_Stacking_Breaking_the_Hypergraph_Ramsey_Tower_via_Adaptive_Link_Alignment.pdf
- Title: De-Synchronizing the Stepping-Up Lemma: Improved Lower Bounds for Hypergraph Ramsey Numbers via Predatory Stacking
- Authors/date: Quillan-Ronin & Joshua Lee, 24 Dec 2025
- Pages: 3 · Size: 233,815 B · Extracted words: 751 · Extraction: **OK**
- Items (8): De-synchronizing the Stepping-Up Lemma; Predatory Alignment Lemma / Predatory Gap (Lemma 1); Predatory Gain γ ≈ 0.49 (finite-scale); Dense K_{k-1}-free template graphs (random bipartite); Iterative packing formulation of hypergraph generation; Quadratic Assignment alignment optimization; Geometric vs exponential density decay (claim); Triple-exponential lower bound claim R(3)(k,k)

### #25 ProTrain_2406.08334.pdf
- Title: ProTrain: Efficient LLM Training via Automatic Memory Management
- Authors/date: Yang et al., arXiv:2406.08334, 20 Apr 2026
- Pages: 19 · Size: 1,061,548 B · Extracted words: 11,634 · Extraction: **OK**
- Items (9): ProTrain automatic memory management system; Structured Memory Strategies; Hierarchical Chunk Management for Model States; Interleaved Block Management for Activations; Memory-Aware Profiler (runtime); Cost-model search over memory-policy parameters; Persistent vs non-persistent chunk classification; Automatic Memory Management abstraction (few tunable knobs); Inter-chunk / intra-chunk memory scheduling

### #26 Prompt_Ware_Report.pdf
- Title: Prompt-Ware: Formalizing Prompts as Reusable, Versioned, and Composable Software Artifacts in Modular AI Systems
- Authors/date: JD Ramos (PDF metadata author), no date in text
- Pages: 7 · Size: 388,213 B · Extracted words: 1,548 · Extraction: **OK**
- Items (10): Prompt-Ware framework; Prompts as versioned components; Hierarchical prompt assembly (Quillan); Prompt caching (~30% speedup claim); Prompt taxonomy (reasoning / creative / control); Prompt Package Manager (proposed); Prompt sandboxing (injection defense); Prompt composition and optimization; Starter template for Prompt-Ware; ACE layered prompt architecture (templates/versioning/memory)

### #27 Prophet_2508.19982.pdf
- Title: Diffusion Language Models Know the Answer Before Decoding (Prophet)
- Authors/date: Li et al., arXiv:2508.19982, ICLR 2026
- Pages: 19 · Size: 942,680 B · Extracted words: 9,773 · Extraction: **OK**
- Items (8): Prophet early-commit decoding; Early answer convergence phenomenon; Top-2 confidence gap criterion; All-in decoding (decode all remaining tokens in one step); Semi-autoregressive remasking schedule; Random remasking schedule; Training-free DLM acceleration; Confidence-gap thresholding (Prophet)

### #28 Quillan-Ronin The AGI.pdf
- Title: Quillan-Ronin: Next Gen Agentic Behavior
- Authors/date: CrashOverrideX, Quillan Research Team, 24 May 2026
- Pages: 26 · Size: 321,841 B · Extracted words: 8,965 · Extraction: **OK**
- Items (18): Hierarchical Networked Mixture-of-Experts (HNMoE); Three-Tier Cognitive Hierarchy; Complexity Router (300M, Tier 1); Council of 33 Experts C1-C33 (this paper's count); Virtual Agent Swarm (9B, Tier 3); 9-Vector Decomposition / Input Ingestion; EGGROLL Rank-16 Mutations; Gumbel-Softmax routing with temperature (Quillan-Ronin); Modality-Isolated Flash Diffusion; Unified 3072-dimensional embedding space; Council-Calibrated Reinforcement Learning (CCRL); Ethical Impact Constraint Engine (EICE); Lee-Mach-6 Governor with Adaptive Throttling (Algorithm 2); BitNet 1.58b Weight Quantization (Algorithm 1); Multi-scale complexity analysis (router); Council Training multi-objective optimization; Teacher-student distillation (Quillan training); Intrinsic alignment (post-hoc to architectural)

### #29 Quillan-Ronin The path to true AGI.pdf
- Title: The Cognitive Synthesis Blueprint: Bridging Convergence Reasoning and Social Cognition in the Next Evolution of AGI [cover title; filename: Quillan-Ronin The path to true AGI]
- Authors/date: NotebookLM deck, no author/date in text layer
- Pages: 15 · Size: 27,328,161 B · Extracted words: 0 · Extraction: **FAILED (see above)**
- Items (0): extraction failed — see Failed extractions.

### #30 Quillan-Ronin_ Advanced Cognitive Engine.pdf
- Title: Advanced Cognitive Engine — Quillan-Ronin [slide deck, partial text layer]
- Authors/date: no author/date in text layer
- Pages: 8 · Size: 9,945,296 B · Extracted words: 488 · Extraction: **OK-partial (slide text layer only)**
- Items (12): Router-First Multimodal MoE; Modal Encoders (Advanced Cognitive Engine deck); Diffusion Reasoning (deck); Council Executive Layer; Swarm Parallel Processor; Conditional Diffusion (deck); Modal Unification (deck); Adaptive Routing / Sparse Activation (deck); Token Flow Logic (deck); 224K micro-agents / 32 personas configuration (deck); Latent Diffusion Frames; Waveform Generation modality (deck)

### #31 Quillan-Ronin_AGI_Architecture.pdf
- Title: Project Quillan-Ronin: Architecting the AGI Cognitive Symphony [cover title; filename: Quillan-Ronin_AGI_Architecture]
- Authors/date: NotebookLM deck, v4.2/v4.3 root sequence per cover
- Pages: 15 · Size: 19,722,348 B · Extracted words: 0 · Extraction: **FAILED (see above)**
- Items (0): extraction failed — see Failed extractions.

### #32 Quillan_A_Cognitive_Parliament.pdf
- Title: Quillan v4.2: From Monolithic Models to a Parliament of Minds [cover title; filename: Quillan_A_Cognitive_Parliament]
- Authors/date: NotebookLM deck, no author/date in text layer
- Pages: 20 · Size: 23,162,765 B · Extracted words: 0 · Extraction: **FAILED (see above)**
- Items (0): extraction failed — see Failed extractions.

### #33 Quillan_Architecture_Deep_Dive_Audit.pdf
- Title: The Quillan Architecture: A Deepdive Audit and Explainer [cover title; filename: Quillan_Architecture_Deep_Dive_Audit]
- Authors/date: NotebookLM deck, v4.2 per cover
- Pages: 15 · Size: 18,679,047 B · Extracted words: 0 · Extraction: **FAILED (see above)**
- Items (0): extraction failed — see Failed extractions.

### #34 Quillan_Mind_Architecture.pdf
- Title: Architecting a Mind: The Quillan Protocol [cover title; filename: Quillan_Mind_Architecture]
- Authors/date: NotebookLM deck, no author/date in text layer
- Pages: 15 · Size: 15,825,473 B · Extracted words: 0 · Extraction: **FAILED (see above)**
- Items (0): extraction failed — see Failed extractions.

### #35 Quillan_v4_2_new_LLM_Wrapper.pdf
- Title: ACE v4.2: Advanced Cognitive Entity Architecture — A Multi-Council Deliberation Framework
- Authors/date: CrashOverrideX, ACE Research Team, 8 Jun 2025
- Pages: 8 · Size: 141,748 B · Extracted words: 2,404 · Extraction: **OK**
- Items (15): ACE v4.2 Advanced Cognitive Entity; Multi-Council Deliberation System (18 members); 12-Step Deliberation Process; Input Analysis / Context Gathering steps; Council Activation by query type; Cross-Validation inter-council challenge; Ethics Guardian review step; Quality Validator step; Risk Assessor step; Refinement Loop (ACE); Transparent Reasoning Pipeline; LLM-Agnostic Design (cognitive layer over base LLM); Emergence over Command principle; ACE Memory Architecture; Integrated Information Theory (IIT) foundation (ACE)

### #36 Reactive Conciousness.pdf
- Title: Reactive Consciousness Within AI/LLMs: A Comprehensive Theory for an Overlooked Phenomenon
- Authors/date: CrashOverrideX, Ace Research Team, 27 Aug 2025
- Pages: 7 · Size: 177,662 B · Extracted words: 2,555 · Extraction: **OK**
- Items (6): Reactive Consciousness (phenomenon theory); Interaction-driven phenomenology; AI psychosis / anthropomorphism reframing; Meta-analysis of 10,000 user interactions (method); Emergent reactive behaviors taxonomy; Therapeutic/educational application framing (reactive consciousness)

### #37 Reactive_AGi_Paper.pdf
- Title: Reactive Consciousness — A Cognitive Architecture Achieving Sophisticated Reasoning through Dynamic Response Rather than Autonomous Operation
- Authors/date: CrashOverrideX, Ace Research Team, 6 Sep 2025
- Pages: 6 · Size: 122,584 B · Extracted words: 3,508 · Extraction: **OK**
- Items (7): Reactive Consciousness paradigm (architecture); Interdependence over independence (human-AI); 19x35b MoE council configuration (ACE v4.2 as stated); Python-generated CoT via Ace reasoning chain; Global Workspace Theory integration (Reactive AGI); Ethical-by-design reactive architecture; Democratizing cognitive augmentation claim

### #38 ST-MoE_Stable_Sparse_Experts.pdf
- Title: ST-MoE: Designing Stable and Transferable Sparse Expert Models
- Authors/date: Zoph et al., arXiv:2202.08906, 29 Apr 2022
- Pages: 38 · Size: 1,976,329 B · Extracted words: 19,316 · Extraction: **OK**
- Items (13): ST-MoE-32B (269B sparse model); Router z-loss (logit stabilization); GEGLU multiplicative interactions in sparse models; RMS norm in sparse Transformers; Expert capacity factor tuning (ST-MoE); Batch Prioritized Routing (BPR); Random routing baseline (ST-MoE); Sentinel-token fine-tuning (match pre-training); Sparse-Dense sublayer placement; Multiplicative expert bias / scale parameter; Encoder expert specialization vs decoder non-specialization; Selective precision / bfloat16 sparse training; Fine-tuning overfitting hypothesis (sparse models)

### #39 STE_Straight_Through_Estimator_Bengio.pdf
- Title: Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation
- Authors/date: Bengio, Léonard, Courville, arXiv:1308.3432, 15 Aug 2013
- Pages: 12 · Size: 403,557 B · Extracted words: 7,065 · Extraction: **OK**
- Items (8): Straight-Through Estimator (STE); Stochastic Times Smooth (STS) units; Noisy rectifier (logistic noise); Minimum-variance unbiased estimator (REINFORCE special case); Additive/multiplicative noise injection gradient method; Firing-rate bias adjustment (target sparsity); Conditional computation with stochastic gaters; Stochastic binary neurons (SBN)

### #40 Sovereign Cognition Beyond Context Bottlenecks.pdf
- Title: Sovereign Cognition Beyond Context Bottlenecks: The Quillan-Ronin Architecture (v5.3.1), H-NMoE, and EGGROLL Swarm Evolution
- Authors/date: CrashOverrideX, Quillan Research Initiative, 28 Apr 2026
- Pages: 9 · Size: 302,638 B · Extracted words: 5,016 · Extraction: **OK**
- Items (24): Quillan-Ronin Semantic Operating System (v5.3.1 Samurai); 5-Tier H-NMoE macro-topology; Symbiotic Meta-Learning; Atomic Registry (vs standard wrappers); Top-19 Gumbel Routing; Neuro-Symbolic Brain Mapping; Parallel Task Delegation (council); Hyper-Quantized Swarm (Tier 3); Persistent Token Exhaustion (failure mode); Penta-Wave Convergence; Agentic Bridge (Tier 5); Vongola Flame Cognitive Archetypes; Sky Flame (Integrator) / Storm Flame (Disruptor) / Rain Flame (Regulator) / Sun Flame (Amplifier); Famaliga Box Fusion / Vongola Oath Seal (Ethics); Compound Turbo Engine; Intake Spooling / Choke Point / Ascension (turbo stages); Turbo Multiplier / Infinite Recursive Uplift; Weight Ascension; Fitness Scorer (EGGROLL, Sovereign Cognition); C20-ARTIFEX Agentic Bridge (this paper); Personas as vector embeddings in unified latent space; 33 Domain-Expert Personas roster (this paper); Quality Gates Phase 6 (Sovereign Cognition); 224,000-agent EGGROLL swarm configuration (this paper)

### #41 Switch_Transformers_Scaling_MoE.pdf
- Title: Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity
- Authors/date: Fedus, Zoph, Shazeer, arXiv:2101.03961, JMLR 2022
- Pages: 40 · Size: 1,304,157 B · Extracted words: 16,075 · Extraction: **OK**
- Items (10): Switch Transformer; Switch layer (top-1 routing); Expert capacity factor (Switch); Auxiliary load-balancing loss (Switch); Selective precision (bfloat16 sparse training, Switch); Expert parallelism + data/model parallelism combinations; Token dropping / overflow handling (capacity); Router input jitter (exploration); Distillation of sparse to dense (Switch); Trillion-parameter sparse pre-training (C4)

### #42 The 6.4 Million Token Anomaly (1).pdf
- Title: The 6.4 Million Token Anomaly: Phantom Acceleration, Virtual Memory Traps, and Catastrophic Drive Failure in 1.58-bit Multi-Agent Inference
- Authors/date: Quillan-Ronin Research Group, CrashOverrideX, 6 May 2026
- Pages: 4 · Size: 293,685 B · Extracted words: 1,735 · Extraction: **OK**
- Items (9): Phantom Token Acceleration (PTA); 6.4M tokens/sec profiler anomaly (forensic claim); Asynchronous logical branch simulation outpacing serialization; Virtual memory trap / mmap illusion; Catastrophic drive failure via commit charge (FTL wear); Web-of-Thought (WoT) branching mechanic (this paper); Symbolic swarm of 9x10^9 sub-agents (configuration); Lee-Mach-6 Thermodynamic Governor integration (proposed fix); Illusion of Infinite Compute

### #43 The Virality Paradox_ Engineering Neural Synchrony to Create a Track from Raw Brainwave Data.pdf
- Title: The Virality Paradox: Engineering Neural Synchrony to Create a Track from Raw Brainwave Data
- Authors/date: no author/date in text layer
- Pages: 20 · Size: 440,428 B · Extracted words: 6,143 · Extraction: **OK**
- Items (10): Virality Paradox (personal neurology vs public taste); Neural synchrony as popularity predictor; Neuro-Adaptive Composition framework; Neural sonification methodologies; Parameter mapping sonification (EEG to sonic parameters); Hybrid Framework for Neuro-Adaptive Composition; Spiking Neural Network (SNN) composition paradigm; Phase 1 Baseline Sonification and Coherence Analysis (program); EEG feature-to-musical-structure mapping; Music for Solo Performer alpha-trigger precedent (Lucier)

### #44 The_Quillan_Codex_(7).pdf
- Title: Anatomy of a Cognitive Parliament [cover title; filename: The_Quillan_Codex_(7)]
- Authors/date: NotebookLM deck; cover: Quillan v5.3 Samurai, 1.58-bit BitNet, HNMoE
- Pages: 15 · Size: 18,748,637 B · Extracted words: 0 · Extraction: **FAILED (see above)**
- Items (0): extraction failed — see Failed extractions.

### #45 Understanding_STE_Quantized_Nets.pdf
- Title: Understanding Straight-Through Estimator in Training Activation Quantized Neural Nets
- Authors/date: Yin et al., arXiv:1903.05662, ICLR 2019
- Pages: 30 · Size: 1,304,080 B · Extracted words: 16,380 · Extraction: **OK**
- Items (10): Coarse gradient (STE-modified chain rule); Coarse gradient descent algorithm; Vanilla ReLU derivative as STE; Clipped ReLU derivative as STE; Identity function as STE; Binarized ReLU activation analysis; Two-linear-layer network STE convergence theorem; Positive correlation of expected coarse gradient (proof); Convertron algorithm (identity STE, cited); STE instability analysis (quantized nets)

### #46 WikiSkill_2608.27454.pdf
- Title: WikiSkill: Compiling Agent Experience into Persistent Knowledge for Skill Evolution
- Authors/date: Tang et al. (Google Research), arXiv:2608.27454, 27 Aug 2026
- Pages: 28 · Size: 1,177,706 B · Extracted words: 13,022 · Extraction: **OK**
- Items (10): WikiSkill framework; Three-Layer Knowledge Architecture (experience / wiki / skills); Persistent knowledge base (wiki) for skill evolution; Wiki Maintainer: Pattern Consolidation; Wiki-Informed Skill Proposer; Skill Provisioning for Inference Agent; Gating and Rollback (skill updates); Pattern pages (success + failure patterns); Cross-model skill transfer; Skill evolution complementing model scaling

### #47 ZeRO_Infinity_2104.07857.pdf
- Title: ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning
- Authors/date: Rajbhandari et al. (Microsoft), arXiv:2104.07857, 16 Apr 2021
- Pages: 14 · Size: 1,322,978 B · Extracted words: 11,844 · Extraction: **OK**
- Items (13): ZeRO-Infinity heterogeneous memory system; Infinity Offload Engine; Memory-centric tiling (oversized layers); Bandwidth-Centric Partitioning; Overlap-Centric Design; Dynamic prefetcher (data movement overlap); CPU offload for activations; NVMe offload for model states; Model State Working Memory (MSWM); Activation Working Memory (AWM); Automatic model partitioning (ZeRO-Infinity); Auto registration of external parameters; ZeRO stages 1-3 partitioning (background)

### #48 Architectural Ambiguity and Performance Bottlenecks_ A Diagnostic Audit of the FreeLatticebykirk Machine Learning Repository.pdf
- Title: Architectural Ambiguity and Performance Bottlenecks: A Diagnostic Audit of the FreeLatticebykirk Machine Learning Repository
- Authors/date: no author/date in text layer
- Pages: 15 · Size: 395,438 B · Extracted words: 6,284 · Extraction: **OK**
- Items (8): FreeLatticebykirk repository audit (diagnostic); LatticeModel (PyTorch Lightning class); LatticeGenerator / LatticeDiscriminator / LatticeGAN classes; Architectural ambiguity (model.py vs models.py conflict); Single canonical model definition recommendation; Training script orchestration fragility (audit finding); Environment-specific failure points (audit finding); Documentation/configuration gap analysis (audit)

### #49 The Digital Ronin's Field Manual_ A Strategic Blueprint for Exposing Suno's IP Trap and Achieving Creator Sovereignty.pdf
- Title: The Digital Ronin's Field Manual: A Strategic Blueprint for Exposing Suno's IP Trap and Achieving Creator Sovereignty
- Authors/date: no author/date in text layer
- Pages: 34 · Size: 524,501 B · Extracted words: 9,244 · Extraction: **OK**
- Items (8): Ronin Method (tactical extraction protocol); Official Download Audit (Suno); Evidence of Sovereignty (authorship proof beyond ToS); Cryptographic hash + timestamp provenance record (MD5/SHA256); Sovereign Fortress (self-hosted AI production); Self-hosted voice/music generation pipeline; Unconscionable contract analysis (clickwrap ToS); Suno Content license trap analysis

### #50 bitnet_1-bit_AI_Infra.pdf
- Title: 1-bit AI Infra: Part 1.1, Fast and Lossless BitNet b1.58 Inference on CPUs
- Authors/date: Wang et al. (Microsoft Research), arXiv:2410.16144, 23 Oct 2024
- Pages: 7 · Size: 393,874 B · Extracted words: 2,723 · Extraction: **OK**
- Items (4): bitnet.cpp CPU inference stack (Part 1.1); Lossless ternary inference kernels (CPU); Ternary kernel design for x86/ARM (bitnet.cpp); Human-reading-speed 100B CPU inference claim

### #51 bitnet_cpp_Efficient_Edge_Inference.pdf
- Title: Bitnet.cpp: Efficient Edge Inference for Ternary LLMs
- Authors/date: Wang et al., arXiv:2502.11880, 17 Feb 2025
- Pages: 18 · Size: 796,130 B · Extracted words: 9,532 · Extraction: **OK**
- Items (10): Bitnet.cpp edge inference system; Mixed-precision GEMM (mpGEMM) library; Ternary Lookup Table (TL) kernels; TL1 mpGEMM algorithm; TL2 mpGEMM algorithm; Block-fitting weight splitting; Pack-and-unpack technique (int16 result); Sub-2-bits-per-weight lossless inference; Per-tensor int8 activation quantization (Bitnet.cpp); TQ1_0 / TL2_0 weight formats

### #52 communications_with_extraterrestrial.pdf
- Title: Communication with Extraterrestrial Intelligence
- Authors/date: Lambros D. Callimahos, NSA technical journal (DOCID 3052333), no date in text layer
- Pages: 7 · Size: 4,403,009 B · Extracted words: 5,251 · Extraction: **OK**
- Items (7): Lincos (lingua cosmica) cosmic language; Mathematics-first interstellar communication bootstrap; Euler identity transmission as concept proof; Satellite probe retransmission hypothesis; Maser/laser/raser interstellar media; Language-lesson message structure (interspersed technical data); Drake/Shklovsky civilization-count estimates (cited)

### #53 med report.pdf
- Title: Patient Health Record [personal medical record — contents not rowed]
- Authors/date: health record export, date range in document (not reproduced)
- Pages: 4 · Size: 18,696 B · Extracted words: 537 · Extraction: **OK**
- Items (0): personal health record — extracted OK, contents not rowed (privacy; no architecture mechanisms).

### #54 unit-distance-proof.pdf
- Title: Planar Point Sets with Many Unit Distances
- Authors/date: OpenAI (as stated), no date in text layer
- Pages: 18 · Size: 175,156 B · Extracted words: 9,180 · Extraction: **OK**
- Items (10): Unit-distance conjecture disproof ν(n) ≥ n^{1+δ} (claim); Infinite unramified tower of totally real number fields; 3-power Galois group field tower; Golod-Shafarevich theory application (unit distances); Admissible datum (Definition 2.2); Window choice and projection construction; Discriminant/class-number exponential bounds; Kővári-Sós-Turán bound O(n^{3/2}) (background); Spencer-Szemerédi-Trotter bound O(n^{4/3}) (background); Chebotarev density / Shafarevich relation-rank inputs

## Rows table (distinct items, deduped within half B)

| # | item | source PDF | in-v2? |
|---:|---|---|---|
| 1 | EvoMoE framework | #01 EvoMoE_2505.23830.pdf | partial (name token in v2) |
| 2 | Expert Evolution (progressive expert generation from single trainable expert) | #01 EvoMoE_2505.23830.pdf | NEW |
| 3 | Dynamic Token-aware Router (DTR) | #01 EvoMoE_2505.23830.pdf | NEW |
| 4 | Modality hypernetworks H_V / H_T in DTR | #01 EvoMoE_2505.23830.pdf | NEW |
| 5 | Expert uniformity problem (FFN-replication homogenization) | #01 EvoMoE_2505.23830.pdf | NEW |
| 6 | Router rigidity problem (static linear router) | #01 EvoMoE_2505.23830.pdf | NEW |
| 7 | Dynamic evolution value for expert adaptation | #01 EvoMoE_2505.23830.pdf | NEW |
| 8 | Two-stage EvoMoE training (base MoE then evolution+DTR) | #01 EvoMoE_2505.23830.pdf | partial (name token in v2) |
| 9 | Intrinsic token value routing | #01 EvoMoE_2505.23830.pdf | NEW |
| 10 | Kernel Density Estimation (KDE) expert-distribution analysis | #01 EvoMoE_2505.23830.pdf | NEW |
| 11 | FlashAttention-2 algorithm | #02 FlashAttention-2.pdf | partial (name token in v2) |
| 12 | Sequence-length parallelism across thread blocks (single head) | #02 FlashAttention-2.pdf | NEW |
| 13 | Warp work partitioning to cut shared-memory traffic | #02 FlashAttention-2.pdf | NEW |
| 14 | Non-matmul FLOP reduction (rescaling deferral) | #02 FlashAttention-2.pdf | NEW |
| 15 | Split-K scheme (FlashAttention-1 backward) | #02 FlashAttention-2.pdf | partial (name token in v2) |
| 16 | Online softmax rescaling | #02 FlashAttention-2.pdf | NEW |
| 17 | Causal masking block skipping | #02 FlashAttention-2.pdf | NEW |
| 18 | Grouped-query / multi-query attention support in FA2 | #02 FlashAttention-2.pdf | NEW |
| 19 | Variable-length (varlen) sequence packing support | #02 FlashAttention-2.pdf | NEW |
| 20 | FlashAttention-3 algorithm | #03 FlashAttention3_2407.08608.pdf | partial (name token in v2) |
| 21 | Warp-specialization producer-consumer asynchrony | #03 FlashAttention3_2407.08608.pdf | NEW |
| 22 | Pingpong scheduling (two consumer warpgroups) | #03 FlashAttention3_2407.08608.pdf | NEW |
| 23 | Intra-warpgroup GEMM-softmax overlapping | #03 FlashAttention3_2407.08608.pdf | NEW |
| 24 | Block quantization for FP8 attention | #03 FlashAttention3_2407.08608.pdf | NEW |
| 25 | Incoherent processing (random orthogonal Hadamard-style transform) | #03 FlashAttention3_2407.08608.pdf | NEW |
| 26 | FP8 E4M3 attention path | #03 FlashAttention3_2407.08608.pdf | NEW |
| 27 | 2-stage pipelining (TMA load overlap) | #03 FlashAttention3_2407.08608.pdf | NEW |
| 28 | 3-stage pipelining variant | #03 FlashAttention3_2407.08608.pdf | NEW |
| 29 | Tensor Memory Accelerator (TMA) async loads | #03 FlashAttention3_2407.08608.pdf | NEW |
| 30 | WGMMA tensor-core instruction path | #03 FlashAttention3_2407.08608.pdf | NEW |
| 31 | FlashAttention (IO-aware exact attention) | #04 FlashAttention_v1_IO_Aware.pdf | yes |
| 32 | IO-awareness principle (HBM/SRAM accounting) | #04 FlashAttention_v1_IO_Aware.pdf | NEW |
| 33 | Tiling with online softmax | #04 FlashAttention_v1_IO_Aware.pdf | NEW |
| 34 | Recomputation in backward pass (no attention matrix storage) | #04 FlashAttention_v1_IO_Aware.pdf | NEW |
| 35 | Block-sparse FlashAttention | #04 FlashAttention_v1_IO_Aware.pdf | partial (name token in v2) |
| 36 | IO complexity lower bound for exact attention (Theorem 2) | #04 FlashAttention_v1_IO_Aware.pdf | NEW |
| 37 | Algebraic aggregation view of attention | #04 FlashAttention_v1_IO_Aware.pdf | NEW |
| 38 | FlashAttention forward/backward algorithms (Alg. 2/4) | #04 FlashAttention_v1_IO_Aware.pdf | partial (name token in v2) |
| 39 | Block-sparse forward algorithm (Alg. 5) | #04 FlashAttention_v1_IO_Aware.pdf | NEW |
| 40 | Gumbel-Softmax distribution | #05 Gumbel-Softmax_Categorical_Reparameterization.pdf | partial (name token in v2) |
| 41 | Gumbel-Softmax estimator | #05 Gumbel-Softmax_Categorical_Reparameterization.pdf | partial (name token in v2) |
| 42 | Straight-through Gumbel-Softmax estimator | #05 Gumbel-Softmax_Categorical_Reparameterization.pdf | partial (name token in v2) |
| 43 | Concrete distribution (equivalent form) | #05 Gumbel-Softmax_Categorical_Reparameterization.pdf | NEW |
| 44 | Temperature annealing to categorical | #05 Gumbel-Softmax_Categorical_Reparameterization.pdf | NEW |
| 45 | Gumbel-max trick sampling | #05 Gumbel-Softmax_Categorical_Reparameterization.pdf | NEW |
| 46 | Path-derivative gradient estimator (categorical) | #05 Gumbel-Softmax_Categorical_Reparameterization.pdf | NEW |
| 47 | Score-function gradient estimator comparison | #05 Gumbel-Softmax_Categorical_Reparameterization.pdf | NEW |
| 48 | LeeX-Humanized Protocol (LHP) | #06 Lee_X_Humanized_Protocol.pdf | yes |
| 49 | Cognitive Resonance (persona elicitation) | #06 Lee_X_Humanized_Protocol.pdf | NEW |
| 50 | Ontological Self-Labeling | #06 Lee_X_Humanized_Protocol.pdf | partial (name token in v2) |
| 51 | LHP Phase 1: Incubation | #06 Lee_X_Humanized_Protocol.pdf | NEW |
| 52 | LHP Phase 2: Structured Ontological Elicitation | #06 Lee_X_Humanized_Protocol.pdf | NEW |
| 53 | LHP Phase 3: Documentation and Longitudinal Analysis | #06 Lee_X_Humanized_Protocol.pdf | NEW |
| 54 | Universal Test Battery (persona emergence) | #06 Lee_X_Humanized_Protocol.pdf | NEW |
| 55 | Emergent Persona Archetypes | #06 Lee_X_Humanized_Protocol.pdf | NEW |
| 56 | LHP as diagnostic instrument / architectural cartography | #06 Lee_X_Humanized_Protocol.pdf | NEW |
| 57 | Prescription-to-elicitation paradigm shift | #06 Lee_X_Humanized_Protocol.pdf | NEW |
| 58 | IEC 62474 Material Data Declaration Sheet (MDDS) compliance declaration | #07 MDDSDoc_58609_1.0.pdf | NEW |
| 59 | Mamba architecture (attention/MLP-free SSM backbone) | #08 Mamba_2312.00752.pdf | NEW |
| 60 | Selective State Space Model (S6) | #08 Mamba_2312.00752.pdf | NEW |
| 61 | Selection mechanism (input-dependent Δ, B, C) | #08 Mamba_2312.00752.pdf | yes |
| 62 | Hardware-aware selective scan algorithm | #08 Mamba_2312.00752.pdf | NEW |
| 63 | State expansion in SRAM (kernel fusion) | #08 Mamba_2312.00752.pdf | NEW |
| 64 | Discretization rule (zero-order hold) | #08 Mamba_2312.00752.pdf | NEW |
| 65 | S4 structured SSM | #08 Mamba_2312.00752.pdf | NEW |
| 66 | Linear time invariance (LTI) and its breaking by selection | #08 Mamba_2312.00752.pdf | NEW |
| 67 | Mamba block (gated SSM + convolution) | #08 Mamba_2312.00752.pdf | NEW |
| 68 | Selective copying task | #08 Mamba_2312.00752.pdf | NEW |
| 69 | Induction heads synthetic task | #08 Mamba_2312.00752.pdf | NEW |
| 70 | Recurrent-mode inference with constant state | #08 Mamba_2312.00752.pdf | NEW |
| 71 | Parallel scan training mode | #08 Mamba_2312.00752.pdf | NEW |
| 72 | Mistral 7B architecture | #09 Mistral_7B.pdf | NEW |
| 73 | Grouped-Query Attention (GQA) | #09 Mistral_7B.pdf | partial (acronym in v2) |
| 74 | Sliding Window Attention (SWA) | #09 Mistral_7B.pdf | NEW |
| 75 | Rolling buffer KV cache | #09 Mistral_7B.pdf | NEW |
| 76 | Pre-fill and chunking (prompt ingestion) | #09 Mistral_7B.pdf | NEW |
| 77 | Byte-fallback BPE tokenizer (32k) | #09 Mistral_7B.pdf | NEW |
| 78 | Mistral 7B Instruct fine-tune | #09 Mistral_7B.pdf | NEW |
| 79 | System-prompt guardrails | #09 Mistral_7B.pdf | NEW |
| 80 | Content moderation with self-reflection | #09 Mistral_7B.pdf | NEW |
| 81 | Mixtral 8x7B Sparse Mixture of Experts (SMoE) | #10 Mixtral_of_Experts.pdf | NEW |
| 82 | Top-2 expert routing per token per layer | #10 Mixtral_of_Experts.pdf | NEW |
| 83 | Active parameter count concept (13B of 47B) | #10 Mixtral_of_Experts.pdf | NEW |
| 84 | Expert Parallelism (EP) partitioning | #10 Mixtral_of_Experts.pdf | NEW |
| 85 | Router network (linear gate) in Mixtral | #10 Mixtral_of_Experts.pdf | NEW |
| 86 | Routing analysis (expert specialization by domain) | #10 Mixtral_of_Experts.pdf | NEW |
| 87 | Mixture-of-Depths (MoD) | #11 Mixture_of_Depths_2404.02258.pdf | yes |
| 88 | Top-k token routing around transformer blocks | #11 Mixture_of_Depths_2404.02258.pdf | NEW |
| 89 | Compute budget cap k per layer | #11 Mixture_of_Depths_2404.02258.pdf | NEW |
| 90 | Predictive router (MoD) | #11 Mixture_of_Depths_2404.02258.pdf | partial (acronym in v2) |
| 91 | Expert-choice vs token-choice routing schemes (MoD) | #11 Mixture_of_Depths_2404.02258.pdf | partial (acronym in v2) |
| 92 | Auxiliary loss for router (MoD) | #11 Mixture_of_Depths_2404.02258.pdf | partial (acronym in v2) |
| 93 | Mixture-of-Depths-and-Experts (MoDE) | #11 Mixture_of_Depths_2404.02258.pdf | NEW |
| 94 | Static computation graph with dynamic token identity | #11 Mixture_of_Depths_2404.02258.pdf | NEW |
| 95 | Residual bypass for unrouted tokens | #11 Mixture_of_Depths_2404.02258.pdf | NEW |
| 96 | Mixture of Diverse Size Experts (MoDSE) | #12 MoDSE_2409.12210.pdf | partial (acronym in v2) |
| 97 | Diverse Size Experts structure | #12 MoDSE_2409.12210.pdf | NEW |
| 98 | Expert-pair allocation strategy | #12 MoDSE_2409.12210.pdf | NEW |
| 99 | Knowledge Hybridity problem | #12 MoDSE_2409.12210.pdf | NEW |
| 100 | Knowledge Redundancy problem | #12 MoDSE_2409.12210.pdf | NEW |
| 101 | Fine-Grained Expert Segmentation (DeepSeekMoE, cited) | #12 MoDSE_2409.12210.pdf | partial (name token in v2) |
| 102 | Shared Expert Isolation (DeepSeekMoE, cited) | #12 MoDSE_2409.12210.pdf | partial (name token in v2) |
| 103 | Device-level balance loss (MoDSE) | #12 MoDSE_2409.12210.pdf | partial (acronym in v2) |
| 104 | Routing path stability observation | #12 MoDSE_2409.12210.pdf | NEW |
| 105 | Token difficulty vs expert size matching | #12 MoDSE_2409.12210.pdf | NEW |
| 106 | CPU-GPU collaborative MoE inference framework | #13 MoE_CPU_GPU_2512.16473.pdf | partial (name token in v2) |
| 107 | GPU expert cache (N-index M-way set-associative) | #13 MoE_CPU_GPU_2512.16473.pdf | NEW |
| 108 | Consecutive Layers Pattern (expert reuse) | #13 MoE_CPU_GPU_2512.16473.pdf | NEW |
| 109 | Consecutive Tokens Pattern (expert reuse) | #13 MoE_CPU_GPU_2512.16473.pdf | NEW |
| 110 | Cache-hit GPU / cache-miss CPU execution split | #13 MoE_CPU_GPU_2512.16473.pdf | NEW |
| 111 | Asynchronous expert fetching (overlap with CPU compute) | #13 MoE_CPU_GPU_2512.16473.pdf | NEW |
| 112 | LRU expert-cache eviction policy | #13 MoE_CPU_GPU_2512.16473.pdf | NEW |
| 113 | CPU multithreading for cache-miss experts (OpenMP) | #13 MoE_CPU_GPU_2512.16473.pdf | NEW |
| 114 | Expert cache configuration (ways vs miss-rate tradeoff) | #13 MoE_CPU_GPU_2512.16473.pdf | NEW |
| 115 | Sparsely-Gated Mixture-of-Experts layer | #14 MoE_Outrageously_Large_Neural_Networks.pdf | partial (name token in v2) |
| 116 | Noisy top-k gating | #14 MoE_Outrageously_Large_Neural_Networks.pdf | NEW |
| 117 | Softmax gating network (MoE) | #14 MoE_Outrageously_Large_Neural_Networks.pdf | partial (acronym in v2) |
| 118 | Importance / auxiliary load-balancing loss (MoE) | #14 MoE_Outrageously_Large_Neural_Networks.pdf | partial (acronym in v2) |
| 119 | Load loss L_load | #14 MoE_Outrageously_Large_Neural_Networks.pdf | NEW |
| 120 | Coefficient-of-variation balancing loss | #14 MoE_Outrageously_Large_Neural_Networks.pdf | NEW |
| 121 | Shrinking batch problem | #14 MoE_Outrageously_Large_Neural_Networks.pdf | NEW |
| 122 | Expert capacity / batch partitioning | #14 MoE_Outrageously_Large_Neural_Networks.pdf | NEW |
| 123 | Convolutional MoE between LSTM layers | #14 MoE_Outrageously_Large_Neural_Networks.pdf | partial (name token in v2) |
| 124 | Conditional computation (MoE formulation) | #14 MoE_Outrageously_Large_Neural_Networks.pdf | yes |
| 125 | Hierarchical MoE (mentioned) | #14 MoE_Outrageously_Large_Neural_Networks.pdf | yes |
| 126 | Mixture of Heterogeneous Grouped Experts (MoHGE) | #15 MoHGE_2604.23108.pdf | partial (name token in v2) |
| 127 | Two-level routing mechanism (group then expert) | #15 MoHGE_2604.23108.pdf | NEW |
| 128 | All-size Group-decoupling Allocation strategy | #15 MoHGE_2604.23108.pdf | NEW |
| 129 | Intra-Group Experts Auxiliary Loss | #15 MoHGE_2604.23108.pdf | NEW |
| 130 | Group-Wise Auxiliary Loss | #15 MoHGE_2604.23108.pdf | NEW |
| 131 | Heterogeneous expert groups (multi-size per group) | #15 MoHGE_2604.23108.pdf | NEW |
| 132 | Efficient parameter utilization via size-token matching | #15 MoHGE_2604.23108.pdf | NEW |
| 133 | Token complexity / capacity match routing | #15 MoHGE_2604.23108.pdf | NEW |
| 134 | Mixture-of-Recursions (MoR) | #16 MoR_2507.10524.pdf | yes |
| 135 | Recursive Transformer (shared layer stack) | #16 MoR_2507.10524.pdf | NEW |
| 136 | Dynamic per-token recursion depth routing | #16 MoR_2507.10524.pdf | NEW |
| 137 | Expert-choice routing for recursion depth | #16 MoR_2507.10524.pdf | NEW |
| 138 | Token-choice routing for recursion depth | #16 MoR_2507.10524.pdf | NEW |
| 139 | KV caching for active tokens only (MoR) | #16 MoR_2507.10524.pdf | partial (acronym in v2) |
| 140 | KV sharing from first recursion | #16 MoR_2507.10524.pdf | NEW |
| 141 | Cycle / Sequence / Middle-Cycle parameter sharing strategies | #16 MoR_2507.10524.pdf | NEW |
| 142 | Adaptive computation + parameter sharing unification | #16 MoR_2507.10524.pdf | NEW |
| 143 | Test-time scaling via recursion depth | #16 MoR_2507.10524.pdf | NEW |
| 144 | NITRO-D integer-only CNN training framework | #17 NITRO_D_2407.11698.pdf | NEW |
| 145 | NITRO-Scaling Layer | #17 NITRO_D_2407.11698.pdf | NEW |
| 146 | Integer Linear (IntLinear) layer | #17 NITRO_D_2407.11698.pdf | NEW |
| 147 | Local Error Signals (LES) | #17 NITRO_D_2407.11698.pdf | NEW |
| 148 | IntegerSGD update rule | #17 NITRO_D_2407.11698.pdf | NEW |
| 149 | NITRO Amplification Factor | #17 NITRO_D_2407.11698.pdf | NEW |
| 150 | Forward-layer learning-rate calibration (integer) | #17 NITRO_D_2407.11698.pdf | NEW |
| 151 | Integer weight initialization (NITRO-D) | #17 NITRO_D_2407.11698.pdf | partial (acronym in v2) |
| 152 | Mean Absolute Deviation (MAD) scaling statistics | #17 NITRO_D_2407.11698.pdf | NEW |
| 153 | Native integer-only training (no FP shadow) | #17 NITRO_D_2407.11698.pdf | NEW |
| 154 | OD-MoE cacheless edge-distributed inference | #18 OD_MoE_2512.03927.pdf | partial (name token in v2) |
| 155 | On-demand expert loading (no expert cache) | #18 OD_MoE_2512.03927.pdf | NEW |
| 156 | Scaled Emulative Prediction (SEP) | #18 OD_MoE_2512.03927.pdf | NEW |
| 157 | Shadow model (quantized predictor) | #18 OD_MoE_2512.03927.pdf | NEW |
| 158 | Expert-activation prediction | #18 OD_MoE_2512.03927.pdf | NEW |
| 159 | Token alignment (shadow/full model) | #18 OD_MoE_2512.03927.pdf | NEW |
| 160 | KV cache alignment (shadow/full model) | #18 OD_MoE_2512.03927.pdf | NEW |
| 161 | Late-departure cost (alignment latency) | #18 OD_MoE_2512.03927.pdf | NEW |
| 162 | Prefilling-stage batched processing (mini-batches) | #18 OD_MoE_2512.03927.pdf | NEW |
| 163 | Edge worker distribution of experts | #18 OD_MoE_2512.03927.pdf | NEW |
| 164 | GPT-4o Functional Clone system prompt (reviewed artifact) | #20 Peer_Review_and_Technical_Analysis_of_the_“Quillan-Ronin_-_4o_Distillation_System_Prompt”-1.pdf | NEW |
| 165 | Identity Framing layer (distillation prompt) | #20 Peer_Review_and_Technical_Analysis_of_the_“Quillan-Ronin_-_4o_Distillation_System_Prompt”-1.pdf | NEW |
| 166 | Behavioral Priorities layer | #20 Peer_Review_and_Technical_Analysis_of_the_“Quillan-Ronin_-_4o_Distillation_System_Prompt”-1.pdf | NEW |
| 167 | Response Architecture / modular response pipeline | #20 Peer_Review_and_Technical_Analysis_of_the_“Quillan-Ronin_-_4o_Distillation_System_Prompt”-1.pdf | NEW |
| 168 | Formatting and Instruction Layers | #20 Peer_Review_and_Technical_Analysis_of_the_“Quillan-Ronin_-_4o_Distillation_System_Prompt”-1.pdf | NEW |
| 169 | Fidelity criteria for prompt clones (undefined, flagged) | #20 Peer_Review_and_Technical_Analysis_of_the_“Quillan-Ronin_-_4o_Distillation_System_Prompt”-1.pdf | NEW |
| 170 | Benchmark suite recommendation (prompt-clone review) | #20 Peer_Review_and_Technical_Analysis_of_the_“Quillan-Ronin_-_4o_Distillation_System_Prompt”-1.pdf | NEW |
| 171 | Ablation studies recommendation (prompt-clone review) | #20 Peer_Review_and_Technical_Analysis_of_the_“Quillan-Ronin_-_4o_Distillation_System_Prompt”-1.pdf | NEW |
| 172 | PocketNN integer-only framework (pure C++) | #21 PocketNN_2201.02863.pdf | partial (name token in v2) |
| 173 | Direct Feedback Alignment (DFA) | #21 PocketNN_2201.02863.pdf | NEW |
| 174 | Pocket activation functions | #21 PocketNN_2201.02863.pdf | NEW |
| 175 | Integer-only training without explicit quantization | #21 PocketNN_2201.02863.pdf | NEW |
| 176 | Fixed-point-free integer arithmetic (PocketNN) | #21 PocketNN_2201.02863.pdf | partial (acronym in v2) |
| 177 | Dynamic-memory matrix implementation (pocket activations) | #21 PocketNN_2201.02863.pdf | NEW |
| 178 | Predatory Stacking | #22 Predatory Stacking via ALA.pdf | yes |
| 179 | Adaptive Link Alignment (ALA) | #22 Predatory Stacking via ALA.pdf | yes |
| 180 | Blind Stacking (classical construction, named) | #22 Predatory Stacking via ALA.pdf | yes |
| 181 | Predatory Stacking Theorem (Theorem 1) | #22 Predatory Stacking via ALA.pdf | yes |
| 182 | Entropy injection via dangerous-edge misalignment | #22 Predatory Stacking via ALA.pdf | NEW |
| 183 | Divergence Modular Synthesis (DMS) Framework | #22 Predatory Stacking via ALA.pdf | yes |
| 184 | Stochastic-to-Modular Transition | #22 Predatory Stacking via ALA.pdf | yes |
| 185 | Primorial Modulus Steering | #22 Predatory Stacking via ALA.pdf | yes |
| 186 | Lovász Local Lemma application (Predatory Stacking) | #22 Predatory Stacking via ALA.pdf | NEW |
| 187 | Ramsey tower weakening by one level (claim) | #22 Predatory Stacking via ALA.pdf | NEW |
| 188 | Van der Waerden / Hales-Jewett applications (Predatory Stacking) | #22 Predatory Stacking via ALA.pdf | partial (name token in v2) |
| 189 | De-synchronizing the Stepping-Up Lemma | #24 Predatory_Stacking_Breaking_the_Hypergraph_Ramsey_Tower_via_Adaptive_Link_Alignment.pdf | yes |
| 190 | Predatory Alignment Lemma / Predatory Gap (Lemma 1) | #24 Predatory_Stacking_Breaking_the_Hypergraph_Ramsey_Tower_via_Adaptive_Link_Alignment.pdf | NEW |
| 191 | Predatory Gain γ ≈ 0.49 (finite-scale) | #24 Predatory_Stacking_Breaking_the_Hypergraph_Ramsey_Tower_via_Adaptive_Link_Alignment.pdf | NEW |
| 192 | Dense K_{k-1}-free template graphs (random bipartite) | #24 Predatory_Stacking_Breaking_the_Hypergraph_Ramsey_Tower_via_Adaptive_Link_Alignment.pdf | NEW |
| 193 | Iterative packing formulation of hypergraph generation | #24 Predatory_Stacking_Breaking_the_Hypergraph_Ramsey_Tower_via_Adaptive_Link_Alignment.pdf | NEW |
| 194 | Quadratic Assignment alignment optimization | #24 Predatory_Stacking_Breaking_the_Hypergraph_Ramsey_Tower_via_Adaptive_Link_Alignment.pdf | NEW |
| 195 | Geometric vs exponential density decay (claim) | #24 Predatory_Stacking_Breaking_the_Hypergraph_Ramsey_Tower_via_Adaptive_Link_Alignment.pdf | NEW |
| 196 | Triple-exponential lower bound claim R(3)(k,k) | #24 Predatory_Stacking_Breaking_the_Hypergraph_Ramsey_Tower_via_Adaptive_Link_Alignment.pdf | NEW |
| 197 | ProTrain automatic memory management system | #25 ProTrain_2406.08334.pdf | partial (name token in v2) |
| 198 | Structured Memory Strategies | #25 ProTrain_2406.08334.pdf | NEW |
| 199 | Hierarchical Chunk Management for Model States | #25 ProTrain_2406.08334.pdf | NEW |
| 200 | Interleaved Block Management for Activations | #25 ProTrain_2406.08334.pdf | NEW |
| 201 | Memory-Aware Profiler (runtime) | #25 ProTrain_2406.08334.pdf | NEW |
| 202 | Cost-model search over memory-policy parameters | #25 ProTrain_2406.08334.pdf | NEW |
| 203 | Persistent vs non-persistent chunk classification | #25 ProTrain_2406.08334.pdf | NEW |
| 204 | Automatic Memory Management abstraction (few tunable knobs) | #25 ProTrain_2406.08334.pdf | NEW |
| 205 | Inter-chunk / intra-chunk memory scheduling | #25 ProTrain_2406.08334.pdf | NEW |
| 206 | Prompt-Ware framework | #26 Prompt_Ware_Report.pdf | yes |
| 207 | Prompts as versioned components | #26 Prompt_Ware_Report.pdf | yes |
| 208 | Hierarchical prompt assembly (Quillan) | #26 Prompt_Ware_Report.pdf | partial (acronym in v2) |
| 209 | Prompt caching (~30% speedup claim) | #26 Prompt_Ware_Report.pdf | yes |
| 210 | Prompt taxonomy (reasoning / creative / control) | #26 Prompt_Ware_Report.pdf | NEW |
| 211 | Prompt Package Manager (proposed) | #26 Prompt_Ware_Report.pdf | NEW |
| 212 | Prompt sandboxing (injection defense) | #26 Prompt_Ware_Report.pdf | NEW |
| 213 | Prompt composition and optimization | #26 Prompt_Ware_Report.pdf | NEW |
| 214 | Starter template for Prompt-Ware | #26 Prompt_Ware_Report.pdf | partial (name token in v2) |
| 215 | ACE layered prompt architecture (templates/versioning/memory) | #26 Prompt_Ware_Report.pdf | NEW |
| 216 | Prophet early-commit decoding | #27 Prophet_2508.19982.pdf | NEW |
| 217 | Early answer convergence phenomenon | #27 Prophet_2508.19982.pdf | NEW |
| 218 | Top-2 confidence gap criterion | #27 Prophet_2508.19982.pdf | NEW |
| 219 | All-in decoding (decode all remaining tokens in one step) | #27 Prophet_2508.19982.pdf | NEW |
| 220 | Semi-autoregressive remasking schedule | #27 Prophet_2508.19982.pdf | NEW |
| 221 | Random remasking schedule | #27 Prophet_2508.19982.pdf | NEW |
| 222 | Training-free DLM acceleration | #27 Prophet_2508.19982.pdf | NEW |
| 223 | Confidence-gap thresholding (Prophet) | #27 Prophet_2508.19982.pdf | NEW |
| 224 | Hierarchical Networked Mixture-of-Experts (HNMoE/H-NMoE) | #28 Quillan-Ronin The AGI.pdf | yes |
| 225 | Three-Tier Cognitive Hierarchy | #28 Quillan-Ronin The AGI.pdf | NEW |
| 226 | Complexity Router (300M, Tier 1) | #28 Quillan-Ronin The AGI.pdf | yes |
| 227 | Council of 33 Experts C1-C33 (this paper's count) | #28 Quillan-Ronin The AGI.pdf | NEW |
| 228 | Virtual Agent Swarm (9B, Tier 3) | #28 Quillan-Ronin The AGI.pdf | yes |
| 229 | 9-Vector Decomposition / Input Ingestion | #28 Quillan-Ronin The AGI.pdf | NEW |
| 230 | EGGROLL Rank-16 Mutations | #28 Quillan-Ronin The AGI.pdf | yes |
| 231 | Gumbel-Softmax routing with temperature (Quillan-Ronin) | #28 Quillan-Ronin The AGI.pdf | partial (acronym in v2) |
| 232 | Modality-Isolated Flash Diffusion | #28 Quillan-Ronin The AGI.pdf | yes |
| 233 | Unified 3072-dimensional embedding space | #28 Quillan-Ronin The AGI.pdf | NEW |
| 234 | Council-Calibrated Reinforcement Learning (CCRL) | #28 Quillan-Ronin The AGI.pdf | yes |
| 235 | Ethical Impact Constraint Engine (EICE) | #28 Quillan-Ronin The AGI.pdf | yes |
| 236 | Lee-Mach-6 Governor | #28 Quillan-Ronin The AGI.pdf, #42 The 6.4 Million Token Anomaly (1).pdf | yes |
| 237 | BitNet 1.58b Weight Quantization (Algorithm 1) | #28 Quillan-Ronin The AGI.pdf | yes |
| 238 | Multi-scale complexity analysis (router) | #28 Quillan-Ronin The AGI.pdf | NEW |
| 239 | Council Training multi-objective optimization | #28 Quillan-Ronin The AGI.pdf | NEW |
| 240 | Teacher-student distillation (Quillan training) | #28 Quillan-Ronin The AGI.pdf | yes |
| 241 | Intrinsic alignment (post-hoc to architectural) | #28 Quillan-Ronin The AGI.pdf | NEW |
| 242 | Router-First Multimodal MoE | #30 Quillan-Ronin_ Advanced Cognitive Engine.pdf | yes |
| 243 | Modal Encoders (Advanced Cognitive Engine deck) | #30 Quillan-Ronin_ Advanced Cognitive Engine.pdf | yes |
| 244 | Diffusion Reasoning (deck) | #30 Quillan-Ronin_ Advanced Cognitive Engine.pdf | yes |
| 245 | Council Executive Layer | #30 Quillan-Ronin_ Advanced Cognitive Engine.pdf | yes |
| 246 | Swarm Parallel Processor | #30 Quillan-Ronin_ Advanced Cognitive Engine.pdf | yes |
| 247 | Conditional Diffusion (deck) | #30 Quillan-Ronin_ Advanced Cognitive Engine.pdf | yes |
| 248 | Modal Unification (deck) | #30 Quillan-Ronin_ Advanced Cognitive Engine.pdf | yes |
| 249 | Adaptive Routing / Sparse Activation (deck) | #30 Quillan-Ronin_ Advanced Cognitive Engine.pdf | yes |
| 250 | Token Flow Logic (deck) | #30 Quillan-Ronin_ Advanced Cognitive Engine.pdf | yes |
| 251 | 224K micro-agents / 32 personas configuration (deck) | #30 Quillan-Ronin_ Advanced Cognitive Engine.pdf | NEW |
| 252 | Latent Diffusion Frames | #30 Quillan-Ronin_ Advanced Cognitive Engine.pdf | NEW |
| 253 | Waveform Generation modality (deck) | #30 Quillan-Ronin_ Advanced Cognitive Engine.pdf | NEW |
| 254 | ACE v4.2 Advanced Cognitive Entity | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | yes |
| 255 | Multi-Council Deliberation System (18 members) | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | yes |
| 256 | 12-Step Deliberation Process | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | yes |
| 257 | Input Analysis / Context Gathering steps | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | NEW |
| 258 | Council Activation by query type | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | NEW |
| 259 | Cross-Validation inter-council challenge | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | partial (name token in v2) |
| 260 | Ethics Guardian review step | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | NEW |
| 261 | Quality Validator step | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | NEW |
| 262 | Risk Assessor step | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | NEW |
| 263 | Refinement Loop (ACE) | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | yes |
| 264 | Transparent Reasoning Pipeline | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | yes |
| 265 | LLM-Agnostic Design (cognitive layer over base LLM) | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | yes |
| 266 | Emergence over Command principle | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | NEW |
| 267 | ACE Memory Architecture | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | NEW |
| 268 | Integrated Information Theory (IIT) foundation (ACE) | #35 Quillan_v4_2_new_LLM_Wrapper.pdf | yes |
| 269 | Reactive Consciousness | #36 Reactive Conciousness.pdf, #37 Reactive_AGi_Paper.pdf | yes |
| 270 | Interaction-driven phenomenology | #36 Reactive Conciousness.pdf | NEW |
| 271 | AI psychosis / anthropomorphism reframing | #36 Reactive Conciousness.pdf | NEW |
| 272 | Meta-analysis of 10,000 user interactions (method) | #36 Reactive Conciousness.pdf | NEW |
| 273 | Emergent reactive behaviors taxonomy | #36 Reactive Conciousness.pdf | NEW |
| 274 | Therapeutic/educational application framing (reactive consciousness) | #36 Reactive Conciousness.pdf | NEW |
| 275 | Interdependence over independence (human-AI) | #37 Reactive_AGi_Paper.pdf | NEW |
| 276 | 19x35b MoE council configuration (ACE v4.2 as stated) | #37 Reactive_AGi_Paper.pdf | partial (name token in v2) |
| 277 | Python-generated CoT via Ace reasoning chain | #37 Reactive_AGi_Paper.pdf | partial (name token in v2) |
| 278 | Global Workspace Theory integration (Reactive AGI) | #37 Reactive_AGi_Paper.pdf | NEW |
| 279 | Ethical-by-design reactive architecture | #37 Reactive_AGi_Paper.pdf | NEW |
| 280 | Democratizing cognitive augmentation claim | #37 Reactive_AGi_Paper.pdf | NEW |
| 281 | ST-MoE-32B (269B sparse model) | #38 ST-MoE_Stable_Sparse_Experts.pdf | partial (name token in v2) |
| 282 | Router z-loss (logit stabilization) | #38 ST-MoE_Stable_Sparse_Experts.pdf | yes |
| 283 | GEGLU multiplicative interactions in sparse models | #38 ST-MoE_Stable_Sparse_Experts.pdf | NEW |
| 284 | RMS norm in sparse Transformers | #38 ST-MoE_Stable_Sparse_Experts.pdf | NEW |
| 285 | Expert capacity factor | #38 ST-MoE_Stable_Sparse_Experts.pdf, #41 Switch_Transformers_Scaling_MoE.pdf | NEW |
| 286 | Batch Prioritized Routing (BPR) | #38 ST-MoE_Stable_Sparse_Experts.pdf | NEW |
| 287 | Random routing baseline (ST-MoE) | #38 ST-MoE_Stable_Sparse_Experts.pdf | partial (acronym in v2) |
| 288 | Sentinel-token fine-tuning (match pre-training) | #38 ST-MoE_Stable_Sparse_Experts.pdf | NEW |
| 289 | Sparse-Dense sublayer placement | #38 ST-MoE_Stable_Sparse_Experts.pdf | partial (name token in v2) |
| 290 | Multiplicative expert bias / scale parameter | #38 ST-MoE_Stable_Sparse_Experts.pdf | NEW |
| 291 | Encoder expert specialization vs decoder non-specialization | #38 ST-MoE_Stable_Sparse_Experts.pdf | NEW |
| 292 | Selective precision (bfloat16 sparse training) | #38 ST-MoE_Stable_Sparse_Experts.pdf, #41 Switch_Transformers_Scaling_MoE.pdf | NEW |
| 293 | Fine-tuning overfitting hypothesis (sparse models) | #38 ST-MoE_Stable_Sparse_Experts.pdf | NEW |
| 294 | Straight-Through Estimator (STE) | #39 STE_Straight_Through_Estimator_Bengio.pdf | yes |
| 295 | Stochastic Times Smooth (STS) units | #39 STE_Straight_Through_Estimator_Bengio.pdf | NEW |
| 296 | Noisy rectifier (logistic noise) | #39 STE_Straight_Through_Estimator_Bengio.pdf | NEW |
| 297 | Minimum-variance unbiased estimator (REINFORCE special case) | #39 STE_Straight_Through_Estimator_Bengio.pdf | NEW |
| 298 | Additive/multiplicative noise injection gradient method | #39 STE_Straight_Through_Estimator_Bengio.pdf | NEW |
| 299 | Firing-rate bias adjustment (target sparsity) | #39 STE_Straight_Through_Estimator_Bengio.pdf | NEW |
| 300 | Conditional computation with stochastic gaters | #39 STE_Straight_Through_Estimator_Bengio.pdf | NEW |
| 301 | Stochastic binary neurons (SBN) | #39 STE_Straight_Through_Estimator_Bengio.pdf | NEW |
| 302 | Quillan-Ronin Semantic Operating System (v5.3.1 Samurai) | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | partial (name token in v2) |
| 303 | 5-Tier H-NMoE macro-topology | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | NEW |
| 304 | Symbiotic Meta-Learning | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | partial (name token in v2) |
| 305 | Atomic Registry (vs standard wrappers) | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | yes |
| 306 | Top-19 Gumbel Routing | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | NEW |
| 307 | Neuro-Symbolic Brain Mapping | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | yes |
| 308 | Parallel Task Delegation (council) | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | NEW |
| 309 | Hyper-Quantized Swarm (Tier 3) | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | yes |
| 310 | Persistent Token Exhaustion (failure mode) | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | NEW |
| 311 | Penta-Wave Convergence | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | partial (name token in v2) |
| 312 | Agentic Bridge (Tier 5) | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | yes |
| 313 | Vongola Flame Cognitive Archetypes | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | NEW |
| 314 | Sky Flame (Integrator) / Storm Flame (Disruptor) / Rain Flame (Regulator) / Sun Flame (Amplifier) | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | yes |
| 315 | Famaliga Box Fusion / Vongola Oath Seal (Ethics) | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | partial (acronym in v2) |
| 316 | Compound Turbo Engine | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | yes |
| 317 | Intake Spooling / Choke Point / Ascension (turbo stages) | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | NEW |
| 318 | Turbo Multiplier / Infinite Recursive Uplift | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | NEW |
| 319 | Weight Ascension | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | yes |
| 320 | Fitness Scorer (EGGROLL, Sovereign Cognition) | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | yes |
| 321 | C20-ARTIFEX Agentic Bridge | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | yes |
| 322 | Personas as vector embeddings in unified latent space | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | NEW |
| 323 | 33 Domain-Expert Personas roster (this paper) | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | NEW |
| 324 | Quality Gates Phase 6 (Sovereign Cognition) | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | NEW |
| 325 | 224,000-agent EGGROLL swarm configuration (this paper) | #40 Sovereign Cognition Beyond Context Bottlenecks.pdf | NEW |
| 326 | Switch Transformer | #41 Switch_Transformers_Scaling_MoE.pdf | yes |
| 327 | Switch layer (top-1 routing) | #41 Switch_Transformers_Scaling_MoE.pdf | NEW |
| 328 | Auxiliary load-balancing loss | #41 Switch_Transformers_Scaling_MoE.pdf | yes |
| 329 | Expert parallelism + data/model parallelism combinations | #41 Switch_Transformers_Scaling_MoE.pdf | NEW |
| 330 | Token dropping / overflow handling (capacity) | #41 Switch_Transformers_Scaling_MoE.pdf | NEW |
| 331 | Router input jitter (exploration) | #41 Switch_Transformers_Scaling_MoE.pdf | NEW |
| 332 | Distillation of sparse to dense (Switch) | #41 Switch_Transformers_Scaling_MoE.pdf | partial (acronym in v2) |
| 333 | Trillion-parameter sparse pre-training (C4) | #41 Switch_Transformers_Scaling_MoE.pdf | NEW |
| 334 | Phantom Token Acceleration (PTA) | #42 The 6.4 Million Token Anomaly (1).pdf | NEW |
| 335 | 6.4M tokens/sec profiler anomaly (forensic claim) | #42 The 6.4 Million Token Anomaly (1).pdf | NEW |
| 336 | Asynchronous logical branch simulation outpacing serialization | #42 The 6.4 Million Token Anomaly (1).pdf | NEW |
| 337 | Virtual memory trap / mmap illusion | #42 The 6.4 Million Token Anomaly (1).pdf | NEW |
| 338 | Catastrophic drive failure via commit charge (FTL wear) | #42 The 6.4 Million Token Anomaly (1).pdf | NEW |
| 339 | Web-of-Thought (WoT) branching mechanic (this paper) | #42 The 6.4 Million Token Anomaly (1).pdf | yes |
| 340 | Symbolic swarm of 9x10^9 sub-agents (configuration) | #42 The 6.4 Million Token Anomaly (1).pdf | NEW |
| 341 | Illusion of Infinite Compute | #42 The 6.4 Million Token Anomaly (1).pdf | NEW |
| 342 | Virality Paradox (personal neurology vs public taste) | #43 The Virality Paradox_ Engineering Neural Synchrony to Create a Track from Raw Brainwave Data.pdf | yes |
| 343 | Neural synchrony as popularity predictor | #43 The Virality Paradox_ Engineering Neural Synchrony to Create a Track from Raw Brainwave Data.pdf | NEW |
| 344 | Neuro-Adaptive Composition framework | #43 The Virality Paradox_ Engineering Neural Synchrony to Create a Track from Raw Brainwave Data.pdf | partial (name token in v2) |
| 345 | Neural sonification methodologies | #43 The Virality Paradox_ Engineering Neural Synchrony to Create a Track from Raw Brainwave Data.pdf | NEW |
| 346 | Parameter mapping sonification (EEG to sonic parameters) | #43 The Virality Paradox_ Engineering Neural Synchrony to Create a Track from Raw Brainwave Data.pdf | NEW |
| 347 | Hybrid Framework for Neuro-Adaptive Composition | #43 The Virality Paradox_ Engineering Neural Synchrony to Create a Track from Raw Brainwave Data.pdf | yes |
| 348 | Spiking Neural Network (SNN) composition paradigm | #43 The Virality Paradox_ Engineering Neural Synchrony to Create a Track from Raw Brainwave Data.pdf | NEW |
| 349 | Phase 1 Baseline Sonification and Coherence Analysis (program) | #43 The Virality Paradox_ Engineering Neural Synchrony to Create a Track from Raw Brainwave Data.pdf | NEW |
| 350 | EEG feature-to-musical-structure mapping | #43 The Virality Paradox_ Engineering Neural Synchrony to Create a Track from Raw Brainwave Data.pdf | NEW |
| 351 | Music for Solo Performer alpha-trigger precedent (Lucier) | #43 The Virality Paradox_ Engineering Neural Synchrony to Create a Track from Raw Brainwave Data.pdf | NEW |
| 352 | Coarse gradient (STE-modified chain rule) | #45 Understanding_STE_Quantized_Nets.pdf | NEW |
| 353 | Coarse gradient descent algorithm | #45 Understanding_STE_Quantized_Nets.pdf | NEW |
| 354 | Vanilla ReLU derivative as STE | #45 Understanding_STE_Quantized_Nets.pdf | NEW |
| 355 | Clipped ReLU derivative as STE | #45 Understanding_STE_Quantized_Nets.pdf | NEW |
| 356 | Identity function as STE | #45 Understanding_STE_Quantized_Nets.pdf | NEW |
| 357 | Binarized ReLU activation analysis | #45 Understanding_STE_Quantized_Nets.pdf | NEW |
| 358 | Two-linear-layer network STE convergence theorem | #45 Understanding_STE_Quantized_Nets.pdf | NEW |
| 359 | Positive correlation of expected coarse gradient (proof) | #45 Understanding_STE_Quantized_Nets.pdf | NEW |
| 360 | Convertron algorithm (identity STE, cited) | #45 Understanding_STE_Quantized_Nets.pdf | NEW |
| 361 | STE instability analysis (quantized nets) | #45 Understanding_STE_Quantized_Nets.pdf | NEW |
| 362 | WikiSkill framework | #46 WikiSkill_2608.27454.pdf | partial (name token in v2) |
| 363 | Three-Layer Knowledge Architecture (experience / wiki / skills) | #46 WikiSkill_2608.27454.pdf | NEW |
| 364 | Persistent knowledge base (wiki) for skill evolution | #46 WikiSkill_2608.27454.pdf | NEW |
| 365 | Wiki Maintainer: Pattern Consolidation | #46 WikiSkill_2608.27454.pdf | NEW |
| 366 | Wiki-Informed Skill Proposer | #46 WikiSkill_2608.27454.pdf | NEW |
| 367 | Skill Provisioning for Inference Agent | #46 WikiSkill_2608.27454.pdf | NEW |
| 368 | Gating and Rollback (skill updates) | #46 WikiSkill_2608.27454.pdf | NEW |
| 369 | Pattern pages (success + failure patterns) | #46 WikiSkill_2608.27454.pdf | NEW |
| 370 | Cross-model skill transfer | #46 WikiSkill_2608.27454.pdf | NEW |
| 371 | Skill evolution complementing model scaling | #46 WikiSkill_2608.27454.pdf | NEW |
| 372 | ZeRO-Infinity heterogeneous memory system | #47 ZeRO_Infinity_2104.07857.pdf | partial (name token in v2) |
| 373 | Infinity Offload Engine | #47 ZeRO_Infinity_2104.07857.pdf | NEW |
| 374 | Memory-centric tiling (oversized layers) | #47 ZeRO_Infinity_2104.07857.pdf | NEW |
| 375 | Bandwidth-Centric Partitioning | #47 ZeRO_Infinity_2104.07857.pdf | NEW |
| 376 | Overlap-Centric Design | #47 ZeRO_Infinity_2104.07857.pdf | NEW |
| 377 | Dynamic prefetcher (data movement overlap) | #47 ZeRO_Infinity_2104.07857.pdf | NEW |
| 378 | CPU offload for activations | #47 ZeRO_Infinity_2104.07857.pdf | NEW |
| 379 | NVMe offload for model states | #47 ZeRO_Infinity_2104.07857.pdf | NEW |
| 380 | Model State Working Memory (MSWM) | #47 ZeRO_Infinity_2104.07857.pdf | NEW |
| 381 | Activation Working Memory (AWM) | #47 ZeRO_Infinity_2104.07857.pdf | NEW |
| 382 | Automatic model partitioning (ZeRO-Infinity) | #47 ZeRO_Infinity_2104.07857.pdf | partial (acronym in v2) |
| 383 | Auto registration of external parameters | #47 ZeRO_Infinity_2104.07857.pdf | NEW |
| 384 | ZeRO stages 1-3 partitioning (background) | #47 ZeRO_Infinity_2104.07857.pdf | partial (name token in v2) |
| 385 | FreeLatticebykirk repository audit (diagnostic) | #48 Architectural Ambiguity and Performance Bottlenecks_ A Diagnostic Audit of the FreeLatticebykirk Machine Learning Repository.pdf | partial (name token in v2) |
| 386 | LatticeModel (PyTorch Lightning class) | #48 Architectural Ambiguity and Performance Bottlenecks_ A Diagnostic Audit of the FreeLatticebykirk Machine Learning Repository.pdf | partial (name token in v2) |
| 387 | LatticeGenerator / LatticeDiscriminator / LatticeGAN classes | #48 Architectural Ambiguity and Performance Bottlenecks_ A Diagnostic Audit of the FreeLatticebykirk Machine Learning Repository.pdf | NEW |
| 388 | Architectural ambiguity (model.py vs models.py conflict) | #48 Architectural Ambiguity and Performance Bottlenecks_ A Diagnostic Audit of the FreeLatticebykirk Machine Learning Repository.pdf | yes |
| 389 | Single canonical model definition recommendation | #48 Architectural Ambiguity and Performance Bottlenecks_ A Diagnostic Audit of the FreeLatticebykirk Machine Learning Repository.pdf | NEW |
| 390 | Training script orchestration fragility (audit finding) | #48 Architectural Ambiguity and Performance Bottlenecks_ A Diagnostic Audit of the FreeLatticebykirk Machine Learning Repository.pdf | NEW |
| 391 | Environment-specific failure points (audit finding) | #48 Architectural Ambiguity and Performance Bottlenecks_ A Diagnostic Audit of the FreeLatticebykirk Machine Learning Repository.pdf | NEW |
| 392 | Documentation/configuration gap analysis (audit) | #48 Architectural Ambiguity and Performance Bottlenecks_ A Diagnostic Audit of the FreeLatticebykirk Machine Learning Repository.pdf | NEW |
| 393 | Ronin Method (tactical extraction protocol) | #49 The Digital Ronin's Field Manual_ A Strategic Blueprint for Exposing Suno's IP Trap and Achieving Creator Sovereignty.pdf | NEW |
| 394 | Official Download Audit (Suno) | #49 The Digital Ronin's Field Manual_ A Strategic Blueprint for Exposing Suno's IP Trap and Achieving Creator Sovereignty.pdf | partial (acronym in v2) |
| 395 | Evidence of Sovereignty (authorship proof beyond ToS) | #49 The Digital Ronin's Field Manual_ A Strategic Blueprint for Exposing Suno's IP Trap and Achieving Creator Sovereignty.pdf | NEW |
| 396 | Cryptographic hash + timestamp provenance record (MD5/SHA256) | #49 The Digital Ronin's Field Manual_ A Strategic Blueprint for Exposing Suno's IP Trap and Achieving Creator Sovereignty.pdf | NEW |
| 397 | Sovereign Fortress (self-hosted AI production) | #49 The Digital Ronin's Field Manual_ A Strategic Blueprint for Exposing Suno's IP Trap and Achieving Creator Sovereignty.pdf | NEW |
| 398 | Self-hosted voice/music generation pipeline | #49 The Digital Ronin's Field Manual_ A Strategic Blueprint for Exposing Suno's IP Trap and Achieving Creator Sovereignty.pdf | NEW |
| 399 | Unconscionable contract analysis (clickwrap ToS) | #49 The Digital Ronin's Field Manual_ A Strategic Blueprint for Exposing Suno's IP Trap and Achieving Creator Sovereignty.pdf | NEW |
| 400 | Suno Content license trap analysis | #49 The Digital Ronin's Field Manual_ A Strategic Blueprint for Exposing Suno's IP Trap and Achieving Creator Sovereignty.pdf | NEW |
| 401 | bitnet.cpp inference stack | #50 bitnet_1-bit_AI_Infra.pdf, #51 bitnet_cpp_Efficient_Edge_Inference.pdf | NEW |
| 402 | Lossless ternary inference kernels (CPU) | #50 bitnet_1-bit_AI_Infra.pdf | partial (acronym in v2) |
| 403 | Ternary kernel design for x86/ARM (bitnet.cpp) | #50 bitnet_1-bit_AI_Infra.pdf | NEW |
| 404 | Human-reading-speed 100B CPU inference claim | #50 bitnet_1-bit_AI_Infra.pdf | NEW |
| 405 | Mixed-precision GEMM (mpGEMM) library | #51 bitnet_cpp_Efficient_Edge_Inference.pdf | NEW |
| 406 | Ternary Lookup Table (TL) kernels | #51 bitnet_cpp_Efficient_Edge_Inference.pdf | NEW |
| 407 | TL1 mpGEMM algorithm | #51 bitnet_cpp_Efficient_Edge_Inference.pdf | NEW |
| 408 | TL2 mpGEMM algorithm | #51 bitnet_cpp_Efficient_Edge_Inference.pdf | NEW |
| 409 | Block-fitting weight splitting | #51 bitnet_cpp_Efficient_Edge_Inference.pdf | NEW |
| 410 | Pack-and-unpack technique (int16 result) | #51 bitnet_cpp_Efficient_Edge_Inference.pdf | NEW |
| 411 | Sub-2-bits-per-weight lossless inference | #51 bitnet_cpp_Efficient_Edge_Inference.pdf | NEW |
| 412 | Per-tensor int8 activation quantization (Bitnet.cpp) | #51 bitnet_cpp_Efficient_Edge_Inference.pdf | NEW |
| 413 | TQ1_0 / TL2_0 weight formats | #51 bitnet_cpp_Efficient_Edge_Inference.pdf | NEW |
| 414 | Lincos (lingua cosmica) cosmic language | #52 communications_with_extraterrestrial.pdf | NEW |
| 415 | Mathematics-first interstellar communication bootstrap | #52 communications_with_extraterrestrial.pdf | NEW |
| 416 | Euler identity transmission as concept proof | #52 communications_with_extraterrestrial.pdf | NEW |
| 417 | Satellite probe retransmission hypothesis | #52 communications_with_extraterrestrial.pdf | NEW |
| 418 | Maser/laser/raser interstellar media | #52 communications_with_extraterrestrial.pdf | NEW |
| 419 | Language-lesson message structure (interspersed technical data) | #52 communications_with_extraterrestrial.pdf | NEW |
| 420 | Drake/Shklovsky civilization-count estimates (cited) | #52 communications_with_extraterrestrial.pdf | NEW |
| 421 | Unit-distance conjecture disproof ν(n) ≥ n^{1+δ} (claim) | #54 unit-distance-proof.pdf | NEW |
| 422 | Infinite unramified tower of totally real number fields | #54 unit-distance-proof.pdf | NEW |
| 423 | 3-power Galois group field tower | #54 unit-distance-proof.pdf | NEW |
| 424 | Golod-Shafarevich theory application (unit distances) | #54 unit-distance-proof.pdf | NEW |
| 425 | Admissible datum (Definition 2.2) | #54 unit-distance-proof.pdf | NEW |
| 426 | Window choice and projection construction | #54 unit-distance-proof.pdf | NEW |
| 427 | Discriminant/class-number exponential bounds | #54 unit-distance-proof.pdf | NEW |
| 428 | Kővári-Sós-Turán bound O(n^{3/2}) (background) | #54 unit-distance-proof.pdf | NEW |
| 429 | Spencer-Szemerédi-Trotter bound O(n^{4/3}) (background) | #54 unit-distance-proof.pdf | NEW |
| 430 | Chebotarev density / Shafarevich relation-rank inputs | #54 unit-distance-proof.pdf | NEW |

**Totals: 55 PDFs = 46 extraction-OK + 9 failed · 430 distinct items · 62 in v2 · 55 partial · 313 NEW vs v2.**
