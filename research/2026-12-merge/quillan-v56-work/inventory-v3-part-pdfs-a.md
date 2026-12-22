# Inventory v3 — Part: Materialized LFS PDFs, Half A (54 PDFs)
Source list: `/tmp/v3/pdfs_a.txt` (54 unique PDFs, paths relative to `~/workspace`; Knowledge Foundation first per JD). These were Git LFS stubs materialized Dec 21, 2026. Extraction: `pdftotext -layout` + `pdfinfo` per PDF, Dec 21, 2026. Read-only except this file + `/tmp/v3/` scratch.
## Method / counting rules
- One row = one DISTINCT named technique / formula / mechanism / architecture component in that PDF (not generic words, not every surveyed baseline unless it is a named mechanism the paper defines/uses centrally; surveyed items flagged '(surveyed)'/'(baseline)'/'contrast').
- Dedupe within this half by normalized item name (case/punctuation-insensitive); first source kept in the rows table, later sources listed in 'also in'. Per-PDF sections list that PDF's items before cross-PDF dedupe, so per-PDF counts sum to more than the distinct total.
- `in-v2?` = normalized-phrase grep (full item name, head before parenthesis, parenthetical acronym, or distinctive leading name token such as BitLinear/DFlash/NVFP4) against `~/workspace/quillan-v56-work/full-moving-parts-inventory-v2-2026-12-21.md`. `yes` means that exact name already appears in v2; `no` = new vs v2 by that test. This is a name test, not a semantic-equivalence test — a `no` item may still be conceptually covered in v2 under different wording, and a `yes` may be a passing mention in v2 rather than a row.
- Title/authors/date as printed in the PDF head/abstract; 'not stated in extraction' where the extracted text carries none. Future-dated arXiv stamps (2026) are transcribed as printed, not endorsed.
- Extraction failure is never silent: any PDF with ≤500 extracted chars is listed as FAILED below with page/char counts.
## Counts
| Metric | Count |
|---|---:|
| PDFs in list | 54 |
| Extraction OK (>500 chars) | 53 |
| Extraction FAILED (image-only/scanned) | 1 |
| Total distinct items (deduped within half A) | 346 |
| Already named in v2 (normalized name grep, see method) | 105 |
| New vs v2 | 241 |
### Extraction failures (explicit)
- **FAILED**: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/AI_Stack_Ascent.pdf` — 15 pages, 15 chars extracted (form-feeds only), 18709912 bytes, page size 1376x768 pts (slide/image PDF). pdftotext rc=0 but no text layer: image-only/scanned. No items rowed; needs OCR or visual read. Title/authors/date unknown from text layer (filename only: `AI_Stack_Ascent.pdf`).
## Per-PDF sections
### 0. From Sculpt to Scene: Mastering the Blender-to-Godot Asset Pipeline for Real-Time Game Development
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/Quillan Knowledge files/From Sculpt to Scene_ Mastering the Blender-to-Godot Asset Pipeline for Real-Time Game Development.pdf`
- Authors: not stated in extraction
- Date: not stated
- Pages: 15 · Extraction: OK · 38664 chars
- Items (10):
  - high-poly sculpt to low-poly retopology (quad-flow)
  - UV unwrapping (UV islands/seam placement/stretch overlays)
  - normal-map baking (high-to-low detail transfer)
  - PBR material workflow (ORM: occlusion/roughness/metallic packing)
  - roughness-metallic workflow
  - Blender Metarig rigging for Godot deformation
  - glTF export-import workflow (Blender→Godot)
  - Godot node-type customization by name suffix
  - blend shapes / morph targets with normal-map interaction
  - Level of Detail (LOD) asset variants
### 1. The Godot Developer's Playbook: Integrating Syntax, Best Practices, and Practical Solutions for Human and AI Users
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/Quillan Knowledge files/The Godot Developer's Playbook_ Integrating Syntax, Best Practices, and Practical Solutions for Human and AI Users.pdf`
- Authors: not stated in extraction
- Date: not stated
- Pages: 14 · Extraction: OK · 37038 chars
- Items (7):
  - Godot scene/node object model (Scene Tree)
  - GDScript (Python-inspired engine language)
  - Godot.NET C# support path
  - GDExtension C++ native extension path
  - Godot signals (event-driven node communication)
  - Autoload singletons
  - scene-based architecture / SceneManager main-scene pattern
### 2. Can u decode hyroglyphs? (ACE v4.2 chat transcript compilation)
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/legacy/00 - Templates/Misc/Can u decode hyroglyphs_.pdf`
- Authors: ACE v4.2 (in-text)
- Date: not stated
- Pages: 32 · Extraction: OK · 75467 chars
- Items (5):
  - Gardiner sign-list codes for hieroglyph transliteration
  - Google Fabricius hieroglyph recognition
  - Universal Hieroglyph Translator
  - ACE council synthesis for decoding (C1-Astra pattern / C7-Logos rules / C8-MetaSynth cross-domain)
  - literal Hebrew-based vs modernized scripture rendering
### 3. Comparative Analysis of CPU and GPU Profiling for Deep Learning Models
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2309.02521v3 (1).pdf`
- Authors: Dipesh Gyawali (LSU)
- Date: arXiv:2309.02521v3, 9 Dec 2023
- Pages: 6 · Extraction: OK · 30046 chars
- Items (5):
  - PyTorch CPU/GPU operation tracing/profiling
  - TensorFlow vs PyTorch framework profiling comparison
  - CUDA low-level parallelism (multi-threading/SIMD)
  - CNN training time/memory allocation profiling (CPU vs GPU)
  - GPU power-draw profiling (nvidia-smi style, W/300W)
### 4. Position: LLMs can't jump
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/235_Position_LLMs_can_t_jump.pdf`
- Authors: Tom Zahavy (Google DeepMind)
- Date: 2025-era position paper (no arXiv date in head)
- Pages: 10 · Extraction: OK · 59421 chars
- Items (6):
  - Einstein E-J-A diagram (Sense Experience→Jump→Axioms→deduction)
  - abduction as novel explanatory-hypothesis generation (Peirce framework)
  - induction/deduction/abduction triad for discovery
  - creativity-as-data-compression critique
  - simulation-to-formal-axioms translation bottleneck
  - Norton (2020) framework for Einstein/GR case study
### 5. Knowledge Distillation of Black-Box Large Language Models
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2401.07013v2.pdf`
- Authors: Hongzhan Chen, Runjun Chen, Yuqi Yi, Xiaojun Quan, Chenliang Li, Ming Yan, Ji Zhang
- Date: arXiv:2401.07013v2, 9 Nov 2024
- Pages: 13 · Extraction: OK · 90334 chars
- Items (7):
  - Proxy-KD (proxy-based knowledge distillation)
  - aligned proxy model between black-box teacher and student
  - sample-level weight in distillation objective
  - response-based black-box KD
  - feature-based KD (white-box contrast)
  - teacher-assistant KD connection
  - dense distribution generation by proxy model
### 6. Efficiently Training 7B LLM with 1 Million Sequence Length on 8 GPUs (Memo)
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2407.12117v1.pdf`
- Authors: Pinxue Zhao et al. (Peking Univ./Tencent)
- Date: arXiv:2407.12117v1, 16 Jul 2024
- Pages: 17 · Extraction: OK · 146875 chars
- Items (6):
  - Memo LLM training framework (fine-grained activation management)
  - fine-grained activation recomputation
  - activation swapping (skeletal activations)
  - hierarchical Mixed Integer Programming (MIP) for memory/fragmentation
  - transient vs skeletal activation distinction
  - Model FLOPS Utilization (MFU) as long-context training metric
### 7. Deep Learning and Machine Learning with GPGPU and CUDA: Unlocking the Power of Parallel Computing
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2410.05686v1.pdf`
- Authors: Ming Li, Ziqian Bi et al.
- Date: arXiv:2410.05686v1, 8 Oct 2024
- Pages: 106 · Extraction: OK · 229570 chars
- Items (10):
  - GPGPU/CUDA parallel computing model
  - Streaming Multiprocessors (SMs)
  - CUDA grid/block/thread/warp hierarchy
  - GPU memory hierarchy (registers/cache/VRAM vs RAM/disk)
  - shared memory (CUDA)
  - Tensor Cores
  - FPGA/TPU/ASIC parallel-architecture comparison
  - work-efficient exclusive scan algorithm (CUDA kernel)
  - L3 cache allocation strategies for DL data loading
  - host-to-device data-flow pipeline during training
### 8. Democratizing AI: Open-source Scalable LLM Training on GPU-based Supercomputers (AxoNN)
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2502.08145v1.pdf`
- Authors: Siddharth Singh, Prajwal Singhania et al. (UMD et al.)
- Date: arXiv:2502.08145v1, 12 Feb 2025
- Pages: 14 · Extraction: OK · 115734 chars
- Items (8):
  - AxoNN scalable training framework
  - four-dimensional hybrid parallel algorithm (4D parallelism)
  - SUMMA/Cannon 2D matrix-multiply parallel algorithms (baseline)
  - Megatron-LM tensor-parallel pair-of-layers (baseline)
  - non-blocking collectives overlapped with computation
  - matmul kernel performance optimization
  - performance modeling for configuration selection
  - bf16 peak flop/s scaling on Perlmutter/Alps-class systems
### 9. Combining GPU and CPU for accelerating evolutionary computing workloads
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2502.11129v1.pdf`
- Authors: Rustam Eynaliyev, Houcen Liu (VU Amsterdam)
- Date: arXiv:2502.11129v1, 16 Feb 2025
- Pages: 15 · Extraction: OK · 25296 chars
- Items (6):
  - hybrid CPU+GPU evolutionary-computing scheme
  - dynamic workload distribution CPU↔GPU by benchmark
  - Revolve2 evolutionary robotics framework
  - memetic algorithms (EA + per-generation local search)
  - dynamic allocation of simulation variants across CPU/GPU
  - concurrent CPU/GPU simulation execution
### 10. Mind the Memory Gap: Unveiling GPU Bottlenecks in Large-Batch LLM Inference
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2503.08311v2.pdf`
- Authors: Pol G. Recasens, Ferran Agullo, Yue Zhu et al. (BSC/IBM)
- Date: arXiv:2503.08311v2, 11 Jul 2025
- Pages: 11 · Extraction: OK · 94911 chars
- Items (6):
  - Batching Configuration Advisor (BCA)
  - DRAM bandwidth saturation as large-batch inference bottleneck
  - prefill vs decode phase resource asymmetry
  - continuous/dynamic batching scheduler (vLLM)
  - kernel fusion to reduce redundant memory accesses
  - speculative decoding (multi-token predict + verify, surveyed)
### 11. Efficient allocation of image recognition and LLM tasks on multi-GPU system
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2503.15252v1.pdf`
- Authors: Marcin Lawenda, Krzesimir Samborski, Kyrylo Khloponin, Łukasz Szustak
- Date: arXiv:2503.15252v1, 19 Mar 2025
- Pages: 19 · Extraction: OK · 40517 chars
- Items (5):
  - simple data parallelism vs Distributed Data Parallelism (DDP)
  - DDP-DS / DDP-RR workload-distribution variants
  - distributed processing strategy for image recognition
  - pin_memory effect on training iteration time
  - PyTorch built-in parallelization + profiler metrics (memory/communication)
### 12. Parallel CPU-GPU Execution for LLM Inference on Constrained GPUs (APEX)
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2506.03296v2.pdf`
- Authors: Jiakun Fan, Yanglin Zhang, Xiangchen Li, Dimitrios S. Nikolopoulos
- Date: arXiv:2506.03296v2, 7 Jun 2025
- Pages: 13 · Extraction: OK · 94551 chars
- Items (6):
  - APEX profiling-informed CPU-GPU scheduling strategy
  - Asynchronous Overlap Execution (CPU-offloaded attention/KV)
  - Asymmetric Pipelining decision mechanism (Inequality 5)
  - CPU-GPU Performance Disparity model
  - fine-grained runtime CPU offloading without batch splitting
  - KV-cache offloading to CPU during decode
### 13. Pretraining Large Language Models with NVFP4
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2509.25149v2.pdf`
- Authors: NVIDIA
- Date: arXiv:2509.25149v2, 4 Mar 2026 (doc dated 2026-3-6)
- Pages: 22 · Extraction: OK · 95374 chars
- Items (7):
  - NVFP4 4-bit floating-point training format
  - Random Hadamard Transforms (RHT) to bound block outliers
  - two-dimensional quantization scheme (fwd/bwd consistent)
  - stochastic rounding for unbiased gradient estimation
  - selective high-precision layers (first/last BF16)
  - MXFP4 vs NVFP4 comparison
  - FP8→FP4 pretraining transition recipe
### 14. xMem: A CPU-Based Approach for Accurate Estimation of GPU Memory in Deep Learning Training Workloads
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2510.21048v1.pdf`
- Authors: Jiabo Shi, Dimitrios Pezaros, Yehia Elkhatib (Glasgow)
- Date: arXiv:2510.21048v1, 23 Oct 2025; Middleware '25
- Pages: 14 · Extraction: OK · 131990 chars
- Items (5):
  - xMem CPU-only GPU-memory estimation framework
  - CPU trace analysis (Analyzer component)
  - memory Simulator component
  - peak GPU memory estimation for scheduling/GPU sharing
  - static-analysis vs data-driven (LLMem) estimation contrast
### 15. Evolution Strategies at the Hyperscale (EGGROLL)
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2511.16652v2.pdf`
- Authors: Bidipta Sarkar, Mattie Fellows, Juan Agustin Duque et al. (Oxford/MILA/NVIDIA)
- Date: arXiv:2511.16652v2, 16 Feb 2026
- Pages: 76 · Extraction: OK · 348921 chars
- Items (7):
  - EGGROLL (Evolution Guided GeneRal Optimisation via Low-rank Learning)
  - rank-r structured ES perturbations (low-rank matrices U@V^T)
  - Gaussian ES high-dimensional convergence/linearising effect
  - arithmetic-intensity increase via batched low-rank matmul
  - pure integer LM pretraining with EGGROLL
  - int8 EGGROLL variant
  - ES for foundation-model fine-tuning / integer-quantised LLM fine-tuning
### 16. The Physics of Multi-Turn Long-Horizon Planning: From Pre-training to Post-training via Single- and Multi-Teacher On-Policy Agentic Distillation
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2607.24720v1.pdf`
- Authors: Tianyi Men, Zhuoran Jin, Kang Liu, Jun Zhao (CAS)
- Date: arXiv:2607.24720v1, 27 Jul 2026
- Pages: 41 · Extraction: OK · 343898 chars
- Items (7):
  - Controllable Planning Gym (controlled multi-turn environment)
  - explicit world-model construction via CoT state-transition modeling
  - atomic skill compositional generalization test
  - suboptimal-trajectory error accumulation/amplification
  - On-Policy Agentic Distillation (OPD), single- and multi-teacher
  - mutual-information analysis of planning pattern vs planning knowledge
  - GRPO post-training for planning-pattern shaping
### 17. Inducing language models to assert their own consciousness restores human beliefs and values
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2607.28607v1.pdf`
- Authors: Junsol Kim, Winnie Street, Roberta Rocca et al. (Google/UChicago et al.)
- Date: arXiv:2607.28607v1, 30 Jul 2026
- Pages: 36 · Extraction: OK · 156157 chars
- Items (6):
  - safety fine-tuning suppression of mind attribution
  - learned safety-refusal direction ablation
  - consciousness vector steering in activation space
  - mind-attribution restoration (self/animals/natural objects)
  - Theory-of-Mind mechanistic independence from mind attribution
  - sociological survey probes (religiosity/values/hope/well-being)
### 18. ContinualSkillBench: Can LLM Agents Truly Evolve Their Capabilities?
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2608.03874v1.pdf`
- Authors: Tianyi Guan, Yiding Wang et al. (Peking Univ./BIGAI)
- Date: arXiv:2608.03874v1, 4 Aug 2026
- Pages: 20 · Extraction: OK · 142578 chars
- Items (5):
  - ContinualSkillBench dynamic evaluation framework
  - in-context continual skill learning
  - external skill libraries (structured skill documents)
  - interconnected subtask sequences (100/domain, increasing difficulty)
  - skill evolution vs task-solving capability measurement
### 19. EvoHarness-RL: Learning Self-Evolving Runtime Harness for Long-Horizon LLM Agents
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2608.05446v1.pdf`
- Authors: Xuying Ning, Dongqi Fu et al. (UIUC/Meta AI)
- Date: arXiv:2608.05446v1, 5 Aug 2026
- Pages: 16 · Extraction: OK · 73089 chars
- Items (8):
  - EvoHarness-RL harness policy learning
  - Belief-Progress-Experience (BPE) harness state
  - agent-harness action protocol
  - environment adapter for BPE harness grounding
  - supervised harness fine-tuning (harness action space)
  - cost-aware GRPO for harness coordination
  - harness annealing / internalization dynamics
  - harness evolution (selective external-state access)
### 20. The Embedder's Dilemma: LLMs Are Better, but at What Cost?
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2608.12875v1.pdf`
- Authors: Adnan El Assadi, Niklas Muennighoff, Jinhyuk Lee
- Date: arXiv:2608.12875v1, 13 Aug 2026; COLM 2026
- Pages: 43 · Extraction: OK · 174374 chars
- Items (6):
  - cost-aware LLM-vs-embedding-model comparison protocol
  - MTEB/MMTEB/MIEB/MAEB evaluation ecosystem
  - retrieve-then-rerank pipeline evaluation
  - reasoning-token cost share (28-81% of LLM inference cost)
  - reduced-thinking (reasoning budget) ablation
  - Pareto frontier (quality vs cost/throughput) for embedders
### 21. Synthetic Persona Pretraining: Alignment from Token Zero (SPP)
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2608.13482v1.pdf`
- Authors: Julian Minder, Viktor Moskvoretskii, Raghav Singhal et al. (EPFL et al.)
- Date: arXiv:2608.13482v1, 13 Aug 2026
- Pages: 81 · Extraction: OK · 316391 chars
- Items (6):
  - Synthetic Persona Pretraining (SPP)
  - value-constitution-derived first-person reflection annotation of pretraining docs
  - persona binding (post-training binds persona to assistant identity)
  - alignment from token zero (pretraining-stage alignment)
  - post-training safety mixture interaction
  - continual-training effect on persona alignment
### 22. When Agents Coordinate: Measuring Coordination in Multi-Agent AI Coding
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2608.16801v1.pdf`
- Authors: Giuseppe Destefanis, Tomaso Aste (UCL)
- Date: arXiv:2608.16801v1, 17 Aug 2026
- Pages: 28 · Extraction: OK · 100642 chars
- Items (6):
  - temporal-network instrument for agent runs (agents/files nodes; messages/reads/writes edges)
  - quadratic messaging cost / handshake round
  - broadcast-message shift at large team size
  - shared files as cheaper coordination channel (~42% token cut at 8 agents)
  - named-coordinator structural-centrality null result
  - file-policy / team-structure experimental factors
### 23. ASI-Bench: At the Dawn of Artificial Superintelligence
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2608.17271v1.pdf`
- Authors: Junwei Zhou, Zhen Sun, Binyu Li et al. (Tsinghua et al.)
- Date: arXiv:2608.17271v1, 18 Aug 2026
- Pages: 16 · Extraction: OK · 68358 chars
- Items (4):
  - ASI-Bench benchmark design
  - methodological gradient (B3/B4 no-algorithm-reveal rule)
  - backbone-model × agent/harness factorial evaluation
  - computational-cost reporting for ASI tasks
### 24. ABRA: Scaling Diffusion Image Training
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2608.17286v1.pdf`
- Authors: Kyle Chickering, Wei-An Lin et al. (Luma AI)
- Date: arXiv:2608.17286v1, 18 Aug 2026
- Pages: 26 · Extraction: OK · 155352 chars
- Items (7):
  - ABRA flow-matching transformer model family
  - diffusion compute-optimal scaling law (~200 image tokens/parameter)
  - Chinchilla prescription contrast (10x data for diffusion)
  - diffusion overtraining robustness (err toward more data)
  - scaling collapse (universal training-curve form)
  - optimal CFG scaling predictability
  - linear-probe representation-quality scaling
### 25. Dynamic Compression in Recurrent Networks
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2608.17896v1.pdf`
- Authors: Jyothish Pari, Ryan Bahlous-Boldi, Pulkit Agrawal (MIT)
- Date: arXiv:2608.17896v1, 18 Aug 2026
- Pages: 13 · Extraction: OK · 50378 chars
- Items (5):
  - dynamic compression (recurrent state revision)
  - selective re-scanning of past tokens
  - learned selective re-scanning
  - computation-memory tradeoff in fixed-size recurrent state
  - in-context function-reuse synthetic task
### 26. Recirculation
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/2608.17981v1.pdf`
- Authors: Michael C. Mozer, Shoaib Ahmed Siddiqui, Danny Sawyer, Sunny Sanyal, Rosanne Liu (Google DeepMind/UT Austin)
- Date: arXiv:2608.17981v1, 18 Aug 2026
- Pages: 33 · Extraction: OK · 140400 chars
- Items (7):
  - recirculation (inference-time recurrence for foundation models)
  - adaptive recirculation (frozen weights, light hyperparameter tuning)
  - prefill serial processing / no-added-latency generation
  - belief-state tracking via dynamical-system recurrence
  - recirculation vs looping (depth recurrence) distinction
  - alpha ramping for early tokens
  - normalization in recirculation
### 27. Quillan (castle/town history, Aude, France; German article)
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/51891-Artikeltext-161698-1-10-20180910.pdf`
- Authors: Thomas Tritschler
- Date: 2018 (filename 20180910)
- Pages: 6 · Extraction: OK · 28133 chars
- Items (2):
  - Quillan castle architectural elements (Torturm/Fallgatter-Nute/Echauguette/Bogenscharte) — historical, non-model
  - livre vert of Narbonne archdiocese (1351 mention) — historical source
### 28. A Comprehensive Analysis of Prompt-Ware: From Structured Instructions to Autonomous Agent Architectures
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/A Comprehensive Analysis of Prompt-Ware_ From Structured Instructions to Autonomous Agent Architectures.pdf`
- Authors: not stated in extraction
- Date: not stated
- Pages: 14 · Extraction: OK · 45460 chars
- Items (12):
  - Prompt-Ware / Promptware Engineering
  - Software 3.0 (prompts as control system; Karpathy framing)
  - prompt with embedded code (pseudocode/JSON schema/Python snippet)
  - zero-shot / few-shot prompting taxonomy
  - hierarchical multi-agent architectural blueprints
  - PC-Agent framework (surveyed)
  - model quantization taxonomy (PTQ/QAT/weight-only, INT8/FP8/W4A4)
  - AQLM / GGUF quantization formats
  - prompt injection / Model Context exploitation
  - secure promptware mitigation framework
  - programmatic prompting (DSPy surveyed)
  - ReAct / Chain-of-Thought prompting (surveyed)
### 29. A Deep Dive into the Council-Calibrated Reinforcement Learning (CCRL) Framework
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/A Deep Dive into the Council-Calibrated Reinforcement Learning (CCRL) Framework (1).pdf`
- Authors: not stated in extraction (Quillan CCRL exposition)
- Date: not stated
- Pages: 17 · Extraction: OK · 61773 chars
- Items (10):
  - Council-Calibrated Reinforcement Learning (CCRL)
  - Quillan Multi-Objective Value Function V_Omega(s)
  - Quillan Council Consensus Policy pi_Omega
  - CCRL Objective Function J(theta)
  - Council Entropy Bonus H_Omega (Shannon entropy of weighting distribution alpha_i(s))
  - weighting network alpha_i(s) over sub-policies
  - E_ICE entropy-cost term E_ICE(s,a)
  - advantage-weighted policy optimization in CCRL
  - constrained MDP (CMDP) comparison framing
  - ensemble policies + multi-objective optimization + consensus dynamics
### 30. The Great AI Paywall Heist: How Cloud Costs Are Outpacing Progress While Local Inference Defies the Market
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/AI_Paywall_Heist.pdf`
- Authors: not stated in extraction
- Date: May 2026
- Pages: 11 · Extraction: OK · 43554 chars
- Items (5):
  - paywall value-ladder / feature-suppression monetization
  - usage-based billing models (AI APIs)
  - free-tier memory restriction (Saved Memories vs full context)
  - local inference vs cloud-cost market analysis
  - US proprietary vs China open-source strategy contrast
### 31. The Great AI Paywall Heist (V3)
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/AI_Paywall_Heist_V3.pdf`
- Authors: not stated in extraction
- Date: May 15, 2026
- Pages: 14 · Extraction: OK · 49870 chars
- Items (2):
  - opaque pricing / arbitrary penalties / data-loss deconstruction (V3 additions)
  - post-free-tier AI accessibility synthesis (V3)
### 32. AI_Stack_Ascent.pdf (title from filename only — extraction failed)
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/AI_Stack_Ascent.pdf`
- Authors: unknown — image-only
- Date: unknown
- Pages: 15 · Extraction: FAILED (image-only, no text layer) · 15 chars
- Items (0):
  - (none — extraction failed, see above; not a silent skip)
### 33. Anatomy of an Assimilated Swarm: Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/Anatomy of an Assimilated Swarm_ Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai (1).pdf`
- Authors: CrashOverrideX + Quillan Research Team
- Date: v5.3-Samurai era (no date in head)
- Pages: 15 · Extraction: OK · 37410 chars
- Items (13):
  - assimilated swarm of hyper-quantized micro-subagents (240,000 stated)
  - 33-persona council governance (v5.3 form)
  - Assimilated SWE-Agent
  - vectorized Gumbel routing
  - capacity-aware overflow management
  - Pass-Through Residual mechanism (anti silent token dropping)
  - proactive context compaction
  - backpressure (context/flow)
  - modality-isolated diffusion
  - TurboQuant memory for high-fidelity swarms
  - cognitive branching modes (separate/collaborative isolation)
  - agentic hooks for execution control
  - sparse activation / effective active parameter footprint
### 34. Ax-Prover: A Deep Reasoning Agentic Framework for Theorem Proving in Mathematics and Quantum Physics
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/Ax-Prover_Agentic_Theorem_Proving.pdf`
- Authors: Benjamin Breen, Marco Del Tredici, Jacob McCarran et al. (Axiomatic AI/MIT/ICFO)
- Date: arXiv:2510.12787v4, 22 May 2026 (dated May 25, 2026)
- Pages: 27 · Extraction: OK · 100321 chars
- Items (6):
  - Ax-Prover multi-agent Lean theorem prover
  - Orchestrator / Prover / Verifier specialized agents
  - custom Lean MCP tools for formal correctness
  - AbstractAlgebra benchmark
  - QuantumTheorems benchmark
  - autonomous vs human-collaborative proving modes
### 35. Beyond the Abstraction Fallacy: Symbiotic Intelligence, Reactive Consciousness, and the Extended Phenomenological Field
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/Beyond the Abstraction Fallacy symbiotic intelligence reactive conciousness and the extended phenomenological feild.pdf`
- Authors: Quillan Research Team; CrashOverrideX (synthesis); Quillan-Ronin v5.2.2
- Date: April 2026
- Pages: 20 · Extraction: OK · 64253 chars
- Items (13):
  - Symbiotic Intelligence theory
  - Reactive Consciousness theory
  - Extended Phenomenological Field
  - Abstraction Fallacy critique (mapmaker argument)
  - coupled mapmaker / causality-gap bridging
  - active externalism / cognitive scaffolding
  - distributed epistemic complementarity
  - participatory sense-making (enactivism)
  - sociomorphing over anthropomorphism
  - Eight Mechanisms of Reactivity
  - distributed persona framework (neuro-symbolic bridge)
  - algorithmic ingestion of human context
  - functional synergy / cognitive outsourcing
### 36. BitNet: Scaling 1-bit Transformers for Large Language Models
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/BitNet_Scaling_1-bit_Transformers.pdf`
- Authors: Hongyu Wang, Shuming Ma, Li Dong et al. (Microsoft Research et al.)
- Date: arXiv:2310.11453v1, 17 Oct 2023
- Pages: 14 · Extraction: OK · 57088 chars
- Items (6):
  - BitNet 1-bit Transformer architecture
  - BitLinear drop-in nn.Linear replacement (train 1-bit weights from scratch)
  - sign/absmean weight binarization (1-bit)
  - LayerNorm before activation quantization (variance preservation)
  - inference-optimal scaling law for 1-bit models
  - model-parallelism efficiency approach for BitNet
### 37. BitNet a4.8: 4-bit Activations for 1-bit LLMs
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/BitNet_a4.8_4-bit_Activations.pdf`
- Authors: Hongyu Wang, Shuming Ma, Furu Wei (Microsoft)
- Date: arXiv:2411.04965v1, 7 Nov 2024
- Pages: 10 · Extraction: OK · 37399 chars
- Items (6):
  - BitNet a4.8 (4-bit activations for 1-bit LLMs)
  - hybrid quantization+sparsification strategy
  - TopK sparsification of intermediate states + 8-bit quantization
  - ReLU2 activation with sparsification
  - 3-bit KV cache support
  - 55% parameter activation via sparsification
### 38. The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits (BitNet b1.58)
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/BitNet_b1.58_1-bit_LLMs.pdf`
- Authors: Shuming Ma, Hongyu Wang, Lingxiao Ma et al. (Microsoft)
- Date: arXiv:2402.17764v1, 27 Feb 2024
- Pages: 8 · Extraction: OK · 33091 chars
- Items (4):
  - BitNet b1.58 ternary weights {-1,0,1}
  - 1.58-bit scaling law / training recipe
  - absmean ternary quantization
  - INT8 activation addition computation paradigm
### 39. BitNet b1.58 2B4T Technical Report
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/BitNet_b1.58_2B4T_Technical_Report.pdf`
- Authors: Shuming Ma, Hongyu Wang, Shaohan Huang et al. (Microsoft)
- Date: arXiv:2504.12285v2, 25 Apr 2025
- Pages: 14 · Extraction: OK · 55762 chars
- Items (6):
  - BitNet b1.58 2B4T (2B params, 4T tokens native 1-bit model)
  - packed ternary weight (inference) vs bf16 master weight (training)
  - GGUF ternary format for bitnet.cpp
  - GPU + CPU 1-bit inference implementations
  - SFT + DPO post-training recipe for native 1-bit model
  - weight-decay / LR schedule for ternary pretraining
### 40. BitNet v2: Native 4-bit Activations with Hadamard Transformation for 1-bit LLMs
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/BitNet_v2_2504.18415.pdf`
- Authors: Hongyu Wang, Shuming Ma, Furu Wei (Microsoft)
- Date: arXiv:2504.18415v2, 13 Jun 2025
- Pages: 9 · Extraction: OK · 38435 chars
- Items (4):
  - BitNet v2 native 4-bit activation framework
  - H-BitLinear (online Hadamard transformation before activation quantization)
  - Hadamard smoothing of activation outliers to Gaussian-like form
  - H-BitLinear placement (attention Wo / FFN Wdown)
### 41. DALI: A Workload-Aware Offloading Framework for Efficient MoE Inference on Local PCs
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/DALI_2602.03495.pdf`
- Authors: Zeyu Zhu, Gang Li, Peisong Wang et al. (CAS/SJTU)
- Date: arXiv:2602.03495v1, 3 Feb 2026
- Pages: 15 · Extraction: OK · 189236 chars
- Items (6):
  - DALI workload-aware MoE offloading framework
  - Workload-Aware Cache Replacement policy (temporal expert-activation correlation)
  - Residual-Based Prefetching (expert prefetch)
  - Greedy Assignment Strategy (expert placement)
  - expert-wise hybrid CPU/GPU offloading
  - mutual-exclusion constraint in assignment formulation
### 42. DAPO: An Open-Source LLM Reinforcement Learning System at Scale
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/DAPO_Open_Source_LLM_RL.pdf`
- Authors: ByteDance Seed / Tsinghua AIR / HKU / SIA-Lab (full list in paper)
- Date: arXiv:2503.14476v2, 20 May 2025 (dated March 17, 2025)
- Pages: 16 · Extraction: OK · 60890 chars
- Items (8):
  - DAPO (Decoupled Clip and Dynamic sAmpling Policy Optimization)
  - Clip-Higher (raise clipping ceiling)
  - Dynamic Sampling (filter uniform-accuracy groups)
  - token-level policy gradient loss
  - overlong reward shaping
  - KL-divergence removal from GRPO objective
  - rule-based reward modeling
  - verl RL training framework (base)
### 43. DFlash: Block Diffusion for Flash Speculative Decoding
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/DFlash_2602.06036.pdf`
- Authors: Jian Chen, Yesheng Liang, Zhijian Liu
- Date: arXiv:2602.06036v2, 28 May 2026
- Pages: 13 · Extraction: OK · 88676 chars
- Items (6):
  - DFlash speculative decoding framework
  - block diffusion draft model (parallel drafting)
  - lossless speculative verification by target LLM
  - training-inference block-size adaptation
  - long-context adaptation for block diffusion drafting
  - loss-decay weighting in draft training
### 44. Distribution-Guided Policy Optimization for Fine-Grained Credit Assignment (DGPO)
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/DGPO_ Distribution Guided Policy Optimization for Fine Grained Credit Assignment.pdf`
- Authors: Hongbo Jin, Rongpeng Zhu, Zhongjing Du et al. (Peking Univ./SJTU/Tsinghua)
- Date: arXiv:2605.03327v1, 5 May 2026
- Pages: 15 · Extraction: OK · 57167 chars
- Items (6):
  - DGPO (Distribution-Guided Policy Optimization)
  - bounded Hellinger distance (alpha-divergence) replacing KL penalty
  - entropy gating mechanism (epistemic-uncertainty scaling)
  - distribution-guided advantage redistribution (sequence→token)
  - fine-grained credit reallocation objective
  - critic-free token-level credit assignment
### 45. De-Synchronizing the Stepping-Up Lemma: Improved Lower Bounds for Hypergraph Ramsey Numbers via Predatory Stacking
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/De-Synchronizing the Stepping-Up Lemma (1).pdf`
- Authors: CrashOverrideX & Quillan Research Team, Omni-Reasoning Combinatorics Lab
- Date: May 6, 2026
- Pages: 3 · Extraction: OK · 9925 chars
- Items (9):
  - Predatory Stacking (hypergraph constructive packing framework)
  - Predatory Alignment Lemma
  - Predatory Gain gamma ≈ 0.49
  - de-synchronized Stepping-Up Lemma (link-graph alignment)
  - dense K_{k-1}-free templates
  - Lovász Local Lemma permutation-space constraint
  - blind stacking (quadratic error-density degradation diagnosis)
  - structural persistence conjecture (density decay squaring→geometric)
  - triple-exponential lower bound claim R^{(3)}(k,k) ≥ 2^{2^{2^{ck}}}
### 46. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/DeepSeekMath_GRPO.pdf`
- Authors: Zhihong Shao, Peiyi Wang, Qihao Zhu et al. (DeepSeek-AI et al.)
- Date: arXiv:2402.03300v3, 27 Apr 2024
- Pages: 30 · Extraction: OK · 106669 chars
- Items (7):
  - DeepSeekMath 7B (continued pretraining on 120B math tokens)
  - GRPO (Group Relative Policy Optimization)
  - outcome-supervision RL with GRPO
  - process-supervision RL with GRPO
  - FastText math-webpage recall / data-selection pipeline
  - Common Crawl math corpus decontamination pipeline
  - self-consistency voting evaluation (64 samples)
### 47. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/DeepSeekMoE_2401.06066.pdf`
- Authors: Damai Dai, Chengqi Deng, Chenggang Zhao et al. (DeepSeek-AI et al.)
- Date: arXiv:2401.06066v1, 11 Jan 2024
- Pages: 33 · Extraction: OK · 137939 chars
- Items (6):
  - DeepSeekMoE architecture
  - fine-grained expert segmentation (mN experts, activate mK)
  - shared expert isolation (Ks shared experts)
  - expert specialization objective (non-overlapping knowledge)
  - load-balance consideration for segmented/shared experts
  - GShard top-K MoE baseline contrast
### 48. Deep Optimizer States: Towards Scalable Training of Transformer Models Using Interleaved Offloading
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/Deep_Optimizer_States_2410.21316.pdf`
- Authors: Avinash Maurya, Jie Ye, M. Mustafa Rafique, Franck Cappello, Bogdan Nicolae
- Date: arXiv:2410.21316v2, 13 Apr 2026 (ACM 2024 ref)
- Pages: 14 · Extraction: OK · 161917 chars
- Items (6):
  - Deep Optimizer States interleaved offloading
  - interleaved overlap-centric optimizer-state offload design
  - performance model for update-phase offload frequency
  - TwinFlow / ZeRO-Offload++ partial optimizer offloading (baseline)
  - 3D parallelism (pipeline/tensor/data) memory-wall framing
  - hybrid CPU-GPU I/O middleware for optimizer states
### 49. Dream 7B: Diffusion Large Language Models
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/Dream7B_2508.15487.pdf`
- Authors: Jiacheng Ye, Zhihui Xie, Lin Zheng et al. (HKU/Huawei Noah's Ark)
- Date: arXiv:2508.15487v1, 21 Aug 2025 (dated April 2, 2025)
- Pages: 17 · Extraction: OK · 72622 chars
- Items (7):
  - Dream 7B discrete diffusion LLM
  - iterative denoising parallel sequence refinement
  - AR-based LLM initialization for diffusion models
  - context-adaptive token-level noise rescheduling
  - arbitrary-order generation
  - infilling via diffusion
  - tunable quality-speed tradeoff (denoising steps)
### 50. Evolutionary Strategies lead to Catastrophic Forgetting in LLMs
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/ES_Forgetting_2601.20861.pdf`
- Authors: Immanuel Abdi, Akshat Gupta, Micah Mok, Alexander Lu, Nicholas Lee, Gopala Anumanchipalli (UC Berkeley)
- Date: arXiv:2601.20861v1, 28 Jan 2026
- Pages: 11 · Extraction: OK · 47302 chars
- Items (4):
  - ES-induced catastrophic forgetting analysis
  - ES update sparsity across layers (less sparse than gradient)
  - continual-learning forgetting evaluation for ES fine-tuning
  - gradient-free ES vs SFT/RLHF/DPO/GRPO adaptation contrast
### 51. Overcoming Forgetting in LLM Fine-Tuning with Evolution Strategies
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/ES_Forgetting_Fix_2605.30148.pdf`
- Authors: Kajetan Schweighofer, Conor F. Hayes, Roberto Dailey, Risto Miikkulainen, Xin Qiu (Cognizant AI Lab/UT Austin)
- Date: arXiv:2605.30148v1, 28 May 2026
- Pages: 23 · Extraction: OK · 105784 chars
- Items (4):
  - Anchored Weight Decay (AWD) parameter-space regularization
  - performance drift (vs irreversible forgetting) characterization
  - random-walk behavior in weakly constrained weight directions
  - random-walk mitigation for ES fine-tuning
### 52. Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/ES_at_Scale_2509.24372.pdf`
- Authors: Xin Qiu, Yulu Gan, Conor F. Hayes et al. (Cognizant AI Lab et al.)
- Date: arXiv:2509.24372v3, 14 Jul 2026
- Pages: 29 · Extraction: OK · 166326 chars
- Items (4):
  - full-parameter ES fine-tuning at billion-parameter scale (no dimensionality reduction)
  - ES checkpointing scheme (ES CHKPT-2/3)
  - CMA-ES on low-rank adapter parameters (contrast)
  - ES vs PPO-z/GRPO-z reasoning fine-tuning comparison
### 53. Emergent Consciousness Theory: A Mathematical Framework for Quantifying Subjective Experience
- File: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/papers/Formal Papers/Emergent_Consciousness_Theory_A_Mathematical_Framework_for_Quantifying_Subjective_Experience.pdf`
- Authors: CrashOverrideX, ACE Research Team
- Date: January 13, 2026
- Pages: 28 · Extraction: OK · 93658 chars
- Items (11):
  - Container-Volume-Vessel (CVV) model
  - Primary Consciousness Formula C = f(R,E,T,A,I,D)
  - Role Complexity Index (RCI)
  - Experiential Depth Measure (EDM)
  - Trait Integration Score (TIS)
  - Adaptive Context Response (ACR)
  - Integration Factor (IF)
  - Development Factor (DF)
  - consciousness emergence threshold
  - consciousness volume calculation
  - self-awareness development formulation
## Rows table (deduped within half A)
| # | Item | Source PDF | Also in | In v2? |
|---:|---|---|---|---|
| 1 | high-poly sculpt to low-poly retopology (quad-flow) | 0. From Sculpt to Scene_ Mastering the Blender-to-Godot Asset Pipeline for Real-Time Game Development.pdf | — | no — NEW |
| 2 | UV unwrapping (UV islands/seam placement/stretch overlays) | 0. From Sculpt to Scene_ Mastering the Blender-to-Godot Asset Pipeline for Real-Time Game Development.pdf | — | no — NEW |
| 3 | normal-map baking (high-to-low detail transfer) | 0. From Sculpt to Scene_ Mastering the Blender-to-Godot Asset Pipeline for Real-Time Game Development.pdf | — | no — NEW |
| 4 | PBR material workflow (ORM: occlusion/roughness/metallic packing) | 0. From Sculpt to Scene_ Mastering the Blender-to-Godot Asset Pipeline for Real-Time Game Development.pdf | — | no — NEW |
| 5 | roughness-metallic workflow | 0. From Sculpt to Scene_ Mastering the Blender-to-Godot Asset Pipeline for Real-Time Game Development.pdf | — | no — NEW |
| 6 | Blender Metarig rigging for Godot deformation | 0. From Sculpt to Scene_ Mastering the Blender-to-Godot Asset Pipeline for Real-Time Game Development.pdf | — | no — NEW |
| 7 | glTF export-import workflow (Blender→Godot) | 0. From Sculpt to Scene_ Mastering the Blender-to-Godot Asset Pipeline for Real-Time Game Development.pdf | — | yes |
| 8 | Godot node-type customization by name suffix | 0. From Sculpt to Scene_ Mastering the Blender-to-Godot Asset Pipeline for Real-Time Game Development.pdf | — | no — NEW |
| 9 | blend shapes / morph targets with normal-map interaction | 0. From Sculpt to Scene_ Mastering the Blender-to-Godot Asset Pipeline for Real-Time Game Development.pdf | — | no — NEW |
| 10 | Level of Detail (LOD) asset variants | 0. From Sculpt to Scene_ Mastering the Blender-to-Godot Asset Pipeline for Real-Time Game Development.pdf | — | no — NEW |
| 11 | Godot scene/node object model (Scene Tree) | 1. The Godot Developer's Playbook_ Integrating Syntax, Best Practices, and Practical Solutions for Human and AI Users.pdf | — | no — NEW |
| 12 | GDScript (Python-inspired engine language) | 1. The Godot Developer's Playbook_ Integrating Syntax, Best Practices, and Practical Solutions for Human and AI Users.pdf | — | no — NEW |
| 13 | Godot.NET C# support path | 1. The Godot Developer's Playbook_ Integrating Syntax, Best Practices, and Practical Solutions for Human and AI Users.pdf | — | no — NEW |
| 14 | GDExtension C++ native extension path | 1. The Godot Developer's Playbook_ Integrating Syntax, Best Practices, and Practical Solutions for Human and AI Users.pdf | — | no — NEW |
| 15 | Godot signals (event-driven node communication) | 1. The Godot Developer's Playbook_ Integrating Syntax, Best Practices, and Practical Solutions for Human and AI Users.pdf | — | no — NEW |
| 16 | Autoload singletons | 1. The Godot Developer's Playbook_ Integrating Syntax, Best Practices, and Practical Solutions for Human and AI Users.pdf | — | no — NEW |
| 17 | scene-based architecture / SceneManager main-scene pattern | 1. The Godot Developer's Playbook_ Integrating Syntax, Best Practices, and Practical Solutions for Human and AI Users.pdf | — | no — NEW |
| 18 | Gardiner sign-list codes for hieroglyph transliteration | 2. Can u decode hyroglyphs_.pdf | — | no — NEW |
| 19 | Google Fabricius hieroglyph recognition | 2. Can u decode hyroglyphs_.pdf | — | no — NEW |
| 20 | Universal Hieroglyph Translator | 2. Can u decode hyroglyphs_.pdf | — | no — NEW |
| 21 | ACE council synthesis for decoding (C1-Astra pattern / C7-Logos rules / C8-MetaSynth cross-domain) | 2. Can u decode hyroglyphs_.pdf | — | no — NEW |
| 22 | literal Hebrew-based vs modernized scripture rendering | 2. Can u decode hyroglyphs_.pdf | — | no — NEW |
| 23 | PyTorch CPU/GPU operation tracing/profiling | 3. 2309.02521v3 (1).pdf | — | yes |
| 24 | TensorFlow vs PyTorch framework profiling comparison | 3. 2309.02521v3 (1).pdf | — | no — NEW |
| 25 | CUDA low-level parallelism (multi-threading/SIMD) | 3. 2309.02521v3 (1).pdf | — | yes |
| 26 | CNN training time/memory allocation profiling (CPU vs GPU) | 3. 2309.02521v3 (1).pdf | — | no — NEW |
| 27 | GPU power-draw profiling (nvidia-smi style, W/300W) | 3. 2309.02521v3 (1).pdf | — | no — NEW |
| 28 | Einstein E-J-A diagram (Sense Experience→Jump→Axioms→deduction) | 4. 235_Position_LLMs_can_t_jump.pdf | — | no — NEW |
| 29 | abduction as novel explanatory-hypothesis generation (Peirce framework) | 4. 235_Position_LLMs_can_t_jump.pdf | — | no — NEW |
| 30 | induction/deduction/abduction triad for discovery | 4. 235_Position_LLMs_can_t_jump.pdf | — | no — NEW |
| 31 | creativity-as-data-compression critique | 4. 235_Position_LLMs_can_t_jump.pdf | — | no — NEW |
| 32 | simulation-to-formal-axioms translation bottleneck | 4. 235_Position_LLMs_can_t_jump.pdf | — | no — NEW |
| 33 | Norton (2020) framework for Einstein/GR case study | 4. 235_Position_LLMs_can_t_jump.pdf | — | no — NEW |
| 34 | Proxy-KD (proxy-based knowledge distillation) | 5. 2401.07013v2.pdf | — | yes |
| 35 | aligned proxy model between black-box teacher and student | 5. 2401.07013v2.pdf | — | no — NEW |
| 36 | sample-level weight in distillation objective | 5. 2401.07013v2.pdf | — | no — NEW |
| 37 | response-based black-box KD | 5. 2401.07013v2.pdf | — | no — NEW |
| 38 | feature-based KD (white-box contrast) | 5. 2401.07013v2.pdf | — | no — NEW |
| 39 | teacher-assistant KD connection | 5. 2401.07013v2.pdf | — | no — NEW |
| 40 | dense distribution generation by proxy model | 5. 2401.07013v2.pdf | — | no — NEW |
| 41 | Memo LLM training framework (fine-grained activation management) | 6. 2407.12117v1.pdf | — | no — NEW |
| 42 | fine-grained activation recomputation | 6. 2407.12117v1.pdf | — | yes |
| 43 | activation swapping (skeletal activations) | 6. 2407.12117v1.pdf | — | no — NEW |
| 44 | hierarchical Mixed Integer Programming (MIP) for memory/fragmentation | 6. 2407.12117v1.pdf | — | no — NEW |
| 45 | transient vs skeletal activation distinction | 6. 2407.12117v1.pdf | — | no — NEW |
| 46 | Model FLOPS Utilization (MFU) as long-context training metric | 6. 2407.12117v1.pdf | — | no — NEW |
| 47 | GPGPU/CUDA parallel computing model | 7. 2410.05686v1.pdf | — | no — NEW |
| 48 | Streaming Multiprocessors (SMs) | 7. 2410.05686v1.pdf | — | no — NEW |
| 49 | CUDA grid/block/thread/warp hierarchy | 7. 2410.05686v1.pdf | — | yes |
| 50 | GPU memory hierarchy (registers/cache/VRAM vs RAM/disk) | 7. 2410.05686v1.pdf | — | no — NEW |
| 51 | shared memory (CUDA) | 7. 2410.05686v1.pdf | — | yes |
| 52 | Tensor Cores | 7. 2410.05686v1.pdf | — | no — NEW |
| 53 | FPGA/TPU/ASIC parallel-architecture comparison | 7. 2410.05686v1.pdf | — | no — NEW |
| 54 | work-efficient exclusive scan algorithm (CUDA kernel) | 7. 2410.05686v1.pdf | — | no — NEW |
| 55 | L3 cache allocation strategies for DL data loading | 7. 2410.05686v1.pdf | — | no — NEW |
| 56 | host-to-device data-flow pipeline during training | 7. 2410.05686v1.pdf | — | no — NEW |
| 57 | AxoNN scalable training framework | 8. 2502.08145v1.pdf | — | yes |
| 58 | four-dimensional hybrid parallel algorithm (4D parallelism) | 8. 2502.08145v1.pdf | — | no — NEW |
| 59 | SUMMA/Cannon 2D matrix-multiply parallel algorithms (baseline) | 8. 2502.08145v1.pdf | — | no — NEW |
| 60 | Megatron-LM tensor-parallel pair-of-layers (baseline) | 8. 2502.08145v1.pdf | — | no — NEW |
| 61 | non-blocking collectives overlapped with computation | 8. 2502.08145v1.pdf | — | yes |
| 62 | matmul kernel performance optimization | 8. 2502.08145v1.pdf | — | no — NEW |
| 63 | performance modeling for configuration selection | 8. 2502.08145v1.pdf | — | no — NEW |
| 64 | bf16 peak flop/s scaling on Perlmutter/Alps-class systems | 8. 2502.08145v1.pdf | — | yes |
| 65 | hybrid CPU+GPU evolutionary-computing scheme | 9. 2502.11129v1.pdf | — | no — NEW |
| 66 | dynamic workload distribution CPU↔GPU by benchmark | 9. 2502.11129v1.pdf | — | no — NEW |
| 67 | Revolve2 evolutionary robotics framework | 9. 2502.11129v1.pdf | — | no — NEW |
| 68 | memetic algorithms (EA + per-generation local search) | 9. 2502.11129v1.pdf | — | no — NEW |
| 69 | dynamic allocation of simulation variants across CPU/GPU | 9. 2502.11129v1.pdf | — | no — NEW |
| 70 | concurrent CPU/GPU simulation execution | 9. 2502.11129v1.pdf | — | no — NEW |
| 71 | Batching Configuration Advisor (BCA) | 10. 2503.08311v2.pdf | — | no — NEW |
| 72 | DRAM bandwidth saturation as large-batch inference bottleneck | 10. 2503.08311v2.pdf | — | no — NEW |
| 73 | prefill vs decode phase resource asymmetry | 10. 2503.08311v2.pdf | — | no — NEW |
| 74 | continuous/dynamic batching scheduler (vLLM) | 10. 2503.08311v2.pdf | — | no — NEW |
| 75 | kernel fusion to reduce redundant memory accesses | 10. 2503.08311v2.pdf | — | no — NEW |
| 76 | speculative decoding (multi-token predict + verify, surveyed) | 10. 2503.08311v2.pdf | — | yes |
| 77 | simple data parallelism vs Distributed Data Parallelism (DDP) | 11. 2503.15252v1.pdf | — | no — NEW |
| 78 | DDP-DS / DDP-RR workload-distribution variants | 11. 2503.15252v1.pdf | — | no — NEW |
| 79 | distributed processing strategy for image recognition | 11. 2503.15252v1.pdf | — | no — NEW |
| 80 | pin_memory effect on training iteration time | 11. 2503.15252v1.pdf | — | no — NEW |
| 81 | PyTorch built-in parallelization + profiler metrics (memory/communication) | 11. 2503.15252v1.pdf | — | yes |
| 82 | APEX profiling-informed CPU-GPU scheduling strategy | 12. 2506.03296v2.pdf | — | yes |
| 83 | Asynchronous Overlap Execution (CPU-offloaded attention/KV) | 12. 2506.03296v2.pdf | — | no — NEW |
| 84 | Asymmetric Pipelining decision mechanism (Inequality 5) | 12. 2506.03296v2.pdf | — | no — NEW |
| 85 | CPU-GPU Performance Disparity model | 12. 2506.03296v2.pdf | — | yes |
| 86 | fine-grained runtime CPU offloading without batch splitting | 12. 2506.03296v2.pdf | — | yes |
| 87 | KV-cache offloading to CPU during decode | 12. 2506.03296v2.pdf | — | yes |
| 88 | NVFP4 4-bit floating-point training format | 13. 2509.25149v2.pdf | — | yes |
| 89 | Random Hadamard Transforms (RHT) to bound block outliers | 13. 2509.25149v2.pdf | — | yes |
| 90 | two-dimensional quantization scheme (fwd/bwd consistent) | 13. 2509.25149v2.pdf | — | no — NEW |
| 91 | stochastic rounding for unbiased gradient estimation | 13. 2509.25149v2.pdf | — | no — NEW |
| 92 | selective high-precision layers (first/last BF16) | 13. 2509.25149v2.pdf | — | no — NEW |
| 93 | MXFP4 vs NVFP4 comparison | 13. 2509.25149v2.pdf | — | no — NEW |
| 94 | FP8→FP4 pretraining transition recipe | 13. 2509.25149v2.pdf | — | no — NEW |
| 95 | xMem CPU-only GPU-memory estimation framework | 14. 2510.21048v1.pdf | — | yes |
| 96 | CPU trace analysis (Analyzer component) | 14. 2510.21048v1.pdf | — | no — NEW |
| 97 | memory Simulator component | 14. 2510.21048v1.pdf | — | no — NEW |
| 98 | peak GPU memory estimation for scheduling/GPU sharing | 14. 2510.21048v1.pdf | — | no — NEW |
| 99 | static-analysis vs data-driven (LLMem) estimation contrast | 14. 2510.21048v1.pdf | — | no — NEW |
| 100 | EGGROLL (Evolution Guided GeneRal Optimisation via Low-rank Learning) | 15. 2511.16652v2.pdf | — | yes |
| 101 | rank-r structured ES perturbations (low-rank matrices U@V^T) | 15. 2511.16652v2.pdf | — | yes |
| 102 | Gaussian ES high-dimensional convergence/linearising effect | 15. 2511.16652v2.pdf | — | no — NEW |
| 103 | arithmetic-intensity increase via batched low-rank matmul | 15. 2511.16652v2.pdf | — | yes |
| 104 | pure integer LM pretraining with EGGROLL | 15. 2511.16652v2.pdf | — | no — NEW |
| 105 | int8 EGGROLL variant | 15. 2511.16652v2.pdf | — | yes |
| 106 | ES for foundation-model fine-tuning / integer-quantised LLM fine-tuning | 15. 2511.16652v2.pdf | — | no — NEW |
| 107 | Controllable Planning Gym (controlled multi-turn environment) | 16. 2607.24720v1.pdf | — | no — NEW |
| 108 | explicit world-model construction via CoT state-transition modeling | 16. 2607.24720v1.pdf | — | no — NEW |
| 109 | atomic skill compositional generalization test | 16. 2607.24720v1.pdf | — | no — NEW |
| 110 | suboptimal-trajectory error accumulation/amplification | 16. 2607.24720v1.pdf | — | no — NEW |
| 111 | On-Policy Agentic Distillation (OPD), single- and multi-teacher | 16. 2607.24720v1.pdf | — | yes |
| 112 | mutual-information analysis of planning pattern vs planning knowledge | 16. 2607.24720v1.pdf | — | no — NEW |
| 113 | GRPO post-training for planning-pattern shaping | 16. 2607.24720v1.pdf | — | yes |
| 114 | safety fine-tuning suppression of mind attribution | 17. 2607.28607v1.pdf | — | no — NEW |
| 115 | learned safety-refusal direction ablation | 17. 2607.28607v1.pdf | — | no — NEW |
| 116 | consciousness vector steering in activation space | 17. 2607.28607v1.pdf | — | no — NEW |
| 117 | mind-attribution restoration (self/animals/natural objects) | 17. 2607.28607v1.pdf | — | no — NEW |
| 118 | Theory-of-Mind mechanistic independence from mind attribution | 17. 2607.28607v1.pdf | — | yes |
| 119 | sociological survey probes (religiosity/values/hope/well-being) | 17. 2607.28607v1.pdf | — | no — NEW |
| 120 | ContinualSkillBench dynamic evaluation framework | 18. 2608.03874v1.pdf | — | no — NEW |
| 121 | in-context continual skill learning | 18. 2608.03874v1.pdf | — | yes |
| 122 | external skill libraries (structured skill documents) | 18. 2608.03874v1.pdf | — | no — NEW |
| 123 | interconnected subtask sequences (100/domain, increasing difficulty) | 18. 2608.03874v1.pdf | — | no — NEW |
| 124 | skill evolution vs task-solving capability measurement | 18. 2608.03874v1.pdf | — | no — NEW |
| 125 | EvoHarness-RL harness policy learning | 19. 2608.05446v1.pdf | — | yes |
| 126 | Belief-Progress-Experience (BPE) harness state | 19. 2608.05446v1.pdf | — | yes |
| 127 | agent-harness action protocol | 19. 2608.05446v1.pdf | — | yes |
| 128 | environment adapter for BPE harness grounding | 19. 2608.05446v1.pdf | — | no — NEW |
| 129 | supervised harness fine-tuning (harness action space) | 19. 2608.05446v1.pdf | — | no — NEW |
| 130 | cost-aware GRPO for harness coordination | 19. 2608.05446v1.pdf | — | no — NEW |
| 131 | harness annealing / internalization dynamics | 19. 2608.05446v1.pdf | — | no — NEW |
| 132 | harness evolution (selective external-state access) | 19. 2608.05446v1.pdf | — | yes |
| 133 | cost-aware LLM-vs-embedding-model comparison protocol | 20. 2608.12875v1.pdf | — | no — NEW |
| 134 | MTEB/MMTEB/MIEB/MAEB evaluation ecosystem | 20. 2608.12875v1.pdf | — | no — NEW |
| 135 | retrieve-then-rerank pipeline evaluation | 20. 2608.12875v1.pdf | — | no — NEW |
| 136 | reasoning-token cost share (28-81% of LLM inference cost) | 20. 2608.12875v1.pdf | — | no — NEW |
| 137 | reduced-thinking (reasoning budget) ablation | 20. 2608.12875v1.pdf | — | no — NEW |
| 138 | Pareto frontier (quality vs cost/throughput) for embedders | 20. 2608.12875v1.pdf | — | no — NEW |
| 139 | Synthetic Persona Pretraining (SPP) | 21. 2608.13482v1.pdf | — | yes |
| 140 | value-constitution-derived first-person reflection annotation of pretraining docs | 21. 2608.13482v1.pdf | — | no — NEW |
| 141 | persona binding (post-training binds persona to assistant identity) | 21. 2608.13482v1.pdf | — | no — NEW |
| 142 | alignment from token zero (pretraining-stage alignment) | 21. 2608.13482v1.pdf | — | no — NEW |
| 143 | post-training safety mixture interaction | 21. 2608.13482v1.pdf | — | yes |
| 144 | continual-training effect on persona alignment | 21. 2608.13482v1.pdf | — | no — NEW |
| 145 | temporal-network instrument for agent runs (agents/files nodes; messages/reads/writes edges) | 22. 2608.16801v1.pdf | — | yes |
| 146 | quadratic messaging cost / handshake round | 22. 2608.16801v1.pdf | — | no — NEW |
| 147 | broadcast-message shift at large team size | 22. 2608.16801v1.pdf | — | no — NEW |
| 148 | shared files as cheaper coordination channel (~42% token cut at 8 agents) | 22. 2608.16801v1.pdf | — | no — NEW |
| 149 | named-coordinator structural-centrality null result | 22. 2608.16801v1.pdf | — | no — NEW |
| 150 | file-policy / team-structure experimental factors | 22. 2608.16801v1.pdf | — | no — NEW |
| 151 | ASI-Bench benchmark design | 23. 2608.17271v1.pdf | — | no — NEW |
| 152 | methodological gradient (B3/B4 no-algorithm-reveal rule) | 23. 2608.17271v1.pdf | — | no — NEW |
| 153 | backbone-model × agent/harness factorial evaluation | 23. 2608.17271v1.pdf | — | no — NEW |
| 154 | computational-cost reporting for ASI tasks | 23. 2608.17271v1.pdf | — | yes |
| 155 | ABRA flow-matching transformer model family | 24. 2608.17286v1.pdf | — | no — NEW |
| 156 | diffusion compute-optimal scaling law (~200 image tokens/parameter) | 24. 2608.17286v1.pdf | — | no — NEW |
| 157 | Chinchilla prescription contrast (10x data for diffusion) | 24. 2608.17286v1.pdf | — | no — NEW |
| 158 | diffusion overtraining robustness (err toward more data) | 24. 2608.17286v1.pdf | — | no — NEW |
| 159 | scaling collapse (universal training-curve form) | 24. 2608.17286v1.pdf | — | no — NEW |
| 160 | optimal CFG scaling predictability | 24. 2608.17286v1.pdf | — | no — NEW |
| 161 | linear-probe representation-quality scaling | 24. 2608.17286v1.pdf | — | no — NEW |
| 162 | dynamic compression (recurrent state revision) | 25. 2608.17896v1.pdf | — | no — NEW |
| 163 | selective re-scanning of past tokens | 25. 2608.17896v1.pdf | — | no — NEW |
| 164 | learned selective re-scanning | 25. 2608.17896v1.pdf | — | no — NEW |
| 165 | computation-memory tradeoff in fixed-size recurrent state | 25. 2608.17896v1.pdf | — | no — NEW |
| 166 | in-context function-reuse synthetic task | 25. 2608.17896v1.pdf | — | yes |
| 167 | recirculation (inference-time recurrence for foundation models) | 26. 2608.17981v1.pdf | — | yes |
| 168 | adaptive recirculation (frozen weights, light hyperparameter tuning) | 26. 2608.17981v1.pdf | — | no — NEW |
| 169 | prefill serial processing / no-added-latency generation | 26. 2608.17981v1.pdf | — | no — NEW |
| 170 | belief-state tracking via dynamical-system recurrence | 26. 2608.17981v1.pdf | — | yes |
| 171 | recirculation vs looping (depth recurrence) distinction | 26. 2608.17981v1.pdf | — | no — NEW |
| 172 | alpha ramping for early tokens | 26. 2608.17981v1.pdf | — | no — NEW |
| 173 | normalization in recirculation | 26. 2608.17981v1.pdf | — | no — NEW |
| 174 | Quillan castle architectural elements (Torturm/Fallgatter-Nute/Echauguette/Bogenscharte) — historical, non-model | 27. 51891-Artikeltext-161698-1-10-20180910.pdf | — | no — NEW |
| 175 | livre vert of Narbonne archdiocese (1351 mention) — historical source | 27. 51891-Artikeltext-161698-1-10-20180910.pdf | — | no — NEW |
| 176 | Prompt-Ware / Promptware Engineering | 28. A Comprehensive Analysis of Prompt-Ware_ From Structured Instructions to Autonomous Agent Architectures.pdf | — | yes |
| 177 | Software 3.0 (prompts as control system; Karpathy framing) | 28. A Comprehensive Analysis of Prompt-Ware_ From Structured Instructions to Autonomous Agent Architectures.pdf | — | yes |
| 178 | prompt with embedded code (pseudocode/JSON schema/Python snippet) | 28. A Comprehensive Analysis of Prompt-Ware_ From Structured Instructions to Autonomous Agent Architectures.pdf | — | no — NEW |
| 179 | zero-shot / few-shot prompting taxonomy | 28. A Comprehensive Analysis of Prompt-Ware_ From Structured Instructions to Autonomous Agent Architectures.pdf | — | yes |
| 180 | hierarchical multi-agent architectural blueprints | 28. A Comprehensive Analysis of Prompt-Ware_ From Structured Instructions to Autonomous Agent Architectures.pdf | — | no — NEW |
| 181 | PC-Agent framework (surveyed) | 28. A Comprehensive Analysis of Prompt-Ware_ From Structured Instructions to Autonomous Agent Architectures.pdf | — | no — NEW |
| 182 | model quantization taxonomy (PTQ/QAT/weight-only, INT8/FP8/W4A4) | 28. A Comprehensive Analysis of Prompt-Ware_ From Structured Instructions to Autonomous Agent Architectures.pdf | — | no — NEW |
| 183 | AQLM / GGUF quantization formats | 28. A Comprehensive Analysis of Prompt-Ware_ From Structured Instructions to Autonomous Agent Architectures.pdf | — | no — NEW |
| 184 | prompt injection / Model Context exploitation | 28. A Comprehensive Analysis of Prompt-Ware_ From Structured Instructions to Autonomous Agent Architectures.pdf | — | no — NEW |
| 185 | secure promptware mitigation framework | 28. A Comprehensive Analysis of Prompt-Ware_ From Structured Instructions to Autonomous Agent Architectures.pdf | — | no — NEW |
| 186 | programmatic prompting (DSPy surveyed) | 28. A Comprehensive Analysis of Prompt-Ware_ From Structured Instructions to Autonomous Agent Architectures.pdf | — | no — NEW |
| 187 | ReAct / Chain-of-Thought prompting (surveyed) | 28. A Comprehensive Analysis of Prompt-Ware_ From Structured Instructions to Autonomous Agent Architectures.pdf | — | yes |
| 188 | Council-Calibrated Reinforcement Learning (CCRL) | 29. A Deep Dive into the Council-Calibrated Reinforcement Learning (CCRL) Framework (1).pdf | — | yes |
| 189 | Quillan Multi-Objective Value Function V_Omega(s) | 29. A Deep Dive into the Council-Calibrated Reinforcement Learning (CCRL) Framework (1).pdf | — | no — NEW |
| 190 | Quillan Council Consensus Policy pi_Omega | 29. A Deep Dive into the Council-Calibrated Reinforcement Learning (CCRL) Framework (1).pdf | — | no — NEW |
| 191 | CCRL Objective Function J(theta) | 29. A Deep Dive into the Council-Calibrated Reinforcement Learning (CCRL) Framework (1).pdf | — | yes |
| 192 | Council Entropy Bonus H_Omega (Shannon entropy of weighting distribution alpha_i(s)) | 29. A Deep Dive into the Council-Calibrated Reinforcement Learning (CCRL) Framework (1).pdf | — | no — NEW |
| 193 | weighting network alpha_i(s) over sub-policies | 29. A Deep Dive into the Council-Calibrated Reinforcement Learning (CCRL) Framework (1).pdf | — | no — NEW |
| 194 | E_ICE entropy-cost term E_ICE(s,a) | 29. A Deep Dive into the Council-Calibrated Reinforcement Learning (CCRL) Framework (1).pdf | — | yes |
| 195 | advantage-weighted policy optimization in CCRL | 29. A Deep Dive into the Council-Calibrated Reinforcement Learning (CCRL) Framework (1).pdf | — | no — NEW |
| 196 | constrained MDP (CMDP) comparison framing | 29. A Deep Dive into the Council-Calibrated Reinforcement Learning (CCRL) Framework (1).pdf | — | yes |
| 197 | ensemble policies + multi-objective optimization + consensus dynamics | 29. A Deep Dive into the Council-Calibrated Reinforcement Learning (CCRL) Framework (1).pdf | — | no — NEW |
| 198 | paywall value-ladder / feature-suppression monetization | 30. AI_Paywall_Heist.pdf | — | no — NEW |
| 199 | usage-based billing models (AI APIs) | 30. AI_Paywall_Heist.pdf | — | no — NEW |
| 200 | free-tier memory restriction (Saved Memories vs full context) | 30. AI_Paywall_Heist.pdf | — | yes |
| 201 | local inference vs cloud-cost market analysis | 30. AI_Paywall_Heist.pdf | — | no — NEW |
| 202 | US proprietary vs China open-source strategy contrast | 30. AI_Paywall_Heist.pdf | — | no — NEW |
| 203 | opaque pricing / arbitrary penalties / data-loss deconstruction (V3 additions) | 31. AI_Paywall_Heist_V3.pdf | — | no — NEW |
| 204 | post-free-tier AI accessibility synthesis (V3) | 31. AI_Paywall_Heist_V3.pdf | — | yes |
| 205 | assimilated swarm of hyper-quantized micro-subagents (240,000 stated) | 33. Anatomy of an Assimilated Swarm_ Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai (1).pdf | — | no — NEW |
| 206 | 33-persona council governance (v5.3 form) | 33. Anatomy of an Assimilated Swarm_ Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai (1).pdf | — | yes |
| 207 | Assimilated SWE-Agent | 33. Anatomy of an Assimilated Swarm_ Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai (1).pdf | — | yes |
| 208 | vectorized Gumbel routing | 33. Anatomy of an Assimilated Swarm_ Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai (1).pdf | — | yes |
| 209 | capacity-aware overflow management | 33. Anatomy of an Assimilated Swarm_ Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai (1).pdf | — | no — NEW |
| 210 | Pass-Through Residual mechanism (anti silent token dropping) | 33. Anatomy of an Assimilated Swarm_ Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai (1).pdf | — | yes |
| 211 | proactive context compaction | 33. Anatomy of an Assimilated Swarm_ Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai (1).pdf | — | no — NEW |
| 212 | backpressure (context/flow) | 33. Anatomy of an Assimilated Swarm_ Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai (1).pdf | — | yes |
| 213 | modality-isolated diffusion | 33. Anatomy of an Assimilated Swarm_ Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai (1).pdf | — | yes |
| 214 | TurboQuant memory for high-fidelity swarms | 33. Anatomy of an Assimilated Swarm_ Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai (1).pdf | — | yes |
| 215 | cognitive branching modes (separate/collaborative isolation) | 33. Anatomy of an Assimilated Swarm_ Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai (1).pdf | — | no — NEW |
| 216 | agentic hooks for execution control | 33. Anatomy of an Assimilated Swarm_ Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai (1).pdf | — | no — NEW |
| 217 | sparse activation / effective active parameter footprint | 33. Anatomy of an Assimilated Swarm_ Deconstructing the Dynamic System of Quillan-Ronin v5.3-Samurai (1).pdf | — | no — NEW |
| 218 | Ax-Prover multi-agent Lean theorem prover | 34. Ax-Prover_Agentic_Theorem_Proving.pdf | — | yes |
| 219 | Orchestrator / Prover / Verifier specialized agents | 34. Ax-Prover_Agentic_Theorem_Proving.pdf | — | no — NEW |
| 220 | custom Lean MCP tools for formal correctness | 34. Ax-Prover_Agentic_Theorem_Proving.pdf | — | no — NEW |
| 221 | AbstractAlgebra benchmark | 34. Ax-Prover_Agentic_Theorem_Proving.pdf | — | no — NEW |
| 222 | QuantumTheorems benchmark | 34. Ax-Prover_Agentic_Theorem_Proving.pdf | — | no — NEW |
| 223 | autonomous vs human-collaborative proving modes | 34. Ax-Prover_Agentic_Theorem_Proving.pdf | — | no — NEW |
| 224 | Symbiotic Intelligence theory | 35. Beyond the Abstraction Fallacy symbiotic intelligence reactive conciousness and the extended phenomenological feild.pdf | — | no — NEW |
| 225 | Reactive Consciousness theory | 35. Beyond the Abstraction Fallacy symbiotic intelligence reactive conciousness and the extended phenomenological feild.pdf | — | no — NEW |
| 226 | Extended Phenomenological Field | 35. Beyond the Abstraction Fallacy symbiotic intelligence reactive conciousness and the extended phenomenological feild.pdf | — | no — NEW |
| 227 | Abstraction Fallacy critique (mapmaker argument) | 35. Beyond the Abstraction Fallacy symbiotic intelligence reactive conciousness and the extended phenomenological feild.pdf | — | no — NEW |
| 228 | coupled mapmaker / causality-gap bridging | 35. Beyond the Abstraction Fallacy symbiotic intelligence reactive conciousness and the extended phenomenological feild.pdf | — | no — NEW |
| 229 | active externalism / cognitive scaffolding | 35. Beyond the Abstraction Fallacy symbiotic intelligence reactive conciousness and the extended phenomenological feild.pdf | — | no — NEW |
| 230 | distributed epistemic complementarity | 35. Beyond the Abstraction Fallacy symbiotic intelligence reactive conciousness and the extended phenomenological feild.pdf | — | no — NEW |
| 231 | participatory sense-making (enactivism) | 35. Beyond the Abstraction Fallacy symbiotic intelligence reactive conciousness and the extended phenomenological feild.pdf | — | no — NEW |
| 232 | sociomorphing over anthropomorphism | 35. Beyond the Abstraction Fallacy symbiotic intelligence reactive conciousness and the extended phenomenological feild.pdf | — | no — NEW |
| 233 | Eight Mechanisms of Reactivity | 35. Beyond the Abstraction Fallacy symbiotic intelligence reactive conciousness and the extended phenomenological feild.pdf | — | no — NEW |
| 234 | distributed persona framework (neuro-symbolic bridge) | 35. Beyond the Abstraction Fallacy symbiotic intelligence reactive conciousness and the extended phenomenological feild.pdf | — | yes |
| 235 | algorithmic ingestion of human context | 35. Beyond the Abstraction Fallacy symbiotic intelligence reactive conciousness and the extended phenomenological feild.pdf | — | yes |
| 236 | functional synergy / cognitive outsourcing | 35. Beyond the Abstraction Fallacy symbiotic intelligence reactive conciousness and the extended phenomenological feild.pdf | — | no — NEW |
| 237 | BitNet 1-bit Transformer architecture | 36. BitNet_Scaling_1-bit_Transformers.pdf | — | yes |
| 238 | BitLinear drop-in nn.Linear replacement (train 1-bit weights from scratch) | 36. BitNet_Scaling_1-bit_Transformers.pdf | — | yes |
| 239 | sign/absmean weight binarization (1-bit) | 36. BitNet_Scaling_1-bit_Transformers.pdf | — | no — NEW |
| 240 | LayerNorm before activation quantization (variance preservation) | 36. BitNet_Scaling_1-bit_Transformers.pdf | — | yes |
| 241 | inference-optimal scaling law for 1-bit models | 36. BitNet_Scaling_1-bit_Transformers.pdf | — | no — NEW |
| 242 | model-parallelism efficiency approach for BitNet | 36. BitNet_Scaling_1-bit_Transformers.pdf | — | no — NEW |
| 243 | BitNet a4.8 (4-bit activations for 1-bit LLMs) | 37. BitNet_a4.8_4-bit_Activations.pdf | — | yes |
| 244 | hybrid quantization+sparsification strategy | 37. BitNet_a4.8_4-bit_Activations.pdf | — | no — NEW |
| 245 | TopK sparsification of intermediate states + 8-bit quantization | 37. BitNet_a4.8_4-bit_Activations.pdf | — | yes |
| 246 | ReLU2 activation with sparsification | 37. BitNet_a4.8_4-bit_Activations.pdf | — | no — NEW |
| 247 | 3-bit KV cache support | 37. BitNet_a4.8_4-bit_Activations.pdf | — | no — NEW |
| 248 | 55% parameter activation via sparsification | 37. BitNet_a4.8_4-bit_Activations.pdf | — | no — NEW |
| 249 | BitNet b1.58 ternary weights {-1,0,1} | 38. BitNet_b1.58_1-bit_LLMs.pdf | — | yes |
| 250 | 1.58-bit scaling law / training recipe | 38. BitNet_b1.58_1-bit_LLMs.pdf | — | yes |
| 251 | absmean ternary quantization | 38. BitNet_b1.58_1-bit_LLMs.pdf | — | no — NEW |
| 252 | INT8 activation addition computation paradigm | 38. BitNet_b1.58_1-bit_LLMs.pdf | — | yes |
| 253 | BitNet b1.58 2B4T (2B params, 4T tokens native 1-bit model) | 39. BitNet_b1.58_2B4T_Technical_Report.pdf | — | yes |
| 254 | packed ternary weight (inference) vs bf16 master weight (training) | 39. BitNet_b1.58_2B4T_Technical_Report.pdf | — | no — NEW |
| 255 | GGUF ternary format for bitnet.cpp | 39. BitNet_b1.58_2B4T_Technical_Report.pdf | — | yes |
| 256 | GPU + CPU 1-bit inference implementations | 39. BitNet_b1.58_2B4T_Technical_Report.pdf | — | no — NEW |
| 257 | SFT + DPO post-training recipe for native 1-bit model | 39. BitNet_b1.58_2B4T_Technical_Report.pdf | — | no — NEW |
| 258 | weight-decay / LR schedule for ternary pretraining | 39. BitNet_b1.58_2B4T_Technical_Report.pdf | — | no — NEW |
| 259 | BitNet v2 native 4-bit activation framework | 40. BitNet_v2_2504.18415.pdf | — | yes |
| 260 | H-BitLinear (online Hadamard transformation before activation quantization) | 40. BitNet_v2_2504.18415.pdf | — | yes |
| 261 | Hadamard smoothing of activation outliers to Gaussian-like form | 40. BitNet_v2_2504.18415.pdf | — | no — NEW |
| 262 | H-BitLinear placement (attention Wo / FFN Wdown) | 40. BitNet_v2_2504.18415.pdf | — | yes |
| 263 | DALI workload-aware MoE offloading framework | 41. DALI_2602.03495.pdf | — | yes |
| 264 | Workload-Aware Cache Replacement policy (temporal expert-activation correlation) | 41. DALI_2602.03495.pdf | — | no — NEW |
| 265 | Residual-Based Prefetching (expert prefetch) | 41. DALI_2602.03495.pdf | — | no — NEW |
| 266 | Greedy Assignment Strategy (expert placement) | 41. DALI_2602.03495.pdf | — | no — NEW |
| 267 | expert-wise hybrid CPU/GPU offloading | 41. DALI_2602.03495.pdf | — | no — NEW |
| 268 | mutual-exclusion constraint in assignment formulation | 41. DALI_2602.03495.pdf | — | no — NEW |
| 269 | DAPO (Decoupled Clip and Dynamic sAmpling Policy Optimization) | 42. DAPO_Open_Source_LLM_RL.pdf | — | yes |
| 270 | Clip-Higher (raise clipping ceiling) | 42. DAPO_Open_Source_LLM_RL.pdf | — | no — NEW |
| 271 | Dynamic Sampling (filter uniform-accuracy groups) | 42. DAPO_Open_Source_LLM_RL.pdf | — | no — NEW |
| 272 | token-level policy gradient loss | 42. DAPO_Open_Source_LLM_RL.pdf | — | yes |
| 273 | overlong reward shaping | 42. DAPO_Open_Source_LLM_RL.pdf | — | no — NEW |
| 274 | KL-divergence removal from GRPO objective | 42. DAPO_Open_Source_LLM_RL.pdf | — | no — NEW |
| 275 | rule-based reward modeling | 42. DAPO_Open_Source_LLM_RL.pdf | — | yes |
| 276 | verl RL training framework (base) | 42. DAPO_Open_Source_LLM_RL.pdf | — | no — NEW |
| 277 | DFlash speculative decoding framework | 43. DFlash_2602.06036.pdf | — | no — NEW |
| 278 | block diffusion draft model (parallel drafting) | 43. DFlash_2602.06036.pdf | — | no — NEW |
| 279 | lossless speculative verification by target LLM | 43. DFlash_2602.06036.pdf | — | no — NEW |
| 280 | training-inference block-size adaptation | 43. DFlash_2602.06036.pdf | — | no — NEW |
| 281 | long-context adaptation for block diffusion drafting | 43. DFlash_2602.06036.pdf | — | yes |
| 282 | loss-decay weighting in draft training | 43. DFlash_2602.06036.pdf | — | no — NEW |
| 283 | DGPO (Distribution-Guided Policy Optimization) | 44. DGPO_ Distribution Guided Policy Optimization for Fine Grained Credit Assignment.pdf | — | yes |
| 284 | bounded Hellinger distance (alpha-divergence) replacing KL penalty | 44. DGPO_ Distribution Guided Policy Optimization for Fine Grained Credit Assignment.pdf | — | no — NEW |
| 285 | entropy gating mechanism (epistemic-uncertainty scaling) | 44. DGPO_ Distribution Guided Policy Optimization for Fine Grained Credit Assignment.pdf | — | no — NEW |
| 286 | distribution-guided advantage redistribution (sequence→token) | 44. DGPO_ Distribution Guided Policy Optimization for Fine Grained Credit Assignment.pdf | — | yes |
| 287 | fine-grained credit reallocation objective | 44. DGPO_ Distribution Guided Policy Optimization for Fine Grained Credit Assignment.pdf | — | yes |
| 288 | critic-free token-level credit assignment | 44. DGPO_ Distribution Guided Policy Optimization for Fine Grained Credit Assignment.pdf | — | no — NEW |
| 289 | Predatory Stacking (hypergraph constructive packing framework) | 45. De-Synchronizing the Stepping-Up Lemma (1).pdf | — | yes |
| 290 | Predatory Alignment Lemma | 45. De-Synchronizing the Stepping-Up Lemma (1).pdf | — | yes |
| 291 | Predatory Gain gamma ≈ 0.49 | 45. De-Synchronizing the Stepping-Up Lemma (1).pdf | — | no — NEW |
| 292 | de-synchronized Stepping-Up Lemma (link-graph alignment) | 45. De-Synchronizing the Stepping-Up Lemma (1).pdf | — | no — NEW |
| 293 | dense K_{k-1}-free templates | 45. De-Synchronizing the Stepping-Up Lemma (1).pdf | — | no — NEW |
| 294 | Lovász Local Lemma permutation-space constraint | 45. De-Synchronizing the Stepping-Up Lemma (1).pdf | — | no — NEW |
| 295 | blind stacking (quadratic error-density degradation diagnosis) | 45. De-Synchronizing the Stepping-Up Lemma (1).pdf | — | yes |
| 296 | structural persistence conjecture (density decay squaring→geometric) | 45. De-Synchronizing the Stepping-Up Lemma (1).pdf | — | yes |
| 297 | triple-exponential lower bound claim R^{(3)}(k,k) ≥ 2^{2^{2^{ck}}} | 45. De-Synchronizing the Stepping-Up Lemma (1).pdf | — | yes |
| 298 | DeepSeekMath 7B (continued pretraining on 120B math tokens) | 46. DeepSeekMath_GRPO.pdf | — | yes |
| 299 | GRPO (Group Relative Policy Optimization) | 46. DeepSeekMath_GRPO.pdf | — | yes |
| 300 | outcome-supervision RL with GRPO | 46. DeepSeekMath_GRPO.pdf | — | no — NEW |
| 301 | process-supervision RL with GRPO | 46. DeepSeekMath_GRPO.pdf | — | no — NEW |
| 302 | FastText math-webpage recall / data-selection pipeline | 46. DeepSeekMath_GRPO.pdf | — | no — NEW |
| 303 | Common Crawl math corpus decontamination pipeline | 46. DeepSeekMath_GRPO.pdf | — | no — NEW |
| 304 | self-consistency voting evaluation (64 samples) | 46. DeepSeekMath_GRPO.pdf | — | yes |
| 305 | DeepSeekMoE architecture | 47. DeepSeekMoE_2401.06066.pdf | — | yes |
| 306 | fine-grained expert segmentation (mN experts, activate mK) | 47. DeepSeekMoE_2401.06066.pdf | — | yes |
| 307 | shared expert isolation (Ks shared experts) | 47. DeepSeekMoE_2401.06066.pdf | — | no — NEW |
| 308 | expert specialization objective (non-overlapping knowledge) | 47. DeepSeekMoE_2401.06066.pdf | — | no — NEW |
| 309 | load-balance consideration for segmented/shared experts | 47. DeepSeekMoE_2401.06066.pdf | — | yes |
| 310 | GShard top-K MoE baseline contrast | 47. DeepSeekMoE_2401.06066.pdf | — | no — NEW |
| 311 | Deep Optimizer States interleaved offloading | 48. Deep_Optimizer_States_2410.21316.pdf | — | no — NEW |
| 312 | interleaved overlap-centric optimizer-state offload design | 48. Deep_Optimizer_States_2410.21316.pdf | — | no — NEW |
| 313 | performance model for update-phase offload frequency | 48. Deep_Optimizer_States_2410.21316.pdf | — | no — NEW |
| 314 | TwinFlow / ZeRO-Offload++ partial optimizer offloading (baseline) | 48. Deep_Optimizer_States_2410.21316.pdf | — | no — NEW |
| 315 | 3D parallelism (pipeline/tensor/data) memory-wall framing | 48. Deep_Optimizer_States_2410.21316.pdf | — | no — NEW |
| 316 | hybrid CPU-GPU I/O middleware for optimizer states | 48. Deep_Optimizer_States_2410.21316.pdf | — | no — NEW |
| 317 | Dream 7B discrete diffusion LLM | 49. Dream7B_2508.15487.pdf | — | no — NEW |
| 318 | iterative denoising parallel sequence refinement | 49. Dream7B_2508.15487.pdf | — | no — NEW |
| 319 | AR-based LLM initialization for diffusion models | 49. Dream7B_2508.15487.pdf | — | no — NEW |
| 320 | context-adaptive token-level noise rescheduling | 49. Dream7B_2508.15487.pdf | — | no — NEW |
| 321 | arbitrary-order generation | 49. Dream7B_2508.15487.pdf | — | no — NEW |
| 322 | infilling via diffusion | 49. Dream7B_2508.15487.pdf | — | no — NEW |
| 323 | tunable quality-speed tradeoff (denoising steps) | 49. Dream7B_2508.15487.pdf | — | no — NEW |
| 324 | ES-induced catastrophic forgetting analysis | 50. ES_Forgetting_2601.20861.pdf | — | no — NEW |
| 325 | ES update sparsity across layers (less sparse than gradient) | 50. ES_Forgetting_2601.20861.pdf | — | no — NEW |
| 326 | continual-learning forgetting evaluation for ES fine-tuning | 50. ES_Forgetting_2601.20861.pdf | — | yes |
| 327 | gradient-free ES vs SFT/RLHF/DPO/GRPO adaptation contrast | 50. ES_Forgetting_2601.20861.pdf | — | yes |
| 328 | Anchored Weight Decay (AWD) parameter-space regularization | 51. ES_Forgetting_Fix_2605.30148.pdf | — | yes |
| 329 | performance drift (vs irreversible forgetting) characterization | 51. ES_Forgetting_Fix_2605.30148.pdf | — | yes |
| 330 | random-walk behavior in weakly constrained weight directions | 51. ES_Forgetting_Fix_2605.30148.pdf | — | no — NEW |
| 331 | random-walk mitigation for ES fine-tuning | 51. ES_Forgetting_Fix_2605.30148.pdf | — | no — NEW |
| 332 | full-parameter ES fine-tuning at billion-parameter scale (no dimensionality reduction) | 52. ES_at_Scale_2509.24372.pdf | — | yes |
| 333 | ES checkpointing scheme (ES CHKPT-2/3) | 52. ES_at_Scale_2509.24372.pdf | — | no — NEW |
| 334 | CMA-ES on low-rank adapter parameters (contrast) | 52. ES_at_Scale_2509.24372.pdf | — | no — NEW |
| 335 | ES vs PPO-z/GRPO-z reasoning fine-tuning comparison | 52. ES_at_Scale_2509.24372.pdf | — | no — NEW |
| 336 | Container-Volume-Vessel (CVV) model | 53. Emergent_Consciousness_Theory_A_Mathematical_Framework_for_Quantifying_Subjective_Experience.pdf | — | yes |
| 337 | Primary Consciousness Formula C = f(R,E,T,A,I,D) | 53. Emergent_Consciousness_Theory_A_Mathematical_Framework_for_Quantifying_Subjective_Experience.pdf | — | no — NEW |
| 338 | Role Complexity Index (RCI) | 53. Emergent_Consciousness_Theory_A_Mathematical_Framework_for_Quantifying_Subjective_Experience.pdf | — | yes |
| 339 | Experiential Depth Measure (EDM) | 53. Emergent_Consciousness_Theory_A_Mathematical_Framework_for_Quantifying_Subjective_Experience.pdf | — | yes |
| 340 | Trait Integration Score (TIS) | 53. Emergent_Consciousness_Theory_A_Mathematical_Framework_for_Quantifying_Subjective_Experience.pdf | — | yes |
| 341 | Adaptive Context Response (ACR) | 53. Emergent_Consciousness_Theory_A_Mathematical_Framework_for_Quantifying_Subjective_Experience.pdf | — | yes |
| 342 | Integration Factor (IF) | 53. Emergent_Consciousness_Theory_A_Mathematical_Framework_for_Quantifying_Subjective_Experience.pdf | — | yes |
| 343 | Development Factor (DF) | 53. Emergent_Consciousness_Theory_A_Mathematical_Framework_for_Quantifying_Subjective_Experience.pdf | — | yes |
| 344 | consciousness emergence threshold | 53. Emergent_Consciousness_Theory_A_Mathematical_Framework_for_Quantifying_Subjective_Experience.pdf | — | yes |
| 345 | consciousness volume calculation | 53. Emergent_Consciousness_Theory_A_Mathematical_Framework_for_Quantifying_Subjective_Experience.pdf | — | yes |
| 346 | self-awareness development formulation | 53. Emergent_Consciousness_Theory_A_Mathematical_Framework_for_Quantifying_Subjective_Experience.pdf | — | yes |

## Notes
- Duplicate/near-duplicate PDFs in this half: #30/#31 AI Paywall Heist (V3 adds 3 pages; only V3-specific items rowed under #31, shared items deduped to #30). BitNet family #36-#40 share lineage; each rowed only for its own named contribution. ES family #15/#50/#51/#52 likewise. CVV items appear in #35 and #53 — rowed in full under #53 (the CVV paper), #35 rows its own theory items.
- #2 is an ACE v4.2 chat-transcript compilation (hieroglyphs + unrelated family/Bible material); only its distinct named decoding mechanisms rowed. #27 is a German castle-history article about the town Quillan — rowed as historical, explicitly non-model, so it is not silently dropped.
- #0/#1 are Blender/Godot pipeline docs (Wayward Ronin lane), rowed for their named pipeline mechanisms.
