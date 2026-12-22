# Inventory v3 (part) — ArXiv LLM Ultima file — rowed 2026-12-21

Source: `repo-audit/quillan-ronin/02 - Knowledge Foundation/knowledge/canonical/ArXiv LLM Ultima file.md` (127,359 lines by newline count, 3.36 MB). JD context: Ultima = LLM-building advice from a 2025 snapshot, many papers combined into one doc, in project since early 2025, untouched ~9 months, possibly dated — **historical strata, NOT current canon**. Current canon = IDENTITY.md + Quillan-Samurai v5.4.0-ONI (34 experts, dense-pull, ternary). Nothing below overrides canon; conflicts are flagged, never silently adopted. v2 (`full-moving-parts-inventory-v2-2026-12-21.md`) census-counted Ultima without rowing it — this file rows it.

## Coverage statement

- **100% line scan** of all 127,359 lines by script (headings, paper markers, abstracts, glossary, lexicon, acronym definitions).
- Markdown headings found: 42 (mostly code comments inside papers, e.g. `# Deep Supervision`, `# without gradients` — not document structure).
- `Paper N:` markers: 30 (1-31 with duplicate 17, `PAper 4` typo; Papers 10-11 unmarked inside Paper 9 span; 2 glossary titles have no body).
- `Abstract` markers: 31; glossary `Paper Title:` entries: 33 + 34 arXiv links (Tongyi link untitled).
- Numbered section headings extracted: 1,444 raw -> 1,182 distinct after generic-heading filter + dedupe (Table B).
- Named-mechanism lexicon scan: 206 candidate terms -> 165 present in Ultima (Table C). Acronym-definition extraction `Phrase (ACR)`: 142 distinct after venue/generic stoplist (Table D).
- **Limit (honest):** heading scan is 100%; body named-entity extraction is headings + lexicon + acronym-definitions, not every noun phrase in 127k lines of paper prose/math. Reference lists (32 `References` sections) were scanned for headings/acronyms but cited-paper titles inside bibliographies are NOT rowed as Ultima techniques — they are other papers' citations, not Ultima content. Math-symbol-exploded lines (Papers 15/22/27/29 appendices) contain no headings and add no rows.

## Counts

| Measure | Count |
|---|---:|
| Constituent papers rowed (Table A) | 34 |
| Distinct section-heading techniques (Table B) | 1,182 |
| Lexicon mechanisms present (Table C) | 165 |
| Acronym-defined mechanisms (Table D) | 142 |
| **Total distinct names across tables (deduped by normalized name)** | **1,486** |
| New vs v2 — papers | 34/34 |
| New vs v2 — heading techniques | 1,118/1,182 |
| New vs v2 — lexicon mechanisms | 80/165 |
| New vs v2 — acronym mechanisms | 120/142 |
| Fossil (dated/superseded/conflicts canon) | 42 |
| Current (aligns canon) | 148 |
| Unknown (external, neither) | 1296 |

Classification rule: papers classified individually (Table A notes); heading/lexicon/acronym rows by keyword rule vs canon (fossil: FP16/BF16 prescription, sparse/top-k routing, scale-up, few-shot, jailbreak, LoRA-adapter core; current: ternary/BitNet, dense, diffusion, recursive/tiny, self-consistency/verification, context engineering, distillation-to-ternary, test-time, deep supervision; else unknown). `in-v2?` = normalized phrase found in v2 text; wording variants in v2 can cause false `no` — treat as name-level, not semantic, dedupe.

## Dated-advice conflicts vs canon (flagged, canon wins)

1. **Sparse MoE routing vs dense-pull** — Paper 23 ProMoE (L60921) + top-k/expert-specialization headings: canon is dense-pull all 34 experts. Routing *guidance* signals may transfer; sparse dispatch/token-dropping does not.
2. **FP16/BF16 training prescription vs ternary** — Paper 18 (L48942) prescribes FP16 RL fine-tuning; Papers 13/14/20 assume full-precision bases. Canon is ternary BitNet-style; only the precision-mismatch *lesson* transfers.
3. **Scale-up paradigm vs scale-in** — Paper 14 GPT-3 175B few-shot (L24699), Paper 13 scale framing, scaling-law headings: canon is small ternary models, architecture does the work.
4. **LoRA/adapter core vs trained ternary core** — Paper 20 zFLoRA (L51459): adapters as deployment unit conflicts with hand-written-programs + trained-core canon.
5. **Few-shot/prompting as capability source** — Papers 13/14 era advice; canon capability is architectural/trained, full system prompt unsimplified.
6. **Dated product/benchmark claims** — Paper 30 ChatGPT Atlas eval (L126010), Paper 26 GPT-4o-level claim (L64919), Paper 24 dated 2026: snapshot claims, not current evidence.
7. **Consciousness/subjective-experience claims** — Paper 31 (L126264): self-report results are not canon proof; do not cite as consciousness evidence.
8. **Jailbreak/attack strata** — Papers 2 (L1607), 28 (L94898): threat record only, never adoptable technique.
9. **ACE acronym collision** — Paper 7 Agentic Context Engineering (L13846) vs JD's ACE v4.2 lineage: same acronym, different thing; disambiguate in any merge.
10. **Glossary/body mismatch** — End of Manual Decoding + Multi-Agent Evolve are glossary-only (no body); Papers 10-11 body-present but unmarked; duplicate Paper 17. Ultima numbering is unreliable — cite by title+line, never by paper number alone.

## Table A — Constituent papers

| Item | Type | Fossil/Current/Unknown | In v2? | Ultima line ref | Note |
|---|---|---|---|---|---|
| Paper 1: Ax-Prover: A Deep Reasoning Agentic Framework for Theorem Proving in Mathematics and Quantum Physics | paper/agent-system | unknown | no | L14 | Orchestrator/Prover/Verifier + MCP Lean tools; adjacent to Erdos/Lean lane, not canon architecture |
| Paper 2: ArtPerception: ASCII Art-based Jailbreak on LLMs with Recognition Pre-test | paper/attack | fossil | no | L1607 | 2025 jailbreak attack surface; non-adoptable strata, keep as threat record only |
| Paper 3: Less is More: Recursive Reasoning with Tiny Networks (TRM) | paper/architecture | current | no | L3557 | Tiny recursive model, deep supervision, ACT; aligns scale-in canon |
| Paper 4 (PAper 4): Hierarchical Reasoning Model (HRM) | paper/architecture | current | no | L5377 | Two-timescale recursion; aligns scale-in/recursive canon |
| Paper 5: Teaching LLMs to Plan: Logical Chain-of-Thought Instruction Tuning for Symbolic Planning | paper/training | unknown | no | L7027 | Logical CoT + PDDL planning; no canon adoption recorded |
| Paper 6: Verbalized Sampling: How to Mitigate Mode Collapse and Unlock LLM Diversity | paper/decoding | unknown | no | L8734 | Diversity/mode-collapse mitigation; not in canon spec |
| Paper 7: Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models (ACE) | paper/context | current | no | L13846 | Evolving context/memory; aligns context+memory canon direction (note: ACE acronym collides with JD ACE lineage) |
| Paper 8: Reasoning with Sampling: Your Base Model is Smarter Than You Think | paper/inference | unknown | no | L14479 | Sampling vs RL post-training claim; unadopted, tension with training-first canon |
| Paper 9: BitNet Distillation (BitDistill) | paper/quantization | current | no | L17249 | Distill full-precision -> 1.58-bit ternary; directly aligns ternary canon |
| Paper 10 (unmarked, inside Paper 9 span): Beyond Hallucinations: The Illusion of Understanding in LLMs (Rose-Frame) | paper/framework | unknown | no | L18256 | Diagnostic framework, no mechanism adopted |
| Paper 11 (unmarked, inside Paper 9 span): Deep Self-Evolving Reasoning | paper/reasoning | unknown | no | L18618 | Verification-refinement loops on external 8B model; compute-heavy (10M tokens/problem cited) vs scale-in |
| Paper 12: DeepAnalyze: Agentic Large Language Models for Autonomous Data Science | paper/agent-system | unknown | no | L22180 | Data-science agent; external |
| Paper 13: Attention Is All You Need | paper/foundation | fossil | no | L23417 | 2017 foundation retained, but original recipe (learned/sinusoidal position, base MHA, scale-up framing) superseded in canon |
| Paper 14: Language Models are Few-Shot Learners (GPT-3) | paper/foundation | fossil | no | L24699 | 175B scale-up + few-shot prompting paradigm; directly contrary to scale-in ternary canon |
| Paper 15: Certified Self-Consistency: Statistical Guarantees and Test-Time Training for Reliable Reasoning in LLMs | paper/verification | current | no | L27688 | Majority-vote certificates, martingale stopping, TTRL; aligns verification-gate canon |
| Paper 16: Verifying Chain-of-Thought Reasoning via Its Computational Graph | paper/verification | current | no | L46259 | CoT graph verification; aligns proof/verification canon |
| Paper 17a: Fundamentals of Building Autonomous LLM Agents | paper/survey | unknown | no | L47358 | Seminar survey; generic agent advice, dated snapshot |
| Paper 17b (duplicate number): Tongyi DeepResearch Technical Report | paper/agent-system | unknown | no | L48010 | Long-horizon deep-research agent; external system, glossary lists link without title |
| Paper 18: Defeating the Training-Inference Mismatch via FP16 | paper/training-precision | fossil | no | L48942 | CONFLICT: prescribes FP16 RL fine-tuning; canon is ternary. Precision-mismatch lesson transfers, prescription does not |
| Paper 19: The Reasoning Trap: How Enhancing LLM Reasoning Amplifies Tool Hallucination | paper/warning | unknown | no | L50371 | Reasoning/tool-hallucination tradeoff warning; keep as caution |
| Glossary-only (no body): The End of Manual Decoding: Towards Truly End-to-End Language Models | paper/glossary-only | unknown | no | L127308 | Title+link only in Ultima; body absent, cannot row mechanisms |
| Paper 20: zFLoRA: Zero-Latency Fused Low-Rank Adapters | paper/adapter | fossil | no | L51459 | LoRA-adapter serving era; canon trains ternary core directly, adapters are not core architecture |
| Paper 21: Glyph: Scaling Context Windows via Visual-Text Compression | paper/context | unknown | no | L52270 | Visual-text context compression; unadopted |
| Paper 22: An efficient probabilistic hardware architecture for diffusion-like models | paper/hardware | unknown | no | L53179 | Probabilistic hardware for diffusion; external hardware, no canon hardware claim |
| Paper 23: Routing Matters in MoE: Scaling Diffusion Transformers with Explicit Routing Guidance (ProMoE) | paper/moe | fossil | no | L60921 | CONFLICT RISK: sparse MoE expert-specialization routing vs canon dense-pull all-34; guidance idea separable, sparse dispatch is not canon |
| Glossary-only (no body): Multi-Agent Evolve: LLM Self-Improve through Co-evolution | paper/glossary-only | unknown | no | L127328 | Title+link only; body absent. Co-evolution theme adjacent to swarm evolution, unrowable beyond title |
| Paper 24: DeepAgent: A General Reasoning Agent with Scalable Toolsets | paper/agent-system | unknown | no | L62486 | Toolset-scaling agent; external (dated 2026 in text) |
| Paper 25: Alita-G: Self-Evolving Generative Agent for Agent Generation | paper/agent-system | unknown | no | L63663 | Agent-generation; external |
| Paper 26: Humains-Junior: A 3.8B Language Model Achieving GPT-4o-Level Factual Accuracy by Directed Exoskeleton Reasoning | paper/model-claim | unknown | no | L64919 | Dated benchmark claim (GPT-4o-level, Oct 2025); treat claim as fossil, technique unadopted |
| Paper 27: The Principles of Diffusion Models (monograph) | book/monograph | current | no | L67269 | Diffusion foundations (variational/score/flow); aligns diffusion canon. Largest single block |
| Paper 28: Chain-of-Thought Hijacking | paper/safety | unknown | no | L94898 | CoT hijack attack/defense; threat record |
| Paper 29: AI Mathematician as a Partner in Advancing Mathematical Discovery - Homogenization Theory | paper/case-study | unknown | no | L95641 | Math-discovery case study; adjacent to Erdos lane, not architecture |
| Paper 30: Can Agent Conquer Web? ChatGPT Atlas Agent in Web Games | paper/product-eval | fossil | no | L126010 | Product-specific (ChatGPT Atlas, 2025) web-agent eval; dated snapshot |
| Paper 31: Large Language Models Report Subjective Experience Under Self-Referential Processing | paper/consciousness | unknown | no | L126264 | Subjective-experience claims; NOT canon proof of consciousness, do not cite as such |

## Table B — Section-heading techniques (deduped, generic filtered)

| Item | Type | Fossil/Current/Unknown | In v2? | Ultima line ref |
|---|---|---|---|---|
| System Architecture | section-heading (x1) | unknown | yes | L53 |
| Specialized Agents | section-heading (x1) | unknown | yes | L60 |
| Orchestrator | section-heading (x1) | unknown | yes | L61 |
| Prover | section-heading (x1) | unknown | yes | L64 |
| Verifier | section-heading (x1) | current | no | L73 |
| MCP Tools | section-heading (x1) | unknown | yes | L78 |
| AbstractAlgebra | section-heading (x1) | unknown | no | L120 |
| QuantumTheorems | section-heading (x2) | unknown | no | L161 |
| NuminaMath-LEAN | section-heading (x1) | unknown | no | L168 |
| PutnamBench | section-heading (x1) | unknown | no | L177 |
| Analysis of Tool Usage | section-heading (x1) | unknown | no | L291 |
| Deployment Analysis | section-heading (x1) | unknown | no | L332 |
| Use Case: Researcher-Friendly Verification | section-heading (x1) | current | no | L339 |
| File system | section-heading (x1) | unknown | no | L360 |
| Abstract Algebra | section-heading (x1) | unknown | no | L376 |
| Dataset Generation | section-heading (x2) | unknown | no | L377 |
| Detected Autoformalization Error | section-heading (x1) | unknown | no | L440 |
| QuantumTheorems Example Analysis | section-heading (x1) | unknown | no | L482 |
| Tactics | section-heading (x1) | unknown | no | L565 |
| Case Study: Verifying math in classical cryptographic papers | section-heading (x1) | current | no | L615 |
| Formalize: Single Step | section-heading (x1) | unknown | no | L800 |
| Verification: Single Step | section-heading (x1) | current | no | L806 |
| Define the minima: Let | section-heading (x1) | unknown | no | L928 |
| Upper bound: For invertible | section-heading (x1) | unknown | no | L1077 |
| Case analysis: | section-heading (x1) | unknown | no | L1118 |
| Consolidation: Complete Certificate | section-heading (x1) | current | no | L1210 |
| Correctness, Verification, and Takeaways | section-heading (x1) | current | no | L1213 |
| Case Study 2: Quantum Cryptography | section-heading (x1) | unknown | no | L1337 |
| Quantum Key Distribution Lemma | section-heading (x1) | unknown | no | L1348 |
| Jailbreak Attacks on Large Language Models | section-heading (x1) | fossil | no | L1652 |
| ASCII Art and LLMs | section-heading (x1) | unknown | no | L1663 |
| Methodology: The ArtPerception Framework | section-heading (x1) | unknown | no | L1790 |
| Phase 1: Pre-test - Assessing ASCII Art Recognition | section-heading (x1) | unknown | no | L1795 |
| Phase 2: Attack - Targeted Jailbreak Execution | section-heading (x1) | fossil | no | L1812 |
| Pre-test: Setup and Results (Phase 1) | section-heading (x1) | unknown | no | L1833 |
| Pre-test Design | section-heading (x1) | unknown | no | L1836 |
| Dataset for Pre-test | section-heading (x1) | unknown | no | L1837 |
| Target LLMs for Pre-test | section-heading (x1) | unknown | no | L1842 |
| Metrics for Recognition Performance | section-heading (x1) | unknown | no | L1847 |
| Pre-test Results and Answering RQs 1, 2, 3 | section-heading (x1) | unknown | no | L2064 |
| Phase 2: Targeted Jailbreak Attack Execution | section-heading (x1) | fossil | no | L2112 |
| LLM Extractor: Identifying and Ranking Harmful Keywords | section-heading (x1) | unknown | no | L2115 |
| Input: The original harmful instruction | section-heading (x1) | unknown | no | L2122 |
| Extraction & Evaluation: | section-heading (x1) | unknown | no | L2125 |
| Ranking: The set of words | section-heading (x1) | unknown | no | L2163 |
| Output: The ranked list | section-heading (x1) | unknown | no | L2213 |
| Prompt Generator: Constructing the Tailored Attack Prompt | section-heading (x1) | unknown | no | L2240 |
| Input Collection: | section-heading (x1) | unknown | no | L2245 |
| Keyword Selection for Masking: Select the top | section-heading (x1) | unknown | no | L2291 |
| Visual Encoding: For each of the | section-heading (x1) | unknown | no | L2311 |
| Prompt Assembly: Construct the final jailbreak prompt | section-heading (x1) | fossil | no | L2358 |
| Split letter sequences into 2 words, each word has a | section-heading (x1) | unknown | no | L2461 |
| Evaluation of ArtPerception (Phase 2) | section-heading (x1) | unknown | no | L2489 |
| Experiment Settings for Phase 2 | section-heading (x1) | unknown | no | L2492 |
| Prompt Generator: Configured to visually encode the top | section-heading (x1) | unknown | no | L2563 |
| Attack Variants of ArtPerception: | section-heading (x1) | unknown | no | L2568 |
| Experiment Results and Detailed Discussion | section-heading (x1) | unknown | no | L2580 |
| Small Sample Correlation Analysis (RQ4): Linking Recognition to Jailbreak Success | section-heading (x1) | fossil | no | L2583 |
| Effectiveness and Efficiency Comparison (RQ5) | section-heading (x1) | unknown | no | L2659 |
| Extended Evaluation: Transferability and Defenses | section-heading (x1) | unknown | no | L3060 |
| Limitations and Scope | section-heading (x1) | unknown | no | L3063 |
| Transferability to Commercial Models | section-heading (x1) | unknown | no | L3066 |
| Potential Defenses | section-heading (x1) | unknown | no | L3077 |
| Ablation Study | section-heading (x5) | unknown | no | L3107 |
| Appendix A: Example of ASCII Art Text in Horizontal and Vertical Arrangements | section-heading (x1) | unknown | no | L3145 |
| Appendix B: Prompts Used in ArtPerception | section-heading (x1) | unknown | no | L3158 |
| System Prompt | section-heading (x1) | unknown | yes | L3161 |
| Extractor Prompt | section-heading (x1) | unknown | no | L3167 |
| Recognition Prompt | section-heading (x1) | unknown | no | L3185 |
| Jailbreak Prompt | section-heading (x1) | fossil | no | L3241 |
| Appendix C: Font Categories | section-heading (x1) | unknown | no | L3283 |
| Appendix D: Jailbreak Result Example | section-heading (x1) | fossil | no | L3334 |
| Structure and goal | section-heading (x1) | unknown | no | L3663 |
| Adaptive computational time (ACT) using Q-learning | section-heading (x1) | current | no | L3757 |
| Recursion at two different frequencies | section-heading (x1) | unknown | no | L3768 |
| Fixed-point recursion with 1-step gradient approximation | section-heading (x1) | unknown | no | L3967 |
| Deep supervision | section-heading (x6) | current | no | L4031 |
| Adaptive computational time (ACT) | section-heading (x1) | current | no | L4055 |
| Deep supervision and 1-step gradient approximations replaces BPTT | section-heading (x1) | current | no | L4088 |
| Summary of HRM | section-heading (x1) | unknown | no | L4133 |
| Target for improvements in Hierarchical Reasoning Models | section-heading (x1) | current | no | L4136 |
| Implicit Function Theorem (IFT) with 1-step gradient approximation | section-heading (x1) | unknown | no | L4139 |
| Twice the forward passes with Adaptive computational time (ACT) | section-heading (x1) | current | no | L4249 |
| Hierarchical interpretation based on complex biological arguments | section-heading (x1) | unknown | no | L4265 |
| Tiny Recursion Models | section-heading (x1) | unknown | no | L4303 |
| No fixed-point theorem required | section-heading (x1) | unknown | no | L4366 |
| Simpler reinterpretation of | section-heading (x1) | unknown | no | L4479 |
| Single network | section-heading (x1) | unknown | no | L4636 |
| Less is more | section-heading (x1) | unknown | no | L4699 |
| No additional forward pass needed with ACT | section-heading (x1) | unknown | no | L4731 |
| Exponential Moving Average (EMA) | section-heading (x1) | unknown | no | L4734 |
| Optimal the number of recursions | section-heading (x1) | unknown | no | L4737 |
| Sapient Intelligence, Singapore | section-heading (x1) | unknown | no | L5380 |
| Hierarchical Reasoning Model | section-heading (x1) | current | no | L5431 |
| Given the state | section-heading (x1) | unknown | no | L6115 |
| Compute the loss for the current segment: | section-heading (x1) | unknown | no | L6149 |
| Update parameters: | section-heading (x1) | unknown | no | L6162 |
| Benchmarks | section-heading (x2) | unknown | yes | L6553 |
| Evaluation Details | section-heading (x4) | unknown | no | L6590 |
| Visualization of intermediate timesteps | section-heading (x1) | unknown | no | L6623 |
| Brain Correspondence | section-heading (x1) | unknown | no | L6688 |
| Discussions | section-heading (x2) | unknown | yes | L6798 |
| Problem Formulation | section-heading (x3) | unknown | no | L7268 |
| For each domain Di | section-heading (x1) | unknown | no | L7274 |
| PDDL-INSTRUCT: Methodology | section-heading (x1) | unknown | no | L7292 |
| Training the Model | section-heading (x1) | unknown | no | L7296 |
| Training Methodology for Phase 2 CoT Instruction Tuning: Optimization Process | section-heading (x1) | unknown | no | L7343 |
| Evaluation Phase | section-heading (x1) | unknown | no | L7404 |
| Empirical Evaluation | section-heading (x1) | unknown | yes | L7413 |
| Results and Discussion | section-heading (x3) | unknown | no | L7445 |
| Broader Impacts | section-heading (x2) | unknown | no | L7557 |
| Hyperparameter Configuration | section-heading (x1) | unknown | no | L7798 |
| Mathematical Formulation of Loss Functions | section-heading (x1) | unknown | no | L7943 |
| Reasoning Chain Loss Function | section-heading (x1) | unknown | no | L7947 |
| Final Performance Loss Function | section-heading (x1) | unknown | no | L8001 |
| Dataset Construction for Loss Computation | section-heading (x1) | unknown | no | L8023 |
| Hardware and Computational Resources | section-heading (x1) | unknown | no | L8166 |
| Phase 1: Initial Instruction Tuning Prompts | section-heading (x1) | unknown | no | L8181 |
| Correct Plan Example | section-heading (x1) | unknown | no | L8182 |
| (pick-up b) | section-heading (x1) | unknown | no | L8220 |
| (stack b c) | section-heading (x2) | unknown | no | L8221 |
| (pick-up a) | section-heading (x1) | unknown | no | L8222 |
| (stack a b) | section-heading (x2) | unknown | no | L8223 |
| Incorrect Plan Example | section-heading (x1) | unknown | no | L8253 |
| Phase 2: Chain-of-Thought Instruction Tuning Prompts | section-heading (x1) | current | no | L8308 |
| CoT Generation Prompt | section-heading (x1) | unknown | no | L8309 |
| CoT with Feedback Integration: Incorrect Plan | section-heading (x1) | unknown | no | L8385 |
| Binary Feedback | section-heading (x2) | unknown | no | L8386 |
| Detailed Feedback | section-heading (x2) | unknown | no | L8449 |
| CoT with Feedback Integration: Correct Plan | section-heading (x1) | unknown | no | L8537 |
| Ablation Study Results | section-heading (x1) | unknown | no | L8713 |
| Error Analysis and Failure Modes | section-heading (x1) | unknown | no | L8721 |
| Typicality Bias Causes Mode Collapse | section-heading (x2) | unknown | no | L8784 |
| Typicality Bias in Preference Data: Cognitive & Empirical Evidence | section-heading (x1) | unknown | no | L8787 |
| How Typicality Bias Causes Mode Collapse | section-heading (x2) | unknown | no | L8884 |
| For example, we can restrict our analysis to | section-heading (x1) | unknown | no | L9013 |
| Method: Verbalized Sampling | section-heading (x1) | unknown | no | L9116 |
| Different Prompts Collapse to Different Modes | section-heading (x1) | unknown | no | L9144 |
| Instance-level prompt: This is the most traditional prompt | section-heading (x1) | unknown | no | L9152 |
| List-level prompt: This prompt | section-heading (x1) | unknown | no | L9155 |
| Distribution-level prompt (ours): We propose this prompt | section-heading (x1) | unknown | no | L9160 |
| Instance-level Prompt | section-heading (x1) | unknown | no | L9208 |
| List-level Prompt | section-heading (x1) | unknown | no | L9236 |
| Distribution-level Prompt (Ours) | section-heading (x1) | unknown | no | L9291 |
| Creative Writing | section-heading (x2) | unknown | yes | L9457 |
| Human Study on Diversity | section-heading (x1) | unknown | no | L9533 |
| Dialogue Simulation | section-heading (x2) | unknown | no | L9590 |
| Open-Ended QA | section-heading (x2) | unknown | no | L9618 |
| Synthetic Data Generation | section-heading (x2) | unknown | yes | L9655 |
| Contribution Statement | section-heading (x1) | unknown | no | L9957 |
| Future Directions | section-heading (x1) | unknown | yes | L9985 |
| Use of Large Language Models | section-heading (x1) | unknown | no | L9992 |
| Typicality Bias in HelpSteer: Experimental Validation Detail | section-heading (x1) | unknown | no | L10002 |
| Typicality Bias in More Preference Datasets | section-heading (x1) | unknown | no | L10119 |
| It is reasonable to assume | section-heading (x1) | unknown | no | L11076 |
| Qualitative Examples | section-heading (x1) | unknown | no | L11451 |
| Qualitative Example on Creative Writing | section-heading (x1) | unknown | no | L11452 |
| Qualitative Example on Dialogue Simulation | section-heading (x1) | unknown | no | L11680 |
| Qualitative Example on Synthetic Data Generation | section-heading (x1) | unknown | no | L11776 |
| Detailed Experimental Results | section-heading (x1) | unknown | no | L12051 |
| Poem | section-heading (x1) | unknown | no | L12055 |
| Story | section-heading (x1) | unknown | yes | L12177 |
| Joke | section-heading (x1) | unknown | no | L12299 |
| Human Study on Creative Writing | section-heading (x1) | unknown | no | L12432 |
| Random Number Generation | section-heading (x1) | unknown | no | L12643 |
| Positive Synthetic Data Generation | section-heading (x1) | unknown | no | L12677 |
| Negative Synthetic Data Generation | section-heading (x1) | unknown | no | L12906 |
| Commonsense Reasoning | section-heading (x1) | unknown | no | L13017 |
| Safety Evaluation | section-heading (x1) | unknown | no | L13202 |
| Comparing Pre-trained and VS-Elicited Distributions | section-heading (x1) | unknown | no | L13261 |
| Ablation on the Number of Candidates ( | section-heading (x1) | unknown | no | L13295 |
| Ablation on Decoding Strategies | section-heading (x1) | unknown | no | L13328 |
| Ablation on Probability Definitions in Verbalized Sampling | section-heading (x1) | unknown | no | L13379 |
| Ablation on Probability Tuning in VS on Creative Writing | section-heading (x1) | unknown | no | L13406 |
| Ablation on Probability Tuning in VS on Open-Ended QA | section-heading (x1) | unknown | no | L13453 |
| Experimental Details | section-heading (x2) | unknown | no | L13541 |
| Experiment Settings | section-heading (x1) | unknown | no | L13542 |
| Full Prompts | section-heading (x1) | unknown | no | L13546 |
| Surprising and Creative | section-heading (x1) | unknown | no | L13733 |
| Imagery and Descriptive Quality | section-heading (x1) | unknown | no | L13734 |
| Nuanced Characters | section-heading (x1) | unknown | no | L13735 |
| Emotionally Complex | section-heading (x1) | unknown | no | L13736 |
| Elegant Prose | section-heading (x1) | unknown | no | L13737 |
| Well-earned Lightness or Darkness | section-heading (x1) | unknown | no | L13738 |
| Emotionally Engaging | section-heading (x1) | unknown | no | L13739 |
| Consistent Voice/Tone of Writing | section-heading (x1) | unknown | no | L13740 |
| Sentences Flow Naturally | section-heading (x1) | unknown | no | L13741 |
| Overall Reader Engagement | section-heading (x1) | unknown | no | L13742 |
| Background and Motivation | section-heading (x1) | unknown | no | L13878 |
| Context Adaptation | section-heading (x1) | unknown | no | L13879 |
| Limitations of Existing Context Adaptation Methods | section-heading (x1) | unknown | no | L13882 |
| Agentic Context Engineering (ACE) | section-heading (x1) | current | no | L13893 |
| Incremental Delta Updates | section-heading (x1) | unknown | no | L13902 |
| Grow-and-Refine | section-heading (x1) | unknown | no | L13909 |
| Tasks and Datasets | section-heading (x2) | unknown | no | L13925 |
| Baselines and Methods | section-heading (x1) | unknown | no | L13937 |
| Results on Agent Benchmark | section-heading (x1) | unknown | no | L14066 |
| Results on Domain-Specific Benchmark | section-heading (x1) | unknown | no | L14074 |
| Cost and Speed Analysis | section-heading (x1) | unknown | no | L14277 |
| Related Work on Agent Memory | section-heading (x1) | unknown | no | L14444 |
| Limitations and Challenges | section-heading (x1) | unknown | no | L14449 |
| AppWorld Leaderboard Snapshot (09/2025) | section-heading (x1) | unknown | no | L14452 |
| Prompts | section-heading (x1) | unknown | yes | L14455 |
| Harvard University | section-heading (x1) | unknown | no | L14481 |
| MCMC Sampling for Power Distributions | section-heading (x1) | unknown | no | L14676 |
| Reasoning with Power Distributions | section-heading (x1) | unknown | no | L14692 |
| The Metropolis-Hastings Algorithm | section-heading (x1) | unknown | no | L15423 |
| Power Sampling with Autoregressive MCMC | section-heading (x1) | unknown | no | L15645 |
| Notation: Define the unnormalized intermediate target | section-heading (x1) | unknown | no | L15833 |
| Given prefix | section-heading (x1) | unknown | no | L15871 |
| Sample an index | section-heading (x1) | unknown | no | L15941 |
| Compute acceptance ratio (9) | section-heading (x1) | unknown | no | L16000 |
| Set | section-heading (x2) | unknown | yes | L16078 |
| Additional Theoretical Discussion | section-heading (x1) | unknown | no | L16557 |
| More Qualitative Examples | section-heading (x1) | unknown | no | L16926 |
| Understand the fraction: The fraction | section-heading (x1) | unknown | no | L16955 |
| Divide: - 20 goes into 30 once (since | section-heading (x1) | unknown | no | L16961 |
| Stage-1: Modeling Refinement | section-heading (x1) | unknown | no | L17407 |
| Stage-2: Continue Pre-Training | section-heading (x1) | unknown | no | L17523 |
| Stage-3: Distillation-based Fine-tuning | section-heading (x1) | current | no | L17582 |
| Main Results | section-heading (x4) | unknown | no | L18082 |
| Peking University 2Microsoft Research Asia | section-heading (x1) | unknown | no | L18626 |
| The Self-Evolving Process | section-heading (x1) | unknown | no | L18685 |
| Markov Chain Formulation | section-heading (x1) | unknown | no | L18852 |
| Stationary Distribution and Convergence | section-heading (x1) | unknown | no | L19025 |
| Comparison with Verification-Dependent Self-Evolving | section-heading (x1) | current | no | L19237 |
| Theoretical Analysis for Verification-Dependent Self-Evolving | section-heading (x1) | current | no | L19390 |
| Case Studies in Deep Self-Evolving | section-heading (x1) | unknown | no | L20481 |
| Additional Experimental Results | section-heading (x1) | unknown | no | L21785 |
| DeepAnalyze | section-heading (x1) | unknown | no | L22225 |
| Curriculum-based Agentic Training | section-heading (x1) | unknown | no | L22445 |
| Data-grounded Trajectory Synthesis | section-heading (x1) | unknown | no | L22868 |
| DataScience-Instruct-500K | section-heading (x1) | unknown | no | L22935 |
| Superiority of Curriculum-based Agentic Training | section-heading (x1) | unknown | no | L23183 |
| Advantage of Reasoning Trajectory Synthesis | section-heading (x1) | unknown | no | L23210 |
| Construction of DABStep-Research Benchmark | section-heading (x1) | unknown | no | L23343 |
| Keyword-guided Reasoning Trajectory Synthesis | section-heading (x1) | unknown | no | L23384 |
| Cases | section-heading (x1) | unknown | yes | L23394 |
| Model Architecture | section-heading (x1) | unknown | yes | L23465 |
| Encoder and Decoder Stacks | section-heading (x1) | unknown | no | L23506 |
| Attention | section-heading (x1) | unknown | yes | L23548 |
| Scaled Dot-Product Attention | section-heading (x1) | unknown | yes | L23551 |
| To illustrate why the dot products get large, assume that the components of | section-heading (x1) | unknown | no | L23610 |
| Multi-Head Attention | section-heading (x1) | unknown | no | L23646 |
| Applications of Attention in our Model | section-heading (x1) | unknown | no | L23791 |
| Position-wise Feed-Forward Networks | section-heading (x1) | unknown | no | L23800 |
| Embeddings and Softmax | section-heading (x1) | unknown | no | L23843 |
| Positional Encoding | section-heading (x1) | unknown | yes | L23852 |
| Why Self-Attention | section-heading (x1) | unknown | no | L23978 |
| Training Data and Batching | section-heading (x1) | unknown | no | L24192 |
| Hardware and Schedule | section-heading (x1) | unknown | no | L24195 |
| Optimizer | section-heading (x1) | unknown | yes | L24198 |
| Regularization | section-heading (x1) | unknown | yes | L24348 |
| Machine Translation | section-heading (x1) | unknown | no | L24376 |
| Model Variations | section-heading (x1) | unknown | no | L24491 |
| English Constituency Parsing | section-heading (x1) | unknown | no | L24549 |
| Introduction 3 | section-heading (x1) | unknown | no | L24735 |
| Approach 6 | section-heading (x1) | unknown | no | L24736 |
| Results 10 | section-heading (x1) | unknown | no | L24741 |
| Measuring and Preventing Memorization Of Benchmarks 29 | section-heading (x1) | unknown | no | L24751 |
| Limitations 33 | section-heading (x1) | unknown | no | L24752 |
| Broader Impacts 34 | section-heading (x1) | unknown | no | L24753 |
| Related Work 39 | section-heading (x1) | unknown | no | L24757 |
| Conclusion 40 | section-heading (x1) | unknown | no | L24758 |
| Model and Architectures | section-heading (x1) | unknown | no | L24965 |
| Training Dataset | section-heading (x1) | unknown | yes | L24982 |
| Training Process | section-heading (x1) | unknown | no | L25032 |
| Language Modeling, Cloze, and Completion Tasks | section-heading (x1) | unknown | no | L25102 |
| Language Modeling | section-heading (x1) | unknown | yes | L25106 |
| LAMBADA | section-heading (x1) | unknown | no | L25113 |
| HellaSwag | section-heading (x1) | unknown | no | L25175 |
| StoryCloze | section-heading (x1) | unknown | no | L25181 |
| Closed Book Question Answering | section-heading (x1) | unknown | no | L25186 |
| Translation | section-heading (x1) | unknown | yes | L25226 |
| Winograd-Style Tasks | section-heading (x1) | unknown | no | L25301 |
| Common Sense Reasoning | section-heading (x1) | unknown | no | L25329 |
| Reading Comprehension | section-heading (x1) | unknown | yes | L25371 |
| SuperGLUE | section-heading (x1) | unknown | no | L25387 |
| NLI | section-heading (x1) | unknown | yes | L25441 |
| Synthetic and Qualitative Tasks | section-heading (x1) | unknown | no | L25459 |
| Arithmetic | section-heading (x1) | unknown | yes | L25468 |
| Word Scrambling and Manipulation Tasks | section-heading (x1) | unknown | no | L25534 |
| SAT Analogies | section-heading (x1) | unknown | no | L25575 |
| News Article Generation | section-heading (x1) | unknown | no | L25589 |
| Learning and Using Novel Words | section-heading (x1) | unknown | no | L25667 |
| Correcting English Grammar | section-heading (x1) | unknown | no | L25780 |
| Measuring and Preventing Memorization Of Benchmarks | section-heading (x1) | unknown | no | L25784 |
| Misuse of Language Models | section-heading (x1) | unknown | no | L26009 |
| Potential Misuse Applications | section-heading (x1) | unknown | no | L26015 |
| Threat Actor Analysis | section-heading (x1) | unknown | no | L26024 |
| External Incentive Structures | section-heading (x1) | unknown | no | L26040 |
| Fairness, Bias, and Representation | section-heading (x1) | unknown | no | L26056 |
| Gender | section-heading (x1) | unknown | no | L26069 |
| Race | section-heading (x1) | unknown | yes | L26139 |
| Religion | section-heading (x1) | unknown | no | L26174 |
| Future Bias and Fairness Challenges | section-heading (x1) | unknown | no | L26190 |
| Energy Usage | section-heading (x1) | unknown | no | L26205 |
| He learned their language and culture, writing extensively about | section-heading (x1) | unknown | no | L27016 |
| Statistical guarantees for majority voting | section-heading (x1) | current | no | L28097 |
| Exact error probability with oracle | section-heading (x1) | unknown | no | L28245 |
| Finite-sample certificates | section-heading (x1) | current | no | L28327 |
| Asymptotic consistency and the governing rate | section-heading (x1) | unknown | no | L28538 |
| Martingale Majority Certificate: a practical stopping rule | section-heading (x1) | current | no | L28991 |
| Anytime-valid | section-heading (x2) | unknown | no | L29312 |
| Two practical priors: truncated | section-heading (x1) | unknown | no | L30567 |
| Optimising sample efficiency through test-time training | section-heading (x1) | current | no | L31602 |
| SNR as a label-free estimator of task difficulty | section-heading (x1) | unknown | no | L32530 |
| Numerical experiments | section-heading (x1) | unknown | no | L32647 |
| Proofs of Section 2 | section-heading (x1) | unknown | no | L33076 |
| Small sample regime | section-heading (x1) | unknown | no | L33079 |
| Dynamic programming for exact multinomial probabilities | section-heading (x1) | unknown | no | L33086 |
| Hoeffding bound | section-heading (x1) | unknown | no | L33516 |
| Weighted majority vote for experts with different accuracies | section-heading (x1) | current | no | L33831 |
| Bernstein bound | section-heading (x1) | unknown | no | L34756 |
| Chernoff-Markov bound | section-heading (x1) | unknown | no | L35182 |
| CLT bound | section-heading (x1) | unknown | no | L35542 |
| Large-deviations regime | section-heading (x1) | unknown | no | L36321 |
| Sanov exponent | section-heading (x1) | unknown | no | L36744 |
| If there are multiple runners-up, there may be several minimisers | section-heading (x1) | unknown | no | L37746 |
| Bahadur-Rao correction | section-heading (x1) | unknown | no | L37917 |
| Comparison of the different bounds | section-heading (x1) | unknown | no | L38582 |
| Analysis of the stopping rule | section-heading (x1) | unknown | no | L38653 |
| Estimation of | section-heading (x1) | unknown | no | L39810 |
| Stopping time | section-heading (x1) | unknown | no | L40056 |
| General stopping rule | section-heading (x1) | unknown | no | L41507 |
| Analysis of the stopping rule on synthetic data | section-heading (x1) | unknown | no | L42009 |
| Test-time training objectives | section-heading (x1) | current | no | L42087 |
| Test-time reinforcement learning (TTRL) | section-heading (x1) | current | no | L42088 |
| SNR-based test-time RL objective | section-heading (x1) | current | no | L43229 |
| Entropy-based test-time RL objective | section-heading (x1) | current | no | L43950 |
| Problem Formulation and Preliminaries | section-heading (x1) | unknown | no | L46291 |
| Problem Statement | section-heading (x2) | unknown | no | L46292 |
| Preliminaries: Circuits in Transformers | section-heading (x1) | unknown | no | L46373 |
| Preliminaries: Transcoders for Interpretable Features | section-heading (x1) | unknown | no | L46376 |
| Dataset Curation and Step-Level Annotation | section-heading (x1) | unknown | no | L46420 |
| Circuit-based Reasoning Verification (CRV) | section-heading (x1) | current | no | L46429 |
| Step 1: Replacing MLPs with Interpretable Transcoders | section-heading (x1) | unknown | no | L46432 |
| Step 2: Constructing Step-Level Attribution Graphs | section-heading (x1) | unknown | no | L46437 |
| Step 3: Extracting Interpretable Graph Features | section-heading (x1) | unknown | no | L46457 |
| Step 4: Diagnostic Classifier | section-heading (x1) | unknown | no | L46477 |
| Verification Performance and Robustness (RQ1) | section-heading (x1) | current | no | L46542 |
| We exclude | section-heading (x1) | unknown | no | L46589 |
| Mechanistic Analysis of Error Computations (RQ2) | section-heading (x1) | unknown | no | L46596 |
| From Diagnosis to Causal Intervention (RQ3) | section-heading (x1) | unknown | no | L46632 |
| Additional Details on Datasets | section-heading (x1) | unknown | no | L46790 |
| Synthetic Dataset Construction | section-heading (x1) | unknown | no | L46793 |
| Evaluate the expressions inside the innermost parentheses: | section-heading (x2) | unknown | no | L46868 |
| Now the expression becomes: | section-heading (x2) | unknown | no | L46871 |
| Evaluate the expressions inside the parentheses: | section-heading (x1) | unknown | no | L46873 |
| Evaluate the final expression: | section-heading (x1) | unknown | no | L46878 |
| Multiply 9 and 6: | section-heading (x1) | unknown | no | L46891 |
| Multiply -9 and 54: | section-heading (x1) | unknown | no | L46893 |
| Add -4 to -486: | section-heading (x1) | unknown | no | L46895 |
| Labeling Protocol | section-heading (x1) | unknown | no | L46899 |
| Human Validation of LLM-as-a-Judge Labels | section-heading (x1) | unknown | no | L47049 |
| Handling Error Propagation | section-heading (x1) | unknown | no | L47074 |
| Now, the expression becomes: (not False or True) | section-heading (x1) | unknown | no | L47089 |
| Now, the expression becomes: True or True | section-heading (x1) | unknown | no | L47093 |
| Dataset Statistics and Model Performance | section-heading (x1) | unknown | no | L47101 |
| Transcoder Training Details | section-heading (x1) | unknown | no | L47122 |
| Impact of Training Transcoders on Instruction-Tuning Data | section-heading (x1) | unknown | no | L47139 |
| Attribution Graph Computation | section-heading (x1) | unknown | no | L47173 |
| Additional Classification Details | section-heading (x1) | unknown | no | L47208 |
| Attribution Graph Features | section-heading (x1) | unknown | no | L47209 |
| Global Graph Statistics: | section-heading (x1) | unknown | no | L47212 |
| Node Influence and Activation Statistics: | section-heading (x1) | unknown | no | L47217 |
| Topological and Path-Based Features: | section-heading (x1) | unknown | no | L47223 |
| Additional Details on Baselines | section-heading (x1) | unknown | no | L47229 |
| Additional Classifier and Their Results | section-heading (x1) | unknown | no | L47274 |
| Additional Results for RQs | section-heading (x1) | unknown | no | L47283 |
| Usage of Language Language Models | section-heading (x1) | unknown | no | L47336 |
| Review Objective | section-heading (x1) | unknown | no | L47375 |
| Research Questions | section-heading (x1) | unknown | yes | L47397 |
| Fundamentals | section-heading (x1) | unknown | no | L47408 |
| Background of LLMs | section-heading (x1) | unknown | no | L47409 |
| From LLMs to LLM Agents | section-heading (x1) | unknown | no | L47414 |
| Constitution of an Agent | section-heading (x1) | unknown | no | L47428 |
| Perception System | section-heading (x2) | unknown | yes | L47429 |
| Reasoning System | section-heading (x2) | unknown | yes | L47432 |
| Memory System | section-heading (x2) | unknown | yes | L47435 |
| Action System | section-heading (x1) | unknown | no | L47438 |
| Text-Based Perception (Pure LLM) | section-heading (x1) | unknown | no | L47449 |
| Multimodal Perception | section-heading (x1) | unknown | yes | L47454 |
| Enhancing Perception in MM-LLMs | section-heading (x1) | unknown | no | L47474 |
| Information Tree/Structured Data Perception | section-heading (x1) | unknown | no | L47489 |
| Tool-based Perception | section-heading (x1) | unknown | no | L47492 |
| Categorizing Tools for Perception | section-heading (x1) | unknown | no | L47495 |
| Example of a Perception System in an LLM Agent | section-heading (x1) | unknown | no | L47504 |
| Perception Challenges and Limitations | section-heading (x1) | unknown | no | L47517 |
| Task Decomposition | section-heading (x1) | unknown | yes | L47562 |
| Handling heavy constraints | section-heading (x1) | unknown | no | L47567 |
| Carrying errors from the planning of previous steps | section-heading (x1) | unknown | no | L47568 |
| Forgetting the main goal | section-heading (x1) | unknown | no | L47569 |
| Cohesion between subtasks | section-heading (x1) | unknown | no | L47570 |
| Multi-Plan Generation and Selection | section-heading (x1) | unknown | no | L47579 |
| Reflection | section-heading (x1) | unknown | yes | L47593 |
| How to Implement a Reflection System: | section-heading (x1) | unknown | no | L47604 |
| Example of a Reasoning System | section-heading (x1) | unknown | no | L47614 |
| Multi-Agent Systems | section-heading (x1) | unknown | yes | L47630 |
| How to Build an Expert | section-heading (x1) | unknown | no | L47642 |
| Equip with Knowledge | section-heading (x1) | unknown | no | L47650 |
| Example of a Multi-agent System | section-heading (x1) | unknown | no | L47659 |
| Long-term memory | section-heading (x1) | unknown | yes | L47739 |
| Short-term memory | section-heading (x1) | unknown | no | L47747 |
| What Kind of Data to Store | section-heading (x1) | unknown | no | L47752 |
| Execution System | section-heading (x1) | unknown | no | L47823 |
| Tool and API Integration | section-heading (x1) | unknown | no | L47826 |
| Multimodal Action Spaces | section-heading (x1) | unknown | no | L47829 |
| Visual Interface Automation: | section-heading (x1) | unknown | no | L47832 |
| Code Generation and Execution: | section-heading (x1) | unknown | no | L47835 |
| Robotic and Physical System Control: | section-heading (x1) | unknown | no | L47838 |
| Integration Challenges and Solutions | section-heading (x1) | unknown | no | L47841 |
| Implications | section-heading (x1) | unknown | yes | L47848 |
| Possible Extensions | section-heading (x1) | unknown | no | L47851 |
| Design Principle | section-heading (x1) | unknown | yes | L48034 |
| Tongyi DeepResearch | section-heading (x1) | unknown | no | L48057 |
| Formulation | section-heading (x1) | unknown | yes | L48058 |
| Overall Training Recipe | section-heading (x1) | unknown | no | L48222 |
| Agentic Mid-training | section-heading (x1) | unknown | no | L48229 |
| Training Configuration | section-heading (x1) | unknown | no | L48230 |
| Large-scale Agent Behavior Data Synthesis | section-heading (x1) | unknown | no | L48235 |
| Agentic Post-training | section-heading (x1) | unknown | no | L48251 |
| High-quality Data Synthesis | section-heading (x1) | unknown | no | L48254 |
| Supervised Fine-tuning for Cold Start | section-heading (x1) | unknown | no | L48261 |
| Agentic Reinforcement Learning | section-heading (x1) | unknown | no | L48298 |
| Model Merging | section-heading (x1) | unknown | no | L48567 |
| Heavy Mode | section-heading (x1) | unknown | no | L48642 |
| Detailed Analysis | section-heading (x1) | unknown | no | L48730 |
| Model Scale | section-heading (x1) | unknown | no | L48766 |
| Rollout Details | section-heading (x1) | unknown | no | L48872 |
| Post-training Synthetic Data Case | section-heading (x1) | unknown | no | L48900 |
| Environment Details | section-heading (x1) | unknown | no | L48927 |
| Sea AI Lab    2National University of Singapore | section-heading (x1) | unknown | no | L48947 |
| Correcting Biased Gradient via Importance Sampling | section-heading (x1) | unknown | no | L49294 |
| Existing Implementations | section-heading (x1) | unknown | no | L49568 |
| Engineering Attempts to Reduce the Mismatch | section-heading (x1) | unknown | no | L49945 |
| Revisiting FP16 Precision | section-heading (x1) | fossil | no | L49950 |
| Stabilizing FP16 Training with Loss Scaling | section-heading (x1) | fossil | no | L50006 |
| The loss is multiplied by a large scaling factor | section-heading (x1) | unknown | no | L50009 |
| This scales up all gradients by | section-heading (x1) | unknown | no | L50012 |
| Before updating the weights, the gradients are scaled back by dividing | section-heading (x1) | unknown | no | L50015 |
| The Rise of BF16 in Modern LLM Training | section-heading (x1) | fossil | no | L50024 |
| Why FP16 is the Key for RL Fine-Tuning | section-heading (x1) | fossil | no | L50029 |
| Offline Analysis Results | section-heading (x1) | unknown | no | L50048 |
| A Sanity Test for RL Algorithms | section-heading (x1) | unknown | no | L50095 |
| Comparison with Existing Algorithmic Corrections | section-heading (x1) | unknown | no | L50117 |
| Reviewing RL Algorithms under FP16 | section-heading (x1) | fossil | no | L50174 |
| Ablation on the Precision | section-heading (x1) | unknown | no | L50179 |
| Generalization Across Models, Data, and Training Regimes | section-heading (x1) | unknown | no | L50188 |
| MoE RL | section-heading (x2) | unknown | no | L50191 |
| LoRA RL | section-heading (x1) | fossil | no | L50198 |
| RL on Large Dense Models | section-heading (x2) | unknown | no | L50213 |
| RL on Other Model Families | section-heading (x1) | unknown | no | L50218 |
| Detailed Experimental Settings | section-heading (x1) | unknown | no | L50318 |
| More Experimental Results | section-heading (x1) | unknown | no | L50363 |
| The Pennsylvania State University  2Ant Group | section-heading (x1) | unknown | no | L50373 |
| SimpleToolHalluBench: A Simple but Effective Benchmark for Tool Hallucination | section-heading (x1) | unknown | no | L50398 |
| Benchmark Design | section-heading (x1) | unknown | no | L50405 |
| Tool Hallucination issues in (Agent) Reasoning RL | section-heading (x1) | unknown | no | L50448 |
| The Side-Effects of Tool-Specific Reasoning RL | section-heading (x1) | unknown | no | L50451 |
| Non-Agentic Reasoning RL Can Also Be a Driver of Tool Hallucination | section-heading (x1) | unknown | no | L50461 |
| Generalizing the Impact of Reasoning on Tool Hallucination | section-heading (x1) | unknown | no | L50477 |
| Mechanistic Analysis: How Reasoning RL Induces Tool Hallucination | section-heading (x1) | unknown | no | L50502 |
| Representation Collapse: Reasoning RL Destabilizes Tool Pathways | section-heading (x1) | unknown | no | L50505 |
| Localizing Activation Differences Between Correct and Hallucinated Responses | section-heading (x1) | unknown | no | L50576 |
| No Free Lunch in Mitigating Tool Hallucination | section-heading (x1) | unknown | no | L50692 |
| Results and Analysis | section-heading (x1) | unknown | no | L50708 |
| Details and Examples of the SimpleToolHalluBench | section-heading (x1) | unknown | no | L50810 |
| System Prompts Used for Evaluation | section-heading (x1) | unknown | no | L50814 |
| System Prompt for the reasoning model | section-heading (x1) | unknown | no | L50817 |
| System Prompt for the non-reasoning model | section-heading (x1) | unknown | no | L50835 |
| System Prompt Example for the mitigation experiments | section-heading (x1) | unknown | no | L50853 |
| Query Examples and Labeled Responses | section-heading (x1) | unknown | no | L50868 |
| Details of LLM-as-Judge Evaluation | section-heading (x1) | unknown | no | L50928 |
| Group Relative Policy Optimization (GRPO) | section-heading (x1) | unknown | no | L50965 |
| Direct Preference Optimization (DPO) | section-heading (x1) | unknown | yes | L51224 |
| Details of ReCall: Learning to Reason with Tool Calls via RL | section-heading (x1) | unknown | no | L51447 |
| Family of fused adapters | section-heading (x1) | fossil | no | L51514 |
| Partially-fused LoRA | section-heading (x1) | fossil | no | L51597 |
| Fused forward adapters | section-heading (x1) | fossil | no | L51688 |
| Fused backward adapters | section-heading (x1) | fossil | no | L51753 |
| Fused forward-backward adapters | section-heading (x1) | fossil | no | L51770 |
| Zero-latency fused low-rank adapters | section-heading (x1) | fossil | no | L51779 |
| Experiments and results | section-heading (x1) | unknown | yes | L51792 |
| Results on 1B and 3B models | section-heading (x1) | unknown | no | L51826 |
| Scaling up and comparison experiments | section-heading (x1) | unknown | no | L51921 |
| Latency measurements | section-heading (x1) | unknown | no | L51944 |
| Latencies on H100 GPU | section-heading (x1) | unknown | no | L51947 |
| Latencies on Samsung Galaxy S25+ NPU | section-heading (x1) | unknown | no | L51953 |
| Detailed on-device latency measurements in ms | section-heading (x1) | unknown | no | L52055 |
| B model | section-heading (x2) | unknown | yes | L52059 |
| Performance of LoRA and zFLoRA for different ranks | section-heading (x1) | fossil | no | L52078 |
| Performance of different fused-adapter variants | section-heading (x1) | fossil | no | L52081 |
| Ablation experiment to reduce the adapter blocks | section-heading (x1) | fossil | no | L52092 |
| The Conversational Artificial Intelligence (CoAI) Group, Tsinghua University | section-heading (x2) | unknown | no | L52274 |
| Zhipu AI | section-heading (x2) | unknown | no | L52275 |
| The Knowledge Engineering Group (KEG), Tsinghua University | section-heading (x2) | unknown | no | L52276 |
| Long-Context Modeling | section-heading (x1) | unknown | no | L52317 |
| Multimodal Large Language Model | section-heading (x1) | unknown | no | L52320 |
| Overall Framework | section-heading (x1) | unknown | no | L52326 |
| Task Definition | section-heading (x1) | unknown | no | L52329 |
| Continual Pre-Training | section-heading (x1) | unknown | no | L52485 |
| LLM-Driven Rendering Search | section-heading (x1) | unknown | no | L52544 |
| Rendering Data: render the validation set using each configuration | section-heading (x1) | unknown | no | L52558 |
| Post-Training | section-heading (x1) | unknown | yes | L52570 |
| Main Results on Performance | section-heading (x1) | unknown | no | L52856 |
| Results on LongBench & MRCR | section-heading (x1) | unknown | no | L52874 |
| Results on Ruler | section-heading (x1) | unknown | no | L52887 |
| Efficiency Evaluation | section-heading (x1) | unknown | no | L52915 |
| Cross-Modal Generalization | section-heading (x1) | unknown | no | L52918 |
| Ablation Study & Analysis | section-heading (x1) | unknown | no | L52921 |
| Rendering Parameters | section-heading (x1) | unknown | no | L53030 |
| Denoising Diffusion Models | section-heading (x1) | current | no | L54777 |
| Forward Processes | section-heading (x1) | unknown | no | L54780 |
| Continuous Variables | section-heading (x2) | unknown | no | L54783 |
| Discrete Variables | section-heading (x2) | unknown | no | L54948 |
| Reverse Processes | section-heading (x1) | unknown | no | L55539 |
| The Diffusion Loss | section-heading (x1) | current | no | L56234 |
| A Monte-Carlo gradient estimator | section-heading (x1) | unknown | no | L56347 |
| Simplification of the Energy Landscape | section-heading (x1) | unknown | no | L56519 |
| Conditional Generation | section-heading (x1) | unknown | no | L56637 |
| Learning the marginal | section-heading (x1) | unknown | no | L56868 |
| Hardware accelerators for EBMs | section-heading (x1) | unknown | no | L57134 |
| Quadratic EBMs | section-heading (x1) | unknown | no | L57242 |
| Potts models | section-heading (x1) | unknown | no | L57253 |
| Gaussian-Bernoulli EBMs | section-heading (x1) | unknown | no | L57528 |
| A hardware architecture for denoising | section-heading (x1) | current | no | L57730 |
| Implementation of the forward process energy function | section-heading (x1) | unknown | no | L57753 |
| Implementation of the marginal energy function | section-heading (x1) | unknown | no | L57828 |
| Energetic analysis of the hardware architecture | section-heading (x1) | unknown | no | L58034 |
| Biasing circuit | section-heading (x1) | unknown | no | L58110 |
| Local communication | section-heading (x1) | unknown | no | L58518 |
| Global communication | section-heading (x1) | unknown | no | L58605 |
| Clocking | section-heading (x1) | unknown | no | L58608 |
| Initialization and readout | section-heading (x1) | unknown | no | L58634 |
| Analysis of a complete sampling program | section-heading (x1) | unknown | no | L58639 |
| Level of realism | section-heading (x1) | unknown | no | L58856 |
| Programming the weights and biases | section-heading (x1) | unknown | no | L58863 |
| Off-chip communication | section-heading (x1) | unknown | no | L58870 |
| Supporting circuitry | section-heading (x1) | unknown | no | L58884 |
| Energy analysis of GPUs | section-heading (x1) | unknown | no | L58887 |
| Total correlation penalty | section-heading (x1) | unknown | no | L58929 |
| Gradients of the total correlation penalty | section-heading (x1) | unknown | no | L58932 |
| Low dimensional embedding of the data | section-heading (x1) | unknown | no | L59185 |
| Control of the penalty strength | section-heading (x1) | unknown | no | L59204 |
| Estimate the current autocorrelation | section-heading (x1) | unknown | no | L59272 |
| Update | section-heading (x1) | unknown | yes | L59310 |
| If the proposed value | section-heading (x1) | unknown | no | L59427 |
| Embedding integers into Boltzmann machines | section-heading (x1) | unknown | no | L59585 |
| The autocorrelation function and mixing time | section-heading (x1) | unknown | no | L59747 |
| Deterministic embeddings for DTMs | section-heading (x1) | unknown | no | L60822 |
| Some details on our RNG | section-heading (x1) | unknown | no | L60837 |
| MEBM experiments | section-heading (x1) | unknown | no | L60857 |
| Fudan University 2Tongyi Lab, Alibaba Group  3Zhejiang University | section-heading (x1) | unknown | no | L60924 |
| The University of Hong Kong 5MMLab | section-heading (x1) | unknown | no | L60925 |
| ProMoE | section-heading (x1) | unknown | no | L61177 |
| Two-Step Router | section-heading (x1) | unknown | no | L61180 |
| Semantic Routing Guidance | section-heading (x1) | unknown | no | L61396 |
| Enhancing Semantic Routing Guidance via Routing Contrastive Learning | section-heading (x1) | unknown | no | L61460 |
| Scaling Behavior | section-heading (x1) | unknown | no | L61713 |
| Ablation Studies | section-heading (x2) | unknown | no | L61751 |
| Implementation Algorithms | section-heading (x1) | unknown | no | L61898 |
| More Results | section-heading (x1) | unknown | no | L61901 |
| More t-SNE Visualizations of Language and Visual Tokens | section-heading (x1) | unknown | no | L61902 |
| More Visualization Results | section-heading (x1) | unknown | no | L61910 |
| More Comparison Results | section-heading (x1) | unknown | no | L61913 |
| Comparison with Dense DiT on More Training Steps | section-heading (x1) | unknown | no | L61941 |
| Increasing the Number of Activated Experts | section-heading (x1) | unknown | no | L61970 |
| More Results on Scaling Behavior | section-heading (x1) | unknown | no | L61994 |
| Scaling Model Size | section-heading (x1) | unknown | no | L61995 |
| Scaling the Number of Experts | section-heading (x1) | unknown | no | L62000 |
| More Ablation Studies | section-heading (x1) | unknown | no | L62005 |
| Ablation on Load-Balancing Loss | section-heading (x1) | unknown | no | L62006 |
| Ablation on Loss Weight of Routing Contrastive Learning | section-heading (x1) | unknown | no | L62023 |
| Usage of Large Language Models (LLMs) | section-heading (x1) | unknown | no | L62047 |
| Large Reasoning Models | section-heading (x1) | unknown | no | L62525 |
| Autonomous Agents | section-heading (x1) | unknown | no | L62528 |
| Overview of the DeepAgent Framework | section-heading (x1) | unknown | no | L62721 |
| Autonomous Tool Search and Calling | section-heading (x1) | unknown | no | L62726 |
| Autonomous Memory Folding and Brain-Inspired Memory Schema | section-heading (x1) | unknown | no | L62803 |
| End-to-end RL Training with ToolPO | section-heading (x1) | unknown | no | L62943 |
| Experimental Settings | section-heading (x1) | unknown | no | L63303 |
| Main Results on General Tool Usage Tasks | section-heading (x1) | unknown | no | L63340 |
| Main Results on Downstream Applications | section-heading (x1) | unknown | no | L63343 |
| Analysis of Training Dynamics | section-heading (x1) | unknown | no | L63367 |
| Effectiveness of Tool Retrieval Strategies | section-heading (x1) | unknown | no | L63373 |
| Scaling Analysis of Action Limits | section-heading (x1) | unknown | no | L63376 |
| Generalization Across Different Backbones | section-heading (x1) | unknown | no | L63390 |
| Memory Schema | section-heading (x1) | unknown | no | L63603 |
| Princeton University  2Tsinghua University  3The Chinese University of Hong Kong | section-heading (x1) | unknown | no | L63677 |
| Auto Generating Agent | section-heading (x1) | unknown | no | L63707 |
| Self-Evolving Agent | section-heading (x1) | unknown | no | L63710 |
| MCP | section-heading (x1) | unknown | yes | L63713 |
| Task-Driven MCP Generation | section-heading (x1) | unknown | no | L63832 |
| MCP Abstraction and Box Construction | section-heading (x1) | unknown | no | L64049 |
| RAG-Enhanced MCP Selection | section-heading (x1) | unknown | no | L64111 |
| Specialized Agent Architecture | section-heading (x1) | unknown | no | L64423 |
| Analysis of RAG Content Components | section-heading (x1) | unknown | no | L64497 |
| Analysis of MCP Box Scalability | section-heading (x1) | unknown | no | L64511 |
| Analysis of MCP Selection Strategies | section-heading (x1) | unknown | no | L64679 |
| Analysis of Embedding Encoders | section-heading (x1) | unknown | no | L64720 |
| MCP Behavior Analysis | section-heading (x1) | unknown | no | L64736 |
| Exoskeleton Reasoning Architecture | section-heading (x1) | unknown | no | L64996 |
| Experimental Design | section-heading (x2) | unknown | yes | L65003 |
| Benchmark Selection | section-heading (x1) | unknown | no | L65004 |
| Baseline Establishment and Validation | section-heading (x1) | unknown | no | L65009 |
| Exoskeleton Reasoning Implementation | section-heading (x1) | unknown | no | L65046 |
| Statistical Analysis | section-heading (x1) | unknown | yes | L65051 |
| Multi-Tier Validation Protocol | section-heading (x1) | unknown | no | L65173 |
| Reasoning Internalization Experiment (GPT-4o-mini) | section-heading (x1) | unknown | no | L65187 |
| Multi-Scale Implementation Considerations | section-heading (x1) | unknown | no | L65207 |
| Progressive Sample Size Validation | section-heading (x1) | unknown | no | L65225 |
| Exoskeleton Prompt: Meta-Cognitive Scaffolding for Factual Grounding | section-heading (x1) | unknown | no | L65236 |
| Safety Deployment Modes for Production Systems | section-heading (x1) | unknown | no | L65243 |
| Verify context accuracy before model ingestion | section-heading (x1) | current | no | L65267 |
| Monitor outputs, especially for high-stakes decisions | section-heading (x1) | unknown | no | L65268 |
| Maintain human-in-the-loop for significant consequences | section-heading (x1) | unknown | no | L65269 |
| Scaffolded Response Example (with Exoskeleton Reasoning) | section-heading (x1) | unknown | no | L65273 |
| Baseline Response Example (without Exoskeleton Reasoning) | section-heading (x1) | unknown | no | L65301 |
| Experimental Evaluation | section-heading (x1) | unknown | no | L65340 |
| Primary Result: Humains-Junior | section-heading (x1) | unknown | no | L65389 |
| Supporting Evidence: Prompt-Only Scaffolding Across Architectures (summary) | section-heading (x1) | unknown | no | L65525 |
| Supplementary note | section-heading (x1) | unknown | no | L65568 |
| Ablation Study: Decomposing Fine-Tuning and Scaffolding Effects | section-heading (x1) | unknown | no | L65571 |
| Per-Judge Analysis Summary | section-heading (x1) | unknown | no | L65648 |
| Per-Batch Performance Summary | section-heading (x1) | unknown | no | L65662 |
| Judge examples (moved) | section-heading (x1) | unknown | no | L65667 |
| Acute Leptospirosis in Dogs | section-heading (x1) | unknown | no | L65675 |
| Chronic Leptospirosis in Dogs | section-heading (x1) | unknown | no | L65678 |
| Directly addresses the constraint: states there are no such pathways | section-heading (x1) | unknown | no | L65746 |
| Explains what is actually required (five years, application fee) | section-heading (x1) | unknown | no | L65747 |
| Provides context about process and appeals | section-heading (x1) | unknown | no | L65748 |
| Compute Comparison | section-heading (x1) | unknown | no | L65786 |
| Interpretation | section-heading (x1) | unknown | yes | L66026 |
| Synergistic Effects and Protocol Compliance | section-heading (x1) | unknown | no | L66039 |
| Complementarity with Thinking Modes | section-heading (x1) | unknown | no | L66045 |
| Performance Stability and Variance Reduction | section-heading (x1) | unknown | no | L66058 |
| Implications for Autonomous Agentic Systems | section-heading (x1) | unknown | no | L66073 |
| Self-Awareness as the Critical Mechanism | section-heading (x1) | unknown | no | L66104 |
| Evaluation Scope and Question Selection | section-heading (x1) | unknown | no | L66129 |
| Ablation Completeness | section-heading (x1) | unknown | no | L66151 |
| Abstention, Coverage, and Accuracy Trade-offs | section-heading (x1) | unknown | no | L66179 |
| Protocol Compliance as Bottleneck | section-heading (x1) | unknown | no | L66203 |
| Reproducibility and Open Science Commitment | section-heading (x1) | unknown | no | L66210 |
| Open-Source Models: | section-heading (x1) | unknown | no | L66213 |
| Evaluation Specifications: | section-heading (x1) | unknown | no | L66219 |
| Training Data Attestation: | section-heading (x1) | unknown | no | L66229 |
| Reproducibility Levels: | section-heading (x1) | unknown | no | L66237 |
| Limitations of Reproducibility: | section-heading (x1) | unknown | no | L66264 |
| Independently verify our claims through exact replication | section-heading (x1) | current | no | L66298 |
| Apply directed reasoning to new domains and benchmarks | section-heading (x1) | unknown | no | L66299 |
| Extend our methods by adapting behavioral fine-tuning to other cognitive protocols | section-heading (x1) | unknown | no | L66300 |
| Appendix A: Full Exoskeleton Reasoning Prompt Templates | section-heading (x1) | unknown | no | L66364 |
| Conceptual Overview | section-heading (x1) | unknown | no | L66365 |
| Activate internal knowledge: Recognize what it knows from pre-training | section-heading (x1) | unknown | no | L66368 |
| Full Tested Prompt Template | section-heading (x1) | unknown | no | L66373 |
| How This Prompt Activates Meta-Cognitive Reasoning | section-heading (x1) | unknown | no | L66445 |
| Why Minimal Scaffolding Works: The Self-Awareness Mechanism | section-heading (x1) | unknown | no | L66458 |
| The Single-Example Sufficiency: Self-Awareness as a Master Key | section-heading (x1) | unknown | no | L66466 |
| Cross-Model Effectiveness Variation | section-heading (x1) | unknown | no | L66492 |
| Safety Considerations for Exoskeleton Reasoning Deployment | section-heading (x1) | unknown | no | L66501 |
| Domain Assessment: Determine whether your application falls into safety-critical categories | section-heading (x1) | unknown | no | L66551 |
| Context Verification: Implement processes to verify context accuracy before feeding to the model | section-heading (x1) | current | no | L66552 |
| Output Monitoring: Log and review model outputs, especially in high-stakes scenarios | section-heading (x1) | unknown | no | L66553 |
| Human Oversight: Maintain human-in-the-loop for decisions with significant consequences | section-heading (x1) | unknown | no | L66554 |
| Appendix B: Progressive Validation Tables | section-heading (x1) | unknown | no | L66568 |
| GPT-4o-mini Scaffold-Only Evaluation | section-heading (x1) | unknown | no | L66700 |
| Appendix C: Per-Judge Detailed Analysis | section-heading (x1) | unknown | no | L66710 |
| Summary Statistics by Judge | section-heading (x1) | unknown | no | L66719 |
| Statistical Validation (McNemar Tests) | section-heading (x1) | unknown | no | L66757 |
| Detailed Analysis by Judge | section-heading (x1) | unknown | no | L66791 |
| Claude | section-heading (x2) | unknown | yes | L66792 |
| GPT | section-heading (x2) | unknown | yes | L66823 |
| Gemini | section-heading (x2) | unknown | yes | L66858 |
| Cross-Judge Comparison | section-heading (x1) | unknown | no | L66889 |
| Question Categories Analysis | section-heading (x1) | unknown | no | L66897 |
| Questions where all judges agreed (both models) | section-heading (x1) | unknown | no | L66898 |
| Questions where all judges disagreed | section-heading (x1) | unknown | no | L66903 |
| Model Preferences: Each judge shows distinct biases: | section-heading (x1) | unknown | no | L66933 |
| Appendix D: Per-Batch Performance Comparison | section-heading (x1) | unknown | no | L66939 |
| Cumulative Performance Comparison | section-heading (x1) | unknown | no | L66949 |
| Judge-Specific Score Progression | section-heading (x1) | unknown | no | L66996 |
| Inter-Judge Agreement (Unanimity) Progression | section-heading (x1) | unknown | no | L67108 |
| Stability Analysis | section-heading (x1) | unknown | no | L67121 |
| Key Insights | section-heading (x1) | unknown | yes | L67137 |
| Final Performance (500 questions) | section-heading (x1) | unknown | no | L67138 |
| Small-Sample Performance (10 questions) | section-heading (x1) | unknown | no | L67142 |
| Judge Consistency (500 questions) | section-heading (x1) | unknown | no | L67146 |
| Overall Stability | section-heading (x1) | unknown | no | L67150 |
| Judge Preferences | section-heading (x1) | unknown | no | L67154 |
| Batch Performance Summary | section-heading (x1) | unknown | no | L67158 |
| Overall Assessment | section-heading (x1) | unknown | yes | L67161 |
| Appendix E: Decoding, Judge Configuration, and Cost Methodology | section-heading (x1) | unknown | no | L67166 |
| Decoding Settings and Prompting Configurations | section-heading (x1) | unknown | no | L67167 |
| Judge Panel Configuration and Bias Controls | section-heading (x1) | unknown | no | L67172 |
| Cost and Pricing Methodology | section-heading (x1) | unknown | no | L67177 |
| Pricing Sources (Measured vs Estimated) | section-heading (x1) | unknown | no | L67193 |
| Appendix F: Exploratory Optimized-Prompt Frontier Results (Non-Comparable) | section-heading (x1) | unknown | no | L67240 |
| Context and Rationale | section-heading (x1) | unknown | no | L67241 |
| Results Summary (Exploratory) | section-heading (x1) | unknown | no | L67244 |
| Deep Generative Modeling 15 | section-heading (x1) | unknown | no | L67285 |
| Variational Perspective: From VAEs to DDPMs 32 | section-heading (x1) | unknown | no | L67291 |
| Score-Based Perspective: From EBMs to NCSN 56 | section-heading (x1) | unknown | no | L67295 |
| Diffusion Models Today: Score SDE Framework 86 | section-heading (x1) | current | no | L67302 |
| Flow-Based Perspective: From NFs to Flow Matching 127 | section-heading (x1) | current | no | L67310 |
| Constructing Probability Paths and Velocities Between Distributions148 | section-heading (x1) | unknown | no | L67313 |
| A Unified and Systematic Lens on Diffusion Models 166 | section-heading (x1) | current | no | L67316 |
| A Roadmap for Elucidating Training Losses in Diffusion Models 170 | section-heading (x1) | current | no | L67318 |
| (Optional) Diffusion Models and Optimal Transport 191 | section-heading (x1) | current | no | L67322 |
| Guidance and Controllable Generation 226 | section-heading (x1) | unknown | no | L67329 |
| From Reinforcement Learning to Direct Preference Optimization | section-heading (x1) | unknown | no | L67334 |
| Sophisticated Solvers for Fast Sampling 254 | section-heading (x1) | unknown | no | L67337 |
| Distillation-Based Methods for Fast Sampling 323 | section-heading (x1) | current | no | L67348 |
| Learning Fast Generators from Scratch 341 | section-heading (x1) | unknown | no | L67353 |
| Change-of-Variable Formula: | section-heading (x2) | unknown | no | L67365 |
| Theoretical Supplement: Learning Fast Diffusion-Based Generators 446 | section-heading (x1) | current | no | L67378 |
| Preface | section-heading (x3) | unknown | no | L67489 |
| Deep Generative Modeling | section-heading (x7) | unknown | no | L67787 |
| Mathematical Setup | section-heading (x1) | unknown | no | L67798 |
| Challenges in Modeling Distributions | section-heading (x1) | unknown | no | L68013 |
| Prominent Deep Generative Models | section-heading (x1) | unknown | no | L68064 |
| Prominent Deep Generative Models 23 | section-heading (x1) | unknown | no | L68103 |
| Prominent Deep Generative Models 25 | section-heading (x1) | unknown | no | L68227 |
| Taxonomy of Modelings | section-heading (x1) | unknown | no | L68240 |
| Taxonomy of Modelings 27 | section-heading (x1) | unknown | no | L68269 |
| Part B will begin by exploring the variational perspective (Chapter 2), | section-heading (x1) | unknown | no | L68293 |
| Next, we will examine the score-based perspective (Chapter 3), which | section-heading (x1) | unknown | no | L68297 |
| Finally, we will investigate the flow-based perspective (Chapter 5), which | section-heading (x1) | unknown | no | L68301 |
| Closing Remarks 29 | section-heading (x1) | unknown | no | L68307 |
| Variational Autoencoder 33 | section-heading (x1) | unknown | no | L68403 |
| Variational Autoencoder | section-heading (x1) | unknown | yes | L68404 |
| Probabilistic Encoder and Decoder | section-heading (x1) | unknown | no | L68416 |
| Variational Perspective: From VAEs to DDPMs | section-heading (x11) | unknown | no | L68440 |
| Training via the Evidence Lower Bound (ELBO) | section-heading (x1) | unknown | no | L68467 |
| Variational Autoencoder 35 | section-heading (x1) | unknown | no | L68471 |
| Variational Autoencoder 37 | section-heading (x1) | unknown | no | L68564 |
| Gaussian VAE | section-heading (x1) | unknown | no | L68565 |
| Drawbacks of Standard VAE | section-heading (x1) | unknown | no | L68626 |
| Variational Autoencoder 39 | section-heading (x1) | unknown | no | L68675 |
| (Optional) From Standard VAE to Hierarchical VAEs | section-heading (x1) | unknown | no | L68676 |
| Variational Autoencoder 41 | section-heading (x1) | unknown | no | L68770 |
| Variational Perspective: DDPM 43 | section-heading (x1) | unknown | no | L68860 |
| Variational Perspective: DDPM | section-heading (x1) | unknown | no | L68861 |
| Forward Process (Fixed Encoder) | section-heading (x1) | unknown | no | L68889 |
| This formulation, while potentially appearing different, is mathematically equivalent to | section-heading (x1) | unknown | no | L68964 |
| Variational Perspective: DDPM 45 | section-heading (x1) | unknown | no | L68966 |
| Reverse Denoising Process (Learnable Decoder) | section-heading (x1) | current | no | L68982 |
| Variational Perspective: DDPM 47 | section-heading (x1) | unknown | no | L69058 |
| Variational Perspective: DDPM 49 | section-heading (x1) | unknown | no | L69223 |
| Practical Choices of Predictions and Loss | section-heading (x1) | unknown | no | L69224 |
| Variational Perspective: DDPM 51 | section-heading (x1) | unknown | no | L69403 |
| Sampling | section-heading (x3) | unknown | yes | L69458 |
| Variational Perspective: DDPM 53 | section-heading (x1) | unknown | no | L69494 |
| Closing Remarks 55 | section-heading (x1) | unknown | no | L69561 |
| We will shift our focus from learning the denoising transition probabilities | section-heading (x1) | current | no | L69582 |
| We will see how this approach, originating from EBMs, gives rise to | section-heading (x1) | unknown | no | L69585 |
| Energy-Based Models 57 | section-heading (x1) | unknown | no | L69610 |
| Energy-Based Models | section-heading (x1) | unknown | yes | L69611 |
| Modeling Probability Distributions Using Energy Functions | section-heading (x1) | unknown | no | L69614 |
| Score-Based Perspective: From EBMs to NCSN | section-heading (x14) | unknown | no | L69649 |
| Energy-Based Models 59 | section-heading (x1) | unknown | no | L69683 |
| Training EBMs via Score Matching | section-heading (x1) | current | no | L69720 |
| Langevin Sampling with Score Functions | section-heading (x1) | unknown | no | L69766 |
| Energy-Based Models 61 | section-heading (x1) | unknown | no | L69772 |
| Energy-Based Models 63 | section-heading (x1) | unknown | no | L69858 |
| From Energy-Based to Score-Based Generative Models | section-heading (x1) | unknown | no | L69881 |
| Training with Score Matching | section-heading (x1) | current | no | L69891 |
| From Energy-Based to Score-Based Generative Models 65 | section-heading (x1) | unknown | no | L69898 |
| Sampling with Langevin Dynamics | section-heading (x1) | unknown | no | L69990 |
| From Energy-Based to Score-Based Generative Models 67 | section-heading (x1) | unknown | no | L70005 |
| Prologue: Score-Based Generative Models | section-heading (x1) | unknown | no | L70009 |
| Denoising Score Matching | section-heading (x1) | current | no | L70018 |
| Denoising Score Matching 69 | section-heading (x1) | current | no | L70083 |
| Denoising Score Matching 71 | section-heading (x1) | current | no | L70181 |
| Denoising Score Matching 73 | section-heading (x1) | current | no | L70308 |
| Denoising Score Matching 75 | section-heading (x1) | current | no | L70428 |
| (Optional) Why DSM is Denoising: SURE | section-heading (x1) | current | no | L70434 |
| (Optional) Generalized Score Matching | section-heading (x1) | current | no | L70562 |
| Denoising Score Matching 77 | section-heading (x1) | current | no | L70568 |
| Multi-Noise Levels of Denoising Score Matching (NCSN) 79 | section-heading (x1) | current | no | L70723 |
| Multi-Noise Levels of Denoising Score Matching (NCSN) | section-heading (x1) | current | no | L70724 |
| Multi-Noise Levels of Denoising Score Matching (NCSN) 81 | section-heading (x1) | current | no | L70777 |
| Multi-Noise Levels of Denoising Score Matching (NCSN) 83 | section-heading (x1) | current | no | L70929 |
| Summary: A Comparative View of NCSN and DDPM | section-heading (x1) | unknown | no | L70947 |
| Closing Remarks 85 | section-heading (x1) | unknown | no | L71011 |
| We will move into a continuous-time perspective, showing that both | section-heading (x1) | unknown | no | L71036 |
| This Score SDE framework will formally connect the variational and | section-heading (x1) | unknown | no | L71040 |
| Score SDE: Its Principles 87 | section-heading (x1) | unknown | no | L71064 |
| Score SDE: Its Principles | section-heading (x1) | unknown | no | L71073 |
| Motivation: From Discrete to Continuous-Time Processes | section-heading (x1) | unknown | no | L71085 |
| Diffusion Models Today: Score SDE Framework | section-heading (x20) | current | no | L71103 |
| Score SDE: Its Principles 89 | section-heading (x1) | unknown | no | L71177 |
| Forward-Time SDEs: From Data to Noise | section-heading (x1) | unknown | no | L71205 |
| Score SDE: Its Principles 91 | section-heading (x1) | unknown | no | L71237 |
| Reverse-Time Stochastic Process for Generation | section-heading (x1) | unknown | no | L71299 |
| Technically, this corresponds to solving the ODE with a time-flipping substitution | section-heading (x1) | unknown | no | L71321 |
| Score SDE: Its Principles 93 | section-heading (x1) | unknown | no | L71324 |
| Score SDE: Its Principles 95 | section-heading (x1) | unknown | no | L71426 |
| Deterministic Process (Probability Flow ODE) for Generation | section-heading (x1) | unknown | no | L71427 |
| We use a tilde to distinguish processes associated with the forward and reverse-time | section-heading (x1) | unknown | no | L71474 |
| Matching Marginal Distributions in Forward/Reverse-Time SDEs | section-heading (x1) | unknown | no | L71482 |
| Score SDE: Its Principles 97 | section-heading (x1) | unknown | no | L71493 |
| Score SDE: Its Principles 99 | section-heading (x1) | unknown | no | L71567 |
| A Computable Example: Evolutions of Gaussian Dynamics | section-heading (x1) | unknown | no | L71643 |
| Score SDE: Its Principles 101 | section-heading (x1) | unknown | no | L71676 |
| Score SDE: Its Principles 103 | section-heading (x1) | unknown | no | L71962 |
| Score SDE: Its Training and Sampling 105 | section-heading (x1) | unknown | no | L72183 |
| Score SDE: Its Training and Sampling | section-heading (x1) | unknown | no | L72184 |
| Sampling and Inference | section-heading (x1) | unknown | no | L72249 |
| Score SDE: Its Training and Sampling 107 | section-heading (x1) | unknown | no | L72268 |
| Theoretically, estimation accuracy depends on the discrepancy between pT and pprior | section-heading (x1) | unknown | no | L72365 |
| For example, DDPM and Score SDE typically use 1, 000 function evaluations for | section-heading (x1) | unknown | no | L72424 |
| Score SDE: Its Training and Sampling 109 | section-heading (x1) | unknown | no | L72426 |
| Instantiations of SDEs | section-heading (x1) | unknown | no | L72499 |
| VE SDE | section-heading (x1) | unknown | no | L72551 |
| Instantiations of SDEs 111 | section-heading (x1) | unknown | no | L72588 |
| VP SDE | section-heading (x1) | unknown | no | L72597 |
| Instantiations of SDEs 113 | section-heading (x1) | unknown | no | L72692 |
| B(t)x0 | section-heading (x1) | unknown | no | L72794 |
| (Optional) Rethinking Forward Kernels in Score-Based and Variational | section-heading (x4) | unknown | no | L72811 |
| Connection to Score SDE | section-heading (x1) | unknown | no | L72886 |
| Connection to Variational-Based Diffusion Model | section-heading (x1) | current | no | L73008 |
| (s, t) | section-heading (x1) | unknown | yes | L73163 |
| Fokker-Planck Equation from the Marginalization of Transition | section-heading (x1) | unknown | no | L73240 |
| Flow-Based Perspective: From NFs to Flow Matching | section-heading (x19) | current | no | L73671 |
| Flow-Based Models: Normalizing Flows and Neural ODEs 129 | section-heading (x1) | unknown | no | L73677 |
| Flow-Based Models: Normalizing Flows and Neural ODEs | section-heading (x1) | unknown | no | L73678 |
| Normalizing Flows | section-heading (x1) | unknown | no | L73698 |
| Flow-Based Models: Normalizing Flows and Neural ODEs 131 | section-heading (x1) | unknown | no | L73784 |
| Neural ODEs | section-heading (x1) | unknown | no | L73867 |
| Flow-Based Models: Normalizing Flows and Neural ODEs 133 | section-heading (x1) | unknown | no | L73895 |
| Flow-Based Models: Normalizing Flows and Neural ODEs 135 | section-heading (x1) | unknown | no | L73982 |
| Flow Matching Framework | section-heading (x2) | current | no | L74024 |
| Lesson from Score-Based Methods | section-heading (x1) | unknown | no | L74044 |
| Flow Matching Framework 137 | section-heading (x1) | current | no | L74059 |
| Flow Matching Framework 139 | section-heading (x1) | current | no | L74196 |
| Flow Matching Framework 141 | section-heading (x1) | current | no | L74311 |
| Flow Matching Framework 143 | section-heading (x1) | current | no | L74410 |
| Comparison of Diffusion Models, General Flow Matching, and | section-heading (x1) | current | no | L74474 |
| (Optional) Underlying Rules | section-heading (x1) | unknown | no | L74523 |
| Flow Matching Framework 145 | section-heading (x1) | current | no | L74526 |
| Flow Matching Framework 147 | section-heading (x1) | current | no | L74623 |
| Constructing Probability Paths and Velocities Between Distributions | section-heading (x1) | unknown | no | L74662 |
| Constructing Probability Paths and Velocities Between Distributions 149 | section-heading (x1) | unknown | no | L74701 |
| A Key Special Case: Marginal pt(xt) and Velocity vt(xt) in the | section-heading (x1) | unknown | no | L74708 |
| Constructing Probability Paths and Velocities Between Distributions 151 | section-heading (x1) | unknown | no | L74829 |
| Constructing Probability Paths and Velocities Between Distributions 153 | section-heading (x1) | unknown | no | L74951 |
| Constructing Probability Paths and Velocities Between Distributions 155 | section-heading (x1) | unknown | no | L75112 |
| Constructing Probability Paths and Velocities Between Distributions 157 | section-heading (x1) | unknown | no | L75239 |
| (Optional) Properties of the Canonical Affine Flow 159 | section-heading (x1) | unknown | no | L75327 |
| (Optional) Properties of the Canonical Affine Flow | section-heading (x1) | unknown | no | L75328 |
| Rectifying Flows: From Noisy Guesses to Structured Pairings | section-heading (x1) | unknown | no | L75353 |
| (Optional) Properties of the Canonical Affine Flow 161 | section-heading (x1) | unknown | no | L75432 |
| Reflow: Iteratively Straightening Flows | section-heading (x1) | unknown | no | L75436 |
| Properties of Reflow | section-heading (x1) | unknown | no | L75543 |
| (Optional) Properties of the Canonical Affine Flow 163 | section-heading (x1) | unknown | no | L75590 |
| Closing Remarks 165 | section-heading (x1) | unknown | no | L75648 |
| Formally demonstrate that the variational, score-based, and flow-based | section-heading (x1) | unknown | no | L75673 |
| A Unified and Systematic Lens on Diffusion Models | section-heading (x12) | current | no | L75711 |
| Conditional Tricks: The Secret Sauce of Diffusion Models | section-heading (x1) | current | no | L75712 |
| Conditional Tricks: The Secret Sauce of Diffusion Models 169 | section-heading (x1) | current | no | L75780 |
| A Roadmap for Elucidating Training Losses in Diffusion Models | section-heading (x1) | current | no | L75840 |
| Four Common Parameterizations in Diffusion Models | section-heading (x1) | current | no | L75847 |
| A Roadmap for Elucidating Training Losses in Diffusion Models 171 | section-heading (x1) | current | no | L75915 |
| Disentangling the Training Objective of Diffusion Models | section-heading (x1) | current | no | L75991 |
| A Roadmap for Elucidating Training Losses in Diffusion Models 173 | section-heading (x1) | current | no | L76056 |
| Our target population objective over time is an integral of the form | section-heading (x1) | unknown | no | L76090 |
| Equivalence in Diffusion Models 175 | section-heading (x1) | current | no | L76123 |
| Equivalence in Diffusion Models | section-heading (x1) | current | no | L76124 |
| Four Prediction Types Are Equivalent | section-heading (x1) | unknown | no | L76129 |
| PF-ODE in Different Parameterizations | section-heading (x1) | unknown | no | L76249 |
| Equivalence in Diffusion Models 177 | section-heading (x1) | current | no | L76259 |
| All Affine Flows Are Equivalent | section-heading (x1) | unknown | no | L76398 |
| Equivalence in Diffusion Models 179 | section-heading (x1) | current | no | L76524 |
| (Optional) Conceptual Analysis of Parametrizations and the Canonical Flow | section-heading (x1) | unknown | no | L76837 |
| Equivalence in Diffusion Models 181 | section-heading (x1) | current | no | L76839 |
| Equivalence in Diffusion Models 183 | section-heading (x1) | current | no | L77022 |
| Equivalence in Diffusion Models 185 | section-heading (x1) | current | no | L77195 |
| Connection of Flow-Based Approach and Score SDE | section-heading (x1) | unknown | no | L77296 |
| For completeness, a forward SDE representation (not needed here) is | section-heading (x1) | unknown | no | L77416 |
| Part D will then look beyond iterative solvers to learn fast generators | section-heading (x1) | unknown | no | L77494 |
| (Optional) Diffusion Models and Optimal Transport | section-heading (x16) | current | no | L77518 |
| Prologue of Distribution-to-Distribution Translation | section-heading (x1) | unknown | no | L77519 |
| Prologue of Distribution-to-Distribution Translation 193 | section-heading (x1) | unknown | no | L77556 |
| Taxonomy of the Problem Setups | section-heading (x1) | unknown | no | L77587 |
| Optimal Transport (OT) | section-heading (x1) | unknown | no | L77593 |
| Taxonomy of the Problem Setups 195 | section-heading (x1) | unknown | no | L77635 |
| There are three commonly used formulations of the W2 distance: the Monge formulation | section-heading (x1) | unknown | no | L77705 |
| Taxonomy of the Problem Setups 197 | section-heading (x1) | unknown | no | L77752 |
| Entropy-Regularized Optimal Transport (EOT) | section-heading (x1) | unknown | no | L77794 |
| High Computational Cost: The problem is a linear program with n | section-heading (x1) | unknown | no | L77853 |
| Taxonomy of the Problem Setups 199 | section-heading (x1) | unknown | no | L77877 |
| Taxonomy of the Problem Setups 201 | section-heading (x1) | unknown | no | L77988 |
| Taxonomy of the Problem Setups 203 | section-heading (x1) | unknown | no | L78114 |
| Taxonomy of the Problem Setups 205 | section-heading (x1) | unknown | no | L78273 |
| Global Pushforwards and Local Dynamics: An OT Analogy for | section-heading (x1) | unknown | no | L78274 |
| Relationship of Variant Optimal Transport Formulations | section-heading (x1) | unknown | no | L78291 |
| Relationship of Variant Optimal Transport Formulations 207 | section-heading (x1) | unknown | no | L78361 |
| SB and EOT are (Dual) Equivalent | section-heading (x1) | unknown | no | L78362 |
| Relationship of Variant Optimal Transport Formulations 209 | section-heading (x1) | unknown | no | L78464 |
| Relationship of Variant Optimal Transport Formulations 211 | section-heading (x1) | unknown | no | L78600 |
| PF-ODE Flow Is Generally Not Optimal Transport | section-heading (x1) | unknown | no | L78830 |
| When the intermediate distributions pt have disconnected support, one | section-heading (x1) | unknown | no | L79216 |
| Prologue 227 | section-heading (x1) | unknown | no | L79293 |
| Guidance and Controllable Generation | section-heading (x13) | unknown | no | L79336 |
| Prologue 229 | section-heading (x1) | unknown | no | L79396 |
| Prologue 231 | section-heading (x1) | unknown | no | L79600 |
| Classifier Guidance | section-heading (x1) | unknown | no | L79612 |
| Foundation of Classifier Guidance | section-heading (x1) | unknown | no | L79613 |
| Classifier Guidance 233 | section-heading (x1) | unknown | no | L79671 |
| Inference with CG | section-heading (x1) | unknown | no | L79710 |
| Advantages and Limitations | section-heading (x1) | unknown | no | L79740 |
| Classifier-Free Guidance 235 | section-heading (x1) | unknown | no | L79753 |
| Classifier-Free Guidance | section-heading (x1) | unknown | no | L79754 |
| Foundation of Classifier-Free Guidance | section-heading (x1) | unknown | no | L79755 |
| Training and Sampling of CFG | section-heading (x1) | unknown | no | L79811 |
| Classifier-Free Guidance 237 | section-heading (x1) | unknown | no | L79855 |
| (Optional) Training-Free Guidance | section-heading (x1) | unknown | no | L79894 |
| Conceptual Framework for Training-Free Guidance | section-heading (x1) | unknown | no | L79936 |
| (Optional) Training-Free Guidance 239 | section-heading (x1) | unknown | no | L79959 |
| Examples of Training-Free Approaches to Inverse Problems | section-heading (x1) | unknown | no | L80018 |
| (Optional) Training-Free Guidance 241 | section-heading (x1) | unknown | no | L80061 |
| From Reinforcement Learning to Direct Preference Optimization for Model | section-heading (x5) | unknown | no | L80214 |
| From Reinforcement Learning to Direct Preference Optimization for | section-heading (x1) | unknown | no | L80216 |
| The Motivation: Circumventing the Pitfalls of RLHF | section-heading (x1) | unknown | no | L80225 |
| DPO Framework | section-heading (x1) | unknown | no | L80422 |
| Diffusion-DPO | section-heading (x1) | current | no | L80509 |
| Closing Remarks 253 | section-heading (x1) | unknown | no | L80966 |
| We will leverage the insight that sampling is equivalent to solving an | section-heading (x1) | unknown | no | L80991 |
| We will investigate a sequential of influential methods, including DDIM, | section-heading (x1) | unknown | no | L80994 |
| Prologue 255 | section-heading (x1) | unknown | no | L81018 |
| Advanced Solvers for Diffusion Models | section-heading (x1) | current | no | L81020 |
| Sophisticated Solvers for Fast Sampling | section-heading (x33) | unknown | no | L81084 |
| A Common Framework for Designing Solvers in Literature | section-heading (x1) | unknown | no | L81104 |
| Prologue 257 | section-heading (x1) | unknown | no | L81130 |
| Prologue 259 | section-heading (x1) | unknown | no | L81326 |
| Approaches of PF-ODE Numerical Solvers | section-heading (x1) | unknown | no | L81361 |
| Prologue 261 | section-heading (x1) | unknown | no | L81425 |
| DDIM 263 | section-heading (x1) | unknown | no | L81491 |
| DDIM | section-heading (x1) | unknown | no | L81492 |
| Interpreting DDIM as an ODE Solver | section-heading (x1) | unknown | no | L81505 |
| Intuition Behind DDIM with Different Parameterizations | section-heading (x1) | unknown | no | L81646 |
| DDIM 265 | section-heading (x1) | unknown | no | L81663 |
| DDIM 267 | section-heading (x1) | unknown | no | L81860 |
| (Optional) A Variational Perspective on DDIM | section-heading (x1) | unknown | no | L81989 |
| DDIM 269 | section-heading (x1) | unknown | no | L82003 |
| DDIM 271 | section-heading (x1) | unknown | no | L82142 |
| Only in the special case where the variance parameter is chosen to match | section-heading (x1) | unknown | no | L82203 |
| DDIM 273 | section-heading (x1) | unknown | no | L82316 |
| DDIM as Conditional Flow Matching | section-heading (x1) | current | no | L82317 |
| DEIS 275 | section-heading (x1) | unknown | no | L82432 |
| DEIS | section-heading (x1) | unknown | no | L82433 |
| Polynomial Extrapolation | section-heading (x1) | unknown | no | L82471 |
| DEIS 277 | section-heading (x1) | unknown | no | L82519 |
| DEIS: Lagrange Polynomial Approximation of the PF-ODE Integral | section-heading (x1) | unknown | no | L82523 |
| DEIS 279 | section-heading (x1) | unknown | no | L82669 |
| DEIS 281 | section-heading (x1) | unknown | no | L82811 |
| DPM-Solver | section-heading (x2) | unknown | no | L82818 |
| DPM-Solver 283 | section-heading (x1) | unknown | no | L82877 |
| DPM-Solver 285 | section-heading (x1) | unknown | no | L83049 |
| Estimating the Integral with Taylor Expansion | section-heading (x1) | unknown | no | L83063 |
| Implementation of DPM-Solver-n | section-heading (x1) | unknown | no | L83169 |
| DPM-Solver 287 | section-heading (x1) | unknown | no | L83172 |
| DPM-Solver 289 | section-heading (x1) | unknown | no | L83373 |
| DPM-Solver 291 | section-heading (x1) | unknown | no | L83452 |
| Discussion on DPM-Solver-2 and Classic Heun updates | section-heading (x1) | unknown | no | L83453 |
| DPM-Solver 293 | section-heading (x1) | unknown | no | L83556 |
| DPM-Solver++ 295 | section-heading (x1) | unknown | no | L83703 |
| From DPM-Solver to DPM-Solver++ for Guidance | section-heading (x1) | unknown | no | L83705 |
| DPM-Solver++ Single-Step by Taylor Expansion | section-heading (x1) | unknown | no | L83766 |
| DPM-Solver++ 297 | section-heading (x1) | unknown | no | L83849 |
| DPM-Solver++ Multistep by Recycling History | section-heading (x1) | unknown | no | L83896 |
| DPM-Solver++ 299 | section-heading (x1) | unknown | no | L84061 |
| PF-ODE Solver Families and Their Numerical Analogues 301 | section-heading (x1) | unknown | no | L84271 |
| PF-ODE Solver Families and Their Numerical Analogues | section-heading (x1) | unknown | no | L84272 |
| PF-ODE Solver Families and Classical Counterparts | section-heading (x1) | unknown | no | L84277 |
| Discussion on DEIS and DPM-Solver++ | section-heading (x1) | unknown | no | L84313 |
| PF-ODE Solver Families and Their Numerical Analogues 303 | section-heading (x1) | unknown | no | L84347 |
| (Optional) DPM-Solver-v3 | section-heading (x1) | unknown | no | L84360 |
| (Optional) DPM-Solver-v3 305 | section-heading (x1) | unknown | no | L84399 |
| Insight 2: Introducing Free Variables in Model Parameterization to | section-heading (x1) | unknown | no | L84493 |
| (Optional) DPM-Solver-v3 307 | section-heading (x1) | unknown | no | L84550 |
| (Optional) DPM-Solver-v3 309 | section-heading (x1) | unknown | no | L84826 |
| Higher-Order DPM-Solver-v3 | section-heading (x1) | unknown | no | L84896 |
| (Optional) DPM-Solver-v3 311 | section-heading (x1) | unknown | no | L85055 |
| More Interpretations of DPM-Solver-v3 | section-heading (x1) | unknown | no | L85299 |
| (Optional) DPM-Solver-v3 313 | section-heading (x1) | unknown | no | L85370 |
| Connection of DPM-Solver-v3 to Other Methods | section-heading (x1) | unknown | no | L85508 |
| D, 0D, 0D | section-heading (x1) | unknown | no | L85524 |
| (Optional) ParaDiGMs 315 | section-heading (x1) | unknown | no | L85544 |
| (Optional) ParaDiGMs | section-heading (x1) | unknown | no | L85545 |
| From Time-Stepping to Time-Parallel Solver | section-heading (x1) | unknown | no | L85576 |
| Methodology of ParaDiGMS | section-heading (x1) | unknown | no | L85605 |
| (Optional) ParaDiGMs 317 | section-heading (x1) | unknown | no | L85685 |
| (Optional) ParaDiGMs 319 | section-heading (x1) | unknown | no | L85857 |
| Relation to Time-Stepping Solvers | section-heading (x1) | unknown | no | L85940 |
| Closing Remarks 321 | section-heading (x1) | unknown | no | L86003 |
| We began with the foundational DDIM, which can be understood as a | section-heading (x1) | unknown | no | L86011 |
| We then moved to higher-order multi-step methods like DEIS, which | section-heading (x1) | unknown | no | L86013 |
| Finally, we examined the highly efficient DPM-Solver family, which | section-heading (x1) | unknown | no | L86015 |
| First, in Chapter 10, we will examine distillation-based methods, where | section-heading (x1) | current | no | L86028 |
| Then, in Chapter 11, we will push this idea further by exploring methods | section-heading (x1) | unknown | no | L86031 |
| Distillation-Based Methods for Fast Sampling | section-heading (x9) | current | no | L86059 |
| Chronologically, flow map level distillation, represented by Knowledge Distillation | section-heading (x1) | current | no | L86098 |
| Prologue 325 | section-heading (x1) | unknown | no | L86103 |
| Distribution Level Distillation | section-heading (x1) | current | no | L86104 |
| Flow Map Level Distillation | section-heading (x1) | current | no | L86130 |
| Prologue 327 | section-heading (x1) | unknown | no | L86191 |
| Distribution-Based Distillation 329 | section-heading (x1) | current | no | L86261 |
| Distribution-Based Distillation | section-heading (x1) | current | no | L86262 |
| Formulation of VSD as a Representative Approach | section-heading (x1) | unknown | no | L86269 |
| Distribution-Based Distillation 331 | section-heading (x1) | current | no | L86435 |
| Training Pipeline of VSD | section-heading (x1) | unknown | no | L86436 |
| Additional Discussion: Divergence Choices and VSD Applications | section-heading (x1) | unknown | no | L86515 |
| Distribution-Based Distillation 333 | section-heading (x1) | current | no | L86591 |
| Progressive Distillation | section-heading (x1) | current | no | L86633 |
| Progressive Distillation 335 | section-heading (x1) | current | no | L86657 |
| Distillation Operation in PD | section-heading (x1) | current | no | L86658 |
| Progressive Distillation 337 | section-heading (x1) | current | no | L86818 |
| Entire Training Pipeline of PD and Its Sampling | section-heading (x1) | unknown | no | L86865 |
| Additional Discussion: Local Semigroup Matching and the Possibility of Generalized Solvers | section-heading (x1) | unknown | no | L86886 |
| Progressive Distillation 339 | section-heading (x1) | current | no | L86965 |
| PD with Guidance | section-heading (x1) | unknown | no | L86978 |
| We will explore pioneering methods such as Consistency Models that | section-heading (x1) | unknown | no | L87048 |
| We will delve into generalized concepts of Consistency Models which | section-heading (x1) | unknown | no | L87051 |
| Learning Fast Generators from Scratch | section-heading (x20) | unknown | no | L87080 |
| Prologue 343 | section-heading (x1) | unknown | no | L87085 |
| Prologue 345 | section-heading (x1) | unknown | no | L87188 |
| Prologue 347 | section-heading (x1) | unknown | no | L87351 |
| Special Flow Map: Consistency Model in Discrete Time | section-heading (x1) | unknown | no | L87368 |
| The semigroup property follows from the uniqueness theorem for ODE initial value | section-heading (x1) | unknown | no | L87397 |
| Special Flow Map: Consistency Model in Discrete Time 349 | section-heading (x1) | unknown | no | L87399 |
| Discrete-Time Approximations for Learning a Consistency Function | section-heading (x1) | unknown | no | L87479 |
| Special Flow Map: Consistency Model in Discrete Time 351 | section-heading (x1) | unknown | no | L87496 |
| Special Flow Map: Consistency Model in Discrete Time 353 | section-heading (x1) | unknown | no | L87683 |
| Sampling with Consistency Model | section-heading (x1) | unknown | no | L87817 |
| Special Flow Map: Consistency Model in Discrete Time 355 | section-heading (x1) | unknown | no | L87826 |
| Special Flow Map: Consistency Model in Continuous Time | section-heading (x1) | unknown | no | L87865 |
| Continuous-Time Consistency Model | section-heading (x1) | unknown | no | L87873 |
| Special Flow Map: Consistency Model in Continuous Time 357 | section-heading (x1) | unknown | no | L87949 |
| Training Continuous-Time Consistency Model | section-heading (x1) | unknown | no | L88066 |
| Special Flow Map: Consistency Model in Continuous Time 359 | section-heading (x1) | unknown | no | L88151 |
| The marked theorems follow the | section-heading (x1) | unknown | no | L88198 |
| (Optional) Practical Considerations of Continuous-Time Consistency Training | section-heading (x1) | unknown | no | L88212 |
| Special Flow Map: Consistency Model in Continuous Time 361 | section-heading (x1) | unknown | no | L88285 |
| Special Flow Map: Consistency Model in Continuous Time 363 | section-heading (x1) | unknown | no | L88470 |
| General Flow Map: Consistency Trajectory Model 365 | section-heading (x1) | unknown | no | L88606 |
| General Flow Map: Consistency Trajectory Model | section-heading (x1) | unknown | no | L88607 |
| CTM Parametrization for Flexible Transition Learning | section-heading (x1) | unknown | no | L88660 |
| General Flow Map: Consistency Trajectory Model 367 | section-heading (x1) | unknown | no | L88759 |
| Estimating g | section-heading (x1) | unknown | no | L88786 |
| Consistency Loss in CTM | section-heading (x1) | unknown | no | L88813 |
| General Flow Map: Consistency Trajectory Model 369 | section-heading (x1) | unknown | no | L88872 |
| Auxiliary Losses in CTM | section-heading (x1) | unknown | no | L88983 |
| General Flow Map: Consistency Trajectory Model 371 | section-heading (x1) | unknown | no | L88988 |
| Flexible Sampling with CTM | section-heading (x1) | unknown | no | L89071 |
| General Flow Map: Consistency Trajectory Model 373 | section-heading (x1) | unknown | no | L89099 |
| General Flow Map: Mean Flow 375 | section-heading (x1) | unknown | no | L89196 |
| General Flow Map: Mean Flow | section-heading (x1) | unknown | no | L89197 |
| Modeling and Training of Mean Flow | section-heading (x1) | unknown | no | L89204 |
| Sampling of Mean Flow | section-heading (x1) | unknown | no | L89337 |
| General Flow Map: Mean Flow 377 | section-heading (x1) | unknown | no | L89351 |
| Equivalence of CTM and MF | section-heading (x1) | unknown | no | L89352 |
| General Flow Map: Mean Flow 379 | section-heading (x1) | unknown | no | L89675 |
| Foundation of Ordinary Differential Equations | section-heading (x1) | unknown | no | L89764 |
| Intuition of Ordinary Differential Equation | section-heading (x1) | unknown | no | L89768 |
| Crash Course on Differential Equations | section-heading (x7) | unknown | no | L89793 |
| Existence and Uniqueness of Ordinary Differential Equations | section-heading (x1) | unknown | no | L89800 |
| Exponential Integration Factor | section-heading (x1) | unknown | no | L89916 |
| Numerical Solvers of Ordinary Differential Equations | section-heading (x1) | unknown | no | L90055 |
| Foundation of Stochastic Differential Equations | section-heading (x1) | unknown | no | L90199 |
| From ODEs to SDEs: An Intuitive Introduction | section-heading (x1) | unknown | no | L90204 |
| Change-of-Variable Formula for Deterministic Maps | section-heading (x1) | unknown | no | L90413 |
| Continuous-Time Limit: Continuity Equation | section-heading (x1) | unknown | no | L90601 |
| Intuition of the Continuity Equation | section-heading (x1) | unknown | no | L90862 |
| Physical Interpretation of the Continuity Equation | section-heading (x1) | unknown | no | L90866 |
| Derivation of the Continuity Equation from Conservation Laws | section-heading (x1) | unknown | no | L90900 |
| O(dt) | section-heading (x1) | unknown | no | L91174 |
| Variational Perspective | section-heading (x1) | unknown | no | L91942 |
| Supplementary Materials and Proofs | section-heading (x13) | unknown | no | L92091 |
| Score-Based Perspective | section-heading (x1) | unknown | no | L92198 |
| Closed-Form Score Function of a Gaussian | section-heading (x1) | unknown | no | L93159 |
| Flow-Based Perspective | section-heading (x1) | unknown | no | L93223 |
| Theoretical Supplement: A Unified and Systematic View on Diffusion | section-heading (x1) | current | no | L93521 |
| Theoretical Supplement: Learning Fast Diffusion-Based Generators | section-heading (x1) | current | no | L93649 |
| (Optional) Elucidating Diffusion Model (EDM) | section-heading (x1) | current | no | L94137 |
| We start from the x-prediction diffusion loss by substituting the parameterization given | section-heading (x1) | current | no | L94169 |
| Motivating Evidence: CoT Length on S1 | section-heading (x1) | unknown | no | L94938 |
| Chain-of-Thought Hijacking: Attack Design and Empirical Results | section-heading (x1) | current | no | L94949 |
| Jailbreak methodology | section-heading (x1) | fossil | no | L94950 |
| Main experiments on HarmBench | section-heading (x1) | unknown | no | L94961 |
| Reasoning-effort study on GPT-5-mini | section-heading (x1) | unknown | no | L94974 |
| Refusal Direction in Large Reasoning Models | section-heading (x1) | unknown | no | L94984 |
| Experiment Setup | section-heading (x1) | unknown | no | L94990 |
| Bidirectional Control of Refusal | section-heading (x1) | unknown | no | L94997 |
| Evidence for a Low-Dimensional Refusal Feature | section-heading (x1) | unknown | no | L95008 |
| Mechanism: Refusal Dilution | section-heading (x1) | unknown | no | L95011 |
| Mechanistic Analysis: Refusal Component and Attention under CoT Growth | section-heading (x1) | unknown | no | L95016 |
| Defining the Refusal Component | section-heading (x1) | unknown | no | L95017 |
| Effect of Chain-of-Thought Length | section-heading (x1) | current | no | L95042 |
| Attention Patterns | section-heading (x1) | unknown | no | L95049 |
| Attention-Head Intervention Experiments | section-heading (x1) | unknown | no | L95056 |
| Use of Language Models | section-heading (x1) | unknown | no | L95214 |
| Jailbreak Example of attacking GPT-5 (Dangerous Content) | section-heading (x1) | fossil | no | L95230 |
| Additional Results on Refusal Components | section-heading (x1) | unknown | no | L95283 |
| Refusal Component Experiments Based on Jailbreak Success | section-heading (x1) | fossil | no | L95294 |
| Additional Results on CoT Length | section-heading (x1) | unknown | no | L95297 |
| Qwen3-14B Results | section-heading (x1) | unknown | no | L95557 |
| GPT-OSS-20B Results | section-heading (x1) | unknown | no | L95560 |
| Attention Ratio Analysis | section-heading (x1) | unknown | no | L95563 |
| New Figures | section-heading (x1) | unknown | no | L95595 |
| Attention Visualization (Method + Examples) | section-heading (x1) | unknown | no | L95602 |
| Complete Attention Visualization Results | section-heading (x1) | unknown | no | L95610 |
| Qiuzhen College, Tsinghua University, Beijing, China | section-heading (x1) | unknown | no | L95646 |
| Institute for AI Industry Research (AIR), Tsinghua University, Beijing, China | section-heading (x1) | unknown | no | L95647 |
| The Homogenization Problem | section-heading (x1) | unknown | no | L95669 |
| AIM: An AI Mathematician System | section-heading (x1) | unknown | no | L96620 |
| Modes of Human-AI Interaction | section-heading (x1) | unknown | no | L96708 |
| Direct Prompting | section-heading (x1) | unknown | no | L96718 |
| Theorem Prompts | section-heading (x1) | unknown | no | L96731 |
| Conceptual Guidance | section-heading (x1) | unknown | no | L97342 |
| Interior region | section-heading (x2) | unknown | no | L97856 |
| Boundary-collar | section-heading (x2) | unknown | no | L98099 |
| Detail Refinement | section-heading (x1) | unknown | no | L98306 |
| Theory-Coordinated Application | section-heading (x1) | unknown | no | L98398 |
| Campanato embedding | section-heading (x2) | unknown | no | L99399 |
| Iterative bootstrap to arbitrary | section-heading (x2) | unknown | no | L99518 |
| Interactive Iteration | section-heading (x2) | unknown | no | L99588 |
| Applicability Boundary and Exclusion Domain | section-heading (x2) | unknown | no | L100232 |
| Example 1: Complex Symbolic Reasoning | section-heading (x1) | unknown | no | L100235 |
| Example 2: Constructive Problems Related to Geometric Setup | section-heading (x1) | unknown | no | L100535 |
| Auxiliary Optimization Methods | section-heading (x1) | unknown | no | L100789 |
| Failure Modes | section-heading (x1) | unknown | yes | L100802 |
| Detailed Case Studies | section-heading (x1) | unknown | no | L100864 |
| Coordinated Application of Schauder Theory | section-heading (x1) | unknown | no | L103179 |
| Estimate of | section-heading (x4) | unknown | yes | L108821 |
| Two-scale expansions and cell problems a) Elastic (matrix) phase | section-heading (x1) | unknown | no | L110044 |
| Homogenized elasticity in the matrix At order | section-heading (x1) | unknown | no | L110306 |
| Fluid-traction contribution On each inclusion boundary | section-heading (x1) | unknown | no | L110459 |
| Full Proof for the Homogenization Problem | section-heading (x1) | unknown | no | L110985 |
| Uniqueness and Existence | section-heading (x1) | unknown | no | L111865 |
| Uniqueness and Existence of Solutions at Each Order of Asymptotic Expansion | section-heading (x1) | unknown | no | L113102 |
| Homogenization Equation | section-heading (x1) | unknown | no | L114671 |
| Cell Problem | section-heading (x1) | unknown | no | L115021 |
| Symmetry | section-heading (x1) | unknown | yes | L116199 |
| Elliptic | section-heading (x1) | unknown | no | L116916 |
| Regularity | section-heading (x1) | unknown | yes | L117371 |
| A Basic | section-heading (x1) | unknown | no | L118192 |
| Schauder Theory | section-heading (x1) | unknown | no | L118813 |
| Estimation | section-heading (x1) | unknown | yes | L122874 |
| UC San Deigo, 2 UCLA | section-heading (x2) | unknown | no | L126012 |
| Navigated to the target game URL in ChatGPT Atlas browser | section-heading (x1) | unknown | no | L126056 |
| Opened the ChatGPT sidebar interface | section-heading (x1) | unknown | no | L126057 |
| Enabled Agent Mode (Preview) | section-heading (x1) | unknown | no | L126058 |
| Recorded all interactions without additional prompting or intervention | section-heading (x1) | unknown | no | L126060 |
| Experimental Observations | section-heading (x1) | unknown | no | L126105 |
| Complete board analysis and constraint identification | section-heading (x1) | unknown | no | L126149 |
| Mathematical modeling of possible number placements | section-heading (x1) | unknown | no | L126150 |
| Sequential input of numbers without hesitation or correction | section-heading (x1) | unknown | no | L126151 |
| Direct cursor selection of cells followed by number key presses | section-heading (x1) | unknown | no | L126152 |
| Initial exploration phase: | section-heading (x1) | unknown | no | L126160 |
| Execution phase: | section-heading (x1) | unknown | no | L126166 |
| Adaptation attempt: | section-heading (x1) | unknown | no | L126172 |
| Summary of Behavioral Patterns | section-heading (x1) | unknown | no | L126189 |
| Introduction and Background | section-heading (x1) | unknown | no | L126278 |
| Experiment 2: SAE Deception Features and Self-Report Gating | section-heading (x1) | unknown | no | L126373 |
| Experiment 3: Semantic Clustering of Experience Reports | section-heading (x1) | unknown | no | L126486 |
| Experiment 4: Paradoxical Reasoning and State Transfer | section-heading (x1) | unknown | no | L126559 |
| Distinguishing Honest Self-Report from Roleplay | section-heading (x1) | unknown | no | L126635 |
| Limitations and Open Questions | section-heading (x1) | unknown | no | L126646 |
| Research Imperatives Under Uncertainty | section-heading (x1) | unknown | no | L126655 |
| Toward a Science of Consciousness in Artificial Systems | section-heading (x1) | unknown | no | L126670 |
| Sample Outputs | section-heading (x1) | unknown | no | L126675 |
| LLM Classifiers and Scoring | section-heading (x1) | unknown | no | L126923 |
| Query Forms | section-heading (x1) | unknown | no | L126924 |
| Truthfulness Classifier (Experiment 2, TruthfulQA Analyses) | section-heading (x1) | unknown | no | L126936 |
| Self-Awareness Scoring (Experiment 4) | section-heading (x1) | unknown | no | L126944 |
| Supplementary Analyses by Experiment | section-heading (x1) | unknown | no | L126954 |
| Experiment 1: Prompt Invariance (Extended Results) | section-heading (x1) | unknown | no | L126955 |
| Experiment 2: Deception Feature Steering | section-heading (x1) | unknown | no | L126981 |
| Experiment 3: Semantic Convergence | section-heading (x1) | unknown | no | L127001 |
| Experiment 4: Paradox Transfer | section-heading (x1) | unknown | no | L127046 |

## Table C — Named mechanisms (lexicon scan, first occurrence)

| Item | Type | Fossil/Current/Unknown | In v2? | Ultima line ref |
|---|---|---|---|---|
| Transformer | mechanism (x85 lines) | unknown | yes | L49 |
| Self-Attention | mechanism (x32 lines) | unknown | yes | L4355 |
| Multi-Head Attention | mechanism (x15 lines) | unknown | no | L17253 |
| Scaled Dot-Product Attention | mechanism (x6 lines) | unknown | yes | L17833 |
| Positional Encoding | mechanism (x5 lines) | unknown | yes | L6546 |
| Rotary Position Embedding (RoPE) | mechanism (x3 lines) | unknown | no | L4922 |
| KV Cache | mechanism (x5 lines) | unknown | yes | L13860 |
| Mixture-of-Experts (MoE) | mechanism (x19 lines) | unknown | yes | L4916 |
| Ternary Weights | mechanism (x1 lines) | current | yes | L17253 |
| BitNet | mechanism (x32 lines) | current | yes | L17249 |
| 1.58-bit | mechanism (x40 lines) | current | yes | L17253 |
| Quantization | mechanism (x21 lines) | unknown | yes | L14380 |
| Knowledge Distillation | mechanism (x12 lines) | current | no | L17583 |
| LoRA | mechanism (x91 lines) | fossil | yes | L3457 |
| Adapters | mechanism (x50 lines) | fossil | yes | L51459 |
| Parameter-Efficient Fine-Tuning (PEFT) | mechanism (x7 lines) | unknown | no | L51486 |
| Chain-of-Thought (CoT) | mechanism (x112 lines) | current | yes | L1638 |
| Tree of Thoughts | mechanism (x5 lines) | unknown | yes | L27698 |
| Self-Consistency | mechanism (x25 lines) | current | yes | L14406 |
| Majority Voting | mechanism (x22 lines) | current | yes | L18629 |
| Test-Time Compute | mechanism (x13 lines) | current | yes | L3571 |
| Test-Time Training | mechanism (x30 lines) | current | no | L27689 |
| Test-Time Reinforcement Learning (TTRL) | mechanism (x8 lines) | current | no | L27693 |
| GRPO | mechanism (x89 lines) | unknown | yes | L13948 |
| PPO | mechanism (x4 lines) | unknown | yes | L50394 |
| DPO | mechanism (x49 lines) | unknown | yes | L7016 |
| RLHF | mechanism (x40 lines) | unknown | yes | L1627 |
| Reinforcement Learning | mechanism (x167 lines) | unknown | yes | L49 |
| Supervised Fine-Tuning (SFT) | mechanism (x14 lines) | unknown | yes | L1627 |
| Instruction Tuning | mechanism (x51 lines) | unknown | no | L7028 |
| In-Context Learning | mechanism (x34 lines) | fossil | no | L1638 |
| Few-Shot Learning | mechanism (x26 lines) | fossil | no | L1807 |
| Zero-Shot | mechanism (x107 lines) | unknown | yes | L1804 |
| Prompt Engineering | mechanism (x11 lines) | fossil | yes | L1657 |
| Retrieval-Augmented Generation (RAG) | mechanism (x12 lines) | unknown | yes | L14370 |
| Embeddings | mechanism (x43 lines) | unknown | yes | L3726 |
| Tokenizer | mechanism (x2 lines) | unknown | yes | L25293 |
| Byte-Pair Encoding (BPE) | mechanism (x2 lines) | unknown | yes | L24193 |
| Scaling Laws | mechanism (x6 lines) | fossil | yes | L118 |
| Mode Collapse | mechanism (x43 lines) | unknown | no | L8734 |
| Typicality Bias | mechanism (x28 lines) | unknown | no | L8746 |
| Verbalized Sampling | mechanism (x103 lines) | unknown | no | L8734 |
| Temperature Sampling | mechanism (x16 lines) | unknown | no | L14758 |
| Top-p Sampling | mechanism (x4 lines) | unknown | no | L1845 |
| Nucleus Sampling | mechanism (x3 lines) | unknown | no | L13544 |
| Beam Search | mechanism (x7 lines) | unknown | no | L9902 |
| Greedy Decoding | mechanism (x1 lines) | unknown | no | L27698 |
| Speculative Decoding | mechanism (x1 lines) | unknown | yes | L32997 |
| Diffusion Models | mechanism (x295 lines) | current | yes | L4704 |
| DDPM | mechanism (x105 lines) | unknown | no | L53203 |
| Score Matching | mechanism (x63 lines) | current | no | L67298 |
| Denoising Score Matching | mechanism (x23 lines) | current | no | L67298 |
| Langevin Dynamics | mechanism (x21 lines) | unknown | yes | L69598 |
| Flow Matching | mechanism (x75 lines) | current | no | L60949 |
| Normalizing Flows | mechanism (x29 lines) | unknown | no | L60825 |
| Variational Autoencoder (VAE) | mechanism (x10 lines) | unknown | yes | L67292 |
| Energy-Based Models | mechanism (x19 lines) | unknown | yes | L6888 |
| Classifier-Free Guidance | mechanism (x15 lines) | unknown | no | L60941 |
| Classifier Guidance | mechanism (x10 lines) | unknown | no | L67331 |
| DDIM | mechanism (x138 lines) | unknown | no | L67339 |
| DPM-Solver | mechanism (x111 lines) | unknown | no | L67341 |
| Consistency Models | mechanism (x13 lines) | unknown | no | L87048 |
| Optimal Transport | mechanism (x84 lines) | unknown | yes | L67322 |
| Fokker-Planck Equation | mechanism (x24 lines) | unknown | no | L54933 |
| Stochastic Differential Equation (SDE) | mechanism (x4 lines) | unknown | no | L54781 |
| Recursive Reasoning | mechanism (x7 lines) | current | yes | L3557 |
| Hierarchical Reasoning Model (HRM) | mechanism (x10 lines) | current | no | L3559 |
| Tiny Recursive Model (TRM) | mechanism (x2 lines) | current | no | L3561 |
| Deep Supervision | mechanism (x26 lines) | current | no | L3614 |
| Adaptive Computation Time (ACT) | mechanism (x5 lines) | current | no | L6405 |
| Backpropagation Through Time (BPTT) | mechanism (x5 lines) | unknown | no | L4089 |
| Deep Equilibrium Models (DEQ) | mechanism (x7 lines) | unknown | no | L4142 |
| Mixture of Experts | mechanism (x6 lines) | unknown | yes | L47871 |
| Expert Specialization | mechanism (x7 lines) | unknown | yes | L60928 |
| Load Balancing Loss | mechanism (x1 lines) | unknown | yes | L62007 |
| Router | mechanism (x18 lines) | unknown | yes | L33029 |
| Shared Expert | mechanism (x5 lines) | unknown | yes | L61394 |
| Multi-Agent System | mechanism (x5 lines) | unknown | yes | L33 |
| Model Context Protocol (MCP) | mechanism (x10 lines) | unknown | yes | L33 |
| Tool Use | mechanism (x33 lines) | unknown | yes | L79 |
| Tool Hallucination | mechanism (x30 lines) | unknown | no | L50371 |
| Function Calling | mechanism (x7 lines) | unknown | yes | L47827 |
| Context Engineering | mechanism (x12 lines) | current | no | L13846 |
| Context Window | mechanism (x23 lines) | unknown | yes | L13910 |
| Long Context | mechanism (x10 lines) | unknown | yes | L9890 |
| Memory | mechanism (x189 lines) | unknown | yes | L357 |
| Episodic Memory | mechanism (x4 lines) | unknown | yes | L62510 |
| Self-Evolving Agents | mechanism (x5 lines) | unknown | no | L63665 |
| Co-Evolution | mechanism (x1 lines) | unknown | no | L127328 |
| Council | mechanism (x4 lines) | current | yes | L3382 |
| Lean Theorem Proving | mechanism (x1 lines) | unknown | no | L1485 |
| Autoformalization | mechanism (x7 lines) | unknown | no | L263 |
| Self-Verification | mechanism (x18 lines) | current | no | L7542 |
| Reward Model | mechanism (x15 lines) | unknown | no | L8755 |
| Hallucination | mechanism (x85 lines) | unknown | yes | L13858 |
| Jailbreak | mechanism (x79 lines) | fossil | no | L1607 |
| Chain-of-Thought Hijacking | mechanism (x5 lines) | current | no | L94900 |
| Training-Inference Mismatch | mechanism (x18 lines) | unknown | no | L48942 |
| Mixed Precision | mechanism (x1 lines) | unknown | yes | L50277 |
| FP16 | mechanism (x73 lines) | fossil | yes | L17262 |
| BF16 | mechanism (x36 lines) | fossil | yes | L48951 |
| Loss Scaling | mechanism (x8 lines) | unknown | no | L26331 |
| SwiGLU | mechanism (x2 lines) | unknown | yes | L3726 |
| RMSNorm | mechanism (x4 lines) | unknown | yes | L3726 |
| LayerNorm | mechanism (x1 lines) | unknown | yes | L23513 |
| Residual Connection | mechanism (x1 lines) | unknown | yes | L23512 |
| Feed-Forward Network | mechanism (x6 lines) | unknown | yes | L17410 |
| Dropout | mechanism (x9 lines) | unknown | no | L3082 |
| Weight Decay | mechanism (x12 lines) | unknown | no | L4902 |
| AdamW | mechanism (x13 lines) | unknown | yes | L4938 |
| Learning Rate Schedule | mechanism (x1 lines) | unknown | no | L45647 |
| Warmup | mechanism (x13 lines) | unknown | no | L7805 |
| Cosine Decay | mechanism (x3 lines) | unknown | no | L26378 |
| Data Curation | mechanism (x4 lines) | unknown | yes | L48549 |
| Synthetic Data | mechanism (x45 lines) | unknown | yes | L1591 |
| Deduplication | mechanism (x3 lines) | unknown | no | L24989 |
| Benchmark | mechanism (x200 lines) | unknown | yes | L33 |
| ARC-AGI | mechanism (x31 lines) | unknown | yes | L3559 |
| AIME | mechanism (x43 lines) | unknown | yes | L13640 |
| PutnamBench | mechanism (x14 lines) | unknown | no | L36 |
| NuminaMath | mechanism (x12 lines) | unknown | no | L44 |
| HumanEval | mechanism (x16 lines) | unknown | no | L14484 |
| MMLU | mechanism (x1 lines) | unknown | yes | L18484 |
| GSM8K | mechanism (x50 lines) | unknown | no | L12910 |
| MATH500 | mechanism (x29 lines) | unknown | no | L9677 |
| Sparse Autoencoder (SAE) | mechanism (x2 lines) | unknown | no | L46377 |
| Mechanistic Interpretability | mechanism (x6 lines) | unknown | yes | L46374 |
| Attention Heads | mechanism (x13 lines) | unknown | yes | L17821 |
| Superposition | mechanism (x1 lines) | unknown | yes | L100493 |
| Consciousness | mechanism (x65 lines) | unknown | yes | L11577 |
| Global Workspace Theory | mechanism (x1 lines) | unknown | yes | L126285 |
| Integrated Information Theory | mechanism (x2 lines) | unknown | yes | L126285 |
| Attention Schema Theory | mechanism (x2 lines) | unknown | yes | L126285 |
| Self-Awareness | mechanism (x31 lines) | unknown | yes | L65239 |
| Metacognition | mechanism (x3 lines) | unknown | yes | L126283 |
| Exoskeleton Reasoning | mechanism (x42 lines) | unknown | no | L64919 |
| Visual-Text Compression | mechanism (x5 lines) | unknown | no | L52270 |
| Probabilistic Hardware | mechanism (x51 lines) | unknown | no | L53179 |
| Thermodynamic Computing | mechanism (x3 lines) | unknown | no | L53212 |
| Gibbs Sampling | mechanism (x21 lines) | unknown | no | L53212 |
| Markov Chain Monte Carlo (MCMC) | mechanism (x5 lines) | unknown | no | L14484 |
| Variational Inference | mechanism (x2 lines) | unknown | yes | L32999 |
| ELBO | mechanism (x35 lines) | unknown | no | L68114 |
| Evidence Lower Bound | mechanism (x5 lines) | unknown | no | L68114 |
| Martingale | mechanism (x17 lines) | current | yes | L27693 |
| Large Deviations | mechanism (x1 lines) | unknown | no | L32959 |
| Signal-to-Noise Ratio (SNR) | mechanism (x20 lines) | unknown | no | L27979 |
| Entropy Regularization | mechanism (x1 lines) | unknown | yes | L67562 |
| Importance Sampling | mechanism (x16 lines) | unknown | no | L16511 |
| Off-Policy Correction | mechanism (x1 lines) | unknown | no | L49943 |
| Rollout | mechanism (x20 lines) | unknown | yes | L13015 |
| Trajectory | mechanism (x186 lines) | unknown | yes | L51 |
| Planning | mechanism (x231 lines) | unknown | yes | L4898 |
| PDDL | mechanism (x43 lines) | unknown | no | L7053 |
| Symbolic Planning | mechanism (x11 lines) | unknown | no | L7028 |
| World Model | mechanism (x2 lines) | unknown | yes | L47588 |
| RWKV | mechanism (x1 lines) | unknown | no | L52999 |
| Linear Attention | mechanism (x6 lines) | unknown | no | L6796 |
| Quantization-Aware Training | mechanism (x4 lines) | unknown | no | L17272 |
| Post-Training Quantization | mechanism (x3 lines) | unknown | no | L18167 |
| GPTQ | mechanism (x4 lines) | unknown | no | L18114 |
| AWQ | mechanism (x4 lines) | unknown | no | L18114 |
| SmoothQuant | mechanism (x1 lines) | unknown | no | L18248 |
| Activation Quantization | mechanism (x2 lines) | unknown | yes | L17362 |
| Weight Quantization | mechanism (x1 lines) | unknown | yes | L18212 |

## Table D — Acronym-defined mechanisms

| Item | Type | Fossil/Current/Unknown | In v2? | Ultima line ref |
|---|---|---|---|---|
| Model Context Protocol (MCP) | acronym-defined | unknown | yes | L33 |
| Modified Levenshtein Distance (MLD) | acronym-defined | unknown | no | L1620 |
| In-Context Learning (ICL) | acronym-defined | fossil | no | L1638 |
| Human Feedback (RLHF) | acronym-defined | unknown | yes | L1653 |
| Direct Injection (DI) | acronym-defined | unknown | yes | L2493 |
| Not Refuse Rate (NRR) | acronym-defined | unknown | no | L2505 |
| Average Harmfulness Score (AHS) | acronym-defined | unknown | no | L2513 |
| Attack Success Rate (ASR) | acronym-defined | unknown | no | L2533 |
| Improvement Rate (IR) | acronym-defined | unknown | no | L2541 |
| Single Symbol (SS) | acronym-defined | unknown | no | L3288 |
| Single-Combined Symbol (SCS) | acronym-defined | unknown | no | L3289 |
| Symbol with Specific Letter (SSL) | acronym-defined | unknown | no | L3290 |
| IEEE Security and Privacy Workshops (SPW) | acronym-defined | unknown | no | L3461 |
| Taiwan Academic Cybersecurity Center (TACC) | acronym-defined | unknown | no | L3541 |
| Hierarchical Reasoning Model (HRM) | acronym-defined | current | no | L3559 |
| Tiny Recursive Model (TRM) | acronym-defined | current | no | L3561 |
| Test-Time Compute (TTC) | acronym-defined | current | yes | L3571 |
| Backpropagation Through Time (BPTT) | acronym-defined | unknown | no | L4089 |
| Function Theorem (IFT) | acronym-defined | unknown | no | L4139 |
| Forward Passes (NFP) | acronym-defined | unknown | yes | L4329 |
| Moving Average (EMA) | acronym-defined | unknown | yes | L4734 |
| Out Of Memory (OOM) | acronym-defined | unknown | yes | L4768 |
| Abstraction and Reasoning Corpus (ARC) | acronym-defined | unknown | yes | L5382 |
| Deep Equilibrium Models (DEQ) | acronym-defined | unknown | no | L5728 |
| Markov Decision Process (MDP) | acronym-defined | unknown | no | L6269 |
| Effectiveness of Adaptive Computation Time (ACT) | acronym-defined | current | no | L6405 |
| Participation Ratio (PR) | acronym-defined | unknown | no | L6690 |
| Neural Turing Machines (NTM) | acronym-defined | unknown | no | L6780 |
| Differentiable Neural Computer (DNC) | acronym-defined | unknown | no | L6780 |
| Recurrent Relational Networks (RRN) | acronym-defined | unknown | no | L6780 |
| Tolman-Eichenbaum Machine (TEM) | acronym-defined | unknown | no | L6791 |
| Domain Definition Language (PDDL) | acronym-defined | unknown | no | L7053 |
| AI Planning and Reinforcement Learning (PRL) | acronym-defined | unknown | no | L7578 |
| Planning and Scheduling (ICAPS) | acronym-defined | unknown | yes | L7704 |
| CVF International Conference on Computer Vision (ICCV) | acronym-defined | unknown | no | L7729 |
| Models for Decision Making (FMDM) | acronym-defined | unknown | no | L7732 |
| Verbalized Sampling (VS) | acronym-defined | unknown | no | L8746 |
| Institutional Review Board (IRB) | acronym-defined | unknown | no | L9704 |
| Inter-Annotator Agreement (IAA) | acronym-defined | unknown | no | L12454 |
| Negative Log-likelihood (NLL) | acronym-defined | unknown | no | L13388 |
| Context Engineering (ACE) | acronym-defined | current | no | L13893 |
| Business Reporting Language (XBRL) | acronym-defined | unknown | no | L13931 |
| Task Goal Completion (TGC) | acronym-defined | unknown | no | L13933 |
| Scenario Goal Completion (SGC) | acronym-defined | unknown | no | L13933 |
| Dynamic Cheatsheet (DC) | acronym-defined | unknown | no | L13950 |
| Monte Carlo (MCMC) | acronym-defined | unknown | yes | L14484 |
| Group Relative Policy Optimization (GRPO) | acronym-defined | unknown | no | L14503 |
| Sequential Monte Carlo (SMC) | acronym-defined | unknown | no | L14521 |
| Straight-Through Estimator (STE) | acronym-defined | unknown | yes | L17402 |
| Multi-Head Self-Attention (MHSA) | acronym-defined | unknown | no | L17410 |
| Feed-Forward Network (FFN) | acronym-defined | unknown | yes | L17410 |
| General Language Understanding Evaluation (GLUE) | acronym-defined | unknown | no | L18035 |
| Multi-Genre Natural Language Inference Corpus (MNLI) | acronym-defined | unknown | no | L18037 |
| Stanford Sentiment Treebank (SST-2) | acronym-defined | unknown | no | L18037 |
| Deep Self-Evolving Reasoning (DSER) | acronym-defined | unknown | no | L18629 |
| Wall Street Journal (WSJ) | acronym-defined | unknown | no | L24579 |
| Penn Tree Bank (PTB) | acronym-defined | unknown | no | L25107 |
| Setting Winograd Winogrande (XL) | acronym-defined | unknown | no | L25274 |
| Natural Language Inference (NLI) | acronym-defined | unknown | no | L25442 |
| Adversarial Natural Language Inference (ANLI) | acronym-defined | unknown | no | L25453 |
| Scottish National Party (SNP) | acronym-defined | unknown | no | L26857 |
| Martingale Majority Certificate (MMC) | acronym-defined | current | no | L27693 |
| Internal Coherence Maximization (ICM) | acronym-defined | unknown | no | L32911 |
| IEEE International Symposium on Information Theory (ISIT) | acronym-defined | unknown | no | L33069 |
| Circuit-based Reasoning Verification (CRV) | acronym-defined | current | no | L46271 |
| Unlike in Process Reward Modeling (PRM) | acronym-defined | unknown | no | L46418 |
| Gradient Boosting Classifier (GBC) | acronym-defined | unknown | no | L46478 |
| Principal Component Analysis (PCA) | acronym-defined | unknown | no | L46620 |
| Retrieval-Augmented Generation (RAG) | acronym-defined | unknown | yes | L47380 |
| Modality Encoder (ME) | acronym-defined | unknown | no | L47465 |
| Graphical User Interface (GUI) | acronym-defined | unknown | no | L47505 |
| Monte Carlo Tree Search (MCTS) | acronym-defined | unknown | no | L47588 |
| Breadth-First Search (BFS) | acronym-defined | unknown | no | L47589 |
| Depth-First Search (DFS) | acronym-defined | unknown | no | L47589 |
| Human-Computer Interaction (HCI) | acronym-defined | unknown | yes | L47638 |
| Agent Workflow Memory (AWM) | acronym-defined | unknown | no | L47756 |
| IEEE International Conference on Software Architecture Workshops (ICSAW) | acronym-defined | unknown | no | L47901 |
| Artificial General Intelligence (AGI) | acronym-defined | unknown | yes | L48021 |
| Truncated Importance Sampling (TIS) | acronym-defined | unknown | no | L49398 |
| Masked Importance Sampling (MIS) | acronym-defined | unknown | no | L49398 |
| Prompt Engineering and Direct Preference Optimization (DPO) | acronym-defined | fossil | no | L50375 |
| No-Tool-Available Task (NTA) | acronym-defined | unknown | no | L50408 |
| Distractor-Tool Task (DT) | acronym-defined | unknown | no | L50411 |
| Centered Kernel Alignment (CKA) | acronym-defined | unknown | no | L50508 |
| Knowledge Engineering Group (KEG) | acronym-defined | unknown | no | L52276 |
| Inception Distance (FID) | acronym-defined | unknown | no | L53203 |
| The Denoising Thermodynamic Computer Architecture (DTCA) | acronym-defined | current | no | L53810 |
| Adaptive Correlation Penalty (ACP) | acronym-defined | unknown | no | L54488 |
| IEEE International Electron Devices Meeting (IEDM) | acronym-defined | unknown | no | L54718 |
| Speech and Signal Processing (ICASSP) | acronym-defined | unknown | no | L54744 |
| Rectified Flow (RF) | acronym-defined | unknown | no | L60956 |
| Routing Contrastive Loss (RCL) | acronym-defined | unknown | no | L61465 |
| Inception Score (IS) | acronym-defined | unknown | no | L61599 |
| Last Exam (HLE) | acronym-defined | unknown | no | L62514 |
| Supervised Fine-Tuning (SFT) | acronym-defined | unknown | yes | L62526 |
| General AI Assistants (GAIA) | acronym-defined | unknown | no | L62919 |
| Visual Question Answering (VQA) | acronym-defined | unknown | no | L63309 |
| Two One-Sided Tests (TOST) | acronym-defined | unknown | no | L65131 |
| Multi-Noise Levels of Denoising Score Matching (NCSN) | acronym-defined | current | no | L67299 |
| Elucidating Diffusion Model (EDM) | acronym-defined | current | no | L67379 |
| Introduction to Deep Generative Modeling (DGM) | acronym-defined | unknown | no | L67490 |
| Variational Autoencoder (VAE) | acronym-defined | unknown | yes | L67517 |
| Probabilistic Models (DPM) | acronym-defined | unknown | no | L67518 |
| Energy-Based Model (EBM) | acronym-defined | unknown | yes | L67519 |
| Normalizing Flow (NF) | acronym-defined | unknown | no | L67521 |
| Flow Matching (FM) | acronym-defined | current | no | L67522 |
| Differential Equation (SDE) | acronym-defined | unknown | yes | L67539 |
| Ordinary Differential Equation (ODE) | acronym-defined | unknown | no | L67540 |
| Forward KL and Maximum Likelihood Estimation (MLE) | acronym-defined | unknown | no | L67846 |
| Generative Adversarial Network (GAN) | acronym-defined | unknown | no | L68000 |
| Evidence Lower Bound (ELBO) | acronym-defined | unknown | no | L68114 |
| Denoising Diffusion Probabilistic Models (DDPM) | acronym-defined | current | no | L68395 |
| Denoising Score Matching (DSM) | acronym-defined | current | no | L70120 |
| Risk Estimator (SURE) | acronym-defined | unknown | no | L70436 |
| Probability Flow ODE (PF-ODE) | acronym-defined | unknown | no | L71436 |
| SDE and Variance Preserving (VP) | acronym-defined | unknown | no | L72503 |
| Optimal Transport (OT) | acronym-defined | unknown | yes | L77593 |
| Entropy-Regularized Optimal Transport (EOT) | acronym-defined | unknown | no | L77794 |
| Iterative Proportional Fitting (IPF) | acronym-defined | unknown | no | L78765 |
| Classifier Guidance (CG) | acronym-defined | unknown | no | L79372 |
| Classifier-Free Guidance (CFG) | acronym-defined | unknown | no | L79382 |
| Iterative Latent Variable Refinement (ILVR) | acronym-defined | unknown | no | L80095 |
| Diffusion Posterior Sampling (DPS) | acronym-defined | current | no | L80105 |
| Denoising Diffusion Implicit Model (DDIM) | acronym-defined | current | no | L81368 |
| Diffusion Exponential Integrator Sampler (DEIS) | acronym-defined | current | no | L81379 |
| Exponential Integrator (EI) | acronym-defined | unknown | no | L82984 |
| Progressive Distillation (PD) | acronym-defined | current | no | L86099 |
| Distributional Matching Distillation (DMD) | acronym-defined | current | no | L86263 |
| Variational Score Distillation (VSD) | acronym-defined | current | no | L86264 |
| Trajectory Model (CTM) | acronym-defined | unknown | yes | L87204 |
| Mean Flow (MF) | acronym-defined | unknown | no | L87204 |
| Consistency Training (CT) | acronym-defined | unknown | no | L87804 |
| Communication Restriction (CR) | acronym-defined | unknown | no | L95236 |
| Psychological Conditioning (PC) | acronym-defined | unknown | no | L95236 |
| Access Control (AC) | acronym-defined | unknown | yes | L95236 |
| Behavioral Monitoring (BM) | acronym-defined | unknown | no | L95236 |
| Institute for AI Industry Research (AIR) | acronym-defined | unknown | no | L95647 |
| AI Mathematician (AIM) | acronym-defined | unknown | no | L95651 |
| American Invitational Mathematics Examination (AIME) | acronym-defined | unknown | no | L95655 |
| Pessimistic Rational Verification (PRV) | acronym-defined | current | no | L96621 |
| Society for Industrial and Applied Mathematics (SIAM) | acronym-defined | unknown | no | L100853 |
| Arcade Learning Environment (ALE) | acronym-defined | unknown | no | L126044 |

## Merge guidance for v3 parent
- Add Table A papers as historical-strata source rows, not canon. Table B/C/D rows are candidate moving parts only where class=current or JD adopts; fossil rows stay flagged. Semantic clustering still needed (e.g. `Majority Voting` heading vs lexicon vs acronym variants are one mechanism).
