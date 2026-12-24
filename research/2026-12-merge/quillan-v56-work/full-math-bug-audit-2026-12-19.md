<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: fixed swarm rank (rank tunable); 9B/900k swarm (9.52B canonical); over-cap geometry (Mini 0.6B/Flagship 1.47B caps).

# Full Math + Bug Audit — 2026-12-19 (PREDATOR lens)

JD: "double check everything because im getting tired of people nitpickking our math being wrong and stuff and calling out bugs and issues."
Prove-it standard. Three parallel lanes: numbers recompute from checkpoint header/config, public surfaces fresh-fetch, code audit build copy. Merge-math audit spot-checked.
No doc push from this audit: browser lane is live-editing MODEL_CARD/About and VM-sync commit a768ba8 just landed — pushing doc fixes concurrently would conflict. Exact fixes listed below for the lane/JD tap. Code fixes: none applied, listed only.

## Verdict in one line
Mini parameter accounting is exact to the element; dense-pull and tied embeddings are real. The nitpicks have ammunition in: KV math on wrong geometry, swarm counts with no parameter reality, Big Boy arithmetic cells, 2M context spec, Dragon PPL, council multiplied by zero by default, ternary-everywhere claim vs BF16 backbone, tokenizer ids past embedding.

## Verified exact (defend these)
- Mini 599,064,677: header Σ elements exact, 7,481 tensors, file-size equation exact. BF16 241,238,117 + ternary-constrained 357,826,560 exact (4 backbone matrices/layer ×24). Live unique 596,237,755 reconciled (dead pocket_dfa 802,816 + 21 unexpected keys 2,045,706 − missing recurrence gates 22,416 − buffers 816).
- Geometry 24L/896/4864/vocab200005/34 experts/rank4 confirmed config+header. Expert LoRA trainable 5,849,088 exact.
- CE→PPL: exp(5.5117)=247.57, exp(3.66983)=39.245, exp(5.5782)=264.59, ln(200005)=12.2061, ln(7)=1.94591, gap 3.5658 nats. All correct.
- Alpha composition (1−α)² etc at α=0.02 → 96.04/1.96/1.96/0.04 exact. Merge audit conclusions spot-checked: α=0.02 hardcoded, gates skipped, BitNet scale multiply-vs-divide unresolved — stand.
- Dense-pull executed: router_mode dense_pull, all 34 experts pull-weighted, other modes raise; Gumbel router None, top-k entries declared-not-fired. lm_head tied to wte genuinely.
- GitHub About + HF honest-status core numbers correct; no download counts claimed in prose; 815M labeled historical; no AGI claim top-of-page.
- Tests run: system-prompt-lock 5/5, handwritten gate 7/7, expert parity 7/7.

## CRITICAL / S1 — fix first
1. **Big Boy table 73 cells 92.3–100.0 published, admitted presentation arithmetic** (README L1007–1137; MMLU-Redux 100.0, SWE-bench 96.4...). Only ~10 cells pending re-test. Fix: pend/delete every Track-A numeric cell until re-run. ARC-AGI-3 "in the 99s" L1038/L1189 unverified — remove or cite artifact.
2. **Council dead by default**: shipped moe_gate all 21,528 elements exactly 0; forward tanh(gate)·moe_out both modes (quillan_v5_4_oni.py:4370) → council contributes 0, zero expert gradient. Hand-written gate flag defaults OFF (:981, runner:175). Fix: default gate ON / fail-loud zero-gate check in runner.
3. **Expert train/eval mismatch default**: parity False (:985); train swarm(x+delta)+noise (:2109), eval delta only (:2232). No setting where swarm both trains and runs at inference. Fix: parity ON default; swarm-at-inference needs deterministic eval path + A/B.
4. **Ternary-everywhere false**: backbone c_attn/c_proj/c_fc plain nn.Linear unless use_packed_ternary (default False :1027, False in ckpt); all 7,481 tensors BF16 on disk, no packed storage. Ternary-in-forward: prism BitLinears + recurrence gate only. Packed path inference-only (buffers). Fix: migrate backbone BitLinear+STE with A/B, or correct claims to "prism+gate ternary, backbone BF16; 357.8M ternary-constrained values stored BF16."
5. **KV math wrong geometry**: Mini is GQA 14Q/2KV (config+header c_attn [1152,896]), not MHA/4:1. Actual 12 KiB/token → 48MiB@4k, 1.5GiB@128k, 24GiB@2M (claimed 84KiB/168GiB, 7× over). Flagship 32Q/8KV/16L actual 32 KiB/token → 64GiB@2M (claimed 72KiB/144GiB matches neither MHA nor GQA, 2.25× over). Fix publish corrected.
6. **Swarm 9.52B fictional parameters**: arithmetic exact, reality per-expert 516,216 adapter params total (172,032 trainable) vs 272M claimed = 527×/1,581× gap. Public text states executed fact ("distributed across 9,520,000,000", "functionally implemented"), per-member arithmetic wrong (34×272M=9.248B≠9.52B; stale 9B variants). Code honestly declares virtual (quillan_eggroll.py); real ES pop 30 full-rank, not low-rank EGGROLL. Fix: "design/virtual budget; sampled population 30" everywhere incl HF.
7. **Context spec**: MODEL_CARD both models 2,097,152 tokens current spec; README 1M+/infinite/3M/32k claims; HF cards omit cap. Reality: config declares 2M, no RoPE scaling in ckpt, runner hard cap 4096, trained/eval 1024. Fix: cap4096 + 128k finish def + 2M aspiration in canonical block + HF.
8. **1.47B current in MODEL_CARD** L35/49/143/187/284 (browser lane fixing; verify landed; archived-legacy 1.47B L234 is correct historical Qwen — don't blanket replace). README L1209 historical mislabel (v5.4 was 1.2B).
9. **Dragon PPL 4.4029 + 73%/59% MMLU + tok/s + 100% MCP** published, quick-run unlabeled (README L301/333/552–584). Canonical Dragon native unverified. Fix strip/gate every location.
10. **900-probe leaderboard** HLE 21/28/16%, ARC, MCP 97–100%, totals+Wilson CIs, no provenance; summary 46–70% contradicts table 9–100%; Flagship PPL 8.0766 vs 8.0891 internal inconsistency. Fix artifact-link or mark unverified whole.
11. **Tokenizer ids past embedding**: embed 200,005 rows; tokenizer max 200,018, added tokens to 200,028 → out-of-embedding ids. Specials mismatch config pad=eos=200000/bos=200001 vs tokenizer endoftext ids, bos/eos/pad all 199999. Fix one canonical special table; cap ids or grow embed.
12. **Flagship 1,574,105,845 unverifiable on VM**: no flagship header/config on VM; figure cited from PC header. Formula core+wte=1,382,688,768, residual 191,417,077 plausible unproven. oni_v2_config "~1.36B / flagship_1.4b" contradicts. Fix bring header/tensor table to VM before "verified" claim; label/retire 1.36–1.4B.
13. **Capability framing**: MODEL_CARD multimodal tags, "subjectively-aware self-hosting", 85% MMLU/100% Code Exec present tense; README omni-modal, $300M/$500M cores, ~3.00B total, 140-paper super-merge. Fix align honest-status, label design/historical.
14. **Donor-fusion contradiction**: canonical package four-donor zero-gradient fusion vs "fusion falsified"/"rebuild pending"/gradient training active coexisting; built-from-scratch vs merge metadata. Fix one construction story per checkpoint dated.

## HIGH/MEDIUM
15. moe_routed_scaling_factor 0.05 dataclass/ckpt vs 0.005 owner_config, never read in build forward; shipped code applied eval-only 0.05·moe_out, build eval = tanh(0)=0. Eval semantics changed. Fix one canonical value wired once or delete field.
16. HF Flagship card body describes Mini architecture/training. Fix own table.
17. Unverified presented measured: lm-eval 0.128/0.148, GRT −0.021 CE, Gate A 16/16; HF "every number measured" false. Cite artifact+date or label.
18. Date staleness: Dec17 heading/Dec19 content, Dec16 training-running claims stale; MODEL_CARD "no v5.5 numbers claimed" under CE/PPL block.
19. Tok/s historical cells + kernel ablation rank-8; HF "fast inference" unmeasured.
20. Rank-8 saturation paths inside canonical blocks quotable as current.
21. Token-skipping contradiction: diffusion skips easy tokens/early-exit vs no-token-skipping claim. Scope claim to council.
22. Stale quoted About, v5.4 quickstart present tense, three deployed models incl Dragon, 90–200MB vs GGUF 379–1008MB, HF-hosting stale false.
23. MODEL_CARD corpus 59.4M, archival loss 0.0789 (PPL~1.08 quotable), code sample 12L/50257 vocab under Flagship heading, both rows same HF link.
24. Deep README present-tense 0.7B/1B sizes, 4.57B/3.62B diagrams, 500M core, 50k vocab, council C0=ASTRA off-by-one, "34 (1+34)" arithmetic.
25. Testimonials/Peer Validated harness-era anecdotes incl AGI-adjacent quote, 9%→42.25% ARC.
26. License Apache-2.0 claimed vs GitHub NOASSERTION; HF conversational tag vs not-chat-model.
27. C0 omission "34-expert council" first mentions.
28. CCRL off default, costs detached contradicting comment; E_ICE ethics aux live with untrained random head gameable.
29. Tristack state never threaded (per-token gated MLP, resets every forward), zero-init gates, grt gate 2.98 not identity; recurrence keys absent ckpt; prism_rank default 0 vs canonical 16.
30. System prompt lock sound core, empty by default, bypassable generate/forward, strips only bos+pad. API hygiene not security boundary.
31. Gate0 42.8842 is 30.68 nats worse than uniform — never "near-uniform". Flagship 7.1701 PPL 1299.97.
32. Canonical counts dead tensors — headline live 596,237,755 or footnote. Recurrence gates reset-init not trained.
33. Third-party mirrors carry download counts/stale fleet (savrn, inferix, chrome-extension repo) — outside surfaces, same claims.

## Fix order
S1 table pend/delete → context spec → MODEL_CARD 1.47B verify → Dragon/leaderboard gate → swarm qualifier+KV corrected numbers → council gate/parity defaults (code, JD tap) → ternary claim correction → tokenizer specials → flagship header to VM → S2 staleness sweep.
