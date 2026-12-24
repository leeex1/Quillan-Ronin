<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: 9B/900k swarm (9.52B canonical); over-cap geometry (Mini 0.6B/Flagship 1.47B caps).

# README Audit — leeex1/Quillan-Ronin — 2026-12-21
Read-only prep. No repo edit/push/merge/publish.

## Current README measured
- Source: GitHub connector get_file_contents README.md, SHA 80f6bd5659df94ba8ae6adfe79c629b5c516f45e, main e31fae1d context.
- Size: 435,973 chars, 6,971 lines, ~47,722 words. Peer model cards are typically 150-400 lines.
- Top canonical block Dec19 present and strong: Mini 599,064,677, Flagship 1,574,105,845, dense-pull 34, swarm design vs executed, context cap 4096, moe_gate 0, benchmark warnings, license mismatch.
- Missing Dec20-21 canon (0 hits): 665,048,805 union Mini, 273,648 union vocab, 0.0761 ternary shock. 53.8% present once but stale framing (backbone BF16).
- Qwen 18 hits (legacy archived labeled in places, still ammo), AGI 85 hits / 67 lines, top-k 17 hits historical.

## Canonical truth table to put at top (exact)
| Item | Exact |
|---|---|
| Mini native | 599,064,677 params, vocab 200,005, hidden 896, 24L, FFN 4864, cap 0.7B absolute |
| Mini union | 665,048,805 params, vocab 273,648, inside 0.7B cap, not adopted/finished |
| Flagship header | 1,574,105,845 params; JD cap 1.47B; +104,105,845 over cap UNRESOLVED, label both, never pick one silently |
| Ternary | Stage-1 backbone 357,826,560 params = 53.8% whole model, per-row gamma1.35+INT8 shock 0.0761 nat; NOT whole-model ternary, embed/head exempt |
| Capability | CE ~5.84, OOD-50 0%, looping 9/9, not converged, research checkpoint not chat model |
| Council | C0 + C1-C34, dense-pull all 34 every token, no sparse top-k |
| Donors | Phi-4 reasoning, Llama, Falcon, BitNet. Qwen OUT (legacy only) |
| Claims banned | No AGI claim (AGI-adjacent behavior/autonomy only), no HF download numbers |

## Peer comparison (structure only, no benchmark borrowing)
Sources:
- BitNet b1.58 2B4T: https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/raw/main/README.md — variants table, model details, How to Use transformers + bitnet.cpp warning, Evaluation table vs peers, MIT license, research-use limitation.
- SmolLM2: https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/raw/main/README.md — TOC, Model Summary, How to use pip+code+memory footprint, Evaluation base/instruct lighteval zero-shot stated, Limitations, Training, License Apache-2.0, Citation BibTeX.
- Phi-4-mini-reasoning: https://huggingface.co/unsloth/Phi-4-mini-reasoning/blob/main/README.md — Model Summary, Intended Uses / out-of-scope, Release Notes, Model Quality table, factual-knowledge limitation explicit.
- Falcon3-1B-Base: https://huggingface.co/tiiuae/Falcon3-1B-Base/blob/main/README.md — family intro, raw-pretrained warning, Model Details bullet spec, Getting started code, Benchmarks lm-eval raw scores method stated, license_link frontmatter.
- Qwen3-0.6B: https://huggingface.co/ITLL/Qwen3-0.6B — Highlights, Model Overview spec table (params/non-embedding/layers/GQA/context), Quickstart transformers+vLLM/SGLang, sampling best practices, thinking mode.
- RWKV-7: https://huggingface.co/RWKV/RWKV7-G1j-2.9B-20260831/blob/main/README.md — introduction, overview provenance table with source SHA-256, Transformers quickstart pinned versions, chat quickstart, license/provenance, citation.

Common peer skeleton: 1-line what, spec table, weights/variants, install, quickstart code that runs, eval table with method, limitations/intended use, training/data summary, license, citation. All above fold, history in paper/blog links not README body.

## Gap list (ours vs peers)
1. LENGTH: 6,971 lines vs peer ~200. History, code dumps, autobiography, songs, success stories in README. Move to docs/history/, link. README target 250-400 lines. JD rule: move, not delete; no shortening architecture/prompt without approval+measurement — relocation with link preserves.
2. STALE CANON: union 665M/273,648, ternary shock, CE/OOD/looping Dec21 absent. Top block Dec19.
3. FLAGSHIP CAP: 1.47B JD cap vs 1.574B header not labeled unresolved at top (1 hit 1.47).
4. QUICKSTART UNVERIFIED: curl/CLI/Ollama/HF paths many, none labeled tested-on date/commit. Peers give one tested path + versions. Pick one, test, pin.
5. EVAL: historical 900-probe/Big Boy/76.5%/PPL4.40 tables remain, warnings present but tables still quotable ammo. Peers: one current table + method. Move historical to docs/benchmarks-history.md.
6. LIMITATIONS: present scattered; peers one section. Ours needs: not converged, looping, OOD 0, moe_gate, ternary partial, context 4096 cap, Dragon unverified.
7. LICENSE: Apache-2.0 frontmatter vs GitHub NOASSERTION mismatch already noted; fix root LICENSE detection.
8. CITATION: no BibTeX (0 hits). Peers all have. Add CITATION.cff + BibTeX (Zenodo WSP 23958070 Nov4 2026).
9. WEIGHTS TABLE: HF/Ollama links present, no file sizes/hashes/formats per checkpoint. RWKV provenance SHA table is model.
10. INSTALL: no requirements/versions/hardware table at top. Peers pin transformers/torch.
11. DONOR LICENSES: Phi MIT, Llama, Falcon-LLM 2.0, BitNet MIT obligations not listed. Add donor attribution table.
12. SECURITY: Dependabot 49 alerts not mentioned; add SECURITY.md link after patch.

## Proposed README outline
1. Title + 2-line what + status badge line (research, not converged)
2. Canonical numbers table (above)
3. Fleet table Mini/Flagship/Dragon spec+weights links+sizes+hashes
4. Quickstart (one tested path, versions, hardware)
5. Architecture in 20 lines (council dense-pull, prism, swarm design vs executed, ternary stage)
6. Donors + licenses attribution
7. Evaluation current only (CE/PPL/OOD/looping, method, date, commit)
8. Limitations / intended use / not AGI
9. Training status + roadmap Mini→Flagship→Dragon, WSP after merge, testing last
10. Repo map (docs/, papers, history links)
11. Citation BibTeX + Zenodo
12. License + SECURITY.md
13. Creator / links / donations

## Exact fixes (patch order)
- P0 numbers block replace Dec19 with Dec21 table above.
- P0 move historical benchmark tables + v5.4 record to docs/history/ with stub links (preserve verbatim).
- P0 limitations section.
- P1 quickstart test+pin, weights hash table, CITATION.cff, donor license table, LICENSE detection.
- P1 Dependabot patch separate (PR72/73 + 43 transitive) then SECURITY.md.
- No invented benchmarks; every number dated + commit/config hash.
