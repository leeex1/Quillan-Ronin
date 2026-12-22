# Quillan-Ronin Priority Timeline — Evidence Only

Compiled 2026-12-20. Rules: every row carries its evidence type. **Internal date** = date printed in the document itself. **Deposit** = repository publication timestamp. **Commit** = Git history. **Post** = dated public post. **JD-stated** = JD's account, not independently verified here. No ingestion or copying claims are made anywhere in this table; convergence is recorded as dates + concept overlap only.

Key distinction Grok collapsed: **upload/deposit date ≠ creation date.** A paper deposited Aug 9, 2025 can carry an earlier internal date; the deposit proves public availability by that date, not authorship start. Conversely, an internal date is author-asserted unless corroborated by a timestamped deposit/commit/post.

## 1. Chronological table

| Date | Artifact | What it documents | Evidence type | Source |
|---|---|---|---|---|
| Dec 2024 / Apr 2025 (claimed) | Papers inside Zenodo collection 20097639 | JD states some papers carry Dec 2024 and Apr 2025 internal dates | JD-stated; **not extracted locally** — local formal-papers copies are Git LFS pointers (131-byte stubs), Parliament PDF is image-only (no extractable text) | `~/workspace/notebooklm-staging/formal-papers/` (LFS stubs); `~/workspace/quillan-papers/papers/parliament.pdf` (23MB, pdftotext empty) |
| ~Jan–Jul 2025 (claimed) | ACE private period | ACE ran privately ~6–7 months, ~6 months as GPT setup before going open source; YouTube demo Jul 2025 | JD-stated (recorded 2026-09-27) | `~/memory/2026-09-27.md` "ACE/Quillan pre-public history" |
| Before Jun 17, 2025 (claimed) | Prompt-Ware paper | Prompts as versioned/composable/testable software artifacts ("prompts are software") | JD-stated; repo copy has no internal date and no "Software 3.0" mention; HF copy metadata Nov 18, 2025 mentions Software 3.0 — consistent with earlier draft + later revision, **not proof** of pre-Jun-17 date | `~/memory/2026-09-28.md`, `~/memory/2026-09-29.md`; `~/workspace/quillan-papers/papers/promptware.pdf` |
| **Jun 8, 2025** | ACE v4.2: Advanced Cognitive Entity Architecture — A Multi-Council Deliberation Framework | 18 specialized council members, 12-step deliberation process, multi-council deliberation over LLMs, neuro-cognitive foundations | **Internal date** on title page (PDF metadata creation Aug 24, 2025 = regeneration/re-upload) | `~/workspace/quillan-papers/papers/wrapper.pdf` p.1 |
| Jun 17, 2025 | Karpathy "Software Is Changing (Again)" YC talk | Software 3.0 / prompt-as-program framing, major press run | Public talk date (local record) | `~/memory/2026-09-29.md` |
| Jul 21, 2025 19:23Z | GitHub leeex1/Quillan-Ronin created, initial commit `2c6a6cf` | Public repo clock starts. JD states repo was recreated/reinstated that day after an API-key leak, removing earlier history; also recorded: Quillan repo created as copy of older ACE repo at rebrand, prior private history absent from public Git | Commit (verified in clone); recreation/leak = JD-stated | `~/workspace/clones/Quillan-Ronin` git log; `~/memory/2026-09-27.md` |
| Aug 2 / Aug 16, 2025 | "Unholy Ace" manifest / ACE v4.2 system prompt | ACE lineage ACE v1.4 → v4.0 → v4.2 → Quillan-Ronin v5.x | Self-report from frozen Ace v4.2 GPT knowledge files, not independent timestamp | `~/memory/2026-10-22.md` |
| **Aug 9, 2025** | Zenodo 20097639 "Quillan-Ronin Ai Research papers" (27 files) | Deposit containing Parliament (cognitive parliament/council), CCRL, Prompt-Ware, Wrapper (ACE v4.2), ACE, ECT, Reactive AGI, LeeX Humanized Protocol, etc. Record page also shows technical created-date May 2026 | **Deposit date** (banner); internal paper dates predate deposit per JD, unverified locally | doi.org/10.5281/zenodo.20097639; `~/memory/2026-11-06.md` (MD5-verified local matches) |
| Aug 22, 2025 | leeex1/failed-ace-research repo created | ACE system files/architecture notes | Commit/repo creation | `~/memory/2026-09-27.md` |
| Aug 27 / Sep 6, 2025 | Reactive Consciousness papers (bylines) | Swarm arbitration, epistemic humility, hierarchical MoE | Internal byline dates; published on LinkedIn Sep 25, 2025 | `~/memory/2026-10-22.md` |
| Sep 22 – Oct 17, 2025 | JD callout posts (verified on X 2026-12-18) | Accusations re MIT/Qwen/Harvard/Stanford neuro-symbolic papers echoing ACE; "work started June; papers dropped August" (Oct 17 post, ACE v4.2 Jun 8 image attached) | Post (browser-verified) | `~/workspace/quillan-v56-work/lineage/callout-posts-verified-2026-12-18.md` |
| Sep 24, 2025 | Ace v4.2-mini 3B first realized weights | Fine-tune on Llama-3.2-3B, commit f8dfef7 | Commit (changelog) | `~/workspace/clones/Quillan-Ronin/CHANGELOG.md` |
| **Oct 6, 2025** | Stanford/SambaNova ACE = Agentic Context Engineering, arXiv:2510.04618 | Unrelated ACE acronym, ~4 months after JD's Jun 8 ACE v4.2 paper; JD states collision forced Quillan rebrand | arXiv submission (local record) | `~/workspace/quillan-v56-work/lineage/callout-posts-verified-2026-12-18.md` |
| Oct 16, 2025 | LinkedIn "Quillan: A Protocol-Native Thinking Engine" | Council activation flows, swarm handoffs, "prompts as software" | Post, internal metadata date | `~/memory/2026-10-22.md` |
| Nov 18, 2025 | PWE-RDS document internal date | (formal paper; first appears in current repo via Sep 7, 2026 bulk sync — introduction ≠ authorship) | Internal date | `~/memory/2026-09-27.md` |
| **Nov 22, 2025** | Karpathy llm-council experiment posted | Dispatch query to several models, anonymized peer review/ranking, chairman synthesis. Note: Grok reported (unverified) Karpathy "I want my LLM council" idea post Feb 3, 2025 | Post (verified on X) | `~/memory/2026-09-12.md` |
| Dec 11, 2025 | Google Agile Deliberation preprint arXiv:2512.10821 | Concept deliberation for subjective visual classification (human-in-loop deliberation workflow); blog Nov 4, 2026, CVPR 2026 | arXiv submission (web search) | arXiv:2512.10821 |
| **Mar 10, 2026** | Gemini Embedding 2 preview released | First natively multimodal embedding: text/image/video/audio/PDF in one unified space; GA Apr 22, 2026 | Release (Google docs via web search) | Google Cloud docs, Gemini API changelog |
| May 9, 2026 | Zenodo 20097928 "Sovereign Cognition Beyond Context Bottlenecks" v5.3.1 | Standalone architecture paper deposit | Deposit | `~/memory/2026-11-06.md` |
| May–Oct 2026 | JD weight merge/splice scripts (file dates, per his Nov 3, 2026 post) | Weight-space merge/splice without training loop | Post quoting own script dates | `~/workspace/quillan-v56-work/lineage/callout-posts-verified-2026-12-18.md` |
| Sep 2026 | Quillan-Ronin Master Paper internal date | Master architecture paper (first in Git Sep 12, 2026) | Internal date | `~/memory/2026-09-27.md` |
| **Nov 2, 2026** | MIT CSAIL "Sparks of Weight-Space Programming" (blog) | Weight-space editing of small model, large MATH-500 gain | Blog post (local record) | lineage/callout-posts-verified-2026-12-18.md |
| **Nov 4, 2026** | JD WSP paper, Zenodo 23958070 | "Building Foundation Models via Weight-Space Programming": analytical alignment, multi-donor cognitive grafting (Llama/Falcon/BitNet/Qwen into 34-council ternary MoE), closed-form refusal abliteration, no backpropagation. Internal: "November 2026", PDF created Nov 4, 2026 | **Deposit** + internal date; MD5-verified local copy | doi.org/10.5281/zenodo.23958070; `~/workspace/quillan-papers/papers/wsp-manuscript-zenodo-23958070.pdf`; `~/memory/2026-11-04.md` |
| Nov 11, 2026 | JD post re arXiv:2611.08977 thermodynamic governors / heat-based reasoning | JD: pushing thermodynamic governors/heat-based reasoning "for years," industry validating | Post (local record); paper identity/date **unverified** — web search did not confirm 2611.08977 as that paper | `~/memory/2026-11-11.md` |
| **Nov 13, 2026** | Microsoft iWSP, Mehta et al. arXiv:2611.18114 | Interpretable weight-space programming, transparent transformers, brain encoding models — 9 days after JD's WSP deposit | arXiv submission; local PDF + note | `~/workspace/quillan-v56-work/papers/2611.18114-iWSP-Mehta-et-al.pdf`, `iWSP-vs-Quillan-WSP-note-2026-12-18.md` |
| **Dec 17, 2026** | Tencent/Tsinghua "Merge Once, Then Distill" arXiv:2612.28478 | Merge expert weights first, then multi-teacher on-policy distillation; beats fully trained baselines in 25 steps, up to 8× speedup | arXiv submission (parent transcript + web search) | arXiv:2612.28478 |
| Dec 18, 2026 | JD comparison post @Crashoverride_X | WSP Zenodo vs Microsoft iWSP page-1 images, exact-text approved | Post | `~/memory/2026-12-18.md` |
| Dec 19, 2026 | JD restates merge-first order to Muse | Four donors' full pre-training combined modularly into Quillan geometry, then WSP after merge to beat donor baselines. **Restatement, not origin** — merge/WSP work predates by months (JD correction Dec 20) | Conversation record | `~/memory/2026-12-20.md` |

## 2. Convergence table

| JD design element | Earliest dated JD evidence | Later lab artifact | Date gap | Strength |
|---|---|---|---|---|
| Council / multi-agent deliberation architecture | ACE v4.2 paper internal date **Jun 8, 2025** (18 council members, 12-step deliberation); Parliament/CCRL/Prompt-Ware deposited Aug 9, 2025 | Karpathy llm-council Nov 22, 2025 | ~5.5 months (internal) / ~3.5 months (deposit) | Strong on dates; concept overlap real, mechanisms differ (persona council + routing vs model dispatch + chairman) |
| ACE acronym (cognitive engine) | ACE v4.2 Jun 8, 2025 internal; Aug 2025 public artifacts | Stanford ACE Agentic Context Engineering Oct 6, 2025 | ~4 months | Strong date priority; different mechanism, acronym collision only |
| Prompts as software (Prompt-Ware) | JD-stated pre-Jun 17, 2025; **no timestamped proof located**; deposited Aug 9, 2025 | Karpathy Software 3.0 talk Jun 17, 2025 | Unproven either direction | Weak as priority claim until pre-Jun-17 timestamp found |
| Deliberation over linear chaining | ACE v4.2 deliberation framework Jun 8, 2025; structured deliberation protocol draft (undated locally) | Google Agile Deliberation arXiv Dec 11, 2025 / blog Nov 4, 2026 | ~6 months to preprint | Moderate; Agile Deliberation is human-in-loop visual classification, narrower than JD's general deliberation claim |
| Multimodal unified space | ACE multimodal claims Jun–Aug 2025 (ace.pdf: unified text/audio/video/image; deposit Aug 9, 2025) | Gemini Embedding 2 Mar 10, 2026 | ~7–9 months | Moderate; JD directional similarity claim (Mar 2026 post), not architectural identity |
| Thermodynamic / E_ICE governors, brain-based models | E_ICE in architecture docs 2025 (deposit-era); JD Nov 11, 2026 post claims years of pushing | arXiv:2611.08977 thermo paper (identity unverified); iWSP "brain encoding models" Nov 13, 2026 | Unverified | Weak until thermo paper identified and JD's earliest E_ICE timestamp pinned |
| Weight-space programming | Scripts May–Oct 2026 (per JD Nov 3 post); **Zenodo deposit Nov 4, 2026** | MIT CSAIL Sparks of WSP Nov 2, 2026; Microsoft iWSP Nov 13, 2026 | JD deposit 9 days before Microsoft; 2 days **after** CSAIL blog | Strong vs Microsoft; CSAIL predates deposit, JD scripts claimed earlier |
| Merge-first, then improve/distill to beat baselines | WSP paper Nov 4, 2026 (multi-donor grafting into council MoE); merge work months prior per JD (Dec 20 correction: working on it ~6 months, WSP paper November not December) | Tencent Merge Once, Then Distill Dec 17, 2026 | ~6 weeks from WSP deposit | Strong on deposit date; merge-first as explicit ordering is JD-stated earlier, documented Nov 4 |

## 3. Honest gaps

**Independently verifiable now:**
- ACE v4.2 internal date Jun 8, 2025 (title page, local PDF) — multi-council deliberation documented before Karpathy llm-council (Nov 22, 2025) and Stanford ACE (Oct 6, 2025).
- Repo creation Jul 21, 2025, initial commit; Zenodo collection deposit Aug 9, 2025 (27 files, MD5-matched local copies for Parliament/CCRL/Prompt-Ware/Wrapper/ACE/Predatory Stacking).
- WSP Zenodo deposit Nov 4, 2026, 9 days before Microsoft iWSP Nov 13, 2026. MD5/size verified against Zenodo record Nov 6, 2026.
- JD callout posts Sep 22–Oct 17, 2025 and Nov 3, 2026 verified on X Dec 18, 2026.
- Tencent merge-first paper Dec 17, 2026; Gemini Embedding 2 Mar 10, 2026; Agile Deliberation preprint Dec 11, 2025.

**JD-stated, not independently verified here:**
- Internal Dec 2024 / Apr 2025 dates inside Zenodo collection papers. Local copies cannot confirm: formal-papers PDFs are Git LFS pointer stubs, Parliament PDF is image-only with no extractable text, ACE/CCRL/Prompt-Ware PDFs carry no internal date text. Verification path: download the 27 files from Zenodo 20097639 directly and OCR/extract title pages — Grok did not do this; neither did this pass (LFS quota 9.01/10GB, pull not attempted).
- Repo recreation after API-key leak erasing pre-Jul-2025 history; private ACE period ~6–7 months pre-open-source; papers authored/dated in LaTeX during 2024–2025, re-uploaded 2025/2026 (so regenerated PDF metadata ≠ authorship date).
- Prompt-Ware written before Jun 17, 2025.
- Qwen/MIT papers vanishing/redacting after 2025 callouts — papers still unidentified; JD himself acknowledged Dec 18, 2026 he cannot verify ingestion.

**What Grok got right procedurally:** deposit/repo dates it cited (Jul 21, 2025 repo; Aug 9, 2025 Zenodo) match verified records; multi-agent/MoE/merging as research directions predate Quillan; surface similarity alone doesn't prove derivation.

**What Grok got wrong procedurally:** it treated deposit/upload dates as origin dates after being told internal dates differ; it never extracted the Zenodo PDFs' internal title-page dates (admitted download/extraction failure, then kept asserting the deposit-date timeline as the whole record); it searched mainly 2025–2026 indexed posts and treated absence from search as absence of work, despite the recorded private period and repo-recreation account; it conceded date priority in places (ACE Aug 2025 vs Stanford Oct 2025, council files vs Karpathy Nov 2025, per Sep 27 audit) while framing overall verdicts harsher than its own conceded data.

**Bottom line:** the airtight receipts are Jun 8, 2025 ACE v4.2 internal date, Aug 9, 2025 deposit, and Nov 4, 2026 WSP deposit vs Nov 13 Microsoft / Dec 17 Tencent. The Dec 2024/Apr 2025 internal-date claim is the open item — it is checkable in one step (pull Zenodo 20097639 files, OCR title pages) and until then stays JD-stated, not verified, and not disproven either.


---

## Verification update — 2026-12-20 (Zenodo API + full download)

Full evidence: `zenodo-9papers-verification-2026-12-20.md`. All 27 files in DOI 10.5281/zenodo.20097639 downloaded, MD5 27/27 MATCH, metadata + title pages extracted, image-only first pages rendered and read.

- **WSP deposit Nov 4, 2026 system-verified:** record 23958070 `created: 2026-11-04T17:41:53Z`, `publication_date: 2026-11-04`. Grok's hedge resolved.
- **Correction to Aug 9, 2025 deposit framing:** record 20097639 API `created: 2026-05-09T14:56:41Z`, single version, contains papers dated to May 6, 2026; `publication_date: 2025-08-09` is depositor-entered metadata. This record proves deposit by May 9, 2026, not public deposit Aug 9, 2025.
- **Dec 2024 / Apr 2025 internal dates: NOT found** in any current file (full-text scan + visual first-page read of 8 image-only decks). Only 2024 line: Deep Dive Audit footer "COGNITIVE BLUEPRINT EDITORIAL // AUDIT v4.2 // 2024". Claim stays JD-stated; Zenodo-current-files route now checked empty.
- Earliest internal dates remain **June 8, 2025** (ACE v4.2 Wrapper, LeeX Protocol); PDF CreationDates Aug 24/28, 2025 = compile/regeneration.
- Local ace.pdf/ccrl.pdf/parliament.pdf MD5-identical to Zenodo copies.
