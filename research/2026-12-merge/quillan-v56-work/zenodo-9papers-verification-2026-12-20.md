# Zenodo 9-Papers Verification — 2026-12-20

Method: Zenodo public API records fetched 2026-12-20; all 27 files in record 20097639 downloaded; MD5 verified against record checksums (27/27 MATCH); pdfinfo metadata + pdftotext pages 1-2 and full-text date scan; image-only first pages rendered (pdftoppm) and read visually (no tesseract on VM). Raw extraction: `zenodo-verify/extract.txt`, record JSON in `zenodo-verify/`.

## Record-level facts (verbatim API fields)

### DOI 10.5281/zenodo.20097639 "Quillan-Ronin Ai Research papers"
- `created`: `2026-05-09T14:56:41.158880+00:00`
- `modified`: `2026-05-09T14:56:45.097119+00:00`
- `metadata.publication_date`: `2025-08-09`
- Files: 27 PDFs (25 unique; 2 exact duplicate pairs). Versions endpoint: exactly 1 version.
- **Critical grading:** the API `created` timestamp is May 9, 2026 — this record version was created then, containing papers dated up to May 6, 2026. `publication_date` 2025-08-09 is a depositor-entered metadata field, not a Zenodo system timestamp. So this record does NOT prove these 27 files were publicly deposited Aug 9, 2025; it proves they were deposited by May 9, 2026, with a claimed publication date of Aug 9, 2025. Any Aug-2025 priority claim needs the earlier deposit evidence (e.g. memory 2026-11-06 MD5 matches, other records), not this record alone.

### DOI 10.5281/zenodo.23958070 WSP — CONFIRMED Nov 4, 2026
- `created`: `2026-11-04T17:41:53.510677+00:00`
- `modified`: `2026-11-04T17:41:53.881707+00:00`
- `metadata.publication_date`: `2026-11-04`
- Title: "Building foundational models using Weight Space Programming"; files: PDF 1,009,007 bytes md5:360f81c393a2181b505b9dc055e053e4, MD 20,745 bytes md5:f7db06f32cf3d9fc8bd902156c796752.
- Here system `created` and `publication_date` agree: deposit Nov 4, 2026 is system-verified, 9 days before Microsoft iWSP Nov 13, 2026. Grok's hedge on this date is resolved against Grok.

## Per-paper evidence (all 27 files; duplicates noted)

Deposit date column = record publication_date 2025-08-09 (claimed) / system created 2026-05-09 for every row. MD5 = downloaded file vs record checksum.

| File | Internal date quote (p1) | PDF CreationDate | Producer | MD5 |
|---|---|---|---|---|
| Quillan_v4_2_new_LLM_Wrapper.pdf (ACE v4.2) | "June 8, 2025" | 2025-08-24 02:04 UTC | pdfTeX-1.40.26 | MATCH ff6fcad6 |
| Lee_X_Humanized_Protocol.pdf | "June 8, 2025" | 2025-08-28 04:09 UTC | pdfTeX-1.40.26 | MATCH fb40b010 |
| Reactive Conciousness.pdf | "August 27, 2025" | 2025-08-28 00:23 UTC | pdfTeX-1.40.26 | MATCH 50dd27c4 |
| Reactive_AGi_Paper.pdf | "September 6, 2025" | 2025-09-06 20:00 UTC | pdfTeX-1.40.26 | MATCH 866a4212 |
| Prompt_Ware_Report.pdf | none on p1 | 2025-11-18 23:32 UTC | Canva (author "Jd Ramos (Jd Double X Music)") | MATCH dd87d690 |
| A Comprehensive Analysis of Prompt-Ware...pdf | none on p1 ("February 2024" appears in body as a reference, not a paper date) | 2025-11-18 23:35 UTC | Canva | MATCH be862972 |
| Predatory_Stacking__Breaking_the_Hypergraph_Ramsey_Tower...pdf | "December 24, 2025" | 2025-12-25 00:01 UTC | pdfTeX-1.40.26 | MATCH bfcbf589 |
| Emergent_Consciousness_Theory...pdf | "January 13, 2026" | 2026-01-13 17:52 UTC | pdfTeX-1.40.26 | MATCH 373a23bf |
| Anatomy of an Assimilated Swarm...v5.3-Samurai (1).pdf | none on p1 | 2026-04-03 23:14 UTC | Chromium Skia/PDF m143 | MATCH b2b4dee8 |
| Beyond the Abstraction Fallacy...pdf | "April 2026" | 2026-04-18 05:09 UTC | pdfTeX-1.40.27 | MATCH 555cadb0 |
| Sovereign Cognition Beyond Context Bottlenecks.pdf | "April 28, 2026" | 2026-04-28 19:04 UTC | pdfTeX-1.40.27 | MATCH 0337cc74 |
| The 6.4 Million Token Anomaly.pdf (+ duplicate "(1)") | "May 6, 2026" | 2026-05-06 02:14 UTC | pdfTeX-1.40.27 | MATCH 49f6bf20 (both) |
| De-Synchronizing the Stepping-Up Lemma.pdf (+ duplicate "(1)") | "May 6, 2026" | 2026-05-06 06:20 UTC | pdfTeX-1.40.27 | MATCH efa75bcd (both) |
| A Deep Dive into the CCRL Framework (1).pdf | none anywhere in text | none in metadata | WeasyPrint 66.0 | MATCH 0ea1b551 |
| The Virality Paradox...Brainwave Data.pdf | none on p1 ("November 2023" in body reference) | none | WeasyPrint 67.0 | MATCH f2a9634d |
| Quillan-Ronin_ Advanced Cognitive Engine.pdf | none on p1-2 | none | (none; text extractable) | MATCH bded2dfa |
| Emergent_Ethics_and_Hybrid_AGI_Architecture.pdf | image-only; p1 "The Inevitable Paradox of Advanced AI", NotebookLM mark, no date | none | (none) | MATCH 3adceee6 |
| Quillan-Ronin The path to true AGI.pdf | image-only; p1 "The Cognitive Synthesis Blueprint", no date | none | (none) | MATCH 9ebb376e |
| Quillan_Mind_Architecture.pdf | image-only; p1 "Architecting a Mind: The Quillan Protocol", NotebookLM, no date | none | (none) | MATCH 74e9f889 |
| Quillan_A_Cognitive_Parliament.pdf | image-only; p1 "Quillan v4.2: From Monolithic Models to a Parliament of Minds", NotebookLM, no date | none | (none) | MATCH daffddca |
| Quillan_Architecture_Deep_Dive_Audit.pdf | image-only; p1 footer verbatim: "COGNITIVE BLUEPRINT EDITORIAL // AUDIT v4.2 // 2024" | none | (none) | MATCH e48cb9ca |
| The_Quillan_Codex_(7).pdf | image-only; p1 "Anatomy of a Cognitive Parliament", "Quillan v5.3 Samurai", NotebookLM, no date | none | (none) | MATCH 112efc800 |
| Pattern_to_Partner.pdf | image-only; p1 "The Journey of Intelligence / From Pattern to Partner", NotebookLM, no date | none | (none) | MATCH 04ea2cde |
| AI_Stack_Ascent.pdf | image-only; p1 "The Emergence of Intelligent Systems: A Journey Up the AI Stack", NotebookLM, no date | none | (none) | MATCH af413d1e |
| Predatory Stacking.pdf | not a valid PDF (file type "data", pdfinfo trailer errors, 0 extractable chars) | none | — | MATCH 0a6bdaa2 (bytes match record; file itself corrupt/non-PDF) |

## Local cross-check
- `~/workspace/quillan-papers/papers/ace.pdf` MD5 bded2dfa = Zenodo Advanced Cognitive Engine. MATCH.
- `ccrl.pdf` MD5 0ea1b551 = Zenodo CCRL. MATCH.
- `parliament.pdf` MD5 daffddca = Zenodo Cognitive Parliament. MATCH.
- formal-papers local copies are LFS stubs (per timeline audit); not MD5-comparable.

## Honest grading — what this does and does not establish
1. **No Dec 2024 or Apr 2025 internal date was found in any of the 27 files** — full-text date scan of every text-extractable PDF, plus visual read of all 8 image-only first pages. The only 2024 date line anywhere is the Deep Dive Audit footer "// 2024" (year only, on a NotebookLM-rendered deck, no month). If JD's Dec 2024/Apr 2025 dates exist, they are not in this record's current files — possibly in an earlier deposit version, local originals, or file-system timestamps Grok was shown. That claim remains JD-stated, now with the Zenodo-current-files route checked and empty.
2. **Earliest hard internal dates: June 8, 2025** (ACE v4.2 Wrapper + LeeX Protocol title pages). Their PDF CreationDates (Aug 24/28, 2025) are LaTeX compile/regeneration timestamps — they prove the PDF bytes existed by then, and the June 8 title-page date is consistent with earlier authorship, but neither is cryptographic proof of June authorship. Internal dates are author-asserted; CreationDate is machine-generated at compile time and harder to fake casually, but still settable.
3. **Record created May 9, 2026** with claimed publication_date Aug 9, 2025. The collection as deposited includes May 2026 papers, so it is a May 2026 deposit of a growing collection, backdated in metadata. Do not cite this record as "deposited Aug 2025" without separate evidence.
4. Image-only NotebookLM decks carry no dates and no metadata — undatable from the files themselves. Their content (v4.2, v5.3) bounds them loosely only.
5. **WSP Nov 4, 2026 is system-verified** (created timestamp = publication_date). Strongest receipt in this pass.
6. MD5 27/27 match proves downloaded bytes = record bytes; local ace/ccrl/parliament copies are byte-identical to Zenodo copies.
