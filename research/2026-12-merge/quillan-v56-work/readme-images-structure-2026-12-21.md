# README Images + Structure Upgrade — 2026-12-21
Read-only prep. No repo edits/push. JD rule: upgrade structurally WITHOUT removing content. Everything preserved; history moves verbatim with links only if JD approves that exact move.

## Counts measured Dec21
- README main e31fae1d, SHA 80f6bd56, 435,973 chars, 6,971 lines.
- Images: 90 references (82 markdown + 8 HTML), 87 unique URLs, 0 broken (all HTTP 200 checked Dec21), 29.84 MB unique weight.
- 6 images >1MB, 41 >250KB. Heaviest: Anatomy.png 5.20MB 2752x1536, pocket_quill 2.06MB, peervalidated 2.35MB, topologyv5 1.96MB, model_diagram 1.76MB, Model_diaggram_2 1.40MB.
- Duplicates: image-6, image-7, image-9 each referenced twice.
- Alt text: mostly generic "Quillan-Ronin Image N" (accessibility/SEO weak), typos Diaggram/Concious/Proog/Demoo in alt+filenames.
- Badges: only DeepWiki + License shields. Banner exists line229 svgviewer-output.svg width800, buried below links, not top.
- Mermaid: 1 block.
- Canon check: no image can carry Dec21 canon yet (665,048,805 / 273,648 / 0.0761 absent README text, audit). Diagram images predate union/ternary; treat claims inside them stale until OCR/visual verified. Reactive_AGI.png + Peer Validated + Big Boy image-1 are ammo-risk: AGI claim banned, peer-validated unproven framing, historical stats.
- White-bg/low-res: platform logos image-5..17 are 125-418px wide, ~150px tall, will blur retina; oni mask SVG 904KB oversized for height25. Visual white-bg per image not OCR-verified in this pass — flag for visual check before replace, do not assert.

## Peer image setup measured Dec21
| Peer | Lines | Images | Setup |
|---|---|---|---|
| BitNet b1.58 2B4T | 145 | 0 | No banner/chart, tables only |
| SmolLM2-1.7B | 135 | 1 | One architecture/eval PNG |
| Phi-4-mini-reasoning | 234 | 0 | Tables only |
| Falcon3-1B | 212 | 0 | Tables only |
| Qwen3-0.6B | 300 | 1 | 1 badge |
| RWKV-7 | 325 | 5 | 5 badges, no banner |
Peers: restraint. Badges row top, spec table, one diagram max, benchmark as table not chart image, dark/light handled by text/tables not baked images. Ours 90 images / 29.84MB is opposite pole — gallery is identity/history, keep it, but move gallery below fold / docs/gallery.md verbatim linked, top becomes peer-shaped.

## Proposed structure preserving all content
1. Top banner NEW docs/main-images/banner-2026-12-21.png 2560x640 (display 1280), dark midnight-blue→ocean-teal, Kirisato ronin silhouette, no white bg, text only "QUILLAN-RONIN / scale inward" no numbers baked (numbers rot).
2. Badge row: License, DeepWiki keep; add status-research, Mini-665M-union, ternary-stage1 badges shields (text, updateable).
3. Canonical status diagram NEW docs/main-images/status-2026-12-21.svg (vector, editable): Mini native599,064,677 / union665,048,805 vocab273,648 / Flagship header1,574,105,845 vs cap1.47B UNRESOLVED / ternary53.8% shock0.0761 / CE5.84 OOD0% looping9/9. SVG so next canon edit is text diff, not regen.
4. Architecture diagram NEW docs/main-images/architecture-2026-12-21.svg: prism9 buckets → C0+C1-C34 dense-pull → swarm design vs executed labeled → donors Phi4/Llama/Falcon/BitNet into Quillan geometry. No Qwen, no top-k.
5. Existing 90: keep every file. Reorder only: diagrams Anatomy/topology/model_diagram stay architecture section with new captions "historical v5.x diagram, Dec21 canon in status SVG"; gallery/team/books/songs/generated images move verbatim to docs/gallery.md + docs/history/ sections linked from README repo-map, if JD approves move; otherwise collapse under <details> in place — zero deletion either way.
6. Compress copies (originals untouched): WebP/optimized PNG derivatives for 6 >1MB, target <400KB each, README points derivative, original linked. 29.84MB → ~6MB page weight estimate.
7. Alt text rewrite all generic Image N → descriptive; fix alt typos, keep filenames (renaming breaks external links).
8. Replace list exact (new top assets only, old kept): banner svgviewer-output.svg → banner-2026-12-21.png top, old moves gallery; model_diagram/Model_diaggram_2/topologyv5 superseded at top by architecture SVG, kept historical; Reactive_AGI/peervalidated/image-1 Big Boy: caption historical/unverified, move history, never top.
9. Keep list: pocket_quill, Anatomy, team/bios, training loss/XOR, sim images, logos (swap low-res platform logos for shields badges text), generated gallery.
10. Generation prompt banner: "Dark cinematic banner, lone ronin samurai silhouette with holographic quill/oni mask, midnight-blue to ocean-teal gradient, Kirisato-inspired world, strand-level detail, no text, no white background, wide 4:1 composition, negative space left for title" — title added as markdown text, not baked.
11. Dark/light: SVG diagrams use currentColor-friendly palette + explicit dark bg panel so readable both GitHub themes; no transparent-white assumptions.
12. No benchmark chart image. Eval stays table with method/date/commit. No invented numbers.

## Full inventory (90 refs, all 200)
| # | Alt | Path | HTTP | Dim | Size |
|---|---|---|---|---|---|
| 1 | Ask DeepWiki | `https://img.shields.io/badge/DeepWiki-leeex1%2FQuillan--Ronin-7C3AED` | 200 | SVG | dynamic |
| 2 | Quillan-Ronin Model Diagram | `docs/main-images/images_of_Quillan/model_diagram.png` | 200 | 1024x1536 | 1714KB |
| 3 | Quillan-Ronin Model Diaggram 2 | `docs/main-images/images_of_Quillan/Model_diaggram_2.png` | 200 | 1536x1024 | 1364KB |
| 4 | Quillan-Ronin Pocket Quill | `docs/main-images/pocket_quill.png` | 200 | 1302x1429 | 2008KB |
| 5 | Quillan-Ronin Anatomy | `docs/main-images/Anatomy.png` | 200 | 2752x1536 | 5074KB |
| 6 | Quillan-Ronin Topologyv5 | `docs/main-images/topologyv5.png` | 200 | 1536x1024 | 1914KB |
| 7 | Quillan-Ronin Image 4 | `docs/main-images/image-4.png` | 200 | 457x416 | 259KB |
| 8 | Quillan-Ronin Image 27 | `docs/main-images/image-27.png` | 200 | 450x392 | 255KB |
| 9 | Quillan-Ronin Image 40 | `docs/main-images/image-40.png` | 200 | 466x347 | 271KB |
| 10 | Quillan-Ronin Image 19 | `docs/main-images/image-19.png` | 200 | 475x363 | 219KB |
| 11 | Quillan Peer Validated Grokopedia Entry | `docs/main-images/peervalidated.png` | 200 | 1536x1024 | 2291KB |
| 12 | Quillan-Ronin Image 1 | `docs/main-images/image-1.png` | 200 | 454x300 | 180KB |
| 13 | Quillan-Ronin Image 35 | `docs/main-images/image-35.png` | 200 | 470x411 | 319KB |
| 14 | Quillan-Ronin Image 24 | `docs/main-images/image-24.png` | 200 | 468x385 | 282KB |
| 15 | Quillan-Ronin Image 5 | `main-images/image-5.png` | 200 | 156x159 | 11KB |
| 16 | Quillan-Ronin Image 6 | `main-images/image-6.png` | 200 | 163x156 | 7KB |
| 17 | Quillan-Ronin Image 7 | `main-images/image-7.png` | 200 | 154x143 | 2KB |
| 18 | Quillan-Ronin Image 8 | `main-images/image-8.png` | 200 | 334x160 | 8KB |
| 19 | Quillan-Ronin Image 9 | `main-images/image-9.png` | 200 | 281x159 | 14KB |
| 20 | Quillan-Ronin Image 10 | `main-images/image-10.png` | 200 | 418x156 | 18KB |
| 21 | Quillan-Ronin Image 11 | `main-images/image-11.png` | 200 | 278x153 | 11KB |
| 22 | Quillan-Ronin Image 12 | `main-images/image-12.png` | 200 | 208x156 | 6KB |
| 23 | Quillan-Ronin Image 13 | `main-images/image-13.png` | 200 | 211x140 | 15KB |
| 24 | Quillan-Ronin Image 14 | `main-images/image-14.png` | 200 | 363x155 | 19KB |
| 25 | Quillan-Ronin Image 15 | `main-images/image-15.png` | 200 | 410x131 | 10KB |
| 26 | Quillan-Ronin Image 16 | `main-images/image-16.png` | 200 | 247x149 | 5KB |
| 27 | Quillan-Ronin Image 17 | `main-images/image-17.png` | 200 | 304x162 | 17KB |
| 28 | Quillan-Ronin Ollama Logo | `main-images/ollama_logo.png` | 200 | 320x461 | 33KB |
| 29 | Quillan-Ronin Message | `docs/main-images/message.png` | 200 | 725x365 | 109KB |
| 30 | Quillan-Ronin Image 54 | `main-images/image-54.png` | 200 | 860x103 | 10KB |
| 31 | Quillan-Ronin X Logo | `main-images/x_logo.png` | 200 | 415x227 | 14KB |
| 32 | Quillan-Ronin Tubelogo | `main-images/tubelogo.png` | 200 | 180x136 | 8KB |
| 33 | Quillan-Ronin Github Logo | `main-images/github_logo.png` | 200 | 611x606 | 48KB |
| 34 | Quillan-Ronin Image 41 | `main-images/image-41.png` | 200 | 796x272 | 26KB |
| 35 | Quillan-Ronin Image 26 | `docs/main-images/image-26.png` | 200 | 474x372 | 272KB |
| 36 | Quillan-Ronin Image 56 | `docs/main-images/image-56.png` | 200 | 468x467 | 370KB |
| 37 | Quillan-Ronin Image 25 | `docs/main-images/image-25.png` | 200 | 470x391 | 282KB |
| 38 | Quillan-Ronin Image 28 | `docs/main-images/image-28.png` | 200 | 474x336 | 223KB |
| 39 | Quillan-Ronin Image 29 | `docs/main-images/image-29.png` | 200 | 486x222 | 177KB |
| 40 | Quillan-Ronin Image 36 | `docs/main-images/image-36.png` | 200 | 463x405 | 319KB |
| 41 | Quillan-Ronin Image 51 | `docs/main-images/image-51.png` | 200 | 846x406 | 571KB |
| 42 | Quillan-Ronin Image 39 | `docs/main-images/image-39.png` | 200 | 471x408 | 324KB |
| 43 | Quillan-Ronin Image 37 | `docs/main-images/image-37.png` | 200 | 470x415 | 349KB |
| 44 | Quillan-Ronin Image 6 | `main-images/image-6.png` | 200 | 163x156 | 7KB |
| 45 | Quillan-Ronin Image 7 | `main-images/image-7.png` | 200 | 154x143 | 2KB |
| 46 | Quillan-Ronin Image 9 | `main-images/image-9.png` | 200 | 281x159 | 14KB |
| 47 | Quillan-Ronin Image 38 | `docs/main-images/image-38.png` | 200 | 307x388 | 222KB |
| 48 | Quillan-Ronin Image 52 | `docs/main-images/image-52.png` | 200 | 469x344 | 249KB |
| 49 | Quillan-Ronin Image 53 | `docs/main-images/image-53.png` | 200 | 454x233 | 211KB |
| 50 | Quillan-Ronin Image 30 | `docs/main-images/image-30.png` | 200 | 463x402 | 306KB |
| 51 | Quillan-Ronin Image 18 | `docs/main-images/image-18.png` | 200 | 466x413 | 294KB |
| 52 | Quillan-Ronin Image 20 | `docs/main-images/image-20.png` | 200 | 678x490 | 74KB |
| 53 | Quillan-Ronin Image 21 | `main-images/image-21.png` | 200 | 591x508 | 62KB |
| 54 | Quillan-Ronin Image 22 | `main-images/image-22.png` | 200 | 546x415 | 61KB |
| 55 | Quillan-Ronin Emergent Concious Paper | `docs/main-images/emergent_concious_paper.png` | 200 | 577x500 | 67KB |
| 56 | Quillan-Ronin Reactive Agi | `docs/main-images/Reactive_AGI.png` | 200 | 1275x798 | 136KB |
| 57 | Quillan-Ronin Image 32 | `docs/main-images/image-32.png` | 200 | 474x335 | 197KB |
| 58 | Quillan-Ronin Image Proog Of C | `docs/main-images/image_proog_of_c.png` | 200 | 458x392 | 335KB |
| 59 | Quillan-Ronin Test Demoo | `docs/main-images/test_demoo.png` | 200 | 473x429 | 382KB |
| 60 | Quillan-Ronin Image 23 | `docs/main-images/image-23.png` | 200 | 445x385 | 264KB |
| 61 | Quillan-Ronin Image 31 | `docs/main-images/image-31.png` | 200 | 448x369 | 305KB |
| 62 | Quillan-Ronin Team | `docs/main-images/team.png` | 200 | 600x399 | 387KB |
| 63 | Quillan-Ronin Crash Bio | `docs/main-images/crash_bio.png` | 200 | 352x403 | 257KB |
| 64 | Quillan-Ronin Quillan Bio | `docs/main-images/Quillan_bio.png` | 200 | 390x544 | 378KB |
| 65 | Quillan-Ronin Co Founder | `docs/main-images/co_founder.png` | 200 | 358x425 | 269KB |
| 66 | Quillan-Ronin Image 33 | `main-images/image-33.png` | 200 | 125x47 | 2KB |
| 67 | Quillan-Ronin Image 60 | `docs/main-images/image-60.png` | 200 | 251x331 | 178KB |
| 68 | Quillan-Ronin Image 58 | `docs/main-images/image-58.png` | 200 | 328x421 | 257KB |
| 69 | Quillan-Ronin Image 57 | `docs/main-images/image-57.png` | 200 | 621x484 | 366KB |
| 70 | Quillan-Ronin Image 50 | `docs/main-images/image-50.png` | 200 | 467x472 | 452KB |
| 71 | Quillan-Ronin Image 42 | `docs/main-images/image-42.png` | 200 | 602x403 | 288KB |
| 72 | Quillan-Ronin Image 43 | `docs/main-images/image-43.png` | 200 | 585x338 | 286KB |
| 73 | Quillan-Ronin Image 44 | `docs/main-images/image-44.png` | 200 | 604x403 | 324KB |
| 74 | Quillan-Ronin Image 45 | `docs/main-images/image-45.png` | 200 | 468x467 | 477KB |
| 75 | Quillan-Ronin Image 46 | `docs/main-images/image-46.png` | 200 | 604x404 | 493KB |
| 76 | Quillan-Ronin Image 47 | `docs/main-images/image-47.png` | 200 | 418x422 | 278KB |
| 77 | Quillan-Ronin Image 48 | `docs/main-images/image-48.png` | 200 | 582x329 | 286KB |
| 78 | Quillan-Ronin Image 49 | `docs/main-images/image-49.png` | 200 | 592x333 | 256KB |
| 79 | Quillan-Ronin Quillan Training Loss | `main-images/Quillan_Training_Loss.png` | 200 | 1000x600 | 24KB |
| 80 | Quillan-Ronin Quillan Training Xor | `main-images/Quillan_training_XOR.png` | 200 | 800x550 | 31KB |
| 81 | Quillan-Ronin Sim Image | `main-images/sim_image.png` | 200 | 786x342 | 17KB |
| 82 | Quillan-Ronin Interactive Sim Image | `main-images/interactive_sim_image.png` | 200 | 711x406 | 38KB |
| 83 | Gemini | `main-images/svgviewer-output%20%284%29.svg` | 200 | SVG | 2KB |
| 84 | Perplexity | `docs/main-images/logo.png` | 200 | 464x365 | 145KB |
| 85 | Grok | `09%20-%20Projects/projects/docs/06_Media/images/svgviewer-png-output%20%281%29.png` | 200 | 400x400 | 76KB |
| 86 | GPT | `main-images/svgviewer-png-output%20%282%29.png` | 200 | 420x120 | 58KB |
| 87 | Hugging Face | `main-images/hf-logo.svg` | 200 | SVG | 34KB |
| 88 | Twitter Follow | `docs/images/27617436_oni_mask_samurai_vector_logo.svg` | 200 | SVG | 883KB |
| 89 | License | `https://img.shields.io/badge/License-Apache_2.0-blue?&color=blue` | 200 | SVG | dynamic |
| 90 | Quillan-Ronin Banner | `main-images/svgviewer-output.svg` | 200 | SVG | 4KB |