# Push prep — GitHub + HuggingFace (Dec 22, 2026) — PREP ONLY, nothing pushed

## GitHub leeex1/Quillan-Ronin
Kept clone ~/workspace/quillan-sync-verify: clean tree, HEAD e31fae1 = origin/main (build-copy sync). Note: Dependabot push 2dd6b772 was PC-side; VM clone HEAD e31fae1 — reconcile/fetch before push so PC commits aren't clobbered.

### Candidate push set (VM files since Dec 19, curated)
Destination proposal: `research/2026-12-merge/` preserving substructure.
- quillan-v56-work *.md (89 files, 7.4MB): merge plan/diagnoses v1+v2/residual/alignment/seat-partition, retention prep+diagnosis, inventories v1-v3, readme audit, core audit, spec-vs-code checklist, antigravity update
- *.json configs (118 files, 25.2MB): exact-hash configs 4e8da9a3…29f973d8, gates/retention/ablation/ce/looping json, alpha ledgers. NOTE union-tokenizer.json 14.8MB + id-maps 9.8MB dominate — push tokenizer (needed locally) or LFS?
- *.py runners (90 files, 0.9MB)
- *.jsonl ledgers (42, 2.2MB), *.log (83, 0.7MB) — optional, provenance value
- Run dirs (text only): full-ternary-merge-{4e8da9a3 220K, d4b7a952 296K, retention-ablation-cef96eed 248K, alignment-pilot-fix 60K} + gates/ledgers/summaries from c95480f5/d45db917/embed-head-fix dirs (exclude .safetensors/.npy/.npz)
- chess-chesuserx text: chess-match-grok/ 352K, warden review, system_v2, move_log, deep_dive (exclude stockfish 101M, sf.tar.gz 78M, pylibs)
Total curated ≈ 37MB (excl. tokenizer jsons ≈ 12MB).

### Exclude
Weights (.safetensors/.pt/.bin), caches (.npy/.npz basis/gamma), sftbundle.tar.zst 1.22GB dataset, stockfish binaries, music-clearance (contains JD real signature image — NEVER public repo), personal/legal/health files, uploads.
Secrets scan of candidate md/json/py: no api keys/tokens/passwords found (pattern scan clean).

## HuggingFace CrashOverrideX
Repos on record: Quillan-Ronin (main), Quillan-Dragon, Ace_v4.2_Mini (+private SuperLEEX); cards published Dec 16 (main 8e7261b, Mini 88fa93c, Dragon 49e4bd9). No login attempted; verify live before upload.
Candidate artifacts (each 1,330,964,597 B ≈1.33GB, LFS):
- cef96eed c95480f5 — residual fixed, retention PASS, ablation FAIL, looping 9/9
- a7f13570 8055bb17 — embed/head fixed CE 12.50 near-uniform, looping 9/9
- 38e41295 d45db917 — first 4→2→1, hidden RMS 36.1 FAIL
Honest label required: research checkpoint, proper-merge withheld, not talking, looping. Recommend upload only latest (a7f13570) + cef96eed as prior, or all three in dated subfolder with README table of hashes/gates. GitHub LFS quota 9.01/10GB resets Jan 1 — weights belong on HF, not GitHub.

## Grok audit grade
Accurate (Dec 19 state): dense-pull design, moe_gate=0 shipped, tokenizer id mismatch 200005 vs 200028, swarm 9.52B = design budget vs ~516k executed, context ~4k cap, repetitive generation, PPL targets unmet, Dragon=Falcon3+prompt, license Apache-2.0.
Stale/superseded Dec 21-22: vocab now union 273,648; Mini CE 5.5117/Flagship framing predates ternary merge line (4→2→1 artifacts, CE 12.50 cold-start union, retention/ablation gates); "backbone BF16 no packed ternary" — merge artifacts are ternary-audited bad 0/5,594; four-donor fusion no longer just "qualified" — measured: donors uncorrelated in dest space cos~0.0005, seat-partition prep 29f973d8 awaiting approval; convergence-first recommendation conflicts with binding merge-first order (JD Dec 21).
Already in binding plan: honest limitations, canonical numbers, Mini→Flagship order, ternary scope tightening, context staging.
New actionable (cheap, adopt): moe_gate fail-closed assertion+test, tokenizer round-trip test incl id edge, load-time sanity check (active params/gate/embed size), auto-generate canonical numbers from code, unit tests BitLinear/STE + pull-gate arithmetic, CI for probe scripts.
Reject/defer: sparse-baseline ablation (dense-pull is identity), unlikelihood before merge proof, leaderboard/reproduction kit before talking model, hot-swap adapters/multimodal expansion now.
