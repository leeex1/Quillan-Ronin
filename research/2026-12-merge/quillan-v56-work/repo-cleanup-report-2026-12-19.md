<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: fixed swarm rank (rank tunable); over-cap geometry (Mini 0.6B/Flagship 1.47B caps).

# Repo cleanup report — 2026-12-19

## Blockers (declared first)
1. **Execution-risk security check** flagged cloned repo content mid-clone: no git/test/build/commit commands inside clone permitted without JD explicit go-ahead. Plain-text audit only done. No local commits made.
2. **No push auth**: `gh auth status` = not logged in; no credential helper. Push blocked on auth regardless. Do not paste token in chat; browser inline-edit lane is the route, or JD approves gh login flow.
3. Repo is 3.3GB; full clone at ~1MB/s impractical. Blobless sparse clone used; HEAD observed `408e4c7 docs(MODEL_CARDS): correct Flagship to 1.574B` — browser lane commits landing (after 3e25a85 README). Coordinate: browser lane owns MODEL_CARD/AGENTS/GEMINI/CLAUDE/tracker/About pass already approved; do not duplicate.

## Verified already correct in README (plain-text grep)
- Mini 815M: labeled historical/separate artifact (lines 94, 96, 480). OK.
- Flagship 1.574B canonical (96 and fleet lines). Remaining 1.47B line 1209 historical v5.4 table. OK.
- Rank: canonical rank-4 stated (413, 494), rank-8 labeled saturation/ablation. OK.
- Dense-pull current, Gumbel/top-k labeled historical superseded (28, 30, 1249). OK.
- AGI: "AGI-adjacent... do not claim AGI" (70, 673). OK. ARC-AGI rows are benchmark names.
- HF download numbers: none found in README grep. Downloads section line 227 only heading hit.
- 2M context: no hits in README grep for 2M/2097152.
- Dragon PPL 4.4029: line 301 labeled historical/native unverified; lines 559/580 in historical metrics context — recommend adding "(historical)" inline at 559/580 for quote-safety.

## Remaining problems / exact inline-edit list (browser lane)
- MODEL_CARD.md:35,49,143,187,234,284 Flagship 1.47B current claims -> 1.574B / 1,574,105,845 (browser lane in progress; verify landed before re-edit). Note 143 archived legacy 1,470,875,861 is genuinely historical — keep, label archived already present.
- CLAUDE.md:431,2291,4224 rank-8 current-sounding in code/diagram snippets -> label historical or rank-4 canonical. Needs JD call: CLAUDE.md may be working doc, not public claim.
- README 559/580 PPL 4.4029 add historical label.
- Repo About description still "Flagship 1.47B" per API Dec19 — browser lane approved fix pending verify.
- Dense-pull code-vs-README: Python modeling path not audited (sparse clone docs only + security block). Unverified, declare.
- docs/ tree not audited (sparse checkout interrupted). Unverified.

## Other repos inventory (API unauthenticated, leeex1)
47 public repos, mostly forks (BitNet, llama.cpp, vscode, etc.). Own-name surfaces: Quillan-Ronin, Quillan-ide, Quillan-Ronin-chrome-extension, quillan.cpp, MCP-DevKit, metamon-game, failed-ace-research. Stale-number audit of those not done this pass; fix only Quillan-Ronin per scope. HF CrashOverrideX cards already corrected Dec19 (commits 10d7439/3113365/017128b).

## Branch cleanup recommendation (no deletion without JD tap)
12 branches: main + 8 dependabot (brace-expansion, next x3, react x3, tar-fs) + backup-origin-main-20261119 + swarm-agents-update + cleanup/pr15-followups. Recommend: delete 8 dependabot after checking open PRs (dependabot recreates), keep backup until local-tree drift reconciled vs HEAD b87d406->3e25a85->408e4c7, JD decides swarm/cleanup branches.

## Next
JD decision: (a) approve processing cloned repo content despite security flag for local commit/patch generation, and/or (b) browser lane finishes inline edits from list above. Push needs auth route JD approves.
