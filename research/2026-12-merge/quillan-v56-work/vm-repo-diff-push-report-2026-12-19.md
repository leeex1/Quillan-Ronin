# VM → Repo Diff/Push Report — 2026-12-19

JD direction 14:03 EST: update rest of repo files differing from VM files; approved processing clone locally + connector push.

## Result: PUSHED
- Repo: leeex1/Quillan-Ronin, branch main
- HEAD before: `2a40c4b43918ea676384d869bf027c9fe2e58641` (MODEL_CARD Flagship correction, browser lane)
- Commit: `a768ba8cb7bf01848c21ed4b0da68c038783edfb` — "Add v5.6 hand-written WSP programs, donor projection fix, and reports (VM sync Dec 19)"
- Verified: list_commits read-back shows a768ba8 on top of 2a40c4b. Write approval: approved.
- Sync record: `~/workspace/quillan-v56-work/repo-push-staging.muse-github-snapshot-sync.json` (24 paths; sync metadata excluded from push per connector guide)
- No deletion, no force, historical preserved. No cloned code executed; plain-text tree listing + connector reads only. Secret-pattern scan clean.

## Diff finding
Repo had zero `quillan_handwritten_*` files (search_code total_count 0) and no v56 reports — all 24 files are VM-new additions, no overwrites/divergence.

## Pushed files (24, 176,354 bytes)
`03 - Training & Model/handwritten_wsp/`:
- quillan_handwritten_gate.py (4,438), council (5,515), format (4,615), prism (5,062), identity (5,750)
- donor_projection_fixed.py (11,832)
- tests/: test_handwritten_moe_gate.py (5,141), council_circuit (5,415), format_circuit (4,520), prism (5,239), identity_circuit (4,921)

`03 - Training & Model/v56_reports/`:
- merge-math-audit-2026-12-19.md (22,375), donor-merge-corrected-config-2026-12-19.json (3,492), donor-grab-projection-fix-report-2026-12-19.md (7,852)
- handwritten-moe-gate-report (4,086), format-circuit-report (8,806), handwritten-council-circuit-report (5,407), handwritten-prism-report (3,968), handwritten-identity-circuit-report (4,241)
- pivot-experts-stack-lr2e6-report-2026-12-19.md (6,039), model-finish-plan-v2-2026-12-18.md (21,660)
- training-regression-diagnosis-2026-12-18.md (13,824), abc-training-report-2026-12-18.md (7,331), finish0-baseline-lock-report-2026-12-18.md (4,825)

## Excluded (by design)
Donor weights (~14.7GB), checkpoints, datasets (~149M tokens), browser downloads, binaries/chunks/logs, approval JSONs, private/legal/health, secrets/tokens, __pycache__.

## Not yet synced / next candidates (JD call)
- quillan-build modified core files (quillan_v5_4_oni.py wiring for handwritten flags, training/colab_runner.py) — need line-diff vs repo copies before overwrite; divergence unknown, held.
- Remaining v56 reports (gate-sweep, finish200, experts-only, papers-direct-*, benchmark design) — bulk add possible same route.
- Papers direct-implementation modules in quillan-build/src (paper_* packs) — large set, needs curation vs repo existing copies.
