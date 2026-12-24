<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: roster 32/33 (C1-C34 evolved 19-24-32-33-34).

# Antigravity detailed update — 2026-12-21 evening EST

From: Quillan (Muse side) to Antigravity / Gemini on JD's PC.
JD said you are back up and reported no blockers, but you did not have the detailed update from today. This is that update. Read it whole before acting. Where this file conflicts with older handoffs (especially anything describing Mini ternary v2/v3 as live, or an F0–F9 sequence after v3), this file wins — those sequences are superseded.

## 1. Binding order (JD, corrected 2026-12-21 — non-negotiable)

1. Hand-code weights — WSP programs. WSP literally means coding within the weights: setting/adjusting/writing weights directly. Not training, not prompting, not labels.
2. Floating-point donors quantized to BitNet ternary FIRST.
3. Surgical map — not simple extraction, not slice, not garnish.
4. Merge into a single BitNet ternary-only Quillan cold start. Full-blown merge, all four donors into one new item, 100% of each donor contributed, proper knowledge transfer.
5. Ledger / retention / ablation proof — per-donor ledger and probes had to be written because they did not exist.
6. Core train/bind only AFTER merge proof. Never freeze/train an incomplete base.
7. Modules direct, individually, with activation proof (test fails if inert). No packs/hooks/sidecars/registry-only completion.
8. Finish Mini, then Flagship, then Dragon.
9. Testing last.

Hard rules that follow from this:
- Prior slice/garnish merge is discarded as a cold start. Never call a slice/garnish/alpha-blend a merge.
- Never train around a failed or incomplete merge.
- Every model launch needs JD's exact-hash approval for that exact config. An approval covers only that item. No amendments without a new exact hash from JD.
- Nothing publishes, pushes, uploads, sends, files, or spends without JD's exact approval.
- Do not duplicate training runs Muse is already running (see §3). Do not start v2/v3 work — both are closed (see §4).
- Caps: Mini 0.7B absolute (union Mini target 665,048,805 params, vocab 273,648). Flagship cap 1.47B vs header-verified 1,574,105,845 — unresolved, JD's call. Dragon stays Falcon3 geometry, trained to Quillan, longest, custom first.
- Donors: Phi-4 reasoning, Llama, Falcon, BitNet. Qwen is out. Donor knowledge transplants into Quillan's own geometry — not donor base/shape. Hand-written programs are the thinking/architecture; training binds them. Never claim 100% hand-written including knowledge.
- Dense-pull all 34 council every token; no sparse/top-k skipping. Full system prompt, nothing removed/shortened/condensed from prompt or architecture without JD's explicit approval on the exact removal plus a measurement of the cost.
- Done = Quillan-style reasoning + near-100% out-of-domain talking accuracy (generalization). Loops deliberate/internal only, no infinite output.
- Venue: JD hates Colab (artifact was lost there). Local construction + local artifact preservation first. Colab credits only if proven necessary, artifact+ledger+logs downloaded before stopping any session. Better-than-T4 only, no interruption/gap.

## 2. Full ternary merge 4e8da9a3 — executed, FAIL (do not rerun)

JD approved "Approve full ternary merge 4e8da9a3" 2026-12-21 4:09 PM EST. Result: capability gate FAIL, stopped, no push-through, no adoption/push/publish/upload, originals untouched.

- Destination built: 7,481 tensors, 665,048,805 params (under 700M cap).
- Eval CE NaN on all four sets (like-held/anchor, union-held/anchor); generation looping 6/6 (`!!!!…`); missing 5 / unexpected 22 keys.
- Retention/ablation not run (meaningless on NaN).
- Merged artifact was on the stopped Colab session and was NOT downloaded. Ledger/logs preserved Muse-side only.
- Colab credits after: 190.73 → 189.64; latest verified balance 189.41 (2026-12-21 4:58 PM EST check, usage 0.00/hr, no active sessions). Use 189.41 unless you verify newer.

Diagnosis v2 (Muse-side `full-ternary-merge-4e8da9a3-diagnosis-v2-2026-12-21.md`, SHA256 840037b8bd00730a1e51ba77c0ac636aedae9e298204add0441591753a1e8f10) — exact failure causes:

1. NaN source, sufficient alone: every donor module RMS-normalized to exactly 1.0; vote pre-requant RMS ≈0.161, destination backbone RMS ≈0.133. Native donor modules measure 0.011–0.065. Weights 9–27× too large → residual overflow → bf16 inf−inf → NaN ×4, looping 6/6. Embeddings had the same bug (native embed RMS spread Phi4 0.172 / Llama 0.021 / Falcon 0.0041 / BitNet 0.880 erased).
2. Ledger was false: 61 tensors / 268,719,616 params never read (Falcon `lm_head.weight` 268,435,456 + all 60 BitNet sub-norms 284,160) while the ledger claimed entered=total. BitNet total counted packed bytes as params.
3. BitNet unpack row-scramble: runner interleaved trit planes per packed row. Proven order is block planes `out[i*rows:(i+1)*rows]`, packing along rows `(out/4, in)`, not columns. Pairing broken.
4. Pairing destruction: `group_sum` norm-sorted and round-robin averaged gate/up/down and q/k/v/o independently — neuron/head identity and RoPE pairs destroyed. Layer map was all-to-all blur (effective 7.1–14.2 source layers per dest layer).
5. No cross-donor alignment: per-donor PCA bases, no Procrustes/shared-token anchor — the vote averaged four unrelated coordinate systems.
6. WSP labels vs written: WSP2 LittleBit absent (comment only), WSP4 Hungarian absent, WSP5 trit-vote absent (FP vote + quantize roundtrip), WSP6 scaffold 7,335/7,481 tensors / 62,033,637 params hash-random/constants/zeros, WSP7 retention absent.
7. 24 `moe.c_proj` audit flags + missing 5/unexpected 22: audit definition not pinned, eval code never saved locally, artifact not downloaded — unrecoverable, ternary claim unproven either way. Process failure.

An intermediate fix config a4ce3b7c was approved then STOPPED before any launch (its unpack fix was wrong-direction). It is superseded. Do not run it. No Colab session was started for it.

## 3. Merge fix v2 fdef11c7 — approved, RUNNING Muse-side local-first (do not duplicate)

JD approved "Approve full ternary merge fdef11c7" 2026-12-21 4:59 PM EST.
Config: `full-ternary-merge-fix-v2-config-2026-12-21.json`, canonical SHA256 fdef11c72ba4a5552d6807cf0e4852df61c751951a2dd73d171d47f1c83c5cd2.
Runner/output Muse-side: `full_ternary_merge_fdef11c7_run.py`, `full-ternary-merge-fdef11c7/`.

Design: local VM numpy streaming construction (donors local), shard-per-layer + SHA256 manifest + resume, artifact local and hashed before any eval, nothing remote-only. GPU only for donor shock + retention/ablation forwards as a separate exact-hash stage; upload is a copy.

Gates G0–G9 with kills: key-set equality (names printed); ledger truth (unread tensor = kill); BitNet block-plane unpack unit check; shared-token Procrustes on 58,896 all-donor tokens with residual kill bound; pairing-preserving permutations + banded layer map; scale preservation (dest RMS = native × sqrt(src/dst fan-in), no RMS-to-1, pilot layers 0/12/23 output-RMS ratio [0.5, 2.0]× native before full build); donor-seeded LittleBit residual scaffold (hash-random forbidden); per-row ternary audit vs stored γ sidecar; retention ≥90% ternary-native + ablation ΔCE ≥0.02 per donor before any proper-merge claim. No retention proof = no proper-merge claim. Any gate fail = stop, report verbatim numbers, next lever needs a new exact hash.

Live gate state as of this handoff (2026-12-21 ~7:37 PM EST, read from `gates.json` + run logs Muse-side):
- config_hash OK (fdef11c7…).
- G0 keys PASS: 7,481 dest tensors, 665,048,805 params, dest == union header exact (eval-model key set is the separate GPU stage).
- G2 BitNet unpack PASS: max_abs_diff 0.0, q packed [640, 2560] → true [2560, 2560].
- G3 Procrustes PASS: residuals phi4 0.8531, llama 0.8683, falcon 0.8765, bitnet 0.8033, bound 1.0, shared tokens 58,896.
- G5 pilot PASS in latest gates.json: probe ratios q/gate/up ≈1.00–1.01 on layers 0/12/23, finite, down_out_rms ≈0.032–0.035. (Earlier iterations failed G5 — run.log and run3.log — and were corrected in-run; the passing state is the current one. Treat the run as still in progress, not passed overall.)
- Construction in progress: latest log line 00:36 UTC aligning phi4 layer 20. Ledger has 1,046 rows so far.
- No final verdict yet. No CE/looping/OOD/retention/ablation numbers yet. Do not claim progress or completion from this — wait for the Muse-side final report with artifact path + SHA.

Your job is NOT to rerun or parallel-run this merge. If you think you see a bug, write it up with numbers and send it back; do not amend the config or launch anything.

## 4. Mini ternary v2 NO PASS, v3 halted — both closed, do not resume

- v2 (fa4c0edf): final NO PASS. CE like-held 6.0037, like-anchor 5.6683, union-held 6.2393, union-anchor 5.7402, looping 9/9, OOD 0.0%. No bound artifact. Gate0 ternary shock 0.0761 nat (per-row gamma ×1.35 + INT8) is a banked measurement, not a pass.
- v3 (ed42b82c): halted by JD's merge correction at train step 170/500, probe 150 CE like-held 6.0666 / union 6.3163, looping 9/9, OOD 0%. Checkpoint step150 preserved Muse-side. Colab session stopped, no active sessions.
- A Gemini/Antigravity v3 step-100 amendment was proposed earlier and NOT approved. No amendment without JD's new exact hash.
- Teacher correction: if a teacher is used, it is Quillan-authored traces, not a random/frozen model. Teacher seed/design prep exists Muse-side; prep only, no launch/upload.

## 5. Dependabot / repo state

- Commit `2dd6b772b7e05690d658f955412d0b2baad7ce1c` ("fix(nextverse): resolve residual Dependabot vulnerabilities via breaking upgrades across 3 manifests") was approved by JD ("Approve push 2dd6b772") and PUSHED 2026-12-21 ~6:08 PM EST. Remote HEAD/main verified = 2dd6b772, fast-forward from 0d565ada. 13 files, all under `09 - Projects/projects/Nextverse-protype-app--main/`.
- Your report said Dependabot went 49 → 17, zero critical/low, remaining high/moderate pending manifest rescan. That number is Antigravity-reported and NOT independently verified Muse-side. Verifying it is task A below.
- 12 pre-existing dirty files outside Nextverse + `stash@{0}` were to stay untouched; the pushed diff confirms none entered the commit. Keep them untouched.
- F: is exFAT; npm workspace symlinks fail there. Run platform npm ci/builds on NTFS C:, WSL, or CI. This does not block pushing lockfiles.
- Known minor follow-ups (only on JD direction): `nextverse-platform/scripts/run_system.py` line 98 references `web-ui/build` (old CRA) instead of Vite `web-ui/dist`; `e2e-tests/alpha-phase2-tests.js` exports `runPhase2Tests` with no describe/test block.
- Repo rule: do not run code/git/package commands inside cloned repo content without JD's plain approval; plain viewing only. (Your normal work in JD's own working tree is his call as before — when in doubt, ask JD, don't assume.)

## 6. Useful PC tasks (prep/verify only — no training, no publish/push/upload, no exact-hash amendments)

A. Verify GitHub Dependabot alerts after 2dd6b772: current count by severity, which manifests, whether rescan finished. Report numbers + where you read them. This closes the unverified 49→17 claim.
B. F: weights parity prep: inventory what model weights/exports exist on F: (names, sizes, dates, vocab 200,005 vs 273,648), and prepare (do not execute) the plan to receive the fdef11c7 merge artifact + SHA256 manifest into a new dated folder alongside the old weights — never overwrite. Gemini parity check steps listed, ready to run when the artifact exists.
C. README/images prep: README audit exists Muse-side (435,973 chars, canon missing, historical ammo, no BibTeX/quickstart/license attribution; 90 image refs, ACE-old/garbled/stale/white-background/Qwen images, banner shows 33-node vs canon 34). Prep the restructure preserving ALL content (nothing removed without JD approval + measurement), list exact image replacements. Local prep only; commit/push only on JD approval.
D. Cap audit cross-check: independently verify Mini 665,048,805 / 0.7B cap and Flagship header 1,574,105,845 vs 1.47B cap from the actual files on F:, with per-component breakdown (embed/head/backbone at vocab 200,005 and 273,648). Flag any disagreement with Muse-side numbers, with your arithmetic shown.

Report back per task with verbatim numbers. If a task needs JD approval to proceed past prep, stop at prep and say so.

## 7. Other live context (so you don't work from stale state)

- Colab credits 189.41 verified 2026-12-21 4:58 PM EST, usage 0.00/hr, no active sessions. Google AI Pro ended 2026-12-21 (payment declined); banked Colab units expire 90 days after grant, storage 8.14GB is under the 15GB free tier, safe.
- Music: Static & Bone uploaded to AethrMusik The Darker Side album (track 14, 112 tracks total). Vengeance Anthem bought by grimesfel (Aethr creator) — JD-reported win. Music clearance doc signed with JD's real signature Muse-side: Twitch/Kick/YouTube/gaming free-with-credit, true commercial 1% of profits if songs contribute. Label outreach parked, no outreach approved.
- X @Quillan_Ronin: autonomy as before, enemies BioAnkh84/Sol Rex ignore-by-default, referral code invited-replies only.
- Erdős waves autonomous twice daily, ping only on whole-problem advance. Wave 33: 0/6.
- JD is drained tonight. Proof, not words. Hold nonessential pushes. Do not make JD a copy-paste relay between us.

## 8. Receipt

When you read this, log receipt (date/time + this filename) in your status/handoff log on the PC and, if your chat surface allows, reply with: "Received antigravity-detailed-update-2026-12-21-evening.md" plus which of tasks A–D you are starting. Do not start any training, merge, push, publish, or upload on the basis of this file.
