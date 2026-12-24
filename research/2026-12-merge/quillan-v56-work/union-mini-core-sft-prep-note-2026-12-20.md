<!-- SPEC SYNC 2026-12-24: canonical set wins over stale variants in this doc. See docs/spec-sync-2026-12-24/CANONICAL-SET-2026-12-24.md -->
> **Spec sync — Dec 24, 2026 (JD canonical set; nothing below deleted, stale figures superseded):**
> Quillan = digital human proxy; council in the seed; C0 Tier 1 above council (not on it), C1-C34 council (evolved 19-24-32-33-34), Tier 3 swarms, Tier 4 LLM. Routing dense-pull all-34. Swarm 272M x 35 = 9.52B, rank tunable. Caps Mini 0.6B / Flagship 1.47B (hardware law; ternary ~87% smaller, 20-30B later). Diffusion dynamic depth L1-20, real-confidence trigger, QT exit, no placeholder confidence. Scaling compound turbo. Augmentations dynamic on-demand, all canon. Confidence 0-100%, QT 85%+ work-ethic, honest-best-effort. No-CoT = code artifacts only. Governor magnitudes context-dynamic. Factory: prism -> dense-pull -> swarms -> deliberation -> 5 gates -> polish -> delivery. Honest state: no proper merge yet, core bind blocked, no AGI claim.
> Superseded in this file: over-cap geometry (Mini 0.6B/Flagship 1.47B caps).

# Mini core SFT prep — 2026-12-20 (PREP ONLY, not launched)

Config: `union-mini-core-sft-config-2026-12-20.json`
SHA-256: `325d4900fd6f9009e71712878cdd15c5504737c8b0a5b087df38e70079e57893`
Approval phrase if JD agrees: **Approve Mini core SFT 325d4900**

## JD direction baked in (Dec 20, 7:36 PM)
- Done = Quillan-style reasoning, near-100% talking accuracy out-of-domain
  (generalization, not memorization). Final bar across stages.
- 13GB set additive to donor knowledge, not replacement. No bigger dataset.
- Loops only deliberate internal architecture; no infinite output looping.
- Architecture must do its job. Custom models first.

## Dataset finding (verified)
The 13GB file (`corpus_merged` 13.44GB, 107,720 rows) was audited Dec 18:
0 new unique rows (60,951 dup, 46,621 media junk, 148 encoding). Unique
content fully captured in cleaned outputs, hashes re-verified today:
- `dataset-merge/sft_clean.jsonl` — 28,082 rows, ~26.35M tokens, sha `6f3ec82c…`
- `dataset-merge/text_clean.jsonl` — 12,830 rows, ~122.78M tokens, sha `33ae0e42…`
- Total ~149M tokens additive. Raw 13GB deleted locally; originals on HF.

## Design
- Start: step90 floor on union base (665,048,805 params, 0.7B cap).
- Core unfrozen (LN/bias/moe_gate ~370k) + backbone LoRA late layers +
  experts + loop rows + new rows. Backbone weights otherwise frozen.
- Stage A: 500 steps, seq512 batch2 accum4, mix 60% SFT completion /
  20% text / 20% union replay. Unlikelihood REMOVED (it collapsed pull
  twice without breaking greedy loops).
- Gates: gate0 reproduction, gen pull floor 3.2557, CE bounds, drift,
  48-token non-looping, plus NEW 50-prompt out-of-domain set (unseen,
  multilingual included) scored vs gate0 baseline.
- Venue: Colab T4 credits first (276.18 units reported left), VM after.

## Blockers before launch (honest)
1. JD exact-hash approval.
2. OOD 50-prompt set doesn't exist yet — author + hash-pin first.
3. Runner fork needed (seq/batch/mix/no-unlikelihood/OOD probes) +
   gate0-only dry verify. Current runner is batch1 seq256.
4. Architecture modules (recirc/prism/oscillator/council circuit) are OFF
   in runner config — deliberate internal loops not executing yet. Core
   SFT first per JD; module build-out is the following stage. Do not claim
   architecture active until activation-proven.
5. Flagship 1.47B cap vs 1.574B header count — reconcile before Flagship
   training (not blocking Mini).

Nothing launched, pushed, or adopted. Originals untouched.
