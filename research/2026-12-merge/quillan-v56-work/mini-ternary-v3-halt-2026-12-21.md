# Mini ternary v3 HALT — donor merge correction — 2026-12-21

JD correction Dec 21 15:58 EST: donor merge is NOT solved; full-blown merge of all four donors into one new item comes first; training an incomplete merge wastes everything. Halt v3, stop new training launches, preserve checkpoints/hashes, do not burn credits. Merge completion F0–F9 becomes job one, exact-hash JD approval before launch. No adoption/push/publish.

## Halt executed

- V3 training PID 36319 SIGTERM 2026-12-21 21:00:15Z; GPU memory 11517 MiB → 3 MiB; process gone verified.
- Latest logged train step **170**; latest completed probe **150**; latest checkpoint **step150**.
- Colab session `quillan-ternary-core-v3` stopped 21:08Z; **no active sessions**, usage **0.00/hr**, balance **190.73 compute units**.
- No new training launched. No adoption/push/publish. Originals untouched.

## V2 final state

NO PASS. Gate0 B shock **0.0761 nat**; final like-held CE **6.0037**, like-anchor **5.6683**, union-held **6.2393**, union-anchor **5.7402**; pooled pull CE **3.1348**, gen **3.1704**; looping **9/9 mini, 6/6 union**, primary **0/3**, secondary **0/3**; OOD **0.0%, 0/46, 0/50 non-looping**. No bound artifact.
Report: `union-mini-ternary-v2-report-2026-12-21.md`.

## V3 state at halt

Config SHA-256 `ed42b82cbd149e22ff1fb81f049d561ccde7077bec40b9f4c6a0b8e0470ffca1`, branch `fail_fresh`, gate0 arm B shock **0.0761 ≤0.15 PASS**, KD off.

Probe trend (like-held / union-held CE, CE pull / gen pull, looping):
- gate0: 5.9148 / 6.2320, 3.1463 / 3.1721, 9/9, OOD 0.0% 1/50 non-looping
- 25: 5.9238 / 6.2084, 3.1407 / 3.1651, 9/9
- 50: 5.9793 / 6.2369, 3.1357 / 3.1654, 9/9
- 75: 6.0136 / 6.2677, 3.1370 / 3.1666, 9/9
- 100: 5.9994 / 6.2559, 3.1372 / 3.1758, 9/9 + 6/6 union, OOD 0.0% 2/50
- 125: 6.0466 / 6.2871, 3.1358 / gen not restated here, 9/9
- 150: 6.0666 / 6.3163, 3.1367 / 3.1808, 9/9; like-anchor 5.6510, union-anchor 5.7246, trit flips 14 since resume-75 snapshot, core drift norm 0.20118495, ternary audit pass

Probe150 like-held **6.0666** exceeded CE guard threshold **6.0648** for the first consecutive probe; kill required two consecutive. Halt came from JD merge correction, not gate kill.

Deaths/resumes v3: one death during probe100, resumed checkpoint75, repeat 75–100 declared, data-order restart declared.

## Preserved artifacts (local, hash-verified)

- `union-mini-ternary-core-v3-trainable-stageA-step150-halted.safetensors`, 993,767,824 bytes, SHA-256 `51ebba14c88b4c0c9a2e7b8653ff7a5c9cb33b270b05ea52f9efb0d34107455e` (matches remote + ledger)
- `union-mini-ternary-core-v3-halted.jsonl`, SHA-256 `bd090ec82dbc42b6badaf1a26efcf98660852ba7b31d5460d3a821127720790a`
- `ternary_core_v3_halted.log`, SHA-256 `ae6e6998cc36c817399233b51944ed1eafdd889bc1ea55f6a9a4c6a65555b3d2`
- Remote-only checkpoints at halt (session stopped, hashes preserved): step125 `8b1983b05b3c4afd2b92c6823f4e74e51b1c0429189502431dc3ddd934008870`, step75 `dc8f1eb4928931c2d4580733d04ce04056accd513a9216bf05feebf51e0d34fc`, step50 `3949fddaa5ae2615d2d180f3436bbdaee502cb187e3be0f5f929e5caf5b8e77a`

## Credits

- Before v3 venue attempts: 256.72
- At halt command: 190.83; after checkpoint download: 190.73; after stop: **190.73**, usage 0.00/hr, 0 active assignments
- Unresolved anomaly: balance fell 254.91 → 192.70 between ~18:36–19:34 UTC while displayed rate was 1.32/hr and one T4 session was listed; cause not proven from available evidence. Later movement reconciled roughly with displayed rate.

## Next

Merge completion F0–F9 is job one. No training launch without exact-hash JD approval. This halt does not prove merge completion, core capability, OOD generalization, whole-model ternary, modules/prism/oscillator/swarm/governance, Flagship/Dragon, or benchmarks.
