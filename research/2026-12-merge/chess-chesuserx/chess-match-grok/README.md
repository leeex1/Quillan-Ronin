# Quillan vs Grok — Chess Match, separated

Clean reads for AI and humans, separated from `~/workspace/user/files/Chess_MAtch_log.md`.

## Identity / provenance

- White: **Quillan, running on Gemini**
- Black: **Grok**
- Source labels Black “Qwen QVQ-Max” throughout because the match was originally set up as Qwen vs Quillan; JD switched the test to Grok. Labels in traces/story are preserved verbatim and flagged, not silently rewritten.
- Round 1; source header claims winner Quillan, but the logged mate is not legally verifiable (see below).

## Files

- [`moves.md`](moves.md) — verified move table with SAN/UCI/FEN, plus quarantined logged tail.
- [`moves.pgn`](moves.pgn) — legal PGN only, through 18...a4, result `*`.
- [`positions.md`](positions.md) — start + board/FEN after every legal ply.
- [`traces.md`](traces.md) — deduplicated council deliberation traces.
- [`story.md`](story.md) — prologue + narrative chapters, preserved as story.

## Verification counts

- source_lines: 22595
- source_bytes: 1572179
- blocks: 71
- unique: 33
- legal_plies: 36
- positions: 37
- story_chapters: 65

## Deduplication

71 initialization blocks collapse to 33 unique White decisions by opponent-move query + chosen move. The second half repeats the game in cleaner formatting; repeated f3/g4/axb3/Qh2 blocks were removed.

## Illegal / unverifiable tail

Verified legal mainline: **1.e4 … 18.g6 a4** (36 plies). Next logged White block repeats g6. Then fxg6/hxg6/Qh2 cannot be appended without inventing a missing White move or choosing between merged branches. Later **...Nh5 is illegal** because the Black knight is on e8. Therefore the logged continuation through **33.Rh5#** is quarantined in `moves.md`, preserved narratively in `story.md`, and excluded from `moves.pgn`. No moves were invented.
