# Qv_J_Ovveride_exe — JD System v2 — strategy preserved in full, score optimized
Simulation at equal strength (Stockfish skill 10 both sides, 16 games each):
- English-Grob shell: 56% | Polish-shell b4/Bb2: 47% | Raw Grob g4: 41% | Raw b4 (earlier): 38% | Baseline 1.e4: 59%
English-Grob preserves the full strategy and scores within noise of baseline vs an unconfusable engine. Against humans, add the confusion dividend the sim cannot measure.

## WHITE — primary shell: English-Grob
1.c4, Nc3, then g4 gambit trigger (vs e5/Nf6/e6 structures). If ...c5: g3/Bg2 fianchetto, b4 break later.
- Gambit: 3.g4 Nxg4 4.Nf3, h3/Rg1 tempo (eval -1.08, practical chaos)
- Second wing: b4/b5 push once Bb2 or Rb1 supports it; b5-push trap vs Nc6 (+1.54 line in Polish shell)
- King: castle kingside ONLY before g4 is played or after g-pawn trades; otherwise central/queenside. Never into the gambit hole.

## WHITE — secondary shell: Polish
1.b4 Bb2, then:
- vs e5/Nc6: b5! push, Bxe5 (+1.27 to +1.54)
- vs d6: e3, c4 break (+0.03)
- vs d5/Nf6: e3, c4 break (-0.93/-1.14), Qa4+ tempo if Bxb4
- vs c5: bxc5 (+0.21)
- g4 second wing delayed to move 4+, supported.

## BLACK — Owen/St George shell
- vs e4: 1...b6 2...Bb7, e6, Bb4 pin; or 1...a6 2...b5 3...Bb7, c5 break (+1.00)
- vs d4: 1...b6 Bb7 e6 Bb4; if c4/d5 structure: Benko ...c5, ...b5 gambit (+0.56 template)
- vs c4/Nf3: ...b6, ...Bb7, ...e6, ...b5 break supported
- REJECTED: immediate ...b5 (+1.91), ...g5 Borg (+2.15), Owen f5 break (+3.14), Na6-b5 early (+3.23)
- King: castle kingside behind e6/Bb7 shell; f7 defended before any flank pawn moves.

## Non-negotiable rules (all phases)
1. Support before second wing pawn.
2. Gambit five-rule gate (attacks something / line opens for placed piece / tempo on recapture / king opposite side / declined still fine).
3. f7/f2 defended before flank moves. Castle by move 10 or when center opens.
4. Counter-threat only if yours lands first ("who lands first?").
5. Pawn finish: cornered king = checks only; flank passer as decoy; promotion stalemate check; king first, pawn second.

## Expected score, honestly
- Vs weaker pool (200-300) at JD's true level: 85-100% in sim.
- Vs equal engine: 47-56% depending on shell — English-Grob is the scoring shell.
- Vs humans equal rating: sim score + confusion dividend (unmeasured, RudeBoy/rapid pool is the instrument).

## Aggression test (equal skill, 16 games/condition)
- System White vs aggressive: 66%, avg 59 moves
- System White vs patient: 62%, avg 66 moves
- System Black vs aggressive: 47%, avg 62 moves
- System Black vs patient: 69%, avg 63 moves
Combined: vs aggressive 56%, vs patient 66%. Slow game verified (avg ~62 moves, many reaching 70-move cap as draws). Punishes aggression as White; as Black early aggression (e4/d4/Qf3) is still the hardest test — f7/king safety gate is the fix. Real-game data same direction: JD scored 29% vs aggressive opponents, 44% vs patient (pre-v2 execution).

## JD design spec (2026-12-20, his words distilled)
- Force them into our slow game/script; confused from opening to close unless they figure out what's coming.
- Opponent should be left with only bad moves until the gambit; impatience/eagerness then makes them grab, by which point JD is developed and has taken material; midgame flips, endgame humiliation.
- Closer: pawn + anything = win, but the pawn delivers checkmate. King support is optional; walking/mobile king stays hard to target and helps endgame.
- Payoff is mid/late game, not opening. Punishes early aggression (White verified 66% vs aggressive; Black early window still leak).

## Black seatbelt variant test (2026-12-20, vs aggressive plans only, 12 games each, equal skill)
Same Owen b6/Bb7 shell, move order only changed:
- Current b6/Bb7: 50% (4W 4D 4L, avg 50 moves) — consistent with 47% aggression test
- Seatbelt b6/e6/Bb7: 54% (4W 5D 3L, avg 55)
- **Nf6 order b6/Nf6/Bb7: 62% (5W 5D 2L, avg 54)** — best; Nf6 hits e4 and develops before Bb7, fewest losses
- e6-first e6/b6/Bb7: 46% (1W 9D 2L, avg 64) — safest but drawish, kills the counterpunch
Candidate rule vs aggressive e4/d4: 1...b6, 2...Nf6, then Bb7/e6. Small sample (12/variant, ±~14%) — promising, not proven; needs more sim volume + RudeBoy/rapid bodies before it replaces the shell outright.
