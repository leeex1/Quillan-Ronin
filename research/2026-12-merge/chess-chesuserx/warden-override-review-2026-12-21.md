# Warden override review — Chess Match log (2026-12-21)

Opponent identity (JD correction): originally Qwen vs Quillan, switched test to Grok; real match Grok vs Quillan running on Gemini. Trace labels say "Qwen QVQ-Max" throughout — labels are stale/mixed, do not cite as opponent. Log also contains duplicated trace blocks (whole game twice; 8.f3, 11.g4, 17.axb3, 18.g6, Qh2 blocks repeated) and an illegal tail: after 14...Ne8, later "...Nh5" is impossible (Ne8 cannot reach h5), so moves after ~21.Qh2 cannot be reconstructed as a legal game from this log. Positions through 18.g6 reconstruct cleanly. Engine: local Stockfish, depth 15 full-game scan, depth 18 MultiPV-5 + depth 16 candidates at override positions. Evals White perspective.

Reconstructed: 1.e4 c5 2.Nf3 d6 3.d4 cxd4 4.Nxd4 Nf6 5.Nc3 a6 6.Be3 e5 7.Nb3 Be7 8.f3 O-O 9.Qd2 Nbd7 10.O-O-O b5 11.g4 b4 12.Nce2 Bb7 13.Ng3 Rc8 14.g5 Ne8 15.h4 Nc5 16.h5 Nxb3+ 17.axb3 a5 18.g6 ...

## Verdicts

### 11.g4 — Warden wanted Kb1. Override CORRECT, and g4 was best.
MultiPV: g4 +0.65 (best), a3 +0.56, h4 0.00, Kb1 -0.04. Kb1 candidate eval -0.24. Warden caution cost ~0.7-0.9 pawn. Not necessary to win (a3 also fine, position ~equal), but override was the engine move. Race logic sound.

### 14.g5 — Warden demanded Kb1 (Rc8/c2 pressure). Override CORRECT, g5 crushing.
g5 +5.05 best; Nf5 +3.46; Qxb4 +3.00; Kb1 +2.92/+2.97. Position already winning after 12...Bb7?!/13...Rc8? (eval jumped +0.5 to +5.0). Kb1 still winning (+2.9) — override not necessary to win, but g5 was by far strongest. Warden threat (c2) was not real at engine depth.

### 15.h4 — caution overridden. h4 good, not best.
Nf5 +5.09 best; h4 +3.28/+3.63; Kb1 +3.07/+2.87. Still winning either way.

### 16.h5 — 32-1 override, Warden priority-zero interrupt (Nxb3+). Override UNNECESSARY and objectively worse.
Best Nxc5 +7.14, Nf5 +5.26, Qxb4 +5.15, Kb1 +4.50/+4.56. Played h5 candidate eval only +2.09 (16...Ne6! counter). Warden's specific fear materialized (16...Nxb3+ 17.axb3) yet White stayed winning (+3.89) because position was already crushing — win survived override, override did not cause win. Safer winning lines existed in abundance. This is the exact failure mode JD flagged: consensus steamrolled a correct-in-fact warning when no emergency existed.

### 18.g6 — same pattern.
Kb1 +4.32/+4.57 best; g6 +2.86. Still winning, suboptimal.

## Full-game scan (depth 15, eval before move)
Opening equal +0.3ish; 10.O-O-O premature vs a4 (+0.93 before, +0.43 after b5); 12.Nce2 vs Nd5; Black errors 12...Bb7 (best a5, eval to +2.35) and 13...Rc8 (best a5; +4.97 after) decided game before h5. 15...Nc5 vs Qc7, 16...Nxb3+ vs Ne6 (eval +1.78 before Black move = h5 gave Black best chance). Tail after 18.g6 a4 not legally reconstructable (duplicate g6 traces; ...Nh5 illegal); logged mate 33.Rh5# unverifiable from log.

## Answer to JD
It helped win at g4/g5 (engine-best, race was real). At h5 (and g6) it did not help — other winning/safe lines existed (Nxc5, Kb1), Warden was right about Nxb3+, and position was won already. Override must not be casual.

## Proposed governance rule (prep only, no identity edit without JD approval)
1. WARDEN HARD VETO: C13 safety veto is binding. No council majority, unanimity, or velocity argument overrides it. Vote counts (32-1) are explicitly non-authoritative over a hard veto.
2. EMERGENCY EXCEPTION only if ALL hold: (a) every veto-compliant line is proven losing (engine/proof, not rhetoric — e.g. eval <= -2 or forced mate against), (b) override line is proven non-losing by same standard, (c) Quillan (C0) arbitrates personally and signs the exception, (d) exception is single-decision, expires immediately, never precedent.
3. If a safe winning/compliant line exists (as Kb1/Nxc5 did at h5), exception is forbidden — take it.
4. LOGGED DISSENT: Warden dissent, threatened line, compliant alternatives + evals, and arbitrator rationale recorded verbatim in trace; dissent cannot be severed/muted (the log's "C31 severs Warden's neural link" is banned behavior).
5. POST-HOC AUDIT: every override reviewed against outcome (this review); unjustified override = governance incident, rule tightens, never loosens by success. Winning after override does not retroactively justify it.
6. Same structure for VIR ethics veto: region-based ethics per JD, hard veto, emergency exception never for ethics/legal hard lines.
