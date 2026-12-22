# Union tokenizer modular bind report — 2026-12-19

JD approved config sha256 `74a59c4aa441afe5d55fffc657584bf422bc9a8a7d8367a78de839f8a9c9cbfb`, verified exact before execution. No push/publish, originals untouched.

## Stage 0 — union tokenizer PASS
- Union vocab **273,648** own Quillan IDs; existing 0–200,028 preserved, new 200,029–273,647 donor-priority (phi4>llama>bitnet>falcon) then donor ID.
- Coverage 100% all donors, zero dropped: Phi-4 200,029/200,029, Llama 128,256/128,256, BitNet 128,256/128,256, Falcon 131,072/131,072.
- Merges union 431,397 (Quillan/Phi-4 first, then llama/bitnet/falcon rank order, deduped).
- Roundtrip pass on 4 texts + 8 donor-only samples (decode exact; some donor-only strings encode as subwords where added-token/merge order splits, but every donor token has own ID/row).
- Artifacts: `union-tokenizer.json`, `union-tokenizer-id-maps.json`.

## Stage 1 — resized transplant PASS (params)
- Started from approved 7501b604 modular transplant artifact (`5e5bc3a7…`, same recipe weights), embedding resized 200,005→273,648 rows.
- New rows by primary donor: Phi-4 24 (rowless specials), Llama 25,011, BitNet 3, Falcon 48,605; other-donor capped α0.05 deltas BitNet 25,008 rows, Falcon 4,479 rows. Falcon embed/head separate α0.05, never averaged. Norm-matched to owner median row norm 1.8964. Specials 200,000–200,004 exact preserved. Missing-owner rows: 0.
- Alignment holdout cos: Phi-4 0.999, Llama 0.7235, BitNet 0.7306, Falcon 0.7877.
- **Params 665,048,805 exact ≤ 700,000,000 PASS** (0.665B under JD 0.7B Mini limit). Live params 662,221,883 (dead-param gap same as prior).
- Artifact: `donors/quillan_mini_union273648_modular4donor.safetensors` sha256 `487e3db43d3eaeadb9fb9945a99368651fec325056263d7a4d3f8ec31b99dc92`.
- Deviation declared: model code freezes VOCAB_SIZE=200005; runner-only monkeypatch to 273648, originals untouched. Permanent geometry change needs code/config update on JD approval.

## Stage 2 — gate0 FAIL, kill criteria triggered, bind NOT run
Declared CPU slice deviation: 2 held + 2 anchor seq512 (config GPU 32/32; no GPU on VM), same slice as prior binds. Slice baseline held 5.9394 / anchor 5.5617; prior modular bind 5.8444 / 5.5277.

| probe | held CE/PPL | anchor | Δheld | Δanchor | looping | pull ent | max pull |
|---|---|---|---|---|---|---|---|
| step0 union | **6.3120/551.2** | **5.6715** | **+0.3726** | **+0.1098** | **yes (fibonacci)** | 3.3134 | 0.0538 |

Raw generations:
- "The council decides" → " to the same case. The reader is not a good thing. I want to" (non-looping, identical to prior bind)
- "The capital of France is" → " the *The *The* (1980) is the *The *The" (repetitive)
- "def fibonacci(n):" → " { \"string\": \"string\": …" (looping, kill)

Kill criteria triggered: ΔCE > +0.10 held and anchor, generation looping. Per config, experts+new-row bind was **not** run. Finite logits, specials exact, params exact, coverage 100%, roundtrip pass, pull within bounds.

## Diagnosis (measured pattern, not proven cause)
Existing-row generations unchanged on council prompt, so backbone/transplant intact. CE regression is consistent with 73,643 new tied-head rows at full median norm competing in softmax: probability mass stolen from existing tokens on every position, plus repetitive new-row attractors. Fix candidates for next exact-hash config (JD call): (a) new-row norm scaled down (e.g. 0.1–0.35× median) then bind grows them; (b) logit bias/mask for new rows during gate, annealed in bind; (c) untie head for new rows only — geometry change, params recount. No fix run without new approval.

## Verdict
Union alphabet/IDs/coverage/params: **done and verified**. Union model gate: **FAIL at step0, killed per config, not adopted, not pushed.** Next: JD pick fix (a/b/c), new exact-hash config, rerun gate+bind.
