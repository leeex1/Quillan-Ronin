# Modular 4-donor bind report — 2026-12-19

JD approved config sha256 `7501b6045e332a019f26e239ce5fc6eb71367a0338c681601b4fa8812f2d4a99`, verified exact before execution. No push/publish, originals untouched.

## What ran
Modular knowledge into Quillan Mini geometry (24L/896/4864, vocab 200005, header params 599,064,677 exact, specials 200000–200004 preserved):
- Phi-4 embed delta α0.1 capped 0.35× row norm + FFN gate/up/down neuron-selected, norm-matched blend α0.02
- Llama attention q/k/v/o projected (kv head-selected), norm-matched α0.02
- Falcon embed + lm_head as separate capped deltas α0.05 each (never averaged), exact rows only
- Council seats: Phi-4 0–8, Llama 9–17, BitNet 18–25, Falcon 26–33; lora_A direction seeded α0.02 norm-matched from donor alignment basis, lora_B owner
- Alignment holdout cos: Phi-4 0.9991, Llama 0.7196, BitNet 0.7263, Falcon 0.7781
- Handwritten moe_gate target 0.05 applied after load (config council bound); dense-pull 34
- Experts-only bind: 5,849,088 trainable LoRA, LR 2e-6, 10 steps seq256 CPU, SFT clean records, probes step 0/5/10

Transplant artifact: `donors/quillan_mini_modular4donor.safetensors` sha256 `5e5bc3a73082fa91c9eb7e6005041e0547532428da88febe02002ce52e08e111`

## Gate (declared CPU deviation)
Config stage0 full 32/32 seq512 on GPU; no GPU on VM. Ran frozen slice 2 held + 2 anchor records seq512, same protocol as prior Falcon/merge slices. Slice baseline owner: held CE 5.9394, anchor 5.5617. Not directly comparable to ABC 32-record CE 5.5782/5.4497.

| probe | held CE/PPL | anchor CE | Δheld | Δanchor | looping | pull entropy | max mean pull |
|---|---|---|---|---|---|---|---|
| step0 transplant+gate | 5.8451/345.5 | 5.5291 | −0.0943 | −0.0326 | no | 3.3174 | 0.0534 |
| step5 bind | 5.8473/346.3 | 5.5283 | −0.0921 | −0.0334 | no | 3.3175 | 0.0534 |
| step10 bind | 5.8444/345.3 | 5.5277 | −0.0950 | −0.0340 | no | 3.3172 | 0.0535 |

Raw generation all probes: " to the same case. The reader is not a good thing. I want to" (prompt "The council decides"), finite, non-looping.
Kill criteria (looping / ΔCE>+0.10 / nonfinite / specials / params / pull>0.25): none triggered. Pass Δ≤+0.05: met on slice.
Honest attribution: gate-on alone accounts for most CE delta (gate-off transplant probe held 5.9519/anchor 5.6501, Δ+0.0125/+0.0884 — anchor would fail pass, not kill). Experts bind 10 steps: CE noise (−0.0007 held step0→10), no gain claimed. No donor model-card bar tested (testing parked), no 100% transfer claim.

## Tokenizer union audit (JD question) — GAP CONFIRMED
Config does **not** account for a union tokenizer. Quillan tokenizer is Phi-4 identical: vocab 200,029, merges 199,742, ID mapping and merges identical to Phi-4 (verified). Model embedding vocab is 200,005, so tokenizer specials 200005–200028 (24 tokens incl `<|assistant|>`, `<|user|>`, `<|system|>`) have no embedding rows.

| donor | vocab | merges | exact in Quillan | donor-only (no Quillan ID/row) |
|---|---|---|---|---|
| Phi-4 | 200,029 | 199,742 | 200,029 | 0 |
| Llama | 128,256 | 280,147 | 103,245 | 25,011 |
| BitNet | 128,256 | 280,147 | 103,245 | 25,011 |
| Falcon | 131,072 | 128,810 | 77,988 | 53,084 |

Union of all four + Quillan: 273,648 tokens; 73,619 beyond Quillan. In this run donor-only tokens were dropped from embedding transfer silently by exact-row mapping (Falcon subword fill from prior run not repeated; declared here). Byte alphabet: Quillan has 256 single-char tokens, so donor-only strings remain encodable as subwords/bytes, but they have no own Quillan alphabet ID or embedding row — JD's union-alphabet design is not implemented. Fix requires new config/hash: union vocab (~273,648 + specials reconcile), embedding resize (+73,619×896 ≈ +66M params, breaks no-added-params unless JD approves geometry change), merges union ordering, donor row transplant per new ID.

## Deviations / failures encountered
- CPU slice gate instead of GPU 32/32 (declared above).
- Falcon exact-rows only this run (prior subword fill not repeated).
- First bind attempts: gate overwritten by checkpoint load → expert grad 0; fixed by applying handwritten gate after load. NaN-loss records filtered.
- Bound artifact save initially failed param assert (tied head duplicate in state_dict); fixed to orig-header keys and rerun.

Bound artifact: `donors/quillan_mini_modular4donor_bound10.safetensors` sha256 `8ccf60653cfe6b24f4133f81522e85015b70809d102cf8e0bf54ab45f853231c`, params 599,064,677 exact.

## Verdict
Modular transplant + gate passes slice kill/pass criteria and is generation-safe; bind is neutral at 10 steps. Not adopted, not pushed. Next: JD call on union tokenizer geometry (added params) before base-model finish, full GPU gate, longer bind only on new exact-hash approval.
