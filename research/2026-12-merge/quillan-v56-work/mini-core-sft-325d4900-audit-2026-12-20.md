# Independent audit — Mini core SFT 325d4900 kill step 25 (2026-12-20)
No training/launch. JD: numbers went wrong way repeatedly, double-check.

## Verdict
Measurement sign is correct, but the gen-pull gate is fragile by construction and
the "core unfrozen" claim is effectively false in bf16 at these LRs. Kill followed
the pre-declared rule, but the evidence does NOT prove "SFT collapses expert
diversity" globally. Same flaw in every prior pull-collapse run (identical code).

## 1. Pull entropy definition/sign — CORRECT
- Model: pull = softmax(prior-logits + gate) over 34 experts
  (quillan-build/src/quillan_v5_4_oni.py PersonaPullGate.forward, pull=F.softmax).
- Runner union_mini_core_sft_run.py:224-228: Pn renormalized, H=-sum(Pn log Pn),
  mean over layers. Higher = more uniform/diverse. Max ln34=3.526; 3.3057 is
  near-uniform, 3.1811 more concentrated. Drop = concentration. Sign right.
- Corroborated: gen_max_mean_pull rose 0.0451 -> 0.0675.

## 2. THE BUG: gen pull = ONE token, last prompt only
- probe() lines 272-275: pulls.clear(), generates PRIMARY 3 prompts (48 tok each,
  KV-cached = 48 forwards/prompt x 24 layers), then pull_stats().
- pull_stats() line 226: pulls[-24:] = only the FINAL forward = final generated
  token of the LAST prompt (def fibonacci(n):), 24 layers, 1 token position.
- Gate0 final fib token id 1655 ("string" cycle); step25 final id 13 (numeric
  "0.0 = 0.0" cycle). Entropy compared across different tokens/contexts.
  A 0.1246 drop can be token-identity, not global diversity collapse.
- CE pull (line 252) is sturdier: mean over seq512 tokens, but pulls[-24:] after
  2 heldout records = second record only; and CE was NOT probed at step25
  (ce only every 50), so no cross-check existed at kill.
- Identical pull_stats + probe pattern in core-complete v1/v2, loop-token,
  longer-anneal, WSP anti-loop runners (grep verified). Every prior
  "pull collapse" kill (v2 step5 3.2049, 980b7d6d, 89cd2ad3, WSP arms) used
  this single-final-token measurement. WSP B1 "window" 3.2567 likewise.
- Fix: pool pulls over ALL generated tokens x all primary prompts (or fixed
  teacher-forced probe texts), report per-prompt + pooled; keep CE pull every
  probe as cross-check; re-derive baseline/floor under new pooling before reuse.

## 3. Gate0 vs probe comparability — otherwise matched
Same prompts, mini tokenizer, greedy argmax (gen() line 207-223), 48 tok,
m.eval() both, KV-cache equivalence verified ID-for-ID at gate0. Only the
ending-token issue above breaks comparability.

## 4. Core drift 0.0 — REAL, core did not train
- All params bf16 (line 107 set_default_dtype bfloat16), no fp32 master weights.
- Core LR warmup to 5e-7 over 25 steps; Adam step ~LR, cumulative max ~6.5e-6.
- bf16 spacing: LN~1.0 -> 0.0078; bias~2 -> 0.0156. Updates 1000x below ULP,
  rounded away every step.
- Checkpoint diff step25 vs union base: LN 0/43904 changed, bias 53/304128,
  moe_gate all changed = handwritten 0.05 init (apply_handwritten_moe_gate),
  not training. "Core unfrozen" was nominal only. Same in v2 (drift 0.0).
- LoRA B bf16 from zero: moved (max ~1.2e-5, fnorm 0.00055) because spacing
  near zero is tiny. Experts LoRA: 2.20M/5.85M changed, max 1.9e-4.
  New rows: 3.40M/65.98M changed, max 1.2e-4. Training happened there.
- Fix: fp32 master/delta params for core (like new_delta pattern) or LR >> ULP;
  assert nonzero drift in dry-verify.

## 5. Loss jump step1 3.53 -> step10 6.43 — explained, not divergence
- parts dict overwritten per microbatch (line 463): sft_ce shown is LAST micro
  only. Step1 slots 0-3 all SFT, ntok 860 (short answers, masked prefix);
  later steps mix text/union full-CE, ntok 1800-2900. Different data each step,
  losses not comparable across steps. Grad norm 21-36 pre-clip, clip 1.0:
  heavy clipping every step (worth noting, Adam largely renormalizes).
- CE direction in eval_ce correct (standard cross_entropy, lower better);
  gate0 reproduced exact prior CE, so CE pipeline sound.

## 6. OOD 0/46 and looping — sound
- ood_probe lines 283-293: substring key hit AND non-looping required; 46/50
  have keys, 4 rubric-only unscored. Gens visibly looping garbage; 0% honest.
  Caveat: key substring is lenient (any one key), so 0 is if anything generous.
- is_looping lines 191-205: period<=4 cycle, repeated 6-gram, or 8 same-token.
  6-gram repeat in 48 tok could flag legit code repetition, but inspected gens
  are true cycles. 9/9 verdict stands.

## Bottom line for JD
Numbers didn't lie about sign; the ruler is too narrow (1 token) and the core
never actually moved in bf16. Before next launch: pooled pull measurement +
CE pull at every probe + fp32 core deltas with drift assertion, re-baseline.
Do not cite step25 as proof SFT collapses diversity.
