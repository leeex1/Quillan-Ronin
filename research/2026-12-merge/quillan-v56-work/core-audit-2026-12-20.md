# Core audit — frozen incomplete base? (2026-12-20, CPU slice, no training)

JD hypothesis: "we froze an incomplete base and thats why looping... check into
the core and see if you can find the looping failure same way astra 6.2 did
with qwen 0.6b"

## Astra record found
Workspace: `lineage/callout-posts-verified-2026-12-18.md:22` — "Sparks of
Weight-Space Programming" (MIT CSAIL, Nov 2 2026, blog): GPT-6 Astra edits
Qwen3.5-0.8B, 0.016% of weights, MATH-500 7.9→48.1. That is sparse
weight-space editing of a *complete, converged* donor — not a looping fix
per se, and no Qwen donor exists in `donors/` (phi4/llama/falcon/bitnet only).
Transferable lesson: tiny, targeted weight edits can unlock a base that
looks broken — IF the base underneath is complete. Ours may not be.

## Audited artifact
`donors/quillan_mini_union273648_modular4donor.safetensors` (487e3db4…),
7,481 tensors, 665,048,805 params, hidden 896, 24 layers. Streamed CPU
numpy audit (BF16), no training. Modular pre-union artifact identical
except wte rows (599,064,677; align_cos phi4 0.9991, llama 0.7196,
bitnet 0.7263, falcon 0.7781 — backbone is essentially a Phi-4 slice).

## Evidence FOR incomplete/frozen base
1. **moe_gate exactly zero in base**: `model.h.{0..23}.moe.moe_gate.weight`
   [1,896] and `.bias` — 48/48 tensors max-abs 0. Council gate exists only
   as runner handwritten override 0.05, frozen in every run. Experts pull
   through a gate the checkpoint itself never learned.
2. **LayerNorms at init**: all ln_1/ln_2 rms 0.999–1.001, max |w−1| ≤0.0156
   (BF16 quantization of 1.0). 48 LN tensors never trained. ln_f rms 0.645
   (trained/sliced) — inconsistent with per-layer LNs.
3. **64 aux modules at init std**: non-backbone weights rms 0.018–0.022
   (= initializer_range 0.02) with zero biases: agentic, ccrl, cluster/
   complexity/gumbel routers, covenant, distill, dqso, e_ice, humility,
   ingest_gate, mamba_ssm, marta, mind_humility, mistral_gqa,
   mixture_of_depths (24), paradox, prompt_ware, q1/q2 bridges,
   quillan_comm/finalizers, tristack gates. Plus `model.recirc_proj.weight`
   exactly zero. These are declared architecture, untrained in checkpoint.
4. **Bias/weight norm mismatch (sliced donor)**: attn.c_attn.weight rms
   0.010–0.019 (layer23: 0.0031) vs c_attn.bias rms 0.44–2.66;
   moe.c_fc.weight [9728,896] rms 0.0047–0.0155 vs c_fc.bias rms
   0.19–0.69, layer22 1.55, layer23 2.39. Generation is bias-dominated
   in late layers — a plausible attractor mechanism: large constant
   offsets, small input-dependent weights → same tokens regardless of
   context = looping/mumbo-jumbo.
5. **Union embedding rows synthetic-uniform**: wte rows 200005–273648
   rms exactly 0.0633–0.0634 every row (vs 0.09–0.24 native rows) —
   scaled-mean init, not donor rows, despite 100% coverage claim being
   about token IDs. New-row training is repairing init, not transplant.
6. **Expert/swarm tensors near-init**: experts lora_A/B rms ~0.003,
   swarm.A/B rms 0.00067 identical all experts/layers, clone_coupling
   0.1001 constant. Prism w_gate rms 0.0013–0.0018.

## Evidence AGAINST (base not simply dead)
- Attn c_proj rms 0.023–0.088, moe c_proj 0.031–0.149: real trained/sliced
  structure. CE 5.84 like-for-like, coherent fragments, factorial broke
  free in loop-token run. Generative core works; it's incomplete around
  and inside it (LN, gate, biases, aux), and every run froze exactly
  those parts (experts+new rows+loop rows only; backbone/LN/bias/gate
  frozen).

## Verdict
JD hypothesis substantially supported: we froze an incomplete base.
Looping plausibly lives in bias-dominated late layers + untrained LN +
zero gate, none of which any run was allowed to move. Astra lesson
applies inverted: sparse edits work on complete bases; first complete
the core (LN/bias/gate), then sparse WSP edits have something to unlock.

## Proposed fix (prep only, exact-hash, NOT launched)
`union-core-complete-unfreeze-config-2026-12-20.json`
sha256 `16f58f0d1636152ccfdcba727bb0e225fb12e658aef96db2ccf7f28c2b8b2dc9`
= backbone-LoRA/gen-pull-rederived config 3961a0f4 + core unfreeze:
all ln_1/ln_2/ln_f, attn/mlp biases, moe_gate (init at handwritten 0.05)
trainable at LR 5e-7, drift kills declared. Same gates, cap, geometry.
Approval phrase: "Approve core-complete unfreeze 16f58f0d".
Pre-declared failure: still 9/9 healthy → hypothesis insufficient,
attractors in sliced attn/mlp weights, next larger SFT/WSP anti-loop.
