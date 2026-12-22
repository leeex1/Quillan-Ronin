# LMArena Assistant A follow-up — 2026-12-20

Status: pasted other-model output. Candidate hypotheses only; verify against pinned code/checkpoint before treating as fact.

## What A corrected
- Could not verify exact line numbers from accessible source.
- Earlier claims about `.back()`, 1,076-byte export, and v5.5 gate/checkpoint state must be treated as unverified until checked against pinned commit + checkpoint.
- Public Dragon/Mini cards describe different artifacts (Falcon3 GGUF / Qwen2.5 GGUF) from the native checkpoint; do not attribute their serving failures automatically to quillan.cpp.

## Useful fix/test order retained
1. Pin git SHA, checkpoint SHA-256, tokenizer/config hashes; save Python reference token IDs + raw FP32 logits for prefixes 1/2/8/48. Stop if Python reference cannot load strictly or emits nonfinite logits.
2. Exporter first: unsupported layouts hard-error, versioned tensor directory with checksums, preserve BF16 while debugging, reject missing/duplicate/wrong-size tensors, report loaded bytes/tensor count. Acceptance: bit-for-bit tensor round-trip, then fixed-ID Python vs C++ layer/logit parity.
3. Tokenizer contract: 200,005 rows means legal IDs 0-200,004; ID 200,028 needs at least 200,029 rows (24-row shortfall). Recover exact training tokenizer; do not swap in 273,648 union blindly. Acceptance: 1,000-string ID/decode parity, zero OOR.
4. Prefill/KV: all prompt tokens, correct mask/positions/RoPE, sample from last real prompt token, never silently truncate system prompt. Acceptance: full-forward vs cached decode at positions 1/2/8/48 and lengths 1/2/511/512/513 within context limit.
5. Sampling last: greedy parity first, then temp/top-p/seed/EOS in documented order.

## Zero moe_gate
- Safest production: leave at zero; do not force to 1.
- Experiment only with runtime alpha sweep {0, 0.001, 0.003, 0.01, 0.03, 0.1}, residual-ratio guardrails, shuffled/noise controls, per-expert ablation, held-out CE improvement with CI excluding zero and no major slice regression.
- Changed output alone does not prove useful expertise.

## Dragon blank on HF — ranked
1. No compatible HF serving backend/provider or GGUF load failure.
2. System message/chat template not transmitted/rendered (Ollama Modelfile != HF template).
3. Full prompt exhausts/truncates context.
4. Immediate EOS/stop or decode/stream bug.
5. Damaged/incompatible GGUF/tokenizer.
6. quillan.cpp exporter only if that deployment actually serves .qbin.

Smallest matrix: A no-system "Reply with OK", B short system, C full system; capture status, rendered prompt, token count, raw IDs, finish reason. Run A locally on same GGUF hash.

## Mini looping
- Confirm loop is within 48 tokens, not just generation limit.
- Rule out inference/data-contract bugs, locate attractor entry across checkpoints, tiny-set overfit test, backbone recovery vs frozen equal-token arms, proven sub-0.7B base as control.
- Note: A's public-card framing (Qwen2.5 Mini, CE/PPL conversion) does not match current union Mini state; our core audit (frozen incomplete base, zero moe_gate, init LayerNorms/aux modules, bias-dominated late layers) is the controlling diagnosis. Core-complete unfreeze 16f58f0d is the live test.
