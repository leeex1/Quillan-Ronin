"""Hand-written answer-format circuit (JD direction 2026-12-18).

Weight-space program #2, following quillan_handwritten_gate pattern:
written constants in code, deterministic, not learned, not merged.
Evaluator: format-circuit report 2026-12-18 (MMLU validation slice).

SPEC (iWSP rebuild test, <=200 words):
Multiple-choice prompts in our evaluator end with the two tokens
"Answer" ":". At exactly that position -- last input token ":" and
second-last "Answer", checked per sequence -- this circuit adds a
written constant vector to the output logits: a uniform boost B to
each of the four letter tokens " A" " B" " C" " D", plus a per-letter
calibration offset c_L. The uniform boost cannot change which letter
ranks first; it only makes a letter the emitted token instead of
prose, removing format loss in generation. The offsets correct the
model's measured marginal letter preference: c_L = -log(p_L) centered
to mean zero, where p_L is the letter-choice share measured on a
visible dev slice, frozen before any evaluation slice is scored.
Everywhere else -- any other last-token pair -- logits are untouched.
No parameters are added; the constants live in config/code. Flag-off
default is exact legacy parity. Dense-pull council behavior is
upstream and unaffected; this circuit only shapes final emission.

Token ids are tokenizer-specific and therefore config, not constants
here: Mini tokenizer " A"=355 " B"=418 " C"=363 " D"=415,
"Answer"=17045, ":"=25 (verified 2026-12-18). Fail loud on bad ids.
"""
import math

import torch

SPEC_WORDS = __doc__.split("SPEC (iWSP rebuild test, <=200 words):")[1] \
    .split("Token ids are tokenizer-specific")[0].split()


def calibration_offsets(letter_counts):
    """Written calibration rule: c_L = -log(p_L), mean-centered.

    letter_counts: 4 non-negative counts of model letter choices on a
    visible dev slice. Laplace smoothing (+1) keeps offsets finite.
    Returns tuple of 4 floats summing to ~0. Deterministic.
    """
    counts = [float(c) for c in letter_counts]
    if len(counts) != 4 or any(c < 0 for c in counts):
        raise ValueError(f"letter_counts must be 4 non-negative, got {counts}")
    total = sum(counts) + 4.0
    raw = [-math.log((c + 1.0) / total) for c in counts]
    mean = sum(raw) / 4.0
    return tuple(r - mean for r in raw)


def format_bias_vector(vocab_size, letter_token_ids, boost=4.0,
                       offsets=(0.0, 0.0, 0.0, 0.0)):
    """Return [vocab] float32 bias: boost+offset at letter ids, else 0."""
    ids = [int(i) for i in letter_token_ids]
    offs = [float(o) for o in offsets]
    if len(ids) != 4 or len(set(ids)) != 4:
        raise ValueError(f"letter_token_ids must be 4 distinct, got {ids}")
    if any(i < 0 or i >= int(vocab_size) for i in ids):
        raise ValueError(f"letter id outside vocab {vocab_size}: {ids}")
    if len(offs) != 4 or not all(math.isfinite(o) for o in offs):
        raise ValueError(f"offsets must be 4 finite floats, got {offs}")
    if not (0.0 <= float(boost) <= 20.0):
        raise ValueError("boost outside [0,20]")
    bias = torch.zeros(int(vocab_size), dtype=torch.float32)
    for i, o in zip(ids, offs):
        bias[i] = float(boost) + o
    return bias


def apply_format_circuit(logits, input_ids, letter_token_ids,
                         trigger_token_ids=(17045, 25), boost=4.0,
                         offsets=(0.0, 0.0, 0.0, 0.0)):
    """Add the written bias at answer positions only.

    logits [B,T,V], input_ids [B,T]. A position t is an answer
    position when input_ids[:,t] == trigger[1] and input_ids[:,t-1]
    == trigger[0]; bias is added to logits[:,t] (predicting the
    token after "Answer:"). Returns new tensor; input untouched.
    Sequences not ending in the trigger pair are bit-identical.
    """
    if logits.dim() != 3 or input_ids.dim() != 2 \
            or logits.shape[:2] != input_ids.shape:
        raise ValueError(f"shape mismatch logits {tuple(logits.shape)} "
                         f"input_ids {tuple(input_ids.shape)}")
    trig = [int(t) for t in trigger_token_ids]
    if len(trig) != 2:
        raise ValueError(f"trigger_token_ids must be 2 ids, got {trig}")
    B, T, V = logits.shape
    if T < 2:
        return logits
    bias = format_bias_vector(V, letter_token_ids, boost, offsets)
    mask = (input_ids[:, 1:] == trig[1]) & (input_ids[:, :-1] == trig[0])
    if not bool(mask.any()):
        return logits
    out = logits.clone()
    add = bias.to(device=logits.device, dtype=logits.dtype)
    out[:, 1:, :] = out[:, 1:, :] + mask.unsqueeze(-1).to(logits.dtype) * add
    return out
