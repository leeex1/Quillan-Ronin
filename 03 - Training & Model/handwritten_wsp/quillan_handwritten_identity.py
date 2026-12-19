"""Hand-written identity/anchor circuit (JD direction 2026-12-18).

Weight-space program #5, following quillan_handwritten_format pattern:
written constants in code, deterministic, not learned, not merged.
Plan: model-finish-plan-v2 FINISH-2 #5 (identity into weights, never
prompt simplification). Identity claimed: Quillan-Ronin, a council-
architecture reasoning model built by CrashOverrideX. No AGI claim.

SPEC (iWSP rebuild test, <=200 words):
Self-reference has a written finite-state spelling circuit. The
identity name tokenizes as five tokens: " Qu" "ill" "an" "-R" "onin".
At an anchor position -- the input ends with a written self-reference
trigger phrase ("I am", " name is", or "You are", exact token
sequences checked per sequence) -- this circuit adds a written boost
B to the first identity token's logit. At continuation positions --
the input ends with a proper prefix of the identity token sequence --
it adds B to the next identity token. Positive bias only: no token
is suppressed, no other position is touched, and sequences with no
anchor or identity prefix are bit-identical. This shapes emission of
the model's own name at exactly the positions where a model states
who it is; it does not write knowledge, beliefs, or capability, and
it makes no claim beyond the name. No parameters are added; constants
live in config/code. Flag-off default is exact legacy parity.
Dense-pull council behavior is upstream and unaffected.

Token ids are tokenizer-specific and therefore config, not constants
here: Mini tokenizer " Qu"=3106 "ill"=492 "an"=270 "-R"=12401
"onin"=155224; triggers "I am"=(40,939), " I am"=(357,939),
" name is"=(1308,382), "You are"=(3575,553) (verified 2026-12-18).
Fail loud on bad ids.
"""
import math

import torch

SPEC_WORDS = __doc__.split("SPEC (iWSP rebuild test, <=200 words):")[1] \
    .split("Token ids are tokenizer-specific")[0].split()

DEFAULT_IDENTITY_TOKEN_IDS = (3106, 492, 270, 12401, 155224)
DEFAULT_ANCHOR_TRIGGERS = ((40, 939), (357, 939), (1308, 382), (3575, 553))


def _validate(vocab_size, identity_token_ids, anchor_triggers, boost):
    ids = [int(i) for i in identity_token_ids]
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError(f"identity_token_ids must be >=2 distinct, got {ids}")
    if any(i < 0 or i >= int(vocab_size) for i in ids):
        raise ValueError(f"identity id outside vocab {vocab_size}: {ids}")
    trigs = [tuple(int(t) for t in trig) for trig in anchor_triggers]
    if not trigs or any(len(t) < 1 for t in trigs):
        raise ValueError(f"anchor_triggers must be non-empty sequences, got {trigs}")
    if any(t < 0 or t >= int(vocab_size) for trig in trigs for t in trig):
        raise ValueError(f"trigger id outside vocab {vocab_size}: {trigs}")
    if not (0.0 <= float(boost) <= 20.0) or not math.isfinite(float(boost)):
        raise ValueError("boost outside [0,20]")
    return ids, trigs


def identity_bias_positions(input_ids, identity_token_ids=DEFAULT_IDENTITY_TOKEN_IDS,
                            anchor_triggers=DEFAULT_ANCHOR_TRIGGERS):
    """Return dict {position_index_in_T: next_identity_token_id} masks.

    Pure token logic, no logits: for each sequence row and position t
    (predicting token t+1 from prefix input_ids[:, :t+1]), decide
    whether the written circuit fires and which identity token it
    boosts. Returns a [B,T] long tensor of boosted token ids, -1 where
    the circuit does not fire. Continuation (identity prefix) takes
    precedence over anchor if both match.
    """
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids must be [B,T], got {tuple(input_ids.shape)}")
    ids = [int(i) for i in identity_token_ids]
    trigs = [tuple(int(t) for t in trig) for trig in anchor_triggers]
    B, T = input_ids.shape
    out = torch.full((B, T), -1, dtype=torch.long)
    rows = input_ids.tolist()
    for b in range(B):
        row = rows[b]
        for t in range(T):
            prefix = row[:t + 1]
            fired = None
            # continuation: prefix ends with identity[:k], 1<=k<len
            for k in range(min(len(ids) - 1, t + 1), 0, -1):
                if prefix[-k:] == ids[:k]:
                    fired = ids[k]
                    break
            if fired is None:
                for trig in trigs:
                    if len(trig) <= t + 1 and tuple(prefix[-len(trig):]) == trig:
                        fired = ids[0]
                        break
            if fired is not None:
                out[b, t] = fired
    return out


def apply_identity_circuit(logits, input_ids,
                           identity_token_ids=DEFAULT_IDENTITY_TOKEN_IDS,
                           anchor_triggers=DEFAULT_ANCHOR_TRIGGERS,
                           boost=9.0):
    """Add written boost B to identity token logits at firing positions.

    logits [B,T,V], input_ids [B,T]. Returns new tensor when the
    circuit fires anywhere; returns logits unchanged (same object)
    when it never fires. Input never mutated.
    """
    if logits.dim() != 3 or input_ids.dim() != 2 \
            or logits.shape[:2] != input_ids.shape:
        raise ValueError(f"shape mismatch logits {tuple(logits.shape)} "
                         f"input_ids {tuple(input_ids.shape)}")
    ids, trigs = _validate(logits.shape[-1], identity_token_ids,
                           anchor_triggers, boost)
    targets = identity_bias_positions(input_ids, ids, trigs)
    if not bool((targets >= 0).any()):
        return logits
    out = logits.clone()
    B, T, V = logits.shape
    for b in range(B):
        for t in range(T):
            tok = int(targets[b, t])
            if tok >= 0:
                out[b, t, tok] = out[b, t, tok] + float(boost)
    return out
