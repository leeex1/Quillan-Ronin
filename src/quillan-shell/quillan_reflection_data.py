#!/usr/bin/env python3
"""ID 22 Synthetic Persona Pretraining -- reflection data-prep helper.

Wires the lane-B reflection pipeline (quillan_p3_losses.persona_example /
continual_replay_mix) to the P1 loss masking (quillan_p1_losses.
reflection_loss_labels / masked_token_nll). Data pipeline only: no persona
embedding, no gate, no parameters.

Mask convention (declared, reconciles lane B + P1 + map row 22):
  persona_example's `loss_mask` is 1 exactly on <assistant> content tokens.
  Map row 22 says "<assistant> loss-masked": those tokens are masked OUT of
  the loss (labels = ignore_index); persona/reflection tokens carry the
  loss. So assistant_mask := loss_mask, labels := reflection_loss_labels.
"""
from typing import Dict, List, Optional, Sequence

import torch

from quillan_p1_losses import masked_token_nll, reflection_loss_labels
from quillan_p3_losses import continual_replay_mix, persona_example

IGNORE_INDEX = -100
REPLAY_FRACTION = 0.05
REPLAY_SEED = 20261216

__all__ = [
    "IGNORE_INDEX", "REPLAY_FRACTION", "REPLAY_SEED",
    "build_reflection_example", "build_reflection_examples",
    "prepare_reflection_batch", "reflection_batch_loss",
    "mix_replay", "prepare_reflection_dataset",
]


def build_reflection_example(persona_text: str, reflection_text: str,
                             assistant_text: str, vocab: Dict[str, int],
                             ignore_index: int = IGNORE_INDEX) -> Dict:
    """One reflection example: input_ids + assistant_mask + P1 labels.

    Fails loud on empty assistant/reflection spans (an example with no
    assistant span or no loss-carrying token is not a reflection example).
    """
    if not assistant_text.split():
        raise ValueError("assistant_text must be non-empty")
    if not reflection_text.split():
        raise ValueError("reflection_text must be non-empty (it carries the loss)")
    ex = persona_example(persona_text, reflection_text, assistant_text, vocab)
    input_ids, assistant_mask = ex["input_ids"], ex["loss_mask"]
    labels = [ignore_index if m else t for t, m in zip(input_ids, assistant_mask)]
    if all(l == ignore_index for l in labels):
        raise ValueError("example has no loss-carrying tokens")
    return {
        "input_ids": input_ids,
        "assistant_mask": assistant_mask,
        "labels": labels,
        "sha256": ex["sha256"],
        "n_assistant_tokens": int(sum(assistant_mask)),
        "n_loss_tokens": int(sum(1 for l in labels if l != ignore_index)),
    }


def build_reflection_examples(records: Sequence[Dict],
                              vocab: Optional[Dict[str, int]] = None) -> List[Dict]:
    """records: dicts with persona/reflection/assistant text keys
    (persona_text/reflection_text/assistant_text also accepted)."""
    vocab = {} if vocab is None else vocab
    out = []
    for r in records:
        out.append(build_reflection_example(
            r.get("persona_text", r.get("persona", "")),
            r.get("reflection_text", r.get("reflection", "")),
            r.get("assistant_text", r.get("assistant", "")), vocab))
    return out


def prepare_reflection_batch(examples: Sequence[Dict], pad_id: int = 0,
                             ignore_index: int = IGNORE_INDEX) -> Dict[str, torch.Tensor]:
    """Pad examples into tensors; labels recomputed through the P1
    reflection_loss_labels (assistant + padding masked) and cross-checked
    against each example's stored labels -- a mismatch fails loud."""
    if not examples:
        raise ValueError("no examples")
    B = len(examples)
    T = max(len(e["input_ids"]) for e in examples)
    input_ids = torch.full((B, T), pad_id, dtype=torch.long)
    assistant_mask = torch.zeros(B, T, dtype=torch.bool)
    attention_mask = torch.zeros(B, T, dtype=torch.long)
    for b, e in enumerate(examples):
        n = len(e["input_ids"])
        if len(e["assistant_mask"]) != n or len(e["labels"]) != n:
            raise ValueError(f"example {b}: mask/labels length != input_ids")
        input_ids[b, :n] = torch.tensor(e["input_ids"], dtype=torch.long)
        assistant_mask[b, :n] = torch.tensor(e["assistant_mask"], dtype=torch.bool)
        attention_mask[b, :n] = 1
    labels = reflection_loss_labels(
        input_ids, assistant_mask=assistant_mask,
        attention_mask=attention_mask, ignore_index=ignore_index)
    for b, e in enumerate(examples):
        n = len(e["input_ids"])
        if labels[b, :n].tolist() != list(e["labels"]):
            raise ValueError(f"example {b}: stored labels != P1 reflection labels")
    return {"input_ids": input_ids, "labels": labels,
            "assistant_mask": assistant_mask, "attention_mask": attention_mask}


def reflection_batch_loss(logits: torch.Tensor, batch: Dict[str, torch.Tensor],
                          ignore_index: int = IGNORE_INDEX) -> torch.Tensor:
    """P1 masked_token_nll over a prepared batch (causal shift inside)."""
    return masked_token_nll(logits, batch["labels"], ignore_index=ignore_index)


def mix_replay(new_examples: Sequence, replay_pool: Sequence,
               replay_fraction: float = REPLAY_FRACTION,
               seed: int = REPLAY_SEED) -> Dict:
    """Deterministic continual replay (default exactly 5% of the mix when
    the pool is large enough; shortfall is reported, never padded with
    duplicates). Same seed + inputs => identical mix order."""
    result = continual_replay_mix(list(new_examples), list(replay_pool),
                                  replay_fraction=replay_fraction, seed=seed)
    result["replay_fraction_requested"] = replay_fraction
    result["seed"] = seed
    result["replay_shortfall"] = bool(
        result["mix"] and abs(result["actual_fraction"] - replay_fraction) > 1e-9)
    return result


def prepare_reflection_dataset(records: Sequence[Dict],
                               replay_records: Optional[Sequence[Dict]] = None,
                               vocab: Optional[Dict[str, int]] = None,
                               replay_fraction: float = REPLAY_FRACTION,
                               seed: int = REPLAY_SEED) -> Dict:
    """Build examples from records, mix in deterministic replay examples."""
    vocab = {} if vocab is None else vocab
    new = build_reflection_examples(records, vocab)
    pool = build_reflection_examples(replay_records, vocab) if replay_records else []
    mixed = mix_replay(new, pool, replay_fraction=replay_fraction, seed=seed)
    mixed["vocab"] = vocab
    return mixed
