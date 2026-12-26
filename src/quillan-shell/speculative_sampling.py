#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exact speculative sampling (Leviathan et al. 2023, "Fast Inference from Transformers
via Speculative Decoding"; Chen et al. 2023, "Accelerating LLM Decoding with Speculative
Sampling").

Given a draft distribution q and a target distribution p over the vocabulary, a token x ~ q
is accepted with probability min(1, p(x)/q(x)).  On the first rejection a replacement token
is drawn from the residual distribution  norm(max(0, p - q)).  If every drafted token is
accepted, one extra "bonus" token is drawn from the target's next-position distribution.
The marginal distribution of every emitted token is exactly p -- this is lossless.

This module is pure torch with no model imports so the math can be unit-tested directly.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch


def filtered_probs(
    logits: torch.Tensor, temp: float = 1.0, top_k: int = 0, top_p: float = 1.0
) -> torch.Tensor:
    """Temperature / top-k / top-p filtered probabilities over the last dim.

    The SAME function must be applied to draft and target logits; otherwise the
    losslessness guarantee does not hold for the filtered target distribution.
    """
    x = logits.float() / max(1e-5, float(temp))
    if top_k and top_k > 0 and top_k < x.size(-1):
        kth = torch.topk(x, top_k, dim=-1).values[..., -1:]
        x = x.masked_fill(x < kth, float("-inf"))
    probs = torch.softmax(x, dim=-1)
    if top_p is not None and 0.0 < top_p < 1.0:
        sp, si = torch.sort(probs, dim=-1, descending=True)
        csum = sp.cumsum(dim=-1)
        drop = csum - sp > top_p  # keep the token that crosses the threshold
        sp = sp.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter_(-1, si, sp)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return probs


def speculative_accept(
    draft_tokens: List[int],
    q_probs: torch.Tensor,
    p_probs: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> Tuple[List[int], int]:
    """Run the accept/reject rule for one speculative block.

    Args:
        draft_tokens: gamma tokens sampled from q.
        q_probs: [gamma, V] draft distributions that produced draft_tokens.
        p_probs: [gamma + 1, V] target distributions; row i scores draft position i and
            row gamma is the bonus position after all drafted tokens.
    Returns:
        (emitted_tokens, n_accepted) where len(emitted_tokens) is between 1 and gamma + 1.
    """
    gamma = len(draft_tokens)
    if q_probs.shape[0] != gamma or p_probs.shape[0] != gamma + 1:
        raise ValueError(
            f"shape mismatch: gamma={gamma} q={tuple(q_probs.shape)} p={tuple(p_probs.shape)}"
        )
    out: List[int] = []
    for i, tok in enumerate(draft_tokens):
        p_x = float(p_probs[i, tok])
        q_x = float(q_probs[i, tok])
        r = float(torch.rand((), generator=generator))
        if q_x > 0.0 and r < min(1.0, p_x / q_x):
            out.append(int(tok))
            continue
        resid = (p_probs[i] - q_probs[i]).clamp(min=0.0)
        z = float(resid.sum())
        dist = resid / z if z > 1e-12 else p_probs[i]
        out.append(int(torch.multinomial(dist, 1, generator=generator)))
        return out, i
    out.append(int(torch.multinomial(p_probs[gamma], 1, generator=generator)))
    return out, gamma
