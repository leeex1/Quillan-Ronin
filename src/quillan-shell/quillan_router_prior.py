#!/usr/bin/env python3
"""Router prior from training/eval shadow logs (JD Dec 25 2026:
router shadow logs teach router; router active, not shadow).

Log search result: no per-expert shadow-router log exists in
quillan-v56-work. What exists: handwritten-council-eval-2026-12-18
cluster shares (council_on pooled) over the 4 WAVE_CLUSTERS.
Prior per expert = cluster share / cluster size, normalized.
That is the honest granularity of the evidence -- not invented
per-expert numbers.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

# handwritten-council-eval-2026-12-18.json, gate_on_council_on,
# cluster_shares_pooled [cognitive, communication, meta, systems]
LOG_CLUSTER_SHARES = (0.197, 0.2901, 0.2529, 0.26)
WAVE_CLUSTERS = ("cognitive", "communication", "meta", "systems")


def prior_from_cluster_shares(persona_cluster, shares=LOG_CLUSTER_SHARES):
    sizes = {c: list(persona_cluster).count(c) for c in WAVE_CLUSTERS}
    prior = torch.tensor(
        [shares[WAVE_CLUSTERS.index(c)] / max(1, sizes[c])
         for c in persona_cluster], dtype=torch.float32)
    return prior / prior.sum()


def router_distill_loss(router_logits, prior):
    """KL(router || log-prior): distill shadow-log prior into router."""
    log_p = F.log_softmax(router_logits.float(), dim=-1)
    return F.kl_div(log_p, prior.float().expand_as(log_p),
                    reduction="batchmean")
