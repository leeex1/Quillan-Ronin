#!/usr/bin/env python3
"""Pipeline handoff attention (JD Dec 25 2026).

JD: right attention TYPE at each handoff, not just placement;
intake-to-output every pipeline layer attention active; fusion
spread, not every layer; spiking sparse (brain-like: sparse firing
patterns, not everything on 24/7).

Audit of prior forward (build copy):
- Prism: 9 facets collapsed by internal mean inside
  NineVectorPrismDecomposition; no attention before prism (1->9
  expansion missing), no pooling attention after (9->1 was a mean).
- Before council: PersonaPullGate is an MLP gate, not dispatch
  cross-attention to expert slots.
- Council<->swarm: low-rank A/B/C/D algebra both directions; no
  broadcast attention parent->clones, no reverse-funnel pooling
  attention clones->parent. Swarm isolation was implicit.
- Council->Quillan: pull/AQCS combine, no Quillan-query
  cross-attention arbitration over council states.
- Backbone attention (MLA/SSM) runs every layer; handoff/fusion
  attention belongs spread at fusion layers only.

Handoff types implemented here (all spiking-sparse: softmax weights
thresholded to firing spikes with straight-through gradient, dense
floor where canon requires dense-pull):
1. pre_prism_expansion   1->9   broadcast cross-attention:
   token query attends 9 learned facet slots (narrow->wide).
2. post_prism_pooling    9->1   reverse-funnel gated pooling:
   token query pools facet tokens (wide->narrow).
3. council_dispatch      1->34  routing cross-attention: token
   query attends expert slots -> pull bias (dense floor kept).
4. council_to_swarm      1->C   broadcast cross-attention per
   expert: parent query attends own clone slots (narrow->wide,
   parent-only isolation: clones built from own swarm params).
5. swarm_to_parent       C->1   spiking reverse-funnel pooling:
   parent query pools only firing clone tokens (wide->narrow).
6. council_to_quillan    34->1  arbitration cross-attention:
   Quillan/token query attends council states, pull as prior bias.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def spiking_weights(logits, spike_threshold=1.0, floor=0.0):
    """Softmax -> threshold spikes (STE grad). logits [..., K].

    A slot fires when its weight exceeds spike_threshold/K (above
    uniform). Non-firing weights are zeroed (plus optional dense
    floor), firing weights renormalized. At least the max fires.
    Returns (weights, spike_rate)."""
    k = logits.size(-1)
    w = F.softmax(logits.float(), dim=-1)
    thresh = spike_threshold / k
    mask = (w > thresh).float()
    # guarantee at least one spike (the max)
    max_mask = torch.zeros_like(w)
    max_mask.scatter_(-1, w.argmax(dim=-1, keepdim=True), 1.0)
    mask = torch.maximum(mask, max_mask)
    hard = w * mask
    hard = hard / hard.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    if floor > 0:
        hard = (1.0 - floor) * hard + floor / k
    # straight-through: forward hard spikes, backward softmax grad
    out = w + (hard - w).detach()
    return out, float(mask.detach().mean().item())


class _LowRankCrossAttention(nn.Module):
    """Query [...,H] attends slots [K,H] (shared) or values [...,K,H]."""

    def __init__(self, hidden_dim, n_slots, rank=16, spike_threshold=1.0,
                 floor=0.0, mode="slots"):
        super().__init__()
        # mode: slots (learned slot K/V), values (caller values),
        # logits (caller uses q/k only). Only needed params exist,
        # so every parameter receives gradient.
        self.mode = mode
        self.hidden_dim, self.n_slots, self.rank = hidden_dim, n_slots, rank
        self.spike_threshold = float(spike_threshold)
        self.floor = float(floor)
        s = 1.0 / math.sqrt(hidden_dim)
        self.q_down = nn.Parameter(torch.randn(hidden_dim, rank) * s)
        self.k_down = nn.Parameter(torch.randn(hidden_dim, rank) * s)
        if mode == "values":
            self.v_up = nn.Parameter(
                torch.randn(rank, hidden_dim) * 0.25 / math.sqrt(rank))
        if mode in ("slots", "logits"):
            self.slot_keys = nn.Parameter(
                torch.randn(n_slots, hidden_dim) * s)
        if mode == "slots":
            self.slot_values = nn.Parameter(
                torch.randn(n_slots, hidden_dim) * s)
        self.last_spike_rate = 0.0

    def attend(self, query, values=None, prior_bias=None):
        """query [...,H]; values [...,K,H] or None for slot values.
        Returns (out [...,H], weights [...,K])."""
        q = query.float() @ self.q_down.float()          # [...,R]
        if values is None:
            keys = self.slot_keys.float()                # [K,H]
            k = keys @ self.k_down.float()               # [K,R]
            logits = torch.einsum("...r,kr->...k", q, k)
            logits = logits / math.sqrt(self.rank)
            if prior_bias is not None:
                logits = logits + prior_bias.float()
            w, rate = spiking_weights(logits, self.spike_threshold,
                                      self.floor)
            out = torch.einsum(
                "...k,kh->...h", w, self.slot_values.float())
        else:
            k = values.float() @ self.k_down.float()     # [...,K,R]
            logits = torch.einsum("...r,...kr->...k", q, k)
            logits = logits / math.sqrt(self.rank)
            if prior_bias is not None:
                logits = logits + prior_bias.float()
            w, rate = spiking_weights(logits, self.spike_threshold,
                                      self.floor)
            v = (values.float() @ self.q_down.float()) @ self.v_up.float()
            # residual value path: pooled values + low-rank transform
            out = torch.einsum("...k,...kh->...h", w, values.float() + v)
        self.last_spike_rate = rate
        return out.to(query.dtype), w


class PipelineAttentionHandoffs(nn.Module):
    """All six handoff attentions for one fusion layer."""

    def __init__(self, hidden_dim, num_experts=34, n_facets=9,
                 clone_slots=16, rank=16):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.clone_slots = clone_slots
        # 1->9 expansion: sparse facet firing
        self.pre_prism = _LowRankCrossAttention(
            hidden_dim, n_facets, rank, spike_threshold=1.0, mode="slots")
        # 9->1 reverse-funnel pooling over facet tokens
        self.post_prism = _LowRankCrossAttention(
            hidden_dim, n_facets, rank, spike_threshold=1.0,
            mode="values")
        # 1->34 dispatch: dense floor (dense-pull canon, all > 0)
        self.dispatch = _LowRankCrossAttention(
            hidden_dim, num_experts, rank, spike_threshold=1.0,
            floor=0.10, mode="logits")
        # parent->clones broadcast; clones->parent spiking pooling
        # (higher threshold = sparser firing, brain-like recall)
        self.to_swarm = _LowRankCrossAttention(
            hidden_dim, clone_slots, rank, spike_threshold=1.0,
            mode="logits")
        self.from_swarm = _LowRankCrossAttention(
            hidden_dim, clone_slots, rank, spike_threshold=1.5,
            mode="values")
        # 34->1 arbitration, pull prior, dense floor
        self.to_quillan = _LowRankCrossAttention(
            hidden_dim, num_experts, rank, spike_threshold=1.0,
            floor=0.10, mode="values")
        # Clone slot gates over swarm rank dim. PARAM-NEUTRAL fix
        # (exact total-param assert): shape stays [clone_slots, 64]
        # for every swarm_rank; swarm_handoff expands it to any R
        # (slice for R<=64, linear interpolate for R>64, e.g. Mini
        # R=77 / Flagship R=123) instead of gate[:, :R] crashing /
        # mismatching when R>64. Zero param delta, no wiring change
        # needed in the main model.
        self.clone_gate = nn.Parameter(
            torch.randn(clone_slots, 64) * 0.1)
        self.telemetry = {}

    def clone_gate_for_rank(self, rank):
        """clone_gate [C,64] -> [C,rank] for ANY rank>=1.

        R<=64: exact legacy slice gate[:, :R] (bit-identical to the
        old behaviour where it worked). R>64: linear interpolation
        of the existing 64 gate values across R (align_corners, so
        endpoints are the learned first/last values; every gate
        parameter receives gradient). No new parameters."""
        rank = int(rank)
        if rank < 1:
            raise ValueError(f"swarm rank must be >= 1, got {rank}")
        gate = self.clone_gate.float()
        if rank <= gate.size(-1):
            return gate[:, :rank]
        return F.interpolate(
            gate.unsqueeze(0), size=rank, mode="linear",
            align_corners=True).squeeze(0)

    # -- 1->9 / 9->1 -------------------------------------------------
    def pre_prism_expansion(self, x):
        """x [B,T,H] -> conditioned x (narrow->wide facet broadcast)."""
        out, w = self.pre_prism.attend(x)
        self.telemetry["pre_prism_spike_rate"] = self.pre_prism.last_spike_rate
        return x + out

    def post_prism_pooling(self, x, facets):
        """x [B,T,H], facets [B,T,9,H] -> pooled [B,T,H] (9->1)."""
        out, w = self.post_prism.attend(x, values=facets)
        self.telemetry["post_prism_spike_rate"] = \
            self.post_prism.last_spike_rate
        return out

    # -- 1->34 dispatch ----------------------------------------------
    def council_dispatch_bias(self, flat_x):
        """flat_x [BT,H] -> dispatch bias [BT,34] for pull logits."""
        q = flat_x.float() @ self.dispatch.q_down.float()
        k = self.dispatch.slot_keys.float() @ self.dispatch.k_down.float()
        logits = torch.einsum("nr,er->ne", q, k) / math.sqrt(
            self.dispatch.rank)
        w, rate = spiking_weights(logits, self.dispatch.spike_threshold,
                                  self.dispatch.floor)
        self.telemetry["dispatch_spike_rate"] = rate
        # log-weight bias: firing experts boosted, floor keeps dense
        return (w.clamp_min(1e-9).log() * 0.1).to(flat_x.dtype)

    # -- council <-> swarm -------------------------------------------
    def swarm_handoff(self, experts, contrib, flat_x):
        """Per-expert broadcast+pooling, parent-only isolation.

        experts: CouncilExpert list (own swarm params each).
        contrib: [E,BT,H] expert contributions; flat_x [BT,H].
        Returns refined contrib [E,BT,H]. Clone tokens for expert e
        are built ONLY from expert e's swarm A/B and parent state;
        no cross-expert mixing anywhere in this handoff."""
        E, BT, H = contrib.shape
        parent = flat_x.unsqueeze(0) + contrib           # [E,BT,H]
        A = torch.stack([e.swarm.A for e in experts]).float()  # [E,H,R]
        Bm = torch.stack([e.swarm.B for e in experts]).float()  # [E,R,H]
        R = A.size(-1)
        z = torch.einsum("enh,ehr->enr", parent.float(), A)     # [E,BT,R]
        gate = self.clone_gate_for_rank(R)                      # [C,R]
        # broadcast: parent query -> clone slots (attention weights
        # over slots, shared slot keys; values are own clone tokens)
        clone_z = z.unsqueeze(2) * (1.0 + torch.tanh(gate)).view(
            1, 1, self.clone_slots, R)                          # [E,BT,C,R]
        clones = parent.float().unsqueeze(2) + torch.einsum(
            "encr,erh->ench", clone_z, Bm)                      # [E,BT,C,H]
        # to_swarm broadcast weights (parent attends clone slots)
        q = parent.float() @ self.to_swarm.q_down.float()
        k = self.to_swarm.slot_keys.float() @ self.to_swarm.k_down.float()
        logits = torch.einsum("enr,cr->enc", q, k) / math.sqrt(
            self.to_swarm.rank)
        w_b, rate_b = spiking_weights(logits, self.to_swarm.spike_threshold)
        broadcast = torch.einsum("enc,ench->enh", w_b, clones)
        # from_swarm reverse-funnel spiking pooling: parent query
        # pools firing clone tokens only
        pooled, w_p = self.from_swarm.attend(
            parent.reshape(E * BT, H),
            values=clones.reshape(E * BT, self.clone_slots, H))
        pooled = pooled.reshape(E, BT, H)
        self.telemetry["to_swarm_spike_rate"] = rate_b
        self.telemetry["from_swarm_spike_rate"] = \
            self.from_swarm.last_spike_rate
        refined_parent = parent + 0.1 * (broadcast - parent) \
            + 0.1 * (pooled - parent)
        return (refined_parent - flat_x.unsqueeze(0)).to(contrib.dtype)

    # -- 34->1 arbitration -------------------------------------------
    def council_to_quillan(self, flat_x, e_all, pull):
        """flat_x [BT,H], e_all [E,BT,H], pull [BT,E] -> [BT,H]."""
        values = e_all.permute(1, 0, 2)                  # [BT,E,H]
        prior = pull.float().clamp_min(1e-9).log()
        out, w = self.to_quillan.attend(flat_x, values=values,
                                        prior_bias=prior)
        self.telemetry["to_quillan_spike_rate"] = \
            self.to_quillan.last_spike_rate
        return out


# Public alias: intake/output stages use the same spiking
# cross-attention primitive with their own slot sets.
SpikingCrossAttention = _LowRankCrossAttention
