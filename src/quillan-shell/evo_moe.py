#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EvoMoE (2505.23830) — Expert Evolution & Individualized Micro-Agent Swarm for 34 Council (HNMoE)
=================================================================================================
Enforces the Canonical Sovereign Council & Swarm Laws across all 34 Council Members:
  - Law 2: All 34 Council members debate queries using their own micro-agent
           swarms. Phase 3: MoDSE pair ranks (17 pairs r1+r2=2*rank, sum rank
           == 34*rank, param-neutral). Legacy 8/24/48 groups summed rank 928
           vs declared budget 136 -- scale-up, removed.
  - Law 3: Each Council member configures its swarm via parent projection W1 [r, D] and
           individualizes each micro-agent m in 0..r-1 via distinct phase/diversity gates.
  - Law 4: Each micro-agent path is incorporated by the parent Council member via W2 [D, r]
           to form that Council member's proposal e_all [BT, 34, D].
  - Law 5: All 34 Council proposals report back to Quillan Core via Throne pull consensus.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

_ENV_VEC = os.environ.get("QUILLAN_EVOMOE_VECTORIZED", "").strip()


def _default_vectorized() -> bool:
    if _ENV_VEC:
        return _ENV_VEC.lower() in ("1", "true", "yes", "on")
    return True


class EvoMoE(nn.Module):
    """Heterogeneous Council experts: MoDSE pair ranks, dense-pull only.
    Pull distribution is sole gating (no shadow router averaging, Phase 3)."""

    PAD_WASTE_LIMIT = 8.0

    def __init__(self, hidden_dim=2048, n_experts=34, rank=4):
        super().__init__()
        self.n_experts, self.hidden_dim = n_experts, hidden_dim
        from quillan_dense_pull import pair_rank_schedule
        self.ranks = pair_rank_schedule(n_experts, rank)
        # contiguous groups of equal rank for batched einsum
        self.groups = []
        lo = 0
        for i in range(1, n_experts + 1):
            if i == n_experts or self.ranks[i] != self.ranks[lo]:
                self.groups.append((lo, i, self.ranks[lo])); lo = i
        self.experts = nn.ModuleList()
        for i in range(n_experts):
            down = nn.Linear(hidden_dim, self.ranks[i], bias=False)
            up = nn.Linear(self.ranks[i], hidden_dim, bias=False)
            nn.init.zeros_(up.weight)  # identity delta at init (preserve trained behavior)
            self.experts.append(nn.Sequential(down, up))
        self.evolution_scale = 0.01  # EGGROLL-style perturbation
        self.vectorized = _default_vectorized()
        self._wcache = None
        self._wkey = None

    def evolve_from_base(self, base_state):
        # Evolutionary update: perturb base to create diverse experts (EGGROLL crossover)
        for expert in self.experts:
            for p in expert.parameters():
                p.data.add_(torch.randn_like(p) * self.evolution_scale)

    def _group_weights(self, dtype: torch.dtype):
        """Returns [(lo, hi, r, W1[n,r,D], W2[n,D,r], micro_profile[1,n,r]), ...].
        Caches only when grad is disabled so multi-step grad_accum never reuses a freed graph."""
        if not torch.is_grad_enabled():
            key = (dtype,) + tuple(p._version for e in self.experts for p in e.parameters())
            if self._wkey == key and self._wcache is not None:
                return self._wcache
        else:
            self._wcache, self._wkey = None, None

        out = []
        dev = self.experts[0][0].weight.device
        for lo, hi, r in self.groups:
            hi = min(hi, self.n_experts)
            n = hi - lo
            if n <= 0:
                continue
            W1 = torch.stack([self.experts[lo + i][0].weight for i in range(n)], dim=0).to(dtype)  # [n, r, D]
            W2 = torch.stack([self.experts[lo + i][1].weight for i in range(n)], dim=0).to(dtype)  # [n, D, r]
            # Deterministic per-(expert, micro-agent) individualization signature in [0.85, 1.15]
            e_idx = torch.arange(lo, hi, device=dev, dtype=torch.float32).view(1, n, 1)
            m_idx = torch.arange(r, device=dev, dtype=torch.float32).view(1, 1, r)
            micro_profile = (1.0 + 0.15 * torch.sin(e_idx * 0.73 + m_idx * 1.17)).to(dtype)
            out.append((lo, hi, r, W1, W2, micro_profile))

        if not torch.is_grad_enabled():
            self._wcache, self._wkey = out, key
        return out

    def forward_council(self, x: torch.Tensor, pull: torch.Tensor = None, gov_scale: float = 1.0):
        """
        Executes all 34 Council members and their individualized micro-agent swarms in 3 batched einsums.
        Returns:
          moe_out: [BT, D] pull-weighted Council synthesis
          combined_pull: [BT, 34] fp32 consensus pull weights
          e_pooled: [34, D] mean expert representations for AQCS Born-rule consensus
        """
        if x.dim() == 3:
            B, S, D = x.shape
            flat_x = x.reshape(-1, D)
        else:
            flat_x = x
            D = flat_x.size(-1)

        # Phase 3: PersonaPullGate pull is the sole distribution. Legacy
        # 0.5*pull + 0.5*softmax(shadow router) deleted.
        if pull is None:
            combined_pull = torch.full((flat_x.shape[0], self.n_experts),
                                       1.0 / self.n_experts, device=flat_x.device)
        else:
            combined_pull = pull.float()

        group_outputs = []
        for lo, hi, r, W1, W2, micro_profile in self._group_weights(flat_x.dtype):
            # Law 3a: Council parent projects query into its r micro-agents -> [BT, n, r]
            h_micro = torch.einsum("td,erd->ter", flat_x, W1)
            # Law 2 & Law 3b: Individualize each micro-agent and run nonlinear swarm debate
            h_ind = h_micro * micro_profile
            swarm_idea = h_ind + (0.25 * gov_scale) * torch.tanh(h_ind)
            # Law 4: Parent Council member incorporates returned micro-agent paths -> [BT, n, D]
            e_group = torch.einsum("ter,edr->ted", swarm_idea, W2)
            group_outputs.append(e_group)

        e_all = torch.cat(group_outputs, dim=1)  # [BT, 34, D]
        # Dec25: capture per-expert stack [34, BT, D] for CCRL outlier
        # (was inert on EvoMoE path: no expert stack captured).
        self._last_expert_out = e_all.transpose(0, 1)
        # Law 5: All 34 Council proposals report back to Throne pull synthesis
        moe_out = torch.einsum("te,ted->td", combined_pull.to(flat_x.dtype), e_all)
        e_pooled = e_all.mean(dim=0)  # [34, D]
        return moe_out, combined_pull, e_pooled

    def forward(self, x: torch.Tensor, pull: torch.Tensor = None, gov_scale: float = 1.0):
        is_3d = (x.dim() == 3)
        if is_3d:
            B, S, D = x.shape
        moe_out, _, _ = self.forward_council(x, pull=pull, gov_scale=gov_scale)
        return moe_out.reshape(B, S, D) if is_3d else moe_out
