#!/usr/bin/env python3
"""Parameter budget (JD Dec 25 2026): Quillan 10%, each council
expert 1.1%, each swarm 1.1% (68 units = 74.8%), rest 15.2%
attention/routing/shared. Mini 600M: Quillan 60M, unit 6.6M.

Expert unit = LoRA A/B + own diffusion down/up, summed over layers.
Swarm unit = swarm A/B/C/D + clone diversity/coupling, over layers.
Ranks are SOLVED from geometry so each unit lands on budget at any
hidden/layer size; fixed ranks cannot hold the percentage across
Mini/Flagship.
"""
from __future__ import annotations

QUILLAN_FRAC = 0.10
UNIT_FRAC = 0.011
N_UNITS = 68
SHARED_FRAC = 0.152


def solve_ranks(total_params: int, hidden_dim: int, n_layer: int,
                diffusion_rank: int = 4) -> dict:
    unit = UNIT_FRAC * total_params
    # expert: layers * (2*H*expert_rank + 2*H*diffusion_rank) = unit
    expert_rank = round((unit / n_layer - 2 * hidden_dim * diffusion_rank)
                        / (2 * hidden_dim))
    # swarm: layers * (4*H*swarm_rank + swarm_rank + 1) = unit
    swarm_rank = round((unit / n_layer - 1) / (4 * hidden_dim + 1))
    expert_unit = n_layer * (2 * hidden_dim * expert_rank
                             + 2 * hidden_dim * diffusion_rank)
    swarm_unit = n_layer * (4 * hidden_dim * swarm_rank + swarm_rank + 1)
    return {"unit_budget": unit, "expert_rank": expert_rank,
            "swarm_rank": swarm_rank, "expert_unit_params": expert_unit,
            "swarm_unit_params": swarm_unit,
            "expert_unit_pct": 100 * expert_unit / total_params,
            "swarm_unit_pct": 100 * swarm_unit / total_params,
            "quillan_budget": QUILLAN_FRAC * total_params,
            "shared_budget": SHARED_FRAC * total_params,
            "units_total": 34 * (expert_unit + swarm_unit)}


def budget_table(total_params: int, hidden_dim: int, n_layer: int,
                 diffusion_rank: int = 4) -> str:
    r = solve_ranks(total_params, hidden_dim, n_layer, diffusion_rank)
    lines = [
        f"total budget {total_params/1e6:.0f}M  H={hidden_dim} L={n_layer}",
        f"Quillan core   10.0%  {r['quillan_budget']/1e6:.1f}M",
        f"each expert     1.1%  {r['expert_unit_params']/1e6:.3f}M "
        f"(rank {r['expert_rank']}, {r['expert_unit_pct']:.3f}%)",
        f"each swarm      1.1%  {r['swarm_unit_params']/1e6:.3f}M "
        f"(rank {r['swarm_rank']}, {r['swarm_unit_pct']:.3f}%)",
        f"68 units       74.8%  {r['units_total']/1e6:.1f}M",
        f"shared/attn    15.2%  {r['shared_budget']/1e6:.1f}M",
    ]
    return "\n".join(lines)
