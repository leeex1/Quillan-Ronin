"""Phase 4 canonical recurrence (JD 2026-12-16): real GRT + Tristack/RCI.

Decisions (plan Phase 4, map v2 MoR entry [76-80 pack] / GRT Paper 21):
- Existing stack repartitioned prelude / core / coda (MoR Middle-Cycle
  layout borrowed; NOT MoR -- no per-token depth, no expert-choice
  filtering, fixed R for ALL tokens, train and inference identical).
- Real blocks recur: core blocks run R times, shared weights, dense-pull
  Council inside every block every pass. Effective depth grows,
  parameter count does not (scale-in).
- GRT gate: RMSNorm conditioning on [h, h_pre], low-rank ternary
  W_proj (rank 8, Phase 2 quantize_weight STE), bias +4.
  Polarity: g = sigmoid(...) is the COPY weight,
      h <- g*h + (1-g)*core(h),  g ~= 0.982 at init,
  so pass 1 is exactly the legacy stack and passes 2..R start as
  near-identity (1.8% candidate blend, measured in tests -- approx,
  not exact; R=1 is exact). Gate weights nonzero at init: the legacy
  both-zero gate/core deadlock and the +-2.5% post-stack scaler
  (x + 0.05*(g-0.5)*x, deleted Phase 4) are gone.
- Param-neutral vs legacy grt_core: gate_in [r,2H] + gate_out [H,r]
  + bias [H] + iter_embed [R,r] == legacy gate_A/gate_B/iter_embed
  shapes exactly. RMSNorm is affine-free (no params). Checkpoint
  migration: grt_core.gate_A.weight->recurrence.gate_in.weight,
  gate_B.weight->gate_out.weight, gate_B.bias->gate_out.bias
  (reset to +4: legacy +2.5 was update-polarity), iter_embed same.
- KV policy (declared here, implemented Phase 7 quillan.cpp):
  recursion-wise KV -- each (core block, recursion step) owns a
  distinct KV slot; cache length = prelude + R*core + coda slots.
  No KV sharing across recursion steps (sharing only if parity-proven
  in Phase 7, max |dlogit| < 1e-3 vs non-shared reference).
- Tristack/RCI: fixed declared rounds, exit reason always
  fixed_depth_complete -- no early exit, no token skipping.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from quillan_ternary import quantize_weight

GATE_BIAS_INIT = 4.0
GATE_RANK = 8


def partition_stack(n_layer: int, prelude: int = 1, coda: int = 1):
    """(prelude_idx, core_idx, coda_idx) covering range(n_layer) once."""
    if n_layer < 1 or prelude < 0 or coda < 0:
        raise ValueError(f"partition n_layer={n_layer} prelude={prelude} coda={coda}")
    # Tiny stacks: shrink prelude/coda so core keeps >=1 real block
    # (n=2 -> prelude[0] core[1] coda[]); shipped sizes unaffected.
    prelude = min(prelude, n_layer - 1)
    coda = min(coda, n_layer - prelude - 1)
    return (list(range(prelude)),
            list(range(prelude, n_layer - coda)),
            list(range(n_layer - coda, n_layer)))


def execution_schedule(n_layer: int, R: int, prelude: int = 1, coda: int = 1):
    """[(block_idx, recursion_step)] -- core repeated R times, all tokens.

    recursion_step 0 for prelude/coda and first core pass.
    """
    if R < 1:
        raise ValueError(f"R={R} < 1: fixed depth is >=1 for every token")
    pre, core, cod = partition_stack(n_layer, prelude, coda)
    sched = [(i, 0) for i in pre]
    for step in range(R):
        sched += [(i, step) for i in core]
    sched += [(i, 0) for i in cod]
    return sched


def effective_depth(n_layer: int, R: int, prelude: int = 1, coda: int = 1) -> int:
    pre, core, cod = partition_stack(n_layer, prelude, coda)
    return len(pre) + R * len(core) + len(cod)


def kv_slot_count(n_layer: int, R: int, prelude: int = 1, coda: int = 1) -> int:
    """Recursion-wise KV: one slot per executed block pass."""
    return effective_depth(n_layer, R, prelude, coda)


class GRTRecurrence(nn.Module):
    """Copy-gate for core passes 2..R. Pass 1 is ungated legacy stack."""

    def __init__(self, hidden_dim: int, R: int = 2, rank: int = GATE_RANK,
                 gamma_mode: str = "per_row"):
        super().__init__()
        if R < 1:
            raise ValueError(f"R={R} < 1")
        self.hidden_dim, self.R, self.rank = hidden_dim, R, rank
        self.gamma_mode = gamma_mode
        self.norm = nn.RMSNorm(hidden_dim * 2, eps=1e-5,
                               elementwise_affine=False)
        self.gate_in = nn.Linear(hidden_dim * 2, rank, bias=False)
        self.gate_out = nn.Linear(rank, hidden_dim, bias=True)
        self.iter_embed = nn.Parameter(torch.zeros(R, rank))
        self.reset_gate_init()

    def reset_gate_init(self):
        """Nonzero weights + bias +4. Called again after oni apply()."""
        nn.init.normal_(self.gate_in.weight, std=0.02)
        nn.init.normal_(self.gate_out.weight, std=0.02)
        nn.init.constant_(self.gate_out.bias, GATE_BIAS_INIT)
        nn.init.zeros_(self.iter_embed)

    def gate(self, h: torch.Tensor, h_pre: torch.Tensor,
             step: int) -> torch.Tensor:
        """Copy weight g in (0,1), [B,T,H]; ~0.982 at init."""
        z = self.norm(torch.cat([h, h_pre], dim=-1))
        z = F.linear(z, quantize_weight(self.gate_in.weight, self.gamma_mode))
        z = z + self.iter_embed[min(step, self.R - 1)]
        z = F.linear(z, quantize_weight(self.gate_out.weight, self.gamma_mode),
                     self.gate_out.bias)
        return torch.sigmoid(z.float()).to(h.dtype)

    def blend(self, h: torch.Tensor, candidate: torch.Tensor,
              h_pre: torch.Tensor, step: int) -> torch.Tensor:
        g = self.gate(h, h_pre, step)
        return g * h + (1.0 - g) * candidate


def legacy_grt_param_count(hidden_dim: int, R: int, rank: int = GATE_RANK) -> int:
    """Legacy GRTRecurrentCore params -- Phase 4 gate must equal this."""
    return rank * hidden_dim * 2 + hidden_dim * rank + hidden_dim + R * rank
