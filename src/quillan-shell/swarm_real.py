#!/usr/bin/env python3
"""Real swarm mesh: parent-only isolation + reprogramming API.

Canon (JD): each council expert owns its swarm; a swarm only ever
sees its OWN parent expert's state, never another expert's, and
the parent can reprogram its own swarm (reconfigure it for the
task at hand) with that configuration persisting across calls.

Was (Dec 25 rewrite): forward(x [...,H]) broadcast the SAME x to
all 34 expert swarms and returned expert_out.mean(dim=-2) -- every
swarm saw a non-parent state and outputs were cross-expert mixed
by the mean. Both violate parent-only isolation.

Now:
  forward(parent_states [...,E,H]) -> [...,E,H]
      Slice [...,e,:] is expert e's swarm applied to expert e's
      parent state only. No broadcast, no mean, no cross-expert
      mixing anywhere (every einsum contracts only within e).
  forward(parent_state [...,H], expert_idx=e) -> [...,H]
      Single-parent form: only expert e's parameters are touched.
  forward_expert_major(e_all [E,BT,H]) -> [E,BT,H]
      Convenience for main-model wiring where expert states are
      expert-major; a pure permute around forward(), no mixing.
  reprogram(expert_idx, mode=None, *, variance_scale=None,
            diversity_scale=None, recurrence_scale=None,
            coupling_scale=None, recurrence_steps=None,
            reset=False) -> dict
      Parent reconfigures ONLY its own swarm. State persists on
      the module across forward calls until reprogrammed/reset.
      Modes: "balanced" (default), "variance", "diversity",
      "recurrence", "quiet", "muted" (identity for that expert).
      Explicit scales override the mode preset. Scales multiply
      the existing variance/diversity/recurrence terms (1.0 =
      original formula); recurrence_steps sets world-recurrence
      iterations (default 2).
  get_reprogram_state(expert_idx=None), reset_reprogram(...)

Backward compat: the old broadcast signature forward([BT,H]) /
forward([B,T,H]) is NOT shimmed -- it cannot preserve parent-only
semantics (there is no per-parent state to give each swarm), so
it raises ValueError naming the required wiring instead of
silently broadcasting. Main-model wiring needed (not done here,
disjoint files): replace
    swarm_out = self.real_swarm.forward(hidden.float())
    hidden = hidden + (swarm_out - hidden) * 0.25
with a per-expert call where expert states exist, e.g. in the MoE
block on e_all [E,BT,H] (before pull-weighted arbitration, which
is council->Quillan mixing and belongs outside the swarm):
    e_all = self.real_swarm.forward_expert_major(e_all)
or parent_states [BT,E,H] -> real_swarm(parent_states).
Note [B,T,H] with T == n_experts is read as [...,E,H] (canonical
per-expert layout wins); pass expert_idx for a single parent.

PARAM-NEUTRAL: parameters are exactly the previous set, names,
shapes and init order (A/B/C/D [E,H,R]/[E,R,H], clone_diversity
[E,R], clone_coupling [E]) -- zero param delta, checkpoint
compatible. Reprogram state is plain Python floats/ints on the
module (no parameters, no buffers), so exact param-count asserts
and strict state_dict loads are unaffected; it persists for the
life of the module instance, not across save/load. Identical
train/eval/decode; gradient flows to the touched experts' params.
gpu_slots kept for constructor compat (declared no-op:
single-process mesh, no device sharding).
"""
import math

import torch
import torch.nn as nn

# mode -> (variance, diversity, recurrence, coupling, steps)
_MODES = {
    "balanced": (1.0, 1.0, 1.0, 1.0, 2),
    "default": (1.0, 1.0, 1.0, 1.0, 2),
    "variance": (2.0, 0.5, 1.0, 1.0, 2),
    "diversity": (0.5, 2.0, 1.0, 1.0, 2),
    "recurrence": (1.0, 1.0, 2.0, 1.5, 4),
    "world": (1.0, 1.0, 2.0, 1.5, 4),
    "quiet": (0.25, 0.25, 0.25, 1.0, 1),
    "muted": (0.0, 0.0, 0.0, 1.0, 0),
}
_KEYS = ("variance_scale", "diversity_scale", "recurrence_scale",
         "coupling_scale", "recurrence_steps")


def _default_state():
    return {"mode": "balanced", "variance_scale": 1.0,
            "diversity_scale": 1.0, "recurrence_scale": 1.0,
            "coupling_scale": 1.0, "recurrence_steps": 2}


class RealSwarmMesh(nn.Module):
    """34 parent-only swarms: variance + diversity + recurrence.

    Expert e's swarm reads only parent state [...,e,:] and expert
    e's parameter slices; output [...,e,:] depends on nothing
    from any other expert (input, params, or reprogram state)."""

    def __init__(self, n_experts=34, gpu_slots=4, rank=4, hidden_dim=896):
        super().__init__()
        self.n_experts, self.gpu_slots = int(n_experts), int(gpu_slots)
        self.rank, self.hidden_dim = int(rank), int(hidden_dim)
        E, H, R = self.n_experts, self.hidden_dim, self.rank
        # Exact previous parameter set/order/init: zero param delta.
        self.A = nn.Parameter(torch.randn(E, H, R) * 0.01)
        self.B = nn.Parameter(torch.randn(E, R, H) * 0.01)
        self.C = nn.Parameter(torch.randn(E, H, R) * 0.01)
        self.D = nn.Parameter(torch.randn(E, R, H) * 0.01)
        self.clone_diversity = nn.Parameter(torch.randn(E, R) * 0.02)
        self.clone_coupling = nn.Parameter(torch.full((E,), 0.1))
        # Per-expert reprogram state: plain Python, persists across
        # calls, touches no parameter/buffer (param-neutral).
        self._reprogram = [_default_state() for _ in range(E)]

    # -- reprogramming API (parent -> own swarm only) ---------------
    def _check_expert(self, expert_idx):
        e = int(expert_idx)
        if not 0 <= e < self.n_experts:
            raise IndexError(
                f"expert_idx {e} out of range [0, {self.n_experts})")
        return e

    def reprogram(self, expert_idx, mode=None, *, variance_scale=None,
                  diversity_scale=None, recurrence_scale=None,
                  coupling_scale=None, recurrence_steps=None,
                  reset=False):
        """Reconfigure expert `expert_idx`'s swarm only; persists.

        Returns a copy of that expert's resulting state. Other
        experts' state, params and outputs are untouched."""
        e = self._check_expert(expert_idx)
        state = _default_state() if reset else dict(self._reprogram[e])
        if mode is not None:
            if mode not in _MODES:
                raise ValueError(
                    f"unknown swarm mode {mode!r}; "
                    f"expected one of {sorted(_MODES)}")
            vals = _MODES[mode]
            state.update(zip(_KEYS, vals))
            state["mode"] = mode
        for key, val in (("variance_scale", variance_scale),
                         ("diversity_scale", diversity_scale),
                         ("recurrence_scale", recurrence_scale),
                         ("coupling_scale", coupling_scale)):
            if val is not None:
                val = float(val)
                if not math.isfinite(val):
                    raise ValueError(f"{key} must be finite, got {val}")
                state[key] = val
                state["mode"] = "custom"
        if recurrence_steps is not None:
            steps = int(recurrence_steps)
            if steps != recurrence_steps or not 0 <= steps <= 8:
                raise ValueError(
                    f"recurrence_steps must be an int in [0, 8], "
                    f"got {recurrence_steps!r}")
            state["recurrence_steps"] = steps
            state["mode"] = "custom"
        self._reprogram[e] = state
        return dict(state)

    def get_reprogram_state(self, expert_idx=None):
        """Copy of one expert's state, or list of all experts'."""
        if expert_idx is None:
            return [dict(s) for s in self._reprogram]
        return dict(self._reprogram[self._check_expert(expert_idx)])

    def reset_reprogram(self, expert_idx=None):
        """Reset one expert (or all) to the balanced default."""
        idxs = (range(self.n_experts) if expert_idx is None
                else [self._check_expert(expert_idx)])
        for e in idxs:
            self._reprogram[e] = _default_state()

    # -- forward: parent-only, per-expert in/out --------------------
    def _expert_forward(self, he, idxs):
        """he [...,k,H] for expert indices `idxs` (list, len k).
        Every contraction is within-expert; no cross-expert term."""
        dtype = he.dtype
        A, B = self.A[idxs].to(dtype), self.B[idxs].to(dtype)
        C, D = self.C[idxs].to(dtype), self.D[idxs].to(dtype)
        micro = 1.0 + 0.2 * torch.tanh(
            self.clone_diversity[idxs].to(dtype))          # [k,R]
        states = [self._reprogram[e] for e in idxs]

        def scale(key):
            return torch.tensor(
                [s[key] for s in states], dtype=dtype,
                device=he.device).view(
                    *([1] * (he.dim() - 2)), len(idxs), 1)

        var = torch.einsum("...eh,ehr->...er", he, A)
        var = torch.einsum("...er,erh->...eh", var * micro, B)
        div = torch.einsum("...eh,ehr->...er", he, C)
        div = torch.einsum("...er,erh->...eh", div * micro, D)
        # World recurrence, per expert, own steps/coupling only.
        # Experts may have different step counts: run to the max
        # and mask each expert's update past its own count.
        max_steps = max(s["recurrence_steps"] for s in states)
        coup = torch.tanh(self.clone_coupling[idxs].to(dtype)) \
            * torch.tensor([s["coupling_scale"] for s in states],
                           dtype=dtype, device=he.device)
        state = he
        for step in range(max_steps):
            active = torch.tensor(
                [1.0 if step < s["recurrence_steps"] else 0.0
                 for s in states], dtype=dtype,
                device=he.device).view(
                    *([1] * (he.dim() - 2)), len(idxs), 1)
            inter = torch.einsum("...eh,ehr->...er", state, A)
            inter = torch.tanh(torch.einsum(
                "...er,erh->...eh", inter * micro, B))
            state = state + active * coup.view(
                *([1] * (he.dim() - 2)), len(idxs), 1) * inter
        return (he + var * (0.25 * scale("variance_scale"))
                + div * (0.467 * 0.25 * scale("diversity_scale"))
                + (state - he) * (0.1 * scale("recurrence_scale")))

    def forward(self, parent_states: torch.Tensor,
                expert_idx=None) -> torch.Tensor:
        """Parent-only swarm.

        expert_idx=None: parent_states [...,E,H] -> [...,E,H],
        slice e from parent e only. expert_idx=e: parent state
        [...,H] -> [...,H] using only expert e's swarm.
        Legacy broadcast input ([BT,H] / [B,T,H] with T != E and
        no expert_idx) raises: no parent-only shim exists for it.
        """
        x = parent_states
        if expert_idx is not None:
            e = self._check_expert(expert_idx)
            if x.dim() < 1 or x.size(-1) != self.hidden_dim:
                raise ValueError(
                    f"single-parent state must be [..., "
                    f"{self.hidden_dim}], got {tuple(x.shape)}")
            out = self._expert_forward(x.unsqueeze(-2), [e])
            return out.squeeze(-2)
        if x.dim() >= 2 and x.size(-2) == self.n_experts \
                and x.size(-1) == self.hidden_dim:
            return self._expert_forward(
                x, list(range(self.n_experts)))
        raise ValueError(
            f"RealSwarmMesh is parent-only: expected per-expert "
            f"parent states [..., {self.n_experts}, "
            f"{self.hidden_dim}] or a single parent [..., "
            f"{self.hidden_dim}] with expert_idx=e; got "
            f"{tuple(x.shape)}. The old broadcast-one-x-to-all-34 "
            f"call has no parent-only equivalent -- wire expert "
            f"states (e.g. forward_expert_major(e_all [E,BT,H])) "
            f"instead of hidden [B,T,H].")

    def forward_expert_major(self, e_all: torch.Tensor) -> torch.Tensor:
        """e_all [E,BT,H] -> [E,BT,H], each expert's swarm on its
        own row only (permute in/out, no mixing)."""
        if e_all.dim() != 3 or e_all.size(0) != self.n_experts \
                or e_all.size(-1) != self.hidden_dim:
            raise ValueError(
                f"forward_expert_major expects [{self.n_experts}, "
                f"BT, {self.hidden_dim}], got {tuple(e_all.shape)}")
        return self.forward(
            e_all.permute(1, 0, 2)).permute(1, 0, 2)

    def shutdown(self):
        return None  # in-process; compat with old process mesh API
