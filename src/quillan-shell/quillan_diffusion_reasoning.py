#!/usr/bin/env python3
"""Per-owner diffusion reasoning (JD Dec 25 2026).

JD direction: diffusion ON regardless -- it is the reasoning engine
(omnimodal: media + reasoning), not an optional refiner. Each council
expert runs its OWN diffusion reasoning, Quillan runs his own; same
engine design, separate parameters and separate persistent state,
never shared/discarded between owners.

Audit that motivated this module (build copy, Dec 25):
- QuillanOniConfig defaults use_diffusion_refiner/use_recurrent_
  diffusion=True, but oni_v2_config.LEAN_AUX_OVERRIDES forced both
  False in every owner config, so shipped Mini/Flagship checkpoints
  carry zero diffusion tensors.
- The existing ModalityIsolatedThermoDiffusion refiner ran only in
  eval deliberation, detached under no_grad: inert in training,
  gradient-free at inference.
- RecurrentDiffusionPack is aux-loss/telemetry only; it never
  transforms the residual stream.

Engine: anchored low-rank denoising iteration. Anchor = the owner's
incoming reasoning state x0; each step proposes target = x0 + up(tanh
(down(h + 0.1*state))) and contracts h toward it. Depth is dynamic
1..20: iterate until measured convergence quality
q = 1/(1 + rms(step)/rms(h)) reaches the QT threshold (0.85 canon)
or max depth. q is a real measured signal (step convergence), not a
placeholder confidence. A confidence DROP (q falls vs previous step)
does not stop refinement -- it keeps iterating to QT/max, per canon
"confidence-drop trigger, refine to QT".

State: per-owner buffer, EMA of the owner's refined mean state,
updated identically in train and eval/inference (reused, never
discarded). Owners never read each other's state.
"""
import math

import torch
import torch.nn as nn


class DiffusionReasoningEngine(nn.Module):
    """One owner's diffusion reasoning engine (separate params+state)."""

    def __init__(self, hidden_dim, rank=4, min_depth=1, max_depth=20,
                 qt_threshold=0.85, alpha=0.2, state_momentum=0.9):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.min_depth = max(1, int(min_depth))
        self.max_depth = max(self.min_depth, int(max_depth))
        self.qt_threshold = float(qt_threshold)
        self.alpha = float(alpha)
        self.state_momentum = float(state_momentum)
        self.down = nn.Parameter(
            torch.randn(self.hidden_dim, self.rank)
            / math.sqrt(self.hidden_dim))
        self.up = nn.Parameter(
            torch.randn(self.rank, self.hidden_dim) * 0.1 / math.sqrt(self.rank))
        self.register_buffer("state", torch.zeros(self.hidden_dim))
        self.last_depth = 0
        self.last_quality = 0.0

    def _quality(self, step, h):
        rel = step.float().pow(2).mean().sqrt() / (
            h.float().pow(2).mean().sqrt() + 1e-6)
        return float((1.0 / (1.0 + rel)).detach().item())

    def forward(self, x):
        anchor = x
        h = x
        state = self.state.to(dtype=x.dtype)
        quality = 0.0
        depth = 0
        for depth in range(1, self.max_depth + 1):
            z = torch.tanh((h + 0.1 * state) @ self.down.to(x.dtype))
            target = anchor + z @ self.up.to(x.dtype)
            step = self.alpha * (target - h)
            h = h + step
            quality = self._quality(step, h)
            if depth >= self.min_depth and quality >= self.qt_threshold:
                break
        self.last_depth = depth
        self.last_quality = quality
        # Forward is pure (train/eval parity, deterministic repeat):
        # pending state is committed by the owner loop via
        # commit_state() once per model forward, then reused.
        self._pending_state = h.detach()
        return h

    def commit_state(self):
        pending = getattr(self, "_pending_state", None)
        if pending is not None:
            self._update_state(pending)
            self._pending_state = None

    @torch.no_grad()
    def _update_state(self, h):
        if self.state.is_meta or h.is_meta:
            return
        mean = h.detach().float().reshape(-1, h.shape[-1]).mean(dim=0)
        m = self.state_momentum
        self.state.mul_(m).add_(mean.to(self.state.dtype), alpha=1.0 - m)


def batched_diffusion_reasoning(experts, h):
    """Vectorized per-expert diffusion over stacked expert states.

    experts: list of CouncilExpert, each owning .diffusion engine.
    h: [E, N, H] per-expert reasoning states -> refined [E, N, H].
    Same formula as DiffusionReasoningEngine.forward, per-expert
    params/state/depth (an expert stops stepping once its measured
    quality reaches QT; others keep refining).
    """
    engines = [e.diffusion for e in experts]
    dtype = h.dtype
    down = torch.stack([e.down for e in engines]).to(dtype)   # [E,H,R]
    up = torch.stack([e.up for e in engines]).to(dtype)       # [E,R,H]
    state = torch.stack([e.state for e in engines]).to(dtype)  # [E,H]
    anchor = h
    cur = h
    min_depth = engines[0].min_depth
    max_depth = engines[0].max_depth
    qt = engines[0].qt_threshold
    alpha = engines[0].alpha
    active = torch.ones(len(engines), dtype=torch.bool, device=h.device)
    depths = [0] * len(engines)
    qualities = [0.0] * len(engines)
    for depth in range(1, max_depth + 1):
        z = torch.tanh(torch.einsum(
            "enh,ehr->enr", cur + 0.1 * state.unsqueeze(1), down))
        target = anchor + torch.einsum("enr,erh->enh", z, up)
        step = alpha * (target - cur)
        mask = active.view(-1, 1, 1).to(dtype)
        cur = cur + step * mask
        rel = step.float().pow(2).mean(dim=(1, 2)).sqrt() / (
            cur.float().pow(2).mean(dim=(1, 2)).sqrt() + 1e-6)
        q = (1.0 / (1.0 + rel)).detach()
        for i in range(len(engines)):
            if bool(active[i]):
                depths[i] = depth
                qualities[i] = float(q[i].item())
        if depth >= min_depth:
            active = active & (q < qt)
            if not bool(active.any()):
                break
    for i, eng in enumerate(engines):
        eng.last_depth = depths[i]
        eng.last_quality = qualities[i]
        eng._pending_state = cur[i].detach()
    return cur
