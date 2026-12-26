"""Config-gated wiring hooks for the Lane A attention/recurrence modules.

Purpose: one import surface the oni integration lane can adopt without
re-deriving gate/identity semantics per call site. This module does NOT
edit or import quillan_v5_4_oni.py / training/colab_runner.py; the
integrator constructs LaneAWiringHooks (or individual hooks) from the
model config and calls the apply_* helpers at the hook points noted in
map-fragments/lane-a-status.md.

Contract (every hook):
- Config-gated at CONSTRUCTION: `enabled=False` (the default for every
  flag) constructs no submodule and adds no parameters, so a default
  checkpoint's state_dict is unchanged. Flipping `.enabled` after
  construction is not supported -- it raises rather than silently
  staying inert (an inert flag is the failure mode this prevents).
- Identity at init when enabled: zero gates (tanh(gate), gate=0),
  Recirculation alpha=0, EnergyReasoner zero-init output, Loopback
  lam=0. Enabling a hook therefore does not change step-0 output
  (Loopback/flash: parity against their baseline, see below); the
  gate parameter receives gradient first, submodule parameters once
  the gate moves off zero.
- Dense-pull preserved: MoBA hook uses MoBADensePullAttention (ALL
  past blocks contribute, gate-weighted; paper top-k selection is
  declared incompatible with the no-skip binding). No token/KV
  skipping anywhere in this module.

Per-hook baseline semantics:
- LoopbackHook(block): disabled -> block(x) once (the un-hooked
  baseline). Enabled, lam=0 -> block applied R times (LoopbackBlock
  parity); lam != 0 mixes in mean of earlier states. R is a real
  recurrence change when the flag flips, declared here, not hidden.
- RecirculationHook: disabled or alpha=0 -> shallow exactly.
- EnergyReasonerHook: disabled -> (x, None); enabled at init ->
  (x, energy). Energy head trains only through the returned energy
  (dynamics are detached inside EnergyReasoner by design). Enabled
  path uses autograd.grad internally (lane A), so it cannot run
  under torch.no_grad()/inference_mode -- integrator gates eval use.
- MoBADensePullHook / MemoryAttentionHook: x + tanh(gate) * mod(x),
  gate=0 at init.
- FlashTiledHook: disabled -> F.scaled_dot_product_attention;
  enabled -> flash_attention_tiled. Both compute the same attention
  (parity, not delta). The tiled path supports no attn_mask and
  assumes q/kv lengths match under causal masking; unsupported calls
  raise instead of silently dropping the mask / mis-masking decode.
  Note: tiled accumulates in q's dtype (lane A implementation), SDPA
  may accumulate in fp32 -- parity tolerance is dtype-dependent.

Config flag names match QuillanOniConfig: use_loopback,
use_recirculation_hook, use_energy_reasoner, use_moba_dense,
memory_attention_trial, use_flash_tiled (all default False there and
here). Legacy recirc_alpha / moba_top_k are deliberately NOT read:
recirc_alpha defaults nonzero (would break identity-at-init) and
moba_top_k is the banned top-k selection. moba_block_size (existing
oni field) is read as the MoBA block size.
"""
from dataclasses import dataclass
from typing import Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from quillan_lane_a_attention_recurrence import (
        EnergyReasoner,
        LoopbackBlock,
        MemoryAttention,
        MoBADensePullAttention,
        Recirculation,
        flash_attention_tiled,
    )
except ImportError:  # package-relative import (src as package)
    from .quillan_lane_a_attention_recurrence import (
        EnergyReasoner,
        LoopbackBlock,
        MemoryAttention,
        MoBADensePullAttention,
        Recirculation,
        flash_attention_tiled,
    )

__all__ = [
    "WiringHookConfig",
    "LoopbackHook",
    "RecirculationHook",
    "EnergyReasonerHook",
    "MoBADensePullHook",
    "MemoryAttentionHook",
    "FlashTiledHook",
    "LaneAWiringHooks",
    "build_wiring_hooks",
]


@dataclass(frozen=True)
class WiringHookConfig:
    """Hook flags + shape params. All flags default False (identity)."""

    use_loopback: bool = False
    loopback_R: int = 2
    use_recirculation_hook: bool = False
    recirculation_alpha: float = 0.0  # 0 = identity at init
    use_energy_reasoner: bool = False
    energy_iters: int = 4
    energy_step: float = 0.1
    use_moba_dense: bool = False
    moba_block: int = 16
    memory_attention_trial: bool = False
    memory_n_memory: int = 256
    use_flash_tiled: bool = False
    flash_block: int = 64

    def __post_init__(self):
        if self.loopback_R < 1:
            raise ValueError(f"loopback_R {self.loopback_R} < 1")
        if self.energy_iters < 1:
            raise ValueError(f"energy_iters {self.energy_iters} < 1")
        if self.moba_block < 1 or self.flash_block < 1:
            raise ValueError("moba_block/flash_block must be >= 1")
        if self.memory_n_memory < 1:
            raise ValueError(f"memory_n_memory {self.memory_n_memory} < 1")

    @classmethod
    def from_cfg(cls, cfg) -> "WiringHookConfig":
        """Read flags from a QuillanOniConfig-like object, a mapping,
        a WiringHookConfig (returned as-is), or None (all disabled).
        Unknown/missing fields fall back to identity defaults."""
        if cfg is None:
            return cls()
        if isinstance(cfg, cls):
            return cfg

        def get(name, default):
            if isinstance(cfg, Mapping):
                return cfg.get(name, default)
            return getattr(cfg, name, default)

        d = cls()
        return cls(
            use_loopback=bool(get("use_loopback", d.use_loopback)),
            loopback_R=int(get("loopback_R", d.loopback_R)),
            use_recirculation_hook=bool(
                get("use_recirculation_hook", d.use_recirculation_hook)),
            recirculation_alpha=float(
                get("recirculation_alpha", d.recirculation_alpha)),
            use_energy_reasoner=bool(
                get("use_energy_reasoner", d.use_energy_reasoner)),
            energy_iters=int(get("energy_iters", d.energy_iters)),
            energy_step=float(get("energy_step", d.energy_step)),
            use_moba_dense=bool(get("use_moba_dense", d.use_moba_dense)),
            # existing oni field name wins over the hook-local name
            moba_block=int(get("moba_block_size",
                               get("moba_block", d.moba_block))),
            memory_attention_trial=bool(
                get("memory_attention_trial", d.memory_attention_trial)),
            memory_n_memory=int(get("memory_n_memory", d.memory_n_memory)),
            use_flash_tiled=bool(get("use_flash_tiled", d.use_flash_tiled)),
            flash_block=int(get("flash_block", d.flash_block)),
        )

    def enabled_hooks(self):
        """Names of hooks whose flag is on, in wiring order."""
        flags = [
            ("loopback", self.use_loopback),
            ("recirculation", self.use_recirculation_hook),
            ("energy_reasoner", self.use_energy_reasoner),
            ("moba_dense", self.use_moba_dense),
            ("memory_attention_trial", self.memory_attention_trial),
            ("flash_tiled", self.use_flash_tiled),
        ]
        return [name for name, on in flags if on]


class _Hook(nn.Module):
    """Construction-time config gate shared by all hooks."""

    def __init__(self, enabled: bool):
        super().__init__()
        self.enabled = bool(enabled)
        self._built = bool(enabled)

    def _require_built(self):
        if self.enabled and not self._built:
            raise RuntimeError(
                f"{type(self).__name__}: enabled was flipped after "
                "construction; hooks are config-gated at construction "
                "(rebuild with enabled=True) -- refusing silent no-op")


class LoopbackHook(_Hook):
    """Row 37. Disabled: block(x) once. Enabled lam=0: block^R(x)."""

    def __init__(self, block: nn.Module, enabled: bool = False, R: int = 2):
        super().__init__(enabled)
        if R < 1:
            raise ValueError(f"LoopbackHook R {R} < 1")
        self.R = R
        if enabled:
            self.loopback = LoopbackBlock(block, R=R)
        else:
            self.block = block

    @property
    def lam(self):
        return self.loopback.lam if self.enabled else None

    def forward(self, x):
        self._require_built()
        return self.loopback(x) if self.enabled else self.block(x)


class RecirculationHook(_Hook):
    """Row 27. Disabled or alpha=0: shallow exactly (deep ignored)."""

    def __init__(self, enabled: bool = False, alpha: float = 0.0):
        super().__init__(enabled)
        if enabled:
            self.recirculation = Recirculation(alpha=alpha)

    @property
    def alpha(self):
        return self.recirculation.alpha if self.enabled else None

    def forward(self, shallow, deep):
        self._require_built()
        if not self.enabled:
            return shallow
        return self.recirculation(shallow, deep)


class EnergyReasonerHook(_Hook):
    """Row 38. Returns (y, energy); disabled -> (x, None), no params."""

    def __init__(self, d_model: int, enabled: bool = False,
                 iters: int = 4, step: float = 0.1):
        super().__init__(enabled)
        if enabled:
            self.reasoner = EnergyReasoner(d_model, iters=iters, step=step)

    def forward(self, x):
        self._require_built()
        if not self.enabled:
            return x, None
        return self.reasoner(x)


class MoBADensePullHook(_Hook):
    """Row 8 dense-pull. x + tanh(gate)*MoBADensePullAttention(x)."""

    def __init__(self, d_model: int, n_head: int = 4, block: int = 16,
                 enabled: bool = False):
        super().__init__(enabled)
        if enabled:
            self.moba = MoBADensePullAttention(d_model, n_head=n_head,
                                               block=block)
            self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, return_block_gate: bool = False):
        self._require_built()
        if not self.enabled:
            return (x, None) if return_block_gate else x
        out, block_gate = self.moba(x)
        y = x + torch.tanh(self.gate) * out
        return (y, block_gate) if return_block_gate else y


class MemoryAttentionHook(_Hook):
    """Row 31 trial. x + tanh(gate)*MemoryAttention(x), gate=0 init."""

    def __init__(self, d_model: int, n_head: int = 4, n_memory: int = 256,
                 enabled: bool = False):
        super().__init__(enabled)
        if enabled:
            self.memory_attention = MemoryAttention(
                d_model, n_head=n_head, n_memory=n_memory)
            self.gate = nn.Parameter(torch.zeros(1))

    def param_accounting(self):
        if not self.enabled:
            return {"memory_table": 0, "w_v_removed": 0}
        return self.memory_attention.param_accounting()

    def forward(self, x):
        self._require_built()
        if not self.enabled:
            return x
        return x + torch.tanh(self.gate) * self.memory_attention(x)


class FlashTiledHook(_Hook):
    """Row 89. Disabled: SDPA. Enabled: tiled online-softmax.

    Enabled path raises on attn_mask or causal q/kv length mismatch
    (decode) rather than silently dropping/mis-applying the mask;
    the integrator gates those call sites to the disabled path.
    """

    def __init__(self, enabled: bool = False, block: int = 64):
        super().__init__(enabled)
        if block < 1:
            raise ValueError(f"FlashTiledHook block {block} < 1")
        self.block = block

    def forward(self, q, k, v, causal: bool = True, attn_mask=None):
        self._require_built()
        if not self.enabled:
            # explicit mask supersedes is_causal (SDPA rejects both set;
            # a caller-supplied mask is assumed to encode causality)
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                is_causal=causal and attn_mask is None)
        if attn_mask is not None:
            raise ValueError(
                "flash_attention_tiled does not support attn_mask; "
                "route masked call sites to SDPA (use_flash_tiled=False)")
        if causal and k.shape[2] != q.shape[2]:
            raise ValueError(
                f"flash_attention_tiled causal assumes q_len == kv_len, "
                f"got q_len={q.shape[2]} kv_len={k.shape[2]}; route "
                "decode/cache call sites to SDPA")
        return flash_attention_tiled(q, k, v, block=self.block,
                                     causal=causal)


class LaneAWiringHooks(nn.Module):
    """All Lane A hooks for one stack, built from one config.

    Hook points (lane-a-status): apply_loopback wraps the core block,
    apply_recirculation(shallow=prelude out, deep=core out),
    apply_post_stack = energy -> moba_dense -> memory_attention in
    that order, attention() replaces the SDPA call. With the default
    config every apply_* is exact identity/baseline and the container
    holds zero parameters (unless a loopback block is supplied, whose
    parameters are the caller's own block either way).
    """

    def __init__(self, d_model: int, n_head: int = 4, cfg=None,
                 loopback_block: Optional[nn.Module] = None):
        super().__init__()
        self.config = WiringHookConfig.from_cfg(cfg)
        c = self.config
        if c.use_loopback and loopback_block is None:
            raise ValueError(
                "use_loopback=True requires loopback_block=<core block>; "
                "refusing to silently skip the loopback hook")
        self.loopback = (
            LoopbackHook(loopback_block, enabled=c.use_loopback,
                         R=c.loopback_R)
            if loopback_block is not None else None)
        self.recirculation = RecirculationHook(
            enabled=c.use_recirculation_hook, alpha=c.recirculation_alpha)
        self.energy = EnergyReasonerHook(
            d_model, enabled=c.use_energy_reasoner,
            iters=c.energy_iters, step=c.energy_step)
        self.moba = MoBADensePullHook(
            d_model, n_head=n_head, block=c.moba_block,
            enabled=c.use_moba_dense)
        self.memory = MemoryAttentionHook(
            d_model, n_head=n_head, n_memory=c.memory_n_memory,
            enabled=c.memory_attention_trial)
        self.flash = FlashTiledHook(enabled=c.use_flash_tiled,
                                    block=c.flash_block)
        self.last_energy = None  # detached telemetry, set by apply_energy

    def enabled_hooks(self):
        return self.config.enabled_hooks()

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def apply_loopback(self, x):
        if self.loopback is None:
            raise RuntimeError(
                "apply_loopback called but no loopback_block was supplied "
                "at construction")
        return self.loopback(x)

    def apply_recirculation(self, shallow, deep):
        return self.recirculation(shallow, deep)

    def apply_energy(self, x):
        y, energy = self.energy(x)
        self.last_energy = None if energy is None else energy.detach()
        return y, energy

    def apply_moba(self, x, return_block_gate: bool = False):
        return self.moba(x, return_block_gate=return_block_gate)

    def apply_memory_attention(self, x):
        return self.memory(x)

    def attention(self, q, k, v, causal: bool = True, attn_mask=None):
        return self.flash(q, k, v, causal=causal, attn_mask=attn_mask)

    def apply_post_stack(self, x):
        """Energy -> MoBA dense-pull -> memory attention, in order.
        Identity at init under any flag combination (zero gates)."""
        x, _ = self.apply_energy(x)
        x = self.apply_moba(x)
        x = self.apply_memory_attention(x)
        return x


def build_wiring_hooks(cfg=None, d_model: Optional[int] = None,
                       n_head: Optional[int] = None,
                       loopback_block: Optional[nn.Module] = None
                       ) -> LaneAWiringHooks:
    """Build from a QuillanOniConfig-like cfg (hidden_dim/n_head read
    from it when d_model/n_head are not given explicitly)."""
    def cfg_get(name, default=None):
        if cfg is None or isinstance(cfg, WiringHookConfig):
            return default
        if isinstance(cfg, Mapping):
            return cfg.get(name, default)
        return getattr(cfg, name, default)

    if d_model is None:
        d_model = cfg_get("hidden_dim")
    if d_model is None:
        raise ValueError(
            "build_wiring_hooks needs d_model or cfg.hidden_dim")
    if n_head is None:
        n_head = cfg_get("n_head", 4)
    return LaneAWiringHooks(d_model=int(d_model), n_head=int(n_head),
                            cfg=cfg, loopback_block=loopback_block)
