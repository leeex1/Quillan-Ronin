"""Equal-QKV spiking backbone attention (JD Dec 25 2026).

Shell issue: Samurai design is equal thirds -- c_attn = 3*n_embd,
Q = K = V = hidden_dim each, c_proj = hidden_dim^2. The Mini
checkpoint funnel (Q896/K128/V128, 14Q/2KV) and the build-copy MLA
replacement (Q latent d/2, KV latent d/4, q/k width H*(dn+dr) !=
v width H*dv) both squeeze K/V relative to Q. JD: attention should
be spiking (sparse firing, brain-like, not everything on 24/7) --
pipeline handoffs already spike; the backbone did not.

This module: separate ternary Wq/Wk/Wv, each d->d (equal), Wo d->d.
Heads H = d/head_dim, every head full Q/K/V (no GQA funnel).
Attention weights are spiking: softmax weights above an absolute
threshold (default 0.05) fire, rest zeroed, straight-through
gradient, max always fires
(quillan_pipeline_attention.spiking_weights, same mechanism as the
handoff attention). Causal + sliding-window + telepathy-prefix
masking and MoBA block-pull bias preserved from the MLA path.
Cache stores (K, V) [B,H,T,head_dim] each -- declared larger than
MLA latent cache (2d vs dc+dr elems/token/layer); param count is
the cap that binds (see below), cache is a runtime memory note.

Param arithmetic per attention layer: 4*d^2.
  Mini     d=896,  18 attn layers (24, SSM every 4th):
           3,211,264/layer vs MLA 2,437,120 -> +13.93M total.
           Model 652.58M -> 666.51M <= 0.7B cap.
  Flagship d=2048, 12 attn layers (16, SSM every 4th):
           16,777,216/layer vs MLA 12,648,448 -> +49.55M total.
           Seat rebalance declared in oni_v2_config: flagship
           dense FFN 1024->896 (-12.59M) so total
           1,658.03M + 49.55M - 12.59M = 1,694.99M <= 1.7B cap.
SSM hybrid layers (%4==3, paper 95) are retained as-is; spiking
applies to every attention layer. Flag-off in config restores the
MLA path as the A/B arm. Checkpoint migration: attn.mla.* keys
become attn.equal_attn.{wq,wk,wv,wo}.weight -- old attn weights do
not load into the equal seat (declared, never reshaped silently).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from direct_dec23_attention_recurrence import TernaryLinear, apply_rope
from quillan_pipeline_attention import spiking_weights


class EqualQKVSpikingAttention(nn.Module):
    """Q=K=V=d ternary projections, spiking causal attention."""

    def __init__(self, d, n_head, head_dim=64, spike_threshold=0.05):
        super().__init__()
        if n_head * head_dim != d:
            raise ValueError(
                f"equal QKV seat needs n_head*head_dim == d, got "
                f"{n_head}*{head_dim} != {d}")
        self.d, self.H, self.dh = int(d), int(n_head), int(head_dim)
        self.spike_threshold = float(spike_threshold)
        self.wq = TernaryLinear(d, d)
        self.wk = TernaryLinear(d, d)
        self.wv = TernaryLinear(d, d)
        self.wo = TernaryLinear(d, d)
        self.last_spike_rate = 0.0

    def param_arithmetic(self):
        parts = {k: self.d * self.d for k in ("wq", "wk", "wv", "wo")}
        parts["total"] = sum(parts.values())
        parts["cache_elems_per_token"] = 2 * self.d
        return parts

    def forward(self, x, cache=None, pos_offset=0, prefix_kv=None,
                moba=None, swa_window=None):
        """x [B,S,d]; cache=(k,v) [B,H,T,dh]; prefix_kv=(k_t,v_t)
        [B,H,Tp,dh] telepathy prefix, aligned-position causal.
        Returns (out [B,S,d], new_cache)."""
        if swa_window is not None and int(swa_window) < 1:
            raise ValueError("swa_window < 1")
        B, S, _ = x.shape
        q = apply_rope(
            self.wq(x).view(B, S, self.H, self.dh).transpose(1, 2),
            pos_offset)
        k_new = apply_rope(
            self.wk(x).view(B, S, self.H, self.dh).transpose(1, 2),
            pos_offset)
        v_new = self.wv(x).view(B, S, self.H, self.dh).transpose(1, 2)
        if cache is not None:
            k = torch.cat([cache[0].to(k_new.dtype), k_new], dim=2)
            v = torch.cat([cache[1].to(v_new.dtype), v_new], dim=2)
        else:
            k, v = k_new, v_new
        new_cache = (k, v)

        if prefix_kv is not None:
            k_t, v_t = prefix_kv
            if k_t.shape[-1] != self.dh or v_t.shape[-1] != self.dh:
                raise ValueError(
                    f"telepathy prefix head_dim must be {self.dh}, got "
                    f"k{k_t.shape[-1]}/v{v_t.shape[-1]}")
            k_all = torch.cat([k_t.to(k.dtype), k], dim=2)
            v_all = torch.cat([v_t.to(v.dtype), v], dim=2)
            tp = k_t.shape[2]
        else:
            k_all, v_all, tp = k, v, 0

        scores = torch.matmul(q.float(), k_all.float().transpose(-1, -2)) \
            / math.sqrt(self.dh)
        q_pos = torch.arange(pos_offset, pos_offset + S,
                             device=x.device).unsqueeze(1)
        # self-KV positions 0..T-1; prefix positions aligned 0..tp-1
        k_pos = torch.cat([
            torch.arange(tp, device=x.device),
            torch.arange(k.shape[2], device=x.device)])
        visible = k_pos.unsqueeze(0) <= q_pos
        if swa_window is not None:
            visible = visible & ((q_pos - k_pos.unsqueeze(0))
                                 < int(swa_window))
        if moba is not None:
            pull = moba.block_pull(q, k, q_offset=pos_offset)
            block_of = torch.arange(k.shape[2], device=x.device) // moba.block
            bias = torch.log(pull[..., block_of].clamp_min(1e-30)).float()
            scores = scores.clone()
            scores[..., tp:] = scores[..., tp:] + bias
            self._last_moba_pull = pull.detach()
        scores = scores.masked_fill(
            ~visible.view(1, 1, S, tp + k.shape[2]), float("-inf"))
        # Spiking weights over keys: ABSOLUTE weight threshold
        # (fire iff softmax weight > spike_threshold), not
        # threshold/T -- absolute keeps decode-step parity with
        # full-sequence forward as the cache grows.
        w, rate = spiking_weights(
            scores, self.spike_threshold * scores.shape[-1], floor=0.0)
        self.last_spike_rate = rate
        out = torch.matmul(w, v_all.float())
        out = out.transpose(1, 2).reshape(B, S, self.d)
        return self.wo(out.to(x.dtype)), new_cache
