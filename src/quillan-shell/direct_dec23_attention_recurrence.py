"""Wave 2/3 direct implementations, Dec 23 2026: papers 15, 35, 38, 43, 95.

Direct-in-geometry modules (no hooks/registry/sidecars): each is a plain
nn.Module meant to be called from the model forward path at the call-site
named in wave23-report-2026-12-23.md. All large projections are ternary
latent weights quantized with quillan_ternary.quantize_weight (per-row
gamma, clipped STE) and INT8 per-token activation quant -- the existing
Quillan ternary path, not a new quantizer. Small router/gain/scale
tensors are FP declared exceptions (same class as router_pull/norm in
quillan_ternary.EXCEPTION_RULES). Foreign methods reimplemented from
their published math; no foreign weights.

Param arithmetic is in each class docstring; `param_arithmetic()` on
each module returns the same arithmetic as a dict and tests assert it
equals sum(p.numel()).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from quillan_ternary import quantize_activation, quantize_weight

__all__ = [
    "TernaryLinear", "MultiHeadLatentAttention", "SwarmTelepathyKV",
    "EnergyBasedReasoner", "CircularPredictiveCoding",
    "SelectiveSSMBlock", "apply_rope",
]


class TernaryLinear(nn.Module):
    """Bias-free ternary linear: y = Q_act(x) @ Q_w(W)^T.

    Params: out*in latent (ternary at forward). No bias, no scale param
    (gamma computed, per quillan_ternary).
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features) * (in_features ** -0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # bf16 shell fix (Dec25): cast input to weight dtype; callers
        # passing h.float() crashed against bf16 weights (prism site).
        if x.dtype != self.weight.dtype:
            x = x.to(self.weight.dtype)
        return F.linear(quantize_activation(x), quantize_weight(self.weight))


def apply_rope(x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
    """Rotary embedding on last dim (even). x: [..., S, dr]. No params."""
    dr = x.shape[-1]
    assert dr % 2 == 0
    s = x.shape[-2]
    pos = torch.arange(pos_offset, pos_offset + s, device=x.device,
                       dtype=torch.float32)
    freqs = 1.0 / (10000.0 ** (torch.arange(0, dr, 2, device=x.device,
                                             dtype=torch.float32) / dr))
    ang = torch.outer(pos, freqs)                       # [S, dr/2]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


# ------------------------------------------------------------------ 15 MLA
class MultiHeadLatentAttention(nn.Module):
    """Paper 15: Multi-head Latent Attention (DeepSeek-V2 MLA math).

    c_Q = W_DQ x;  q_nope = W_UQ c_Q;  q_rope = RoPE(W_QR c_Q)
    c_KV = W_DKV x; k_nope = W_UK c_KV; v = W_UV c_KV
    k_rope = RoPE(W_KR x)  (shared across heads, decoupled)
    attn over concat([q_nope, q_rope]) . concat([k_nope, k_rope]) / sqrt(dn+dr)
    Cache stores ONLY (c_KV, k_rope): dc+dr elems/token/layer.

    Params (all ternary latent, bias-free):
      W_DQ d*dq + W_UQ dq*H*dn + W_QR dq*H*dr + W_DKV d*dc
      + W_UK dc*H*dn + W_UV dc*H*dv + W_KR d*dr + W_O H*dv*d
    Quillan geometry example d=1024,H=16,dn=dv=64,dr=32,dc=256,dq=512:
      524288+524288+262144+262144+262144+262144+32768+1048576
      = 3,178,496/layer vs MHA QKVO 4*d^2 = 4,194,304
      => -1,015,808/layer (param-negative replacement, no cap breach).
    Cache 256+32=288 vs MHA 2*H*64=2048 elems/token/layer (7.1x less).
    """

    def __init__(self, d: int = 1024, n_head: int = 16, d_nope: int = 64,
                 d_v: int = 64, d_rope: int = 32, d_c: int = 256,
                 d_q: int = 512):
        super().__init__()
        self.d, self.H = d, n_head
        self.dn, self.dv, self.dr, self.dc, self.dq = \
            d_nope, d_v, d_rope, d_c, d_q
        self.w_dq = TernaryLinear(d, d_q)
        self.w_uq = TernaryLinear(d_q, n_head * d_nope)
        self.w_qr = TernaryLinear(d_q, n_head * d_rope)
        self.w_dkv = TernaryLinear(d, d_c)
        self.w_uk = TernaryLinear(d_c, n_head * d_nope)
        self.w_uv = TernaryLinear(d_c, n_head * d_v)
        self.w_kr = TernaryLinear(d, d_rope)
        self.w_o = TernaryLinear(n_head * d_v, d)

    def param_arithmetic(self) -> dict:
        d, H, dn, dv, dr, dc, dq = (self.d, self.H, self.dn, self.dv,
                                    self.dr, self.dc, self.dq)
        parts = {"w_dq": d * dq, "w_uq": dq * H * dn, "w_qr": dq * H * dr,
                 "w_dkv": d * dc, "w_uk": dc * H * dn, "w_uv": dc * H * dv,
                 "w_kr": d * dr, "w_o": H * dv * d}
        parts["total"] = sum(parts.values())
        parts["cache_elems_per_token"] = dc + dr
        return parts

    def _qkv(self, x, c_kv, k_rope, pos_offset):
        B, S, _ = x.shape
        c_q = self.w_dq(x)
        q_nope = self.w_uq(c_q).view(B, S, self.H, self.dn).transpose(1, 2)
        q_rope = apply_rope(
            self.w_qr(c_q).view(B, S, self.H, self.dr).transpose(1, 2),
            pos_offset)                                        # [B,H,S,dr]
        q = torch.cat([q_nope, q_rope], dim=-1)                # [B,H,S,dn+dr]
        k = torch.cat([
            self.w_uk(c_kv).view(B, -1, self.H, self.dn),
            k_rope.unsqueeze(2).expand(B, -1, self.H, self.dr)],
            dim=-1).transpose(1, 2)
        v = self.w_uv(c_kv).view(B, -1, self.H, self.dv).transpose(1, 2)
        return q, k, v

    def forward(self, x: torch.Tensor, cache=None, pos_offset: int = 0,
                prefix_kv=None, moba=None, swa_window=None):
        """x [B,S,d]. cache=(c_kv [B,T,dc], k_rope [B,T,dr]) or None.
        prefix_kv=(k_t, v_t) [B,H,Tp,dn+dr] telepathy prefix (paper 35),
        causally masked by aligned position. moba: [8] MoBAAttention
        (Integration2, always-on from CausalSelfAttention) -- dense
        block-pull logit bias log(pull[block(key)]) added to self-KV
        scores; every visible block pull > 0, no block skipping.
        swa_window: [97] Mistral sliding window (Dec23) -- key visible
        iff 0 <= q_pos-k_pos < swa_window, applied to self KV and
        telepathy prefix alike; None = global layer. Cache is not
        truncated (mask mechanism; rolling-buffer saving not claimed).
        Returns (out, new_cache)."""
        if swa_window is not None and int(swa_window) < 1:
            raise ValueError("swa_window < 1 ([97])")
        c_kv_new = self.w_dkv(x)
        k_rope_new = apply_rope(self.w_kr(x), pos_offset)
        if cache is not None:
            c_kv = torch.cat([cache[0], c_kv_new], dim=1)
            k_rope = torch.cat([cache[1], k_rope_new], dim=1)
        else:
            c_kv, k_rope = c_kv_new, k_rope_new
        q, k, v = self._qkv(x, c_kv, k_rope, pos_offset)
        moba_bias = None
        if moba is not None:
            pull = moba.block_pull(q, k, q_offset=pos_offset)
            block_of = torch.arange(k.shape[2], device=x.device) // moba.block
            moba_bias = torch.log(
                pull[..., block_of].clamp_min(1e-30)).to(q.dtype)
            self._last_moba_pull = pull.detach()
        if prefix_kv is not None:
            k_t, v_t = prefix_kv
            tp = k_t.shape[2]
            k_all = torch.cat([k_t.to(k.dtype), k], dim=2)
            v_all = torch.cat([v_t.to(v.dtype), v], dim=2)
            sq = x.shape[1]
            q_pos = torch.arange(pos_offset, pos_offset + sq,
                                 device=x.device).unsqueeze(1)
            # prefix positions are aligned 0..tp-1 (sender causal states);
            # self KV positions are 0..k.shape[2]-1.
            k_pre_pos = torch.arange(tp, device=x.device).unsqueeze(0)
            k_self_pos = torch.arange(k.shape[2], device=x.device).unsqueeze(0)
            mask_pre = k_pre_pos <= q_pos
            mask_self = k_self_pos <= q_pos
            if swa_window is not None:  # [97]
                mask_pre = mask_pre & ((q_pos - k_pre_pos) < int(swa_window))
                mask_self = mask_self & ((q_pos - k_self_pos) < int(swa_window))
            mask = torch.cat([mask_pre, mask_self], dim=1)
            if moba_bias is not None:
                # float additive mask: -inf where masked out, MoBA
                # log-pull bias on self-KV positions, 0 on prefix.
                fmask = torch.where(
                    mask.view(1, 1, sq, tp + k.shape[2]),
                    torch.zeros((), dtype=q.dtype, device=x.device),
                    torch.full((), float("-inf"), dtype=q.dtype,
                               device=x.device))
                fmask = fmask.expand(q.shape[0], q.shape[1], sq,
                                     tp + k.shape[2]).clone()
                fmask[..., tp:] = fmask[..., tp:] + moba_bias
                out = F.scaled_dot_product_attention(
                    q, k_all, v_all, attn_mask=fmask)
            else:
                out = F.scaled_dot_product_attention(
                    q, k_all, v_all,
                    attn_mask=mask.view(1, 1, sq, tp + k.shape[2]))
        elif moba_bias is not None or swa_window is not None:
            sq = x.shape[1]
            q_pos = torch.arange(pos_offset, pos_offset + sq,
                                 device=x.device).unsqueeze(1)
            k_pos = torch.arange(k.shape[2], device=x.device).unsqueeze(0)
            mask_self = k_pos <= q_pos
            if swa_window is not None:  # [97]
                mask_self = mask_self & ((q_pos - k_pos) < int(swa_window))
            _bias = (moba_bias if moba_bias is not None else
                     torch.zeros((), dtype=q.dtype, device=x.device))
            fmask = torch.where(
                mask_self.view(1, 1, sq, k.shape[2]),
                _bias,
                torch.full((), float("-inf"), dtype=q.dtype,
                           device=x.device))
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=fmask)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=(cache is None and x.shape[1] > 1))
        out = out.transpose(1, 2).reshape(x.shape[0], x.shape[1],
                                          self.H * self.dv)
        return self.w_o(out), (c_kv, k_rope)


# ------------------------------------------------------- 35 Swarm Telepathy
class SwarmTelepathyKV(nn.Module):
    """Paper 35: Swarm Telepathy KV transfer between council agents.

    Sender hidden x_a [B,S,d] is compressed to a latent c = W_D x_a
    [B,S,dc] (the only thing transferred: dc elems/token vs full KV
    2*H*dh), then expanded receiver-side to prefix K/V per head and
    gated per head by alpha_h = sigmoid(g_h) (FP gain, declared
    exception). Receiver attends over concat([alpha*k_t, k_self]) /
    concat([alpha*v_t, v_self]) -- dense, no token/head skipping:
    alpha scales, never selects.

    Params: W_D d*dc + W_UK dc*H*dh + W_UV dc*H*dh (ternary)
            + gate H (FP). Example d=1024,dc=256,H=16,dh=64:
            262144 + 262144 + 262144 + 16 = 786,448 per transfer link.
            Shared across council pairs (one translator), NOT per pair:
            per-pair would be 34*33 links and is rejected on params.
    """

    def __init__(self, d: int = 1024, n_head: int = 16, head_dim: int = 64,
                 d_c: int = 256):
        super().__init__()
        self.d, self.H, self.dh, self.dc = d, n_head, head_dim, d_c
        self.w_d = TernaryLinear(d, d_c)
        self.w_uk = TernaryLinear(d_c, n_head * head_dim)
        self.w_uv = TernaryLinear(d_c, n_head * head_dim)
        self.gate = nn.Parameter(torch.zeros(n_head))  # alpha=0.5 at init

    def param_arithmetic(self) -> dict:
        parts = {"w_d": self.d * self.dc,
                 "w_uk": self.dc * self.H * self.dh,
                 "w_uv": self.dc * self.H * self.dh,
                 "gate_fp": self.H}
        parts["total"] = sum(parts.values())
        parts["transfer_elems_per_token"] = self.dc
        return parts

    def compress(self, x_sender: torch.Tensor) -> torch.Tensor:
        """The transferred object: latent c [B,S,dc]."""
        return self.w_d(x_sender)

    def expand(self, c: torch.Tensor):
        B, S, _ = c.shape
        alpha = torch.sigmoid(self.gate).view(1, self.H, 1, 1)
        k = self.w_uk(c).view(B, S, self.H, self.dh).transpose(1, 2) * alpha
        v = self.w_uv(c).view(B, S, self.H, self.dh).transpose(1, 2) * alpha
        return k, v

    def attend(self, q, k_self, v_self, c_sender):
        """q/k_self/v_self [B,H,S,dh]; returns attention over
        telepathy prefix ++ self KV (causal mask on self part only is
        caller's job when S_q==S_self; here prefix is fully visible)."""
        k_t, v_t = self.expand(c_sender)
        k = torch.cat([k_t, k_self], dim=2)
        v = torch.cat([v_t, v_self], dim=2)
        return F.scaled_dot_product_attention(q, k, v)


# ------------------------------------------------- 38 Energy-Based Reasoner
class EnergyBasedReasoner(nn.Module):
    """Paper 38: Energy-Based Reasoners -- reasoning as energy descent.

    E(h; x) = 0.5*||h - x||^2 - sqrt(d)*softplus(W2 tanh(W1 h))
    (sqrt(d) balances the scalar reward's gradient norm against the
    d-dim anchor gradient; minimizer shape is what matters, eta sets
    the descent rate)
    h_{t+1} = h_t - eta * dE/dh   (autograd, create_graph in training)
    Context x anchors h (no conditioner projection: x is already the
    residual-stream hidden, so no added d^2). steps=0 is exact identity
    (ablation). Energy is returned per step so descent is measurable,
    not asserted.

    Params: W1 r*d + W2 r (ternary latent; W2 as [1,r]) .
    Example d=1024, r=256: 262144 + 256 = 262,400 per reasoner site.
    """

    def __init__(self, d: int = 1024, rank: int = 256):
        super().__init__()
        self.d, self.r = d, rank
        self.w1 = TernaryLinear(d, rank)
        self.w2 = TernaryLinear(rank, 1)

    def param_arithmetic(self) -> dict:
        parts = {"w1": self.r * self.d, "w2": self.r}
        parts["total"] = sum(parts.values())
        return parts

    def energy(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        anchor = 0.5 * ((h - x) ** 2).sum(dim=-1)
        # softplus head: -mean softplus(pre-activation) rewards states
        # the energy net scores as coherent; w2 mixes the r features.
        feat = torch.tanh(self.w1(h))
        reward = F.softplus(self.w2(feat).squeeze(-1))
        return anchor - math.sqrt(self.d) * reward

    def forward(self, x: torch.Tensor, steps: int = 4, eta: float = 0.5):
        h = x
        energies = []
        # enable_grad: energy descent needs autograd even under a
        # caller's no_grad (eval); create_graph only in training so
        # eval output carries no graph back to x.
        with torch.enable_grad():
            for _ in range(steps):
                # Dec25 fix: preserve graph whenever caller grad is on,
                # train AND eval (was eval detach severing council/swarm
                # gradient). Detach only for no-grad inference.
                _graph = torch.is_grad_enabled() and h.requires_grad
                h_in = h if _graph else h.detach().requires_grad_(True)
                e = self.energy(h_in, x if _graph else x.detach())
                energies.append(e.detach())
                grad = torch.autograd.grad(
                    e.sum(), h_in, create_graph=_graph)[0]
                h = h_in - eta * grad
        return h, energies


# ------------------------------------------- 43 Circular Predictive Coding
class CircularPredictiveCoding(nn.Module):
    """Paper 43: Circular Predictive Coding over the layer stack.

    States h_l, l=0..L-1 (council/layer states [B,L,d]). Prediction
    p_l = W h_{l-1} with circular wrap p_0 = W h_{L-1} (the circle:
    top layer predicts bottom, no privileged input layer in the loop).
    Error e_l = h_l - p_l; energy E = 0.5 * sum_l ||e_l||^2 / d.
    Inference: h_l -= eta * dE/dh_l
                   = eta * (W^T e_{l+1} - e_l)   (indices mod L)
    computed in closed form (exact gradient of E, no autograd loop).
    One SHARED ternary W for all layers (declared: per-layer W_l would
    cost L*d^2; shared is the param-feasible form, deviation noted).
    eta=0 is exact identity (ablation).

    Params: W d*d (ternary) + per-layer gain L (FP exception).
    Example d=1024, L=12: 1,048,576 + 12 = 1,048,588 total, once.
    """

    def __init__(self, d: int = 1024, n_layer: int = 12):
        super().__init__()
        self.d, self.L = d, n_layer
        self.w = TernaryLinear(d, d)
        self.gain = nn.Parameter(torch.ones(n_layer))

    def param_arithmetic(self) -> dict:
        parts = {"w_shared": self.d * self.d, "gain_fp": self.L}
        parts["total"] = sum(parts.values())
        return parts

    def errors(self, h: torch.Tensor) -> torch.Tensor:
        pred = self.w(torch.roll(h, shifts=1, dims=1))  # p_l = W h_{l-1}
        return h - pred

    def energy(self, h: torch.Tensor) -> torch.Tensor:
        e = self.errors(h)
        return 0.5 * (e ** 2).sum(dim=(1, 2)) / self.d

    def forward(self, h: torch.Tensor, steps: int = 4, eta: float = 0.1):
        """h [B,L,d] -> (refined h, [energy per step incl. initial])."""
        energies = [self.energy(h).detach()]
        w_q = quantize_weight(self.w.weight)            # [d,d]
        for _ in range(steps):
            e = self.errors(h)                         # [B,L,d]
            # dE/dh_l = e_l - W^T e_{l+1}  (e_{l+1} depends on h_l)
            back = F.linear(torch.roll(e, shifts=-1, dims=1), w_q.t())
            grad = (e - back) / self.d
            h = h - eta * self.gain.view(1, -1, 1) * grad * self.d
            energies.append(self.energy(h).detach())
        return h, energies


# ------------------------------------------------------------------ 95 Mamba
class SelectiveSSMBlock(nn.Module):
    """Paper 95: Mamba selective SSM (S6), exact ZOH discretization.

    in: [x|z] = W_in u (di=expand*d each); x -> depthwise causal conv
    k=4 -> SiLU; selective (dt,B,C) = split(W_x x), dt = softplus(
    W_dt dt_raw + bias_dt); A = -exp(A_log) [di,N];
    ZOH: dA = exp(dt*A), dB = (dA-1)/A * B   (exact, not dt*B approx
    used by the old mamba_block.py stub);
    h_t = dA*h_{t-1} + dB*x_t;  y_t = sum_N C_t*h_t + D*x_t;
    out = W_out (y * SiLU(z)).
    Sequential scan here is the reference math; a fused parallel scan
    is a kernel concern at wiring time, semantics identical.

    Params: W_in d*2di + conv di*k + conv_bias di + W_x di*(dt_rank+2N)
      + W_dt dt_rank*di + dt_bias di + A_log di*N + D di + W_out di*d
      (W_in/W_x/W_dt/W_out ternary; conv/A_log/D/biases FP exceptions,
       same class as norm/router in the ternary audit).
    Example d=1024, expand=2 (di=2048), N=16, dt_rank=64, k=4:
      4194304 + 8192 + 2048 + 196608 + 131072 + 2048 + 32768 + 2048
      + 2097152 = 6,666,240 per block. That EXCEEDS an attention+FFN
      replacement budget at expand=2 -- wiring must either replace a
      full block (attn 4.19M + FFN 2*d*ffn... see report) or use
      expand=1; declared, not hidden. expand=1: di=1024 total
      2097152+4096+1024+98304+65536+1024+16384+1024+1048576=3,333,120.
    """

    def __init__(self, d: int = 1024, d_state: int = 16, expand: int = 2,
                 dt_rank: int | None = None, conv_kernel: int = 4):
        super().__init__()
        self.d, self.N, self.k = d, d_state, conv_kernel
        self.di = expand * d
        self.dt_rank = dt_rank or math.ceil(d / 16)
        self.w_in = TernaryLinear(d, 2 * self.di)
        self.conv = nn.Conv1d(self.di, self.di, conv_kernel,
                              groups=self.di, padding=conv_kernel - 1)
        self.w_x = TernaryLinear(self.di, self.dt_rank + 2 * d_state)
        self.w_dt = TernaryLinear(self.dt_rank, self.di)
        self.dt_bias = nn.Parameter(torch.zeros(self.di))
        # A = -(1..N) per channel at init (Mamba init), stored as log.
        a = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(
            a.log().repeat(self.di, 1).clone())
        self.D = nn.Parameter(torch.ones(self.di))
        self.w_out = TernaryLinear(self.di, d)

    def param_arithmetic(self) -> dict:
        d, di, N, r, k = self.d, self.di, self.N, self.dt_rank, self.k
        parts = {"w_in": d * 2 * di, "conv": di * k, "conv_bias": di,
                 "w_x": di * (r + 2 * N), "w_dt": r * di, "dt_bias": di,
                 "A_log": di * N, "D": di, "w_out": di * d}
        parts["total"] = sum(parts.values())
        return parts

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        Bsz, S, _ = u.shape
        xz = self.w_in(u)
        x, z = xz[..., :self.di], xz[..., self.di:]
        x = self.conv(x.transpose(1, 2))[..., :S].transpose(1, 2)
        x = F.silu(x)
        dtbc = self.w_x(x)
        dt_raw, Bm, Cm = torch.split(
            dtbc, [self.dt_rank, self.N, self.N], dim=-1)
        dt = F.softplus(self.w_dt(dt_raw) + self.dt_bias)   # [B,S,di]
        A = -torch.exp(self.A_log)                          # [di,N]
        h = torch.zeros(Bsz, self.di, self.N, device=u.device,
                        dtype=u.dtype)
        ys = []
        for t in range(S):
            dA = torch.exp(dt[:, t].unsqueeze(-1) * A)      # [B,di,N]
            # exact ZOH input matrix: A^{-1}(dA - I) B x
            dB = (dA - 1.0) / A * Bm[:, t].unsqueeze(1)     # [B,di,N]
            h = dA * h + dB * x[:, t].unsqueeze(-1)
            ys.append((h * Cm[:, t].unsqueeze(1)).sum(dim=-1)
                      + self.D * x[:, t])
        y = torch.stack(ys, dim=1) * F.silu(z)
        return self.w_out(y)
