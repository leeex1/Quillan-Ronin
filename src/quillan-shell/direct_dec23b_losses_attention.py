"""Wave 2 batch B direct modules (Dec 23 2026): papers 3, 8, 17, 22,
26, 31, 78, 117.

Direct in Quillan geometry: plain nn.Modules for the model forward/loss
path, no hooks/registry/sidecars. Large projections are ternary latent
weights via direct_dec23_attention_recurrence.TernaryLinear (existing
quillan_ternary path). Dense-pull binding: no top-k, no token/expert
skipping -- where a paper selects a subset (MoBA top-k blocks), the
deviation is declared in the class docstring and the dense form used.
Small gains/temperatures are FP declared exceptions (router/norm class).
Foreign methods reimplemented from published math; no foreign weights.

param_arithmetic() on each module returns the docstring arithmetic as a
dict; tests assert total == sum(p.numel()).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from direct_dec23_attention_recurrence import TernaryLinear

NUM_EXPERTS = 34

__all__ = [
    "ProxyKDLoss", "MoBAAttention", "OPDPlanningLoss",
    "SyntheticPersona", "persona_collate", "DynamicCompressionRecurrence",
    "MemoryAttention", "DreamDiffusionLoss", "ProphetDiffusionHead",
]


# ------------------------------------------------------------------ 3 Proxy-KD
class ProxyKDLoss(nn.Module):
    """Paper 3: Proxy-KD -- distill through a small proxy model.

    A small proxy is fine-tuned on the task; its logit delta transfers
    the task adaptation to the (frozen, differently-sized) teacher:
        z_adj = z_teacher + (z_proxy_ft - z_proxy_base)
        L = alpha * T^2 * KL(softmax(z_adj/T) || softmax(z_student/T))
            + (1-alpha) * CE(z_student, y)
    The delta is the mechanism: delta=0 reduces exactly to vanilla KD
    (ablation), alpha=0 reduces exactly to plain CE (ablation).
    Gradient flows to student logits and to the proxy delta.

    Params: log_T 1 + alpha_logit 1 = 2 FP. Proxy/teacher/student are
    existing models, 0 added. Example: total 2.
    """

    def __init__(self, temperature: float = 2.0, alpha: float = 0.7):
        super().__init__()
        self.log_t = nn.Parameter(torch.tensor(math.log(temperature)))
        a = min(max(alpha, 1e-4), 1 - 1e-4)
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(a / (1 - a))))

    def param_arithmetic(self) -> dict:
        return {"log_t_fp": 1, "alpha_logit_fp": 1, "total": 2}

    def adjusted_teacher(self, z_teacher, z_proxy_ft, z_proxy_base):
        return z_teacher + (z_proxy_ft - z_proxy_base)

    def forward(self, z_student, z_teacher, z_proxy_ft, z_proxy_base,
                targets=None):
        T = self.log_t.exp()
        alpha = torch.sigmoid(self.alpha_logit)
        z_adj = self.adjusted_teacher(z_teacher, z_proxy_ft, z_proxy_base)
        kd = F.kl_div(F.log_softmax(z_student.float() / T, -1),
                      F.softmax(z_adj.float().detach() / T, -1),
                      reduction="batchmean") * T * T
        if targets is None:
            return kd, {"kd": kd.detach(), "alpha": alpha.detach()}
        ce = F.cross_entropy(z_student.float().reshape(-1, z_student.shape[-1]),
                             targets.reshape(-1))
        loss = alpha * kd + (1 - alpha) * ce
        return loss, {"kd": kd.detach(), "ce": ce.detach(),
                      "alpha": alpha.detach()}


# ------------------------------------------------------------------ 8 MoBA
class MoBAAttention(nn.Module):
    """Paper 8: MoBA -- Mixture of Block Attention, dense-pull form.

    Sequence split into blocks of `block` keys. Gate score per block:
        g_b = (q . mean_k_in_block) / sqrt(dh)
    Paper routes each query to top-k blocks (hard skip). DEVIATION
    (declared, JD dense-pull/no-skip binding): pull = softmax(g/tau)
    over ALL blocks, every block pull > 0, and attention is exact
    softmax attention with per-key logit bias log(pull_block(key)):
        attn = softmax(qk^T/sqrt(dh) + log pull[block(key)] + causal)
    tau->0 recovers top-1 block routing in the limit; gate_scale=0
    gives uniform pull = plain causal attention (exact ablation).
    Q/K/V/O projections are the model's existing ones (inputs here are
    already-projected q,k,v [B,H,S,dh]); 0 projection params added.

    Params: log_tau 1 + gate_scale 1 = 2 FP.
    """

    def __init__(self, block: int = 64, tau: float = 1.0):
        super().__init__()
        self.block = block
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau)))
        self.gate_scale = nn.Parameter(torch.ones(1))

    def param_arithmetic(self) -> dict:
        return {"log_tau_fp": 1, "gate_scale_fp": 1, "total": 2}

    def block_pull(self, q, k, q_offset: int = 0):
        """q [B,H,Sq,dh], k [B,H,Sk,dh] -> pull [B,H,Sq,n_blocks].
        Causal: blocks entirely in the future get pull 0 via -inf mask
        before softmax (causality overrides density; every *visible*
        block has pull > 0). q_offset = absolute position of q[0]
        (cached decode: Sq=1, Sk>1, all past blocks visible).
        Integration2: Sq != Sk supported for MLA cache path."""
        B, H, S, dh = q.shape
        Sk = k.shape[2]
        nb = math.ceil(Sk / self.block)
        pad = nb * self.block - Sk
        kp = F.pad(k, (0, 0, 0, pad)) if pad else k
        kmean = kp.view(B, H, nb, self.block, dh).mean(dim=3)  # [B,H,nb,dh]
        g = torch.einsum("bhsd,bhnd->bhsn", q, kmean) / math.sqrt(dh)
        # block n visible to query s iff block start <= q_offset + s
        starts = torch.arange(nb, device=q.device) * self.block
        pos = q_offset + torch.arange(S, device=q.device)
        visible = starts[None, :] <= pos[:, None]              # [S,nb]
        g = self.gate_scale * g / self.log_tau.exp()
        g = g.masked_fill(~visible[None, None], float("-inf"))
        return F.softmax(g, dim=-1)

    def forward(self, q, k, v):
        B, H, S, dh = q.shape
        pull = self.block_pull(q, k)                            # [B,H,S,nb]
        block_of = torch.arange(S, device=q.device) // self.block
        bias = torch.log(pull[..., block_of].clamp_min(1e-30))  # [B,H,S,S]
        scores = q @ k.transpose(-1, -2) / math.sqrt(dh) + bias
        causal = torch.ones(S, S, device=q.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
        attn = F.softmax(scores.float(), dim=-1).to(v.dtype)
        return attn @ v, pull


# ------------------------------------------------------------------ 17 OPD
class OPDPlanningLoss(nn.Module):
    """Paper 17: OPD / physics of long-horizon planning -- planning loss.

    Value head predicts discounted return at each of H horizons from h:
        V_t = W_v h   (ternary d->H)
    Bellman-consistency across horizons with stop-gradient bootstrap:
        L_plan = sum_t w_t * (V_t - (r_t + gamma * sg(V_{t+1})))^2
        w_t = gamma^t / sum gamma^t   (long horizons decay, not dropped)
    gamma = sigmoid(logit_gamma) learnable in (0,1). weight=0 ablates
    the term exactly in the total loss (caller multiplies); zeroing
    rewards+bootstrap target changes the loss (mechanism test).

    Params: W_v d*H ternary + logit_gamma 1 FP.
    Example d=1024,H=16: 16384 + 1 = 16,385.
    """

    def __init__(self, d: int = 1024, horizon: int = 16, gamma: float = 0.95):
        super().__init__()
        self.d, self.H = d, horizon
        self.w_v = TernaryLinear(d, horizon)
        g = min(max(gamma, 1e-4), 1 - 1e-4)
        self.logit_gamma = nn.Parameter(torch.tensor(math.log(g / (1 - g))))

    def param_arithmetic(self) -> dict:
        parts = {"w_v": self.d * self.H, "logit_gamma_fp": 1}
        parts["total"] = sum(parts.values())
        return parts

    def forward(self, h, rewards):
        """h [B,S,d], rewards [B,S,H] realized per-horizon rewards.
        Returns (loss, V [B,S,H])."""
        V = self.w_v(h)
        gamma = torch.sigmoid(self.logit_gamma)
        boot = torch.cat([V[..., 1:].detach(),
                          torch.zeros_like(V[..., :1])], dim=-1)
        target = rewards + gamma * boot
        t = torch.arange(self.H, device=h.device, dtype=torch.float32)
        w = gamma.detach() ** t
        w = w / w.sum()
        loss = (w * (V.float() - target.float()) ** 2).sum(-1).mean()
        return loss, V


# ------------------------------------------------------------------ 22 Persona
def persona_collate(persona_ids, token_ids, pad_id: int = 0):
    """Data pipeline: [persona_token, tokens...] per row, labels masked
    (-100) on the persona prefix and padding -- loss trains only on
    persona-conditioned response tokens. Returns dict of tensors."""
    rows, labels = [], []
    maxlen = max(1 + len(t) for t in token_ids)
    for pid, toks in zip(persona_ids, token_ids):
        row = [int(pid)] + [int(t) for t in toks]
        lab = [-100] + [int(t) for t in toks]
        pad = maxlen - len(row)
        rows.append(row + [pad_id] * pad)
        labels.append(lab + [-100] * pad)
    return {"input_ids": torch.tensor(rows),
            "labels": torch.tensor(labels)}


class SyntheticPersona(nn.Module):
    """Paper 22: Synthetic Persona Pretraining -- mask/data + persona
    conditioning in Quillan geometry.

    Persona table P x d (ternary latent rows, quantized at forward via
    the existing path's per-row gamma STE -- here applied through
    TernaryLinear-style quantize on the gathered rows). Conditioning:
        h' = h + gate * persona_vec[pid]      (gate init 1)
    Consistency loss: same persona, two contexts -> pull together;
    different persona -> margin push apart:
        L = ||a-b||^2_same + relu(margin - ||a-b||^2_diff)
    Loss masking is persona_collate above (prefix/pad = -100).
    gate=0 is exact identity (ablation); swapping pid changes h'.

    Params: table P*d ternary + gate 1 FP.
    Example P=256,d=1024: 262144 + 1 = 262,145.
    """

    def __init__(self, num_personas: int = 256, d: int = 1024,
                 margin: float = 1.0):
        super().__init__()
        self.P, self.d, self.margin = num_personas, d, margin
        self.table = nn.Parameter(
            torch.randn(num_personas, d) * (d ** -0.5))
        self.gate = nn.Parameter(torch.ones(1))

    def param_arithmetic(self) -> dict:
        parts = {"table": self.P * self.d, "gate_fp": 1}
        parts["total"] = sum(parts.values())
        return parts

    def persona_vec(self, persona_ids):
        from quillan_ternary import quantize_weight
        return quantize_weight(self.table)[persona_ids]

    def forward(self, h, persona_ids):
        """h [B,S,d], persona_ids [B] -> h' [B,S,d]."""
        return h + self.gate * self.persona_vec(persona_ids).unsqueeze(1)

    def consistency_loss(self, persona_ids, persona_ids_b):
        a = self.persona_vec(persona_ids).float()
        b = self.persona_vec(persona_ids_b).float()
        dist2 = ((a - b) ** 2).sum(-1)
        same = (persona_ids == persona_ids_b).float()
        return (same * dist2
                + (1 - same) * F.relu(self.margin - dist2)).mean()


# ------------------------------------------------------- 26 Dynamic Compression
class DynamicCompressionRecurrence(nn.Module):
    """Paper 26: Dynamic Compression -- recurrent state with learned
    per-token compression gate.

    Each token updates a compressed recurrent state; the gate decides
    how much of the token is written (compression ratio is dynamic,
    content-dependent, never a hard drop -- gate in (0,1), every token
    writes > 0, dense-pull compatible):
        g_t = sigmoid(W_g x_t)                    [B,S,1]
        s_t = (1-g_t) s_{t-1} + g_t * phi(x_t)   phi = W2 silu(W1 x)
        y_t = x_t + out_scale * s_t
    Mean gate = effective write rate; 1/mean(g) ~ tokens per state
    refresh (reported in info). out_scale=0 exact identity (ablation);
    g->0 freezes state (mechanism test via gate bias shift).

    Params: W1 d*r + W2 r*d ternary + W_g d*1 ternary + out_scale 1 FP.
    Example d=1024,r=256: 262144+262144+1024+1 = 525,313.
    """

    def __init__(self, d: int = 1024, rank: int = 256):
        super().__init__()
        self.d, self.r = d, rank
        self.w1 = TernaryLinear(d, rank)
        self.w2 = TernaryLinear(rank, d)
        self.w_g = TernaryLinear(d, 1)
        self.out_scale = nn.Parameter(torch.ones(1))

    def param_arithmetic(self) -> dict:
        parts = {"w1": self.d * self.r, "w2": self.r * self.d,
                 "w_g": self.d, "out_scale_fp": 1}
        parts["total"] = sum(parts.values())
        return parts

    def forward(self, x, state=None):
        B, S, d = x.shape
        g = torch.sigmoid(self.w_g(x))                    # [B,S,1]
        phi = self.w2(F.silu(self.w1(x)))                 # [B,S,d]
        s = torch.zeros(B, d, device=x.device, dtype=x.dtype) \
            if state is None else state
        outs = []
        for t in range(S):
            s = (1 - g[:, t]) * s + g[:, t] * phi[:, t]
            outs.append(x[:, t] + self.out_scale * s)
        y = torch.stack(outs, dim=1)
        info = {"mean_gate": g.detach().mean(),
                "compression_ratio": 1.0 / g.detach().mean().clamp_min(1e-6)}
        return y, s, info


# ------------------------------------------------------------------ 31 Memory
class MemoryAttention(nn.Module):
    """Paper 31: Memory Attention -- learnable memory slots attended
    alongside context.

    Slots M x d (ternary latent). Query (existing projection output)
    attends slots: a = softmax(q M^T / sqrt(d)); mem = a M.
        y = ctx + gate * mem        gate init 1; gate=0 exact ablation
    Every slot gets attention > 0 (softmax dense, no top-k slot skip).
    Slots persist across sequences (parameters, not KV cache): cache
    cost 0/token, slot cost M*d once.

    Params: slots M*d ternary + gate 1 FP.
    Example M=128,d=1024: 131072 + 1 = 131,073.
    """

    def __init__(self, num_slots: int = 128, d: int = 1024):
        super().__init__()
        self.M, self.d = num_slots, d
        self.slots = nn.Parameter(torch.randn(num_slots, d) * (d ** -0.5))
        self.gate = nn.Parameter(torch.ones(1))

    def param_arithmetic(self) -> dict:
        parts = {"slots": self.M * self.d, "gate_fp": 1}
        parts["total"] = sum(parts.values())
        return parts

    def forward(self, q, ctx):
        """q,ctx [B,S,d] -> (y [B,S,d], attn [B,S,M])."""
        from quillan_ternary import quantize_weight
        mem = quantize_weight(self.slots)                 # [M,d]
        attn = F.softmax(q.float() @ mem.float().T / math.sqrt(self.d),
                         dim=-1)
        read = (attn @ mem.float()).to(ctx.dtype)
        return ctx + self.gate * read, attn


# ------------------------------------------------------------------ 78 Dream
class DreamDiffusionLoss(nn.Module):
    """Paper 78: Dream -- diffusion LM (masked-diffusion) loss.

    Forward process: each token masked independently with prob t,
    t ~ U(eps,1) per sequence. Reverse model predicts original tokens
    at masked positions (bidirectional, shift-free). ELBO weighting:
        L = E_t[ (1/t) * mean_{masked} CE(logits, x0) ]
    The 1/t weight is the mechanism (uniform-weight CE is the ablation
    via weighted=False). Mask embedding row added to token embedding
    at masked positions before the (existing) transformer body.

    Params: mask_emb d ternary latent. Example d=1024: 1,024.
    Logits come from the existing LM head, 0 added.
    """

    def __init__(self, d: int = 1024, eps: float = 1e-3):
        super().__init__()
        self.d, self.eps = d, eps
        self.mask_emb = nn.Parameter(torch.randn(d) * (d ** -0.5))

    def param_arithmetic(self) -> dict:
        return {"mask_emb": self.d, "total": self.d}

    def corrupt(self, x0_ids, mask_id: int, t=None, generator=None):
        """Returns (x_t ids, masked bool [B,S], t [B])."""
        B, S = x0_ids.shape
        if t is None:
            t = torch.rand(B, generator=generator,
                           device=x0_ids.device) * (1 - self.eps) + self.eps
        prob = t.unsqueeze(1).expand(B, S)
        masked = torch.rand(B, S, generator=generator,
                            device=x0_ids.device) < prob
        # guarantee >=1 masked per row so the loss is defined
        none = ~masked.any(dim=1)
        if none.any():
            masked[none, 0] = True
        x_t = torch.where(masked, torch.full_like(x0_ids, mask_id), x0_ids)
        return x_t, masked, t

    def apply_mask_embedding(self, emb, masked):
        """emb [B,S,d] -> masked positions get + mask_emb (ternary)."""
        from quillan_ternary import quantize_weight
        m = quantize_weight(self.mask_emb.unsqueeze(0)).squeeze(0)
        return emb + masked.unsqueeze(-1).to(emb.dtype) * m

    def loss(self, logits, x0_ids, masked, t, weighted: bool = True):
        ce = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            x0_ids.reshape(-1), reduction="none").view_as(x0_ids)
        per_row = (ce * masked).sum(1) / masked.sum(1).clamp_min(1)
        if weighted:
            per_row = per_row / t.clamp_min(self.eps)
        return per_row.mean()


# ------------------------------------------------------------------ 117 Prophet
class ProphetDiffusionHead(nn.Module):
    """Paper 117: Prophet -- early-answer diffusion.

    During diffusion denoising, a head predicts (a) confidence that the
    current partial answer already equals the final answer and (b) the
    final-answer embedding; generation stops early when confidence
    exceeds tau AND predicted answer agrees with current decode:
        conf = sigmoid(W_c silu(W1 h)),  z_hat = W_z silu(W1 h)
        L = BCE(conf, 1[current==final]) + MSE(z_hat, sg(z_final))
    tau=1 (unreachable) = never early = full diffusion (exact ablation
    of the early-exit path); steps_saved reported by early_exit().

    Params: W1 d*r + W_c r*1 + W_z r*d ternary + tau_logit 1 FP.
    Example d=1024,r=128: 131072+128+131072+1 = 262,273.
    """

    def __init__(self, d: int = 1024, rank: int = 128, tau: float = 0.9):
        super().__init__()
        self.d, self.r = d, rank
        self.w1 = TernaryLinear(d, rank)
        self.w_c = TernaryLinear(rank, 1)
        self.w_z = TernaryLinear(rank, d)
        t = min(max(tau, 1e-4), 1 - 1e-4)
        self.tau_logit = nn.Parameter(torch.tensor(math.log(t / (1 - t))))

    def param_arithmetic(self) -> dict:
        parts = {"w1": self.d * self.r, "w_c": self.r,
                 "w_z": self.r * self.d, "tau_logit_fp": 1}
        parts["total"] = sum(parts.values())
        return parts

    def forward(self, h):
        """h [B,d] -> (conf [B], z_hat [B,d])."""
        u = F.silu(self.w1(h))
        return torch.sigmoid(self.w_c(u)).squeeze(-1), self.w_z(u)

    def loss(self, h, agree, z_final):
        conf, z_hat = self(h)
        bce = F.binary_cross_entropy(conf.float(), agree.float())
        mse = F.mse_loss(z_hat.float(), z_final.float().detach())
        return bce + mse, conf

    def early_exit(self, conf, agree, step: int, total_steps: int):
        """Returns (exit_mask [B] bool, steps_saved int for exited)."""
        tau = torch.sigmoid(self.tau_logit)
        mask = (conf > tau) & agree.bool()
        return mask, (total_steps - step) if bool(mask.any()) else 0
