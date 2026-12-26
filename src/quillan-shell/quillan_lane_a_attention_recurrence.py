"""Lane A P2 attention/recurrence direct implementations.

Papers: 89 FlashAttention, 95 Mamba S6, 8 MoBA (dense-pull adapted:
ALL blocks contribute, gate weights only -- no top-k selection, no
token/KV skipping, per JD binding), 31 Memory Attention, 37 Loopback,
38 Energy-Based Reasoners, 27 Recirculation.
New module only; oni.py/runner hooks noted in lane-a-status.md.
Identity/zero-gate inits so insertion is step-0 parity, gradients flow.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# 89 FlashAttention: tiled online-softmax, O(block*d) workspace, no NxN
def flash_attention_tiled(q, k, v, block=64, causal=True):
    # q,k,v: (B,H,N,D)
    B,H,N,D = q.shape; scale = 1.0/math.sqrt(D)
    out = torch.zeros_like(q); m = torch.full((B,H,N,1), -float('inf'), device=q.device, dtype=q.dtype)
    l = torch.zeros(B,H,N,1, device=q.device, dtype=q.dtype)
    for s in range(0, k.shape[2], block):
        kb, vb = k[:,:,s:s+block], v[:,:,s:s+block]
        scores = (q @ kb.transpose(-1,-2)) * scale  # (B,H,N,block) only
        if causal:
            qi = torch.arange(N, device=q.device)[:,None]
            ki = torch.arange(s, s+kb.shape[2], device=q.device)[None,:]
            scores = scores.masked_fill(ki > qi, -float('inf'))
        m_new = torch.maximum(m, scores.amax(-1, keepdim=True))
        m_new = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
        p = torch.exp(scores - m_new)
        alpha = torch.exp(m - m_new); alpha = torch.where(torch.isfinite(alpha), alpha, torch.zeros_like(alpha))
        l = l*alpha + p.sum(-1, keepdim=True)
        out = out*alpha + p @ vb
        m = m_new
    return out / l.clamp_min(1e-9)


# 95 Mamba S6 selective SSM channel, zero-gate identity beside attention
class MambaS6Channel(nn.Module):
    def __init__(self, d_model, d_state=16):
        super().__init__()
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, d_model*2)
        self.dt_proj = nn.Linear(d_model, d_model)
        self.B_proj = nn.Linear(d_model, d_state)
        self.C_proj = nn.Linear(d_model, d_state)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state+1.).repeat(d_model,1)))
        self.D = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        self.gate = nn.Parameter(torch.zeros(1))  # identity at init
    def forward(self, x):  # (B,N,D) causal selective scan, all tokens
        B,N,D = x.shape
        xz = self.in_proj(x); u, z = xz.chunk(2, dim=-1)
        dt = F.softplus(self.dt_proj(x))  # (B,N,D) input-dependent
        Bm, Cm = self.B_proj(x), self.C_proj(x)  # (B,N,S)
        A = -torch.exp(self.A_log)  # (D,S)
        h = torch.zeros(B,D,self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(N):
            dA = torch.exp(dt[:,t].unsqueeze(-1) * A.unsqueeze(0))  # (B,D,S)
            dBu = (dt[:,t]*u[:,t]).unsqueeze(-1) * Bm[:,t].unsqueeze(1)
            h = h*dA + dBu
            ys.append((h * Cm[:,t].unsqueeze(1)).sum(-1) + self.D*u[:,t])
        y = torch.stack(ys, dim=1) * F.silu(z)
        return x + torch.tanh(self.gate) * self.out_proj(y)


# 8 MoBA dense-pull adaptation: every block attended, mean-pool gate weights
class MoBADensePullAttention(nn.Module):
    """CONFLICT DECLARED: paper top-k block selection violates no-skip
    binding. Adapted: parameter-free mean-pool block gate produces
    weights, ALL blocks contribute to every query (dense-pull)."""
    def __init__(self, d_model, n_head=4, block=16):
        super().__init__()
        self.h, self.block = n_head, block
        self.qkv = nn.Linear(d_model, 3*d_model); self.out = nn.Linear(d_model, d_model)
    def forward(self, x):
        B,N,D = x.shape; H, dh = self.h, D//self.h
        q,k,v = self.qkv(x).chunk(3, dim=-1)
        q,k,v = [t.view(B,N,H,dh).transpose(1,2) for t in (q,k,v)]
        nb = math.ceil(N/self.block)
        pad = nb*self.block - N
        kp = F.pad(k,(0,0,0,pad)); vp = F.pad(v,(0,0,0,pad))
        kb = kp.view(B,H,nb,self.block,dh); vb = vp.view(B,H,nb,self.block,dh)
        block_repr = kb.mean(3)  # (B,H,nb,dh) mean-pool gate, parameter-free
        gate = torch.softmax((q @ block_repr.transpose(-1,-2))/math.sqrt(dh), dim=-1)  # all blocks >0
        # dense: attend within all blocks, weight block outputs by gate
        outs = []
        for b in range(nb):
            o = flash_attention_tiled(q, kb[:,:,b], vb[:,:,b], block=self.block, causal=False)
            # causal mask across blocks: queries before block start get 0 from it via gate renormalisation below
            outs.append(o)
        stacked = torch.stack(outs, dim=3)  # B,H,N,nb,dh
        # zero future-block contributions, renormalise gate (still all past blocks contribute)
        qi = torch.arange(N, device=x.device)
        block_start = torch.arange(nb, device=x.device)*self.block
        allowed = (block_start[None,:] <= qi[:,None]).float()  # N,nb
        g = gate * allowed[None,None]
        g = g / g.sum(-1, keepdim=True).clamp_min(1e-9)
        y = (stacked * g.unsqueeze(-1)).sum(3)
        return self.out(y.transpose(1,2).reshape(B,N,D)), g


# 31 Memory Attention: learned memory tables replace W_V (param-accounted)
class MemoryAttention(nn.Module):
    def __init__(self, d_model, n_head=4, n_memory=256):
        super().__init__()
        self.h = n_head
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        # No W_V: values come from tied memory table indexed by key argmax-free soft lookup
        self.memory = nn.Parameter(torch.randn(n_memory, d_model)*0.02)
        self.mem_key = nn.Parameter(torch.randn(n_memory, d_model)*0.02)
        self.out = nn.Linear(d_model, d_model)
    def param_accounting(self):
        return {"memory_table": self.memory.numel()+self.mem_key.numel(),
                "w_v_removed": self.q_proj.weight.numel()}
    def forward(self, x):
        B,N,D = x.shape; H, dh = self.h, D//self.h
        q = self.q_proj(x).view(B,N,H,dh).transpose(1,2)
        k = self.k_proj(x).view(B,N,H,dh).transpose(1,2)
        # soft memory lookup per token (all memory slots contribute)
        lookup = torch.softmax(x @ self.mem_key.T / math.sqrt(D), dim=-1) @ self.memory  # B,N,D
        v = lookup.view(B,N,H,dh).transpose(1,2)
        y = flash_attention_tiled(q,k,v,block=32,causal=True)
        return self.out(y.transpose(1,2).reshape(B,N,D))


# 37 Loopback: shared block, fixed R all tokens, identity-init readout
class LoopbackBlock(nn.Module):
    def __init__(self, block: nn.Module, R=2):
        super().__init__(); self.block, self.R = block, R
        self.lam = nn.Parameter(torch.zeros(1))  # lambda=0 identity readout mix
    def forward(self, x):
        h = x; states = []
        for _ in range(self.R):
            h = self.block(h); states.append(h)
        # loopback readout: final + tanh(lam)*mean(earlier states); lam=0 => exact last state
        if len(states) > 1:
            return states[-1] + torch.tanh(self.lam)*torch.stack(states[:-1]).mean(0)
        return states[-1]


# 38 Energy-Based Reasoner: fp energy head, fixed iters, zero-init output
class EnergyReasoner(nn.Module):
    def __init__(self, d_model, iters=4, step=0.1):
        super().__init__(); self.iters, self.step = iters, step
        self.energy_net = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model,1))
        self.out = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def energy(self, h): return self.energy_net(h).squeeze(-1)
    def forward(self, x):
        h = x.detach().clone().requires_grad_(True)
        for _ in range(self.iters):  # no backprop through dynamics (detached each step)
            e = self.energy(h).sum()
            g, = torch.autograd.grad(e, h)
            h = (h - self.step*g).detach().requires_grad_(True)
        return x + self.out(h.detach()), self.energy(x.detach())


# 27 Recirculation: deep->shallow norm-ratio leak, alpha=0 identity
class Recirculation(nn.Module):
    def __init__(self, alpha=0.0):
        super().__init__(); self.alpha = nn.Parameter(torch.tensor(float(alpha)))
    def forward(self, shallow, deep):
        # leak deep state rescaled to shallow norm (norm-ratio), alpha=0 identity
        deep_scaled = deep * (shallow.norm(dim=-1,keepdim=True) /
                              deep.norm(dim=-1,keepdim=True).clamp_min(1e-9))
        return shallow + torch.tanh(self.alpha) * deep_scaled
