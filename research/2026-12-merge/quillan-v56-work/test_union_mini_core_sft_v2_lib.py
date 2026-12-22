"""CPU tiny-slice tests: pooled pull + fp32 core movement. Run:
~/workspace/.venv-torch/bin/python test_union_mini_core_sft_v2_lib.py"""
import math
import torch
import torch.nn as nn
from union_mini_core_sft_v2_lib import (pooled_pull_stats, attach_core_deltas,
                                        core_delta_stats, merge_core_deltas)

torch.manual_seed(0)

# --- pooled pull: must use ALL rows, not last forward ---
# forward1: uniform over 34 (H=ln34); forward2: one-hot (H=0)
uni = torch.full((2, 34), 1 / 34)
onehot = torch.zeros(1, 34); onehot[0, 0] = 1.0
s = pooled_pull_stats([uni, onehot])
assert s["pull_rows"] == 3 and s["pull_forwards"] == 2, s
expect = (2 * math.log(34) + 0.0) / 3
assert abs(s["pull_entropy"] - round(expect, 4)) < 1e-3, (s, expect)
last_only = pooled_pull_stats([onehot])["pull_entropy"]
assert s["pull_entropy"] != last_only, "pooled == last-only: bug present"
print("pooled pull OK", s, "last-only would be", last_only)

# --- tiny model with real core structure, bf16 base ---
class Attn(nn.Module):
    def __init__(self, d):
        super().__init__(); self.c_attn = nn.Linear(d, 2 * d); self.c_proj = nn.Linear(d, d)
    def forward(self, x): return self.c_proj(self.c_attn(x)[..., :x.shape[-1]])
class Moe(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.c_fc = nn.Linear(d, 2 * d); self.c_proj = nn.Linear(2 * d, d)
        self.moe_gate = nn.Linear(d, 1)
    def forward(self, x):
        return self.c_proj(torch.relu(self.c_fc(x))) + self.moe_gate(x)
class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln_1 = nn.RMSNorm(d); self.ln_2 = nn.RMSNorm(d)
        self.attn = Attn(d); self.moe = Moe(d)
    def forward(self, x):
        x = x + self.attn(self.ln_1(x)); return x + self.moe(self.ln_2(x))
class Tiny(nn.Module):
    def __init__(self, d=16, layers=2):
        super().__init__()
        self.h = nn.ModuleList([Block(d) for _ in range(layers)])
        self.ln_f = nn.RMSNorm(d)
    def forward(self, x): 
        for b in self.h: x = b(x)
        return self.ln_f(x)

m = Tiny().to(torch.bfloat16)
base0 = {n: p.detach().clone() for n, p in m.named_parameters()}
deltas, params = attach_core_deltas(m)
assert deltas and all(d.dtype == torch.float32 for d in deltas.values())
assert all(not p.requires_grad for n, p in m.named_parameters()
           if n in deltas), "core base must be frozen"
x = torch.randn(2, 8, 16, dtype=torch.bfloat16)
out0 = m(x)
opt = torch.optim.AdamW(params, lr=5e-7, weight_decay=0.0)  # audited core LR
for step in range(25):
    opt.zero_grad()
    loss = m(x).float().pow(2).mean()
    loss.backward(); opt.step()
st = core_delta_stats(deltas)
print("core stats after 25 steps @5e-7:", st)
assert st["core_delta_norm"] > 0 and st["core_delta_nonzero"] > 0, st
assert st["core_ln_delta_max"] > 0, "LN delta still zero: bf16 rounding bug"
for n, p in m.named_parameters():
    if n in deltas:
        assert torch.equal(p.detach(), base0[n]), f"base moved pre-merge {n}"
merge_core_deltas(m, deltas)
assert core_delta_stats(deltas)["core_delta_norm"] == 0.0
print("fp32 core movement + merge OK; deltas:", len(deltas),
      "params:", sum(d.numel() for d in deltas.values()))
print("ALL TESTS PASS")
