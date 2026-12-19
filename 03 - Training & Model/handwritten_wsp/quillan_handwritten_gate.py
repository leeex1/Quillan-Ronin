"""Hand-written moe_gate weight-space program (JD direction 2026-12-18).

Weight-space programming proper (cf. Microsoft iWSP, arXiv:2611.18114;
JD's WSP paper, Zenodo 10.5281/zenodo.23958070, Nov 4 2026): the gate
weights below are WRITTEN in code, deterministically. Not random init,
not learned, not donor-merged. An evaluator scores them; nothing is
claimed without the test (tests/test_handwritten_moe_gate.py).

SPEC (iWSP rebuild test, <=200 words):
The council gate in each block computes g = tanh(w.x + b) and the block
returns h_dense + g * (pull-weighted sum of all 34 experts). As shipped
in Mini, w and b are exactly zero in all 24 layers, so g = 0 and the
council contributes nothing and receives no gradient. This program
writes, per layer L of N: a depth-ramped target gate
g_L = target * (0.5 + 0.5*L/(N-1)) (early layers half strength, deepest
full), bias b_L = atanh(g_L), and a ternary direction
w_j = modulation * b_L * s_j / sqrt(H), where s_j = +1/-1 is the parity
of popcount(j & (L+1)) (a Walsh row: balanced, near-orthogonal across
layers, exactly ternary). Input x is RMSNorm output (per-token RMS ~1),
so u = s.x/sqrt(H) has std ~1 and g stays near g_L, modulated
token-by-token by roughly +-modulation fraction. The gate is scalar: it
scales the whole council sum and cannot select or suppress any single
expert, so dense-pull anti-collapse behavior is untouched.

Scaling interaction: target defaults to 0.05, matching the legacy eval
constant and cfg.moe_routed_scaling_factor. NOTE: moe_routed_scaling_
factor is defined in config but NOT applied anywhere in
UnrolledCouncilMoEBlock.forward (verified by grep 2026-12-18), so this
gate is the single scaling on the council sum -- no double-count. If
routed scaling is ever wired into forward, target must be divided by it.

Flag-off default: config use_handwritten_moe_gate=False leaves weights
exactly as constructed/loaded (legacy parity, zero gate on Mini).
No parameters are added; existing moe_gate weight [1,H] + bias [1]
are overwritten in place when the program is applied.
"""
import math

import torch

SPEC_WORDS = __doc__.split("SPEC (iWSP rebuild test, <=200 words):")[1] \
    .split("Scaling interaction:")[0].split()


def handwritten_moe_gate_weights(hidden_dim, layer_idx, n_layer,
                                 target=0.05, modulation=0.5):
    """Return (weight [1,H], bias [1]) float32 tensors, written in code.

    Deterministic: same inputs -> identical tensors, every run, no RNG.
    Raises ValueError on out-of-range knobs (fail loud, never silent).
    """
    H, L, N = int(hidden_dim), int(layer_idx), int(n_layer)
    if H <= 0 or N <= 0 or not (0 <= L < N):
        raise ValueError(f"bad shape H={H} L={L} N={N}")
    if not (0.0 < float(target) < 1.0):
        raise ValueError("target gate must be in (0,1)")
    if not (0.0 <= float(modulation) <= 1.0):
        raise ValueError("modulation must be in [0,1]")
    depth_frac = 1.0 if N == 1 else L / (N - 1)
    g_layer = float(target) * (0.5 + 0.5 * depth_frac)
    b = math.atanh(g_layer)
    mask = L + 1
    signs = torch.tensor(
        [1.0 if bin(j & mask).count("1") % 2 == 0 else -1.0
         for j in range(H)], dtype=torch.float32)
    w = (float(modulation) * b / math.sqrt(H)) * signs
    return w.reshape(1, H), torch.tensor([b], dtype=torch.float32)


@torch.no_grad()
def apply_handwritten_moe_gate(blocks, target=0.05, modulation=0.5):
    """Write the program into each block's moe.moe_gate in place.

    `blocks` is a sequence of transformer blocks each exposing
    .moe.moe_gate (nn.Linear H->1). Returns per-layer stats list.
    Works on a freshly built model or a checkpoint-loaded one; callers
    gate this behind config use_handwritten_moe_gate (default off).
    """
    blocks = list(blocks)
    stats = []
    for L, blk in enumerate(blocks):
        gate = blk.moe.moe_gate
        H = gate.weight.shape[1]
        w, b = handwritten_moe_gate_weights(H, L, len(blocks),
                                            target=target,
                                            modulation=modulation)
        gate.weight.data.copy_(w.to(gate.weight.dtype))
        gate.bias.data.copy_(b.to(gate.bias.dtype))
        stats.append({"layer": L, "target_g": float(torch.tanh(b)),
                      "bias": float(b), "weight_abs": float(w.abs().max()),
                      "sign_balance": float((w > 0).float().mean())})
    return stats
