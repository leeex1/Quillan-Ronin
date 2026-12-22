"""Fixed measurement + fp32 core deltas for Mini core SFT v2 (audit 2026-12-20).

Fixes vs 325d4900 runner:
1. Pooled pull: entropy over ALL captured token rows x layers x forwards,
   never pulls[-24:] (single final token of last prompt).
2. Core training via fp32 delta parameters applied in forward hooks;
   bf16 base frozen. Delta accumulates in fp32 (Adam step ~5e-7 is
   ~1000x below bf16 ULP near 1.0, so direct bf16 core training rounded
   away: LN 0/43904 changed in audited run).
"""
import torch
import torch.nn.functional as F


def pooled_pull_stats(pulls):
    """Pool every captured pull row. pulls: list of tensors [..., n_experts]."""
    if not pulls:
        return {}
    rows = torch.cat([p.detach().float().reshape(-1, p.shape[-1]) for p in pulls], dim=0)
    Pn = rows / rows.sum(-1, keepdim=True).clamp_min(1e-12)
    H = -(Pn.clamp_min(1e-9).log() * Pn).sum(-1)
    return {
        "pull_entropy": round(float(H.mean()), 4),
        "pull_entropy_std": round(float(H.std()), 4) if H.numel() > 1 else 0.0,
        "max_mean_pull": round(float(Pn.mean(0).max()), 4),
        "pull_rows": int(rows.shape[0]),
        "pull_forwards": int(len(pulls)),
    }


def _is_core_param(name):
    parts = name.split(".")
    is_ln = (len(parts) >= 3 and parts[0] == "h" and parts[2] in ("ln_1", "ln_2")
             and name.endswith(".weight")) or name == "ln_f.weight"
    is_bias = name.endswith(("attn.c_attn.bias", "attn.c_proj.bias",
                             "moe.c_fc.bias", "moe.c_proj.bias"))
    is_gate = ".moe.moe_gate." in name
    return is_ln or is_bias or is_gate


def attach_core_deltas(m):
    """Freeze bf16 core base; return (deltas dict name->fp32 Parameter, params).

    Forward hooks add delta contributions cast to activation dtype. The delta
    itself is added (not base+delta), so small fp32 deltas are representable
    in bf16 activation space instead of rounding against base ~1.0.
    """
    modules = dict(m.named_modules())
    deltas = {}
    for name, p in m.named_parameters():
        if _is_core_param(name):
            p.requires_grad_(False)
            deltas[name] = torch.nn.Parameter(
                torch.zeros(p.shape, dtype=torch.float32, device=p.device))
    for name, delta in deltas.items():
        mod_name, _, attr = name.rpartition(".")
        mod = modules[mod_name]
        if attr == "weight" and mod.__class__.__name__ == "RMSNorm":
            eps = float(getattr(mod, "eps", None) or 1e-5)
            def ln_hook(mod, args, out, delta=delta, eps=eps):
                x = args[0].float()
                normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
                return out + (normed * delta).to(out.dtype)
            mod.register_forward_hook(ln_hook)
        elif attr == "bias":
            def bias_hook(mod, args, out, delta=delta):
                return out + delta.to(out.dtype)
            mod.register_forward_hook(bias_hook)
        elif attr == "weight":  # moe_gate Linear weight
            def gate_hook(mod, args, out, delta=delta):
                return out + (args[0].float() @ delta.T).to(out.dtype)
            mod.register_forward_hook(gate_hook)
        else:
            raise ValueError(f"unhandled core param {name}")
    return deltas, list(deltas.values())


def core_delta_stats(deltas):
    ln_max = bias_rms_max = gate_max = 0.0
    total_norm_sq = 0.0
    nonzero = 0
    total = 0
    for name, d in deltas.items():
        df = d.detach().float()
        total_norm_sq += float(df.pow(2).sum())
        nonzero += int((df != 0).sum())
        total += df.numel()
        if "ln_" in name or name == "ln_f.weight":
            ln_max = max(ln_max, float(df.abs().max()))
        elif ".moe.moe_gate." in name:
            gate_max = max(gate_max, float(df.abs().max()))
        elif name.endswith(".bias"):
            bias_rms_max = max(bias_rms_max, float(df.pow(2).mean().sqrt()))
    return {
        "core_ln_delta_max": round(ln_max, 8),
        "core_bias_delta_rms_max": round(bias_rms_max, 8),
        "core_gate_delta_max": round(gate_max, 8),
        "core_delta_norm": round(total_norm_sq ** 0.5, 8),
        "core_delta_nonzero": nonzero,
        "core_delta_total": total,
    }


def merge_core_deltas(m, deltas):
    """Fold fp32 deltas into bf16 base params (final bound artifact only)."""
    params = dict(m.named_parameters())
    with torch.no_grad():
        for name, d in deltas.items():
            if bool((d != 0).any()):
                params[name].add_(d.detach().to(params[name].dtype))
                d.zero_()
