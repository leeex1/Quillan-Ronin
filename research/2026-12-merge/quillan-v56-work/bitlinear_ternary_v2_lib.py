"""True ternary BitLinear for Mini conversion (prep 2026-12-20, NO launch).

Forward contract (the only thing that counts as ternary):
  effective weight Wq = gamma * RoundClip(W_shadow / gamma, -1, 1)
  => every effective weight is EXACTLY in {-gamma, 0, +gamma}.
  gamma = absmean(W_shadow) per-tensor (BitNet b1.58 canonical), detached.
  Activations: per-token absmax INT8 [-127,127], dequantized, clipped STE.
Backward: clipped STE -- grad passes to fp32 shadow where |W/gamma|<=1,
  leak (default 0) outside. STE is biased; never claim unbiased.
fp32 shadow = STE latent master weights ONLY. It is never used directly
  in forward; forward sees Wq. Export = packed trits + gamma, shadow dropped.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

def _clipped_ste_round_clip(xs, lo, hi, leak=0.0):
    clipped = torch.clamp(xs, lo, hi)
    q = torch.round(clipped)
    proxy = clipped + leak * (xs - clipped) if leak else clipped
    at_bound = (xs.detach() == lo) | (xs.detach() == hi)
    proxy = proxy + torch.where(at_bound, (xs - xs.detach()) * (1.0 - leak),
                                torch.zeros_like(xs))
    return proxy + (q - proxy).detach()

def ternary_weight(w_shadow, gamma_mode="per_tensor", eps=1e-5, leak=0.0, gamma_scale=1.0):
    """Return (Wq, gamma). Wq values exactly {-gamma,0,+gamma}."""
    if gamma_mode == "per_tensor":
        gamma = (w_shadow.detach().abs().mean()*gamma_scale).clamp(min=eps)
    elif gamma_mode == "per_row":  # declared deviation, legacy identity only
        gamma = (w_shadow.detach().abs().mean(dim=-1, keepdim=True)*gamma_scale).clamp(min=eps)
    else:
        raise ValueError(gamma_mode)
    return _clipped_ste_round_clip(w_shadow / gamma, -1.0, 1.0, leak) * gamma, gamma

def quantize_activation_int8(x, leak=0.0):
    scale = 127.0 / x.detach().abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5)
    return _clipped_ste_round_clip(x * scale, -127.0, 127.0, leak) / scale

class BitLinearSTE(nn.Module):
    """Ternary linear. Shadow fp32 latent; forward ternary-only. Bias exempt fp32."""
    def __init__(self, in_features, out_features, bias=True,
                 gamma_mode="per_tensor", quantize_act=True, ste_leak=0.0, gamma_scale=1.0):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.gamma_mode, self.quantize_act, self.ste_leak, self.gamma_scale = gamma_mode, quantize_act, ste_leak, gamma_scale
        self.weight_shadow = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float32))
        nn.init.normal_(self.weight_shadow, std=1.0 / in_features ** 0.5)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.register_buffer("_last_gamma", torch.zeros(1), persistent=False)
        self._cached_wq=None

    @classmethod
    def from_bf16(cls, weight_bf16, bias=None, **kw):
        """Conversion init: shadow = exact fp32 copy of bf16 base weight."""
        out_f, in_f = weight_bf16.shape
        m = cls(in_f, out_f, bias=bias is not None, **kw)
        with torch.no_grad():
            m.weight_shadow.copy_(weight_bf16.float())
            if bias is not None:
                m.bias.copy_(bias.float())
        return m

    def effective_weight(self):
        if self._cached_wq is not None:return self._cached_wq
        wq, gamma = ternary_weight(self.weight_shadow, self.gamma_mode, leak=self.ste_leak, gamma_scale=self.gamma_scale)
        self._last_gamma = gamma.detach().clone()
        return wq

    def cache_eval_weight(self):
        with torch.no_grad():self._cached_wq=self.effective_weight().detach().clone()
    def clear_eval_cache(self):self._cached_wq=None
    def forward(self, x):
        wq = self.effective_weight()
        xq = quantize_activation_int8(x.float(), self.ste_leak) if self.quantize_act else x.float()
        return F.linear(xq.float(), wq.float(), self.bias.float() if self.bias is not None else None).to(x.dtype)

    @torch.no_grad()
    def audit_ternary(self):
        wq, gamma = ternary_weight(self.weight_shadow, self.gamma_mode, gamma_scale=self.gamma_scale)
        ratio = wq / gamma
        ok = bool(torch.all((ratio == -1) | (ratio == 0) | (ratio == 1)))
        return {"ok": ok, "zero_frac": float((ratio == 0).float().mean()),
                "gamma": float(gamma.mean()), "gamma_scale": self.gamma_scale, "gamma_mode": self.gamma_mode, "numel": int(wq.numel()),
                "unique_ratio": sorted(set(ratio.unique().tolist()))}

    @torch.no_grad()
    def export_packed(self):
        """Inference artifact: trits int8 {-1,0,1} + gamma. No shadow, no float weight."""
        wq, gamma = ternary_weight(self.weight_shadow, self.gamma_mode, gamma_scale=self.gamma_scale)
        return {"trits": torch.round(wq / gamma).to(torch.int8),
                "gamma": gamma, "bias": self.bias.detach().clone() if self.bias is not None else None}

# --- Tensor classification for union Mini checkpoint (665,048,805) ---
# ternary: backbone linears. exempt: declared, with reason. aux_off: modules
# OFF in runner, declared FP, never claimed ternary/active.
TERNARY_PATTERNS = (".attn.c_attn.weight", ".attn.c_proj.weight",
                    ".moe.c_fc.weight", ".moe.c_proj.weight")
EXEMPT_RULES = [
    ("embedding_tied_head", ("model.wte.weight",),
     "245.19M tied embed/head FP: BitNet keeps embed/head higher precision; "
     "ternary head over 273,648 vocab destroys logit resolution; donor token rows live here"),
    ("norm", ("ln_1.weight", "ln_2.weight", "ln_f.weight"), "norms FP (SubLN/RMSNorm in b1.58)"),
    ("bias", (".bias",), "biases FP; legacy bias-dominated core, removing = different model"),
    ("router_gate", ("moe_gate.weight", "router.weight", "pull_gate"),
     "dense-pull routing math FP; 34-way pull entropy is the gate signal, ternary gate = quantized routing"),
    ("expert_factors", ("lora_A", "lora_B", "swarm."),
     "council expert rank-4 factors FP: rank budget is scale-in knob; ternary rank-4 factor collapses expert identity"),
    ("prism", ("prism.",), "prism FP stage-1; BitLinear prism exists in code, migrate stage-2 measured, not silent"),
]
def classify(name):
    if any(p in name for p in TERNARY_PATTERNS):
        return ("ternary", "backbone BitLinear STE")
    for cat, pats, why in EXEMPT_RULES:
        if any(p in name for p in pats):
            return ("exempt:" + cat, why)
    return ("aux_off_fp", "auxiliary module OFF in runner; declared FP, not active, not ternary")
