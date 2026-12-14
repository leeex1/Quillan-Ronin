#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quillan-Ronin v5.5-ONI — Turnkey Google Colab GPU QAT + JEPA + Reasoning Distillation Kit.

Combines:
  1. Next-token Cross-Entropy on <think>...</think> reasoning + final answer traces
     from `samurai_clean_reasoning_v1.jsonl` (28,094 deduplicated reasoning traces).
  2. JEPA Latent Predictive Auxiliary Loss + LeJEPA SIGReg Anti-Collapse
     from Balestriero & LeCun, "Proving and Improving the Platonic Representation
     Hypothesis with JEPAs" (arXiv:2610.39302v1, 109M text JEPA beating 72B LLMs):
       L_JEPA(f) = E_{(x1,x2)~pi}[ || p_phi(f(x1)) - sg(f_EMA(x2)) ||_2^2 ]
                   + lambda_sigreg * Omega_SIGReg(f(x1))
     where (x1, x2) are "good views" of the same reasoning episode (trimmed/masked
     reasoning context vs. target reasoning+answer representation), f_EMA is updated
     by exponential moving average, and Omega_SIGReg aligns 1D random projections to
     N(0, 1) via the Epps-Pulley characteristic function statistic (with gradient
     clipping max_norm=1.0 per Table 8 to prevent collapse).
  3. Edge-Native Quantization-Aware Training (QAT) for zero-GPU `Quillan.cpp` QLON v2:
     - `bitnet158`: BitNet b1.58 per-row absmean STE ternary {-1, 0, +1} + INT8 act STE.
     - `bitnet_v2`: BitNet v2 H-BitLinear (online Fast Walsh-Hadamard Transform +
                    ternary STE weights + native INT4/INT8 activation STE, arXiv:2504.18415).
     - `littlebit_v2`: Dual-scale row/col absmean ternary STE + optional low-rank
                       latent residual U @ V^T (foldable to QLON v2 I2_S on export).

Supports Google Colab T4 (16GB), L4 (24GB), A100 (40/80GB), and fast CPU `--smoke-test`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pathlib
import random
import struct
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# =============================================================================
# 1. GPU Tier Auto-Detection & Hardware Presets (T4 / L4 / A100 / CPU)
# =============================================================================

@dataclass
class GPUProfile:
    name: str
    dtype: torch.dtype
    batch_size: int
    grad_accum: int
    max_seq_len: int
    grad_checkpointing: bool
    use_lora_only: bool


def detect_gpu_profile(requested: str = "auto") -> GPUProfile:
    """Select optimal memory/precision preset for Colab T4 / L4 / A100 or CPU."""
    req = requested.lower().strip()
    if req == "cpu" or not torch.cuda.is_available():
        return GPUProfile("cpu", torch.float32, batch_size=2, grad_accum=1, max_seq_len=128, grad_checkpointing=False, use_lora_only=False)

    gpu_name = torch.cuda.get_device_name(0).lower()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = torch.cuda.is_bf16_supported()

    if req == "t4" or (req == "auto" and ("t4" in gpu_name or vram_gb < 20.0)):
        return GPUProfile(
            name=f"T4 ({vram_gb:.1f}GB)",
            dtype=torch.float16,
            batch_size=1,
            grad_accum=16,
            max_seq_len=1024,
            grad_checkpointing=True,
            use_lora_only=True,
        )
    if req == "l4" or (req == "auto" and ("l4" in gpu_name or vram_gb < 36.0)):
        return GPUProfile(
            name=f"L4 ({vram_gb:.1f}GB)",
            dtype=torch.bfloat16 if bf16_ok else torch.float16,
            batch_size=2,
            grad_accum=8,
            max_seq_len=1536,
            grad_checkpointing=True,
            use_lora_only=False,
        )
    return GPUProfile(
        name=f"A100 ({vram_gb:.1f}GB)",
        dtype=torch.bfloat16 if bf16_ok else torch.float16,
        batch_size=4,
        grad_accum=4,
        max_seq_len=2048,
        grad_checkpointing=True,
        use_lora_only=False,
    )


# =============================================================================
# 2. BitNet b1.58 / BitNet v2 (H-BitLinear) / LittleBit v2 QAT Modules
# =============================================================================

def _fast_walsh_hadamard(x: torch.Tensor) -> torch.Tensor:
    """Orthogonal Fast Walsh-Hadamard Transform along last dim (power-of-2 block)."""
    orig_shape = x.shape
    d = orig_shape[-1]
    if d <= 1:
        return x
    # Apply blockwise FWHT on largest power-of-2 divisor if d is not a power of 2
    p2 = 1
    while (p2 << 1) <= d and (d % (p2 << 1)) == 0:
        p2 <<= 1
    if p2 <= 1:
        return x

    res = x.float().reshape(-1, d // p2, p2).clone()
    h = 1
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    while h < p2:
        res = res.reshape(-1, p2 // (2 * h), 2, h)
        u = res[:, :, 0, :].clone()
        v = res[:, :, 1, :].clone()
        res[:, :, 0, :] = (u + v) * inv_sqrt2
        res[:, :, 1, :] = (u - v) * inv_sqrt2
        h *= 2
    return res.reshape(orig_shape).to(dtype=x.dtype)


class HadamardSTE(torch.autograd.Function):
    """Online Hadamard transform with exact orthogonal backward (BitNet v2 Eq. 7-8)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        return _fast_walsh_hadamard(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        return _fast_walsh_hadamard(grad_output)


def ste_round_clip(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    q = torch.clamp(torch.round(x), lo, hi)
    return x + (q - x).detach()


def quantize_act_int8_ste(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-token absmax INT8 activation STE (BitNet b1.58 / v2 Eq. 5)."""
    gamma = x.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    x_q = ste_round_clip(x * (127.0 / gamma), -128.0, 127.0)
    return x_q * (gamma / 127.0)


def quantize_act_int4_ste(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-token absmean INT4 activation STE (BitNet v2 Eq. 6, sqrt(7) scale)."""
    beta = x.abs().mean(dim=-1, keepdim=True).clamp(min=eps)
    sqrt7 = math.sqrt(7.0)
    x_q = ste_round_clip(x * (sqrt7 / beta), -8.0, 7.0)
    return x_q * (beta / sqrt7)


class QATLinear(nn.Module):
    """
    Drop-in QAT Linear wrapper supporting:
      - `bitnet158`: Per-row absmean ternary STE {-1, 0, +1} + INT8 act STE.
                     Exact 1:1 match with `Quillan.cpp` QLON v2 `pack_i2s_interleaved`.
      - `bitnet_v2`: Online Hadamard transform H_m(x) + per-row ternary STE + INT4 act STE.
      - `littlebit_v2`: Dual-scale row/col absmean ternary STE:
                        W_q = diag(r) * RoundClip(W / (r * c^T), -1, 1) * diag(c)
                        + optional low-rank latent residual (U @ V^T) for sub-bit recovery.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        quant_mode: str = "bitnet158",
        act_bits: int = 8,
        littlebit_rank: int = 8,
    ) -> None:
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.quant_mode = quant_mode
        self.act_bits = act_bits
        self.littlebit_rank = littlebit_rank if quant_mode == "littlebit_v2" else 0

        self.weight = nn.Parameter(base_linear.weight.detach().clone())
        if base_linear.bias is not None:
            self.bias = nn.Parameter(base_linear.bias.detach().clone())
        else:
            self.register_parameter("bias", None)

        if self.quant_mode == "littlebit_v2":
            # Learnable dual row/column scale factors (initialized from weight absmean)
            with torch.no_grad():
                w_abs = self.weight.detach().float().abs()
                r0 = w_abs.mean(dim=1, keepdim=True).clamp(min=1e-5).sqrt()
                c0 = (w_abs / r0.clamp(min=1e-5)).mean(dim=0, keepdim=True).clamp(min=1e-5)
            self.row_scale = nn.Parameter(r0.to(self.weight.dtype))
            self.col_scale = nn.Parameter(c0.to(self.weight.dtype))
            if self.littlebit_rank > 0:
                r = min(self.littlebit_rank, self.in_features, self.out_features)
                self.latent_u = nn.Parameter(torch.zeros(self.out_features, r, dtype=self.weight.dtype))
                self.latent_v = nn.Parameter(
                    torch.randn(r, self.in_features, dtype=self.weight.dtype) * (1.0 / math.sqrt(self.in_features))
                )
            else:
                self.register_parameter("latent_u", None)
                self.register_parameter("latent_v", None)
        else:
            self.register_parameter("row_scale", None)
            self.register_parameter("col_scale", None)
            self.register_parameter("latent_u", None)
            self.register_parameter("latent_v", None)

    def quantize_weight(self) -> torch.Tensor:
        w = self.weight
        if self.quant_mode == "littlebit_v2":
            scale = (self.row_scale.abs().clamp(min=1e-5) * self.col_scale.abs().clamp(min=1e-5)).clamp(min=1e-6)
            w_tri = ste_round_clip(w / scale, -1.0, 1.0)
            w_q = w_tri * scale
            if self.latent_u is not None and self.latent_v is not None:
                w_q = w_q + (self.latent_u @ self.latent_v)
            return w_q

        # bitnet158 & bitnet_v2: per-row absmean ternary STE (matches QLON v2 pack_i2s_interleaved)
        row_alpha = w.abs().mean(dim=1, keepdim=True).clamp(min=1e-6)
        w_tri = ste_round_clip(w / row_alpha, -1.0, 1.0)
        return w_tri * row_alpha

    def effective_weight_fp32(self) -> torch.Tensor:
        """Return folded FP32 weight matrix suitable for QLON v2 ternary packing."""
        with torch.no_grad():
            w = self.weight.detach().float()
            if self.quant_mode == "littlebit_v2" and self.latent_u is not None and self.latent_v is not None:
                w = w + (self.latent_u.detach().float() @ self.latent_v.detach().float())
            return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x
        if self.quant_mode == "bitnet_v2":
            x_in = HadamardSTE.apply(x_in)
            x_in = quantize_act_int4_ste(x_in) if self.act_bits <= 4 else quantize_act_int8_ste(x_in)
        elif self.quant_mode in ("bitnet158", "littlebit_v2"):
            x_in = quantize_act_int8_ste(x_in) if self.act_bits >= 8 else quantize_act_int4_ste(x_in)

        w_q = self.quantize_weight()
        return F.linear(x_in, w_q, self.bias)


def inject_qat_layers(
    model: nn.Module,
    quant_mode: str = "bitnet158",
    act_bits: int = 8,
    littlebit_rank: int = 8,
    skip_names: Sequence[str] = ("lm_head", "wte", "embed", "router", "gate"),
) -> int:
    """Replace backbone nn.Linear modules in-place with QATLinear, skipping embeddings/routers."""
    if quant_mode == "none":
        return 0
    replaced = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if any(skip in full_name.lower() for skip in skip_names):
                continue
            if isinstance(child, nn.Linear) and not isinstance(child, QATLinear):
                qat_mod = QATLinear(
                    child,
                    quant_mode=quant_mode,
                    act_bits=act_bits,
                    littlebit_rank=littlebit_rank,
                )
                setattr(module, child_name, qat_mod)
                replaced += 1
    return replaced


# =============================================================================
# 3. JEPA Latent Predictive Objective + LeJEPA SIGReg Anti-Collapse
#    (Balestriero & LeCun, arXiv:2610.39302v1 — 109M Text JEPA)
# =============================================================================

class SIGRegLoss(nn.Module):
    """
    Sketched Isotropic Gaussian Regularization (LeJEPA / Epps-Pulley CF test).
    Projects latent embeddings Z in R^{B x D} onto K random unit vectors u_k ~ S^{D-1}
    and matches empirical 1D characteristic functions to N(0, 1): phi_0(t) = exp(-t^2 / 2).
    """

    def __init__(self, num_slices: int = 64, num_knots: int = 17, t_max: float = 3.0) -> None:
        super().__init__()
        self.num_slices = num_slices
        t = torch.linspace(-t_max, t_max, num_knots)
        # Gaussian integration weights w(t) = exp(-t^2 / 2)
        w = torch.exp(-0.5 * t * t)
        w = w / w.sum()
        self.register_buffer("t_grid", t)
        self.register_buffer("weights", w)
        self.register_buffer("phi_target", torch.exp(-0.5 * t * t))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: [N, D] latent vectors (N >= 2)."""
        if z.dim() > 2:
            z = z.reshape(-1, z.shape[-1])
        n, d = z.shape
        if n < 2:
            return z.new_zeros(())

        # Standardize per-batch to zero mean / unit RMS so scale drift doesn't break CF
        z_f = z.float()
        z_centered = z_f - z_f.mean(dim=0, keepdim=True)
        std = z_centered.std(dim=0, keepdim=True).clamp(min=1e-4)
        z_norm = z_centered / std

        # Random unit directions u_k in R^{D x K}
        dirs = torch.randn(d, self.num_slices, device=z.device, dtype=torch.float32)
        dirs = F.normalize(dirs, dim=0)
        proj = z_norm @ dirs  # [N, K]

        # Empirical CF: E[cos(t * proj)] + i E[sin(t * proj)]
        angles = proj.unsqueeze(-1) * self.t_grid.view(1, 1, -1)  # [N, K, T]
        cf_real = torch.cos(angles).mean(dim=0)  # [K, T]
        cf_imag = torch.sin(angles).mean(dim=0)  # [K, T]

        diff_sq = (cf_real - self.phi_target.view(1, -1)) ** 2 + cf_imag ** 2
        epps_pulley = (diff_sq * self.weights.view(1, -1)).sum(dim=-1).mean()

        # VICReg variance floor safeguard (prevents zero-variance collapse on tiny batches)
        var_floor = F.relu(1.0 - torch.sqrt(z_centered.var(dim=0, unbiased=False) + 1e-4)).mean()
        return epps_pulley + 0.25 * var_floor


class JEPALatentHead(nn.Module):
    """
    JEPA Online Projector + Predictor + EMA Target Projector for Causal LMs.

    Given pooled hidden states h1 (view 1: prompt + trimmed/masked <think>)
    and h2 (view 2: prompt + full <think> + answer):
      - Online encoder projects h1 -> z1 = proj_online(h1)
      - Predictor maps z1 -> z_hat = predictor(z1)
      - EMA target encoder projects h2 -> z2_ema = sg(proj_ema(h2))
      - Predictive loss: || norm(z_hat) - norm(z2_ema) ||_2^2
      - Anti-collapse loss: SIGReg(z1)
    """

    def __init__(
        self,
        hidden_dim: int,
        latent_dim: int = 256,
        ema_momentum: float = 0.992,
        sigreg_slices: int = 64,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.ema_momentum = ema_momentum

        self.proj_online = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim, bias=False),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim, bias=False),
        )
        self.predictor = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim, bias=False),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim, bias=False),
        )
        self.proj_ema = copy.deepcopy(self.proj_online)
        for p in self.proj_ema.parameters():
            p.requires_grad = False

        self.sigreg = SIGRegLoss(num_slices=sigreg_slices)

    @torch.no_grad()
    def update_ema(self, momentum: Optional[float] = None) -> float:
        """EMA update: theta_ema <- m * theta_ema + (1 - m) * theta_online. Returns L2 delta."""
        m = self.ema_momentum if momentum is None else momentum
        total_delta_sq = 0.0
        for p_ema, p_on in zip(self.proj_ema.parameters(), self.proj_online.parameters()):
            prev = p_ema.data.clone()
            p_ema.data.mul_(m).add_(p_on.data, alpha=1.0 - m)
            total_delta_sq += float((p_ema.data - prev).float().pow(2).sum().item())
        return math.sqrt(total_delta_sq)

    def forward(
        self,
        h_view1: torch.Tensor,
        h_view2: torch.Tensor,
        sigreg_weight: float = 0.02,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        h_view1, h_view2: [B, D] pooled hidden representations of two good views.
        Returns (total_jepa_loss, metrics_dict).
        """
        z1 = self.proj_online(h_view1.float())
        z_pred = self.predictor(z1)
        with torch.no_grad():
            z2_target = self.proj_ema(h_view2.float())

        # L2-normalized predictive invariance loss (rotation-invariant per Thm. 1)
        z_pred_n = F.normalize(z_pred, dim=-1)
        z2_n = F.normalize(z2_target, dim=-1)
        pred_loss = (z_pred_n - z2_n).pow(2).sum(dim=-1).mean()

        reg_loss = self.sigreg(z1)
        total = pred_loss + sigreg_weight * reg_loss
        return total, {
            "jepa_pred_loss": float(pred_loss.detach().item()),
            "jepa_sigreg_loss": float(reg_loss.detach().item()),
        }


# =============================================================================
# 4. Dataset Loader with Good-View JEPA Pairing (`samurai_clean_reasoning_v1.jsonl`)
# =============================================================================

DEFAULT_SYSTEM_PROMPT = (
    "You are Quillan-Ronin v5.5-ONI, a sovereign reasoning model built by CrashOverrideX "
    "with a 34-Council architecture and Bushido ethics. Think step by step inside "
    "<think>...</think> tags before giving your final answer."
)


class SamuraiReasoningJEPADataset(Dataset):
    """
    Loads `samurai_clean_reasoning_v1.jsonl` (fields: system, user, think, answer).
    Produces:
      - Full CE sequence (`input_ids`, `labels` masked on prompt tokens)
      - Good-view JEPA pair (`view1_ids`, `view2_ids`):
        View 1 = prompt + randomly trimmed/15%-masked <think> span (Table 8 recipe)
        View 2 = prompt + full <think> + final answer (target scene representation)
    """

    def __init__(
        self,
        jsonl_path: str,
        tokenizer: Any,
        max_seq_len: int = 1024,
        max_samples: Optional[int] = None,
        mask_prob: float = 0.15,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.mask_prob = mask_prob
        self.records: List[Dict[str, str]] = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                user = (rec.get("user") or "").strip()
                answer = (rec.get("answer") or "").strip()
                if not user or not answer:
                    continue
                self.records.append(
                    {
                        "system": (rec.get("system") or DEFAULT_SYSTEM_PROMPT).strip(),
                        "user": user,
                        "think": (rec.get("think") or "").strip(),
                        "answer": answer,
                    }
                )
                if max_samples is not None and len(self.records) >= max_samples:
                    break

        self.pad_id = getattr(tokenizer, "pad_token_id", None)
        if self.pad_id is None:
            self.pad_id = getattr(tokenizer, "eos_token_id", 200000) or 0
        self.eos_id = getattr(tokenizer, "eos_token_id", 200000) or 0

    def __len__(self) -> int:
        return len(self.records)

    def _encode(self, text: str, max_len: int) -> List[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return ids[:max_len]

    def _trim_and_mask(self, ids: List[int]) -> List[int]:
        """Good-view crop (50-90%) + 15% random token masking per arXiv:2610.39302v1 Table 8."""
        if len(ids) <= 8:
            return list(ids)
        keep_frac = random.uniform(0.55, 0.90)
        keep_len = max(4, int(len(ids) * keep_frac))
        start = random.randint(0, max(0, len(ids) - keep_len))
        cropped = list(ids[start : start + keep_len])
        for i in range(len(cropped)):
            if random.random() < self.mask_prob:
                cropped[i] = self.pad_id
        return cropped

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        rec = self.records[idx]
        prompt = f"<|quillan_start|>{rec['system']}\n<|quillan_user|>{rec['user']}\n<|quillan_assistant|>"
        if rec["think"]:
            completion = f"<think>\n{rec['think']}\n</think>\n{rec['answer']}"
            view1_text = f"<|quillan_user|>{rec['user']}\n<think>\n{rec['think']}\n</think>"
        else:
            completion = rec["answer"]
            view1_text = f"<|quillan_user|>{rec['user']}"

        prompt_ids = self._encode(prompt, self.max_seq_len // 2)
        comp_ids = self._encode(completion, self.max_seq_len - len(prompt_ids) - 1) + [self.eos_id]

        input_ids = (prompt_ids + comp_ids)[: self.max_seq_len]
        labels = ([-100] * len(prompt_ids) + comp_ids)[: self.max_seq_len]

        # Good views for JEPA latent alignment
        v1_raw = self._encode(view1_text, min(256, self.max_seq_len))
        v1_ids = self._trim_and_mask(v1_raw)
        v2_ids = self._encode(f"<|quillan_user|>{rec['user']}\n{rec['answer']}", min(256, self.max_seq_len))

        return {
            "input_ids": input_ids,
            "labels": labels,
            "view1_ids": v1_ids,
            "view2_ids": v2_ids,
        }


def collate_jepa_batch(batch: List[Dict[str, List[int]]], pad_id: int) -> Dict[str, torch.Tensor]:
    def _pad(key: str, pad_val: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seqs = [b[key] for b in batch]
        max_l = max(len(s) for s in seqs)
        out = torch.full((len(seqs), max_l), pad_val, dtype=torch.long)
        mask = torch.zeros((len(seqs), max_l), dtype=torch.float32)
        for i, s in enumerate(seqs):
            out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1.0
        return out, mask

    input_ids, attn_mask = _pad("input_ids", pad_id)
    labels, _ = _pad("labels", -100)
    view1_ids, view1_mask = _pad("view1_ids", pad_id)
    view2_ids, view2_mask = _pad("view2_ids", pad_id)
    return {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "labels": labels,
        "view1_ids": view1_ids,
        "view1_mask": view1_mask,
        "view2_ids": view2_ids,
        "view2_mask": view2_mask,
    }


# =============================================================================
# 5. Hidden-State Hook Helper & QLON v2 Exporter (Quillan.cpp Compatible)
# =============================================================================

class FinalNormHook:
    """Captures [B, T, D] hidden states from final RMSNorm/LayerNorm without touching model code."""

    def __init__(self, model: nn.Module) -> None:
        self.last_hidden: Optional[torch.Tensor] = None
        target = self._locate_norm(model)
        self._handle = target.register_forward_hook(self._hook_fn)

    @staticmethod
    def _locate_norm(model: nn.Module) -> nn.Module:
        core = getattr(model, "model", model)
        for attr in ("ln_f", "norm", "final_layernorm"):
            mod = getattr(core, attr, None)
            if mod is not None:
                return mod
        raise RuntimeError("Could not locate final norm layer (ln_f / norm) for JEPA hook.")

    def _hook_fn(self, module: nn.Module, inp: Any, out: torch.Tensor) -> None:
        self.last_hidden = out[0] if isinstance(out, tuple) else out

    def masked_mean_pool(self, mask: torch.Tensor) -> torch.Tensor:
        if self.last_hidden is None:
            raise RuntimeError("FinalNormHook did not capture hidden states.")
        h = self.last_hidden
        m = mask.to(device=h.device, dtype=h.dtype).unsqueeze(-1)
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    def remove(self) -> None:
        self._handle.remove()


QLON_MAGIC = 0x514C4F4E
QLON_VERSION = 2


def pack_i2s_interleaved(weight_fp32: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize [out_dim, in_dim] FP32 matrix to BitNet I2_S 2-bit interleaved 128-stride bytes."""
    w = weight_fp32.detach().float().cpu()
    out_dim, in_dim = int(w.shape[0]), int(w.shape[1])
    row_scales = w.abs().mean(dim=1).clamp(min=1e-8)
    tri = torch.clamp(torch.round(w / row_scales.unsqueeze(1)), -1.0, 1.0).to(torch.int32) + 1

    tri_np = tri.numpy().astype(np.uint8)
    row_bytes = (in_dim + 3) // 4
    packed = np.zeros((out_dim, row_bytes), dtype=np.uint8)

    full_blocks = (in_dim // 128) * 128
    if full_blocks > 0:
        n_blk = full_blocks // 128
        blk = tri_np[:, :full_blocks].reshape(out_dim, n_blk, 4, 32)
        p_blk = blk[:, :, 0, :] | (blk[:, :, 1, :] << 2) | (blk[:, :, 2, :] << 4) | (blk[:, :, 3, :] << 6)
        packed[:, : (full_blocks // 4)] = p_blk.reshape(out_dim, n_blk * 32)

    for j in range(full_blocks, in_dim):
        packed[:, j >> 2] |= (tri_np[:, j] & 0x03) << ((j & 3) * 2)

    return row_scales.numpy().astype(np.float32), packed


def _write_qlon_matrix(f: Any, mod: nn.Module) -> None:
    if isinstance(mod, QATLinear):
        w = mod.effective_weight_fp32()
        b = mod.bias.detach().float().cpu().numpy().astype(np.float32) if mod.bias is not None else None
    elif hasattr(mod, "unpack_to_float"):
        w = mod.unpack_to_float(torch.float32)
        b = mod.bias.detach().float().cpu().numpy().astype(np.float32) if getattr(mod, "bias", None) is not None else None
    else:
        w = mod.weight.detach().float()
        b = mod.bias.detach().float().cpu().numpy().astype(np.float32) if getattr(mod, "bias", None) is not None else None

    scales, packed = pack_i2s_interleaved(w)
    out_dim, in_dim = int(w.shape[0]), int(w.shape[1])
    flags = 1 if b is not None else 0
    f.write(struct.pack("<BII", flags, in_dim, out_dim))
    scales.tofile(f)
    packed.tofile(f)
    if b is not None:
        b.tofile(f)


def export_qlon_v2_from_model(model: nn.Module, out_path: pathlib.Path, max_seq_len: int = 2048) -> None:
    """Export trained QuillanRoninOni / QuillanOniForCausalLM directly to QLON v2 for Quillan.cpp."""
    core = getattr(model, "model", model)
    cfg = getattr(core, "config", getattr(model, "config", None))
    if cfg is None or not hasattr(core, "h") or not hasattr(core, "wte"):
        raise RuntimeError("export_qlon_v2_from_model requires a QuillanRoninOni backbone (with .wte, .ln_f, .h).")

    vocab_size = int(getattr(cfg, "vocab_size"))
    hidden_dim = int(getattr(cfg, "hidden_dim", getattr(cfg, "hidden_size")))
    ffn_dim = int(getattr(cfg, "ffn_dim", getattr(cfg, "intermediate_size")))
    n_layer = int(getattr(cfg, "n_layer", getattr(cfg, "num_hidden_layers")))
    n_head = int(getattr(cfg, "n_head", getattr(cfg, "num_attention_heads")))
    n_kv = int(getattr(cfg, "num_key_value_heads", n_head) or n_head)
    head_dim = int(getattr(cfg, "head_dim", hidden_dim // n_head))
    rope_theta = float(getattr(cfg, "rope_base", getattr(cfg, "rope_theta", 500000.0)))
    eps = float(getattr(cfg, "rms_norm_eps", 1e-6))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".qlon.tmp")
    with open(tmp_path, "wb") as f:
        f.write(
            struct.pack(
                "<IIIIIIIIIIIff",
                QLON_MAGIC,
                QLON_VERSION,
                vocab_size,
                hidden_dim,
                ffn_dim,
                n_layer,
                n_head,
                n_kv,
                head_dim,
                int(max_seq_len),
                1,
                rope_theta,
                eps,
            )
        )
        core.wte.weight.detach().to(torch.float16).cpu().numpy().tofile(f)
        core.ln_f.weight.detach().float().cpu().numpy().astype(np.float32).tofile(f)
        for blk in core.h:
            blk.ln_1.weight.detach().float().cpu().numpy().astype(np.float32).tofile(f)
            blk.ln_2.weight.detach().float().cpu().numpy().astype(np.float32).tofile(f)
            _write_qlon_matrix(f, blk.attn.c_attn)
            _write_qlon_matrix(f, blk.attn.c_proj)
            _write_qlon_matrix(f, blk.moe.c_fc)
            _write_qlon_matrix(f, blk.moe.c_proj)

    tmp_path.replace(out_path)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[QLON v2] Exported {out_path} ({mb:.2f} MB)")


# =============================================================================
# 6. Fast CPU Smoke-Test Model & Self-Verification (--smoke-test)
# =============================================================================

class _TinyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class _TinyBlock(nn.Module):
    def __init__(self, d: int, ff: int) -> None:
        super().__init__()
        self.ln_1 = _TinyRMSNorm(d)
        self.attn = nn.Module()
        self.attn.c_attn = nn.Linear(d, d, bias=False)
        self.attn.c_proj = nn.Linear(d, d, bias=False)
        self.ln_2 = _TinyRMSNorm(d)
        self.moe = nn.Module()
        self.moe.c_fc = nn.Linear(d, ff, bias=False)
        self.moe.c_proj = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln_1(x)
        x = x + self.attn.c_proj(F.silu(self.attn.c_attn(h)))
        h2 = self.ln_2(x)
        x = x + self.moe.c_proj(F.silu(self.moe.c_fc(h2)))
        return x


class TinySmokeLM(nn.Module):
    """Minimal 2-layer transformer for <3s CPU smoke-test of CE + JEPA + QAT + EMA."""

    def __init__(self, vocab_size: int = 256, hidden_dim: int = 64, ffn_dim: int = 128, n_layer: int = 2) -> None:
        super().__init__()
        self.config = argparse.Namespace(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            ffn_dim=ffn_dim,
            n_layer=n_layer,
            n_head=4,
            num_key_value_heads=2,
            head_dim=16,
            rope_base=10000.0,
            rms_norm_eps=1e-6,
        )
        self.wte = nn.Embedding(vocab_size, hidden_dim)
        self.h = nn.ModuleList([_TinyBlock(hidden_dim, ffn_dim) for _ in range(n_layer)])
        self.ln_f = _TinyRMSNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None, **kwargs: Any) -> Any:
        x = self.wte(input_ids)
        for blk in self.h:
            x = blk(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        return argparse.Namespace(logits=logits, loss=loss)


def run_smoke_test() -> None:
    """Fast (<5s) random-init CPU smoke test across bitnet158, bitnet_v2, and littlebit_v2."""
    t0 = time.time()
    torch.manual_seed(42)
    device = torch.device("cpu")

    for mode in ("bitnet158", "bitnet_v2", "littlebit_v2"):
        model = TinySmokeLM(vocab_size=256, hidden_dim=64, ffn_dim=128, n_layer=2).to(device)
        n_qat = inject_qat_layers(model, quant_mode=mode, act_bits=4 if mode == "bitnet_v2" else 8, littlebit_rank=4)
        assert n_qat == 8, f"Expected 8 QAT layers, got {n_qat}"

        jepa = JEPALatentHead(hidden_dim=64, latent_dim=32, ema_momentum=0.95, sigreg_slices=16).to(device)
        hook = FinalNormHook(model)
        opt = torch.optim.AdamW(list(model.parameters()) + list(jepa.parameters()), lr=1e-3)

        losses: List[float] = []
        ema_deltas: List[float] = []
        grad_norms: List[float] = []

        for step in range(3):
            opt.zero_grad(set_to_none=True)
            ids = torch.randint(1, 255, (4, 24), device=device)
            labels = ids.clone()
            labels[:, :6] = -100
            v1_ids = ids[:, :16]
            v2_ids = ids[:, 4:]
            v1_mask = torch.ones_like(v1_ids, dtype=torch.float32)
            v2_mask = torch.ones_like(v2_ids, dtype=torch.float32)

            ce_out = model(input_ids=ids, labels=labels)
            ce_loss = ce_out.loss

            _ = model(input_ids=v1_ids)
            h1 = hook.masked_mean_pool(v1_mask)
            with torch.no_grad():
                _ = model(input_ids=v2_ids)
                h2 = hook.masked_mean_pool(v2_mask)

            jepa_loss, metrics = jepa(h1, h2, sigreg_weight=0.02)
            total_loss = ce_loss + 0.25 * jepa_loss
            assert torch.isfinite(total_loss), f"[{mode}] Non-finite loss: {total_loss}"

            total_loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(jepa.parameters()), 1.0).item())
            assert gnorm > 0.0 and math.isfinite(gnorm), f"[{mode}] Invalid grad norm: {gnorm}"
            opt.step()
            ema_delta = jepa.update_ema()
            assert ema_delta > 0.0 and math.isfinite(ema_delta), f"[{mode}] EMA did not update: {ema_delta}"

            losses.append(float(total_loss.item()))
            grad_norms.append(gnorm)
            ema_deltas.append(ema_delta)

        hook.remove()
        print(
            f"[SMOKE PASS] mode={mode:12s} | qat_layers={n_qat} | "
            f"loss={losses[0]:.4f}->{losses[-1]:.4f} | grad_norm={grad_norms[-1]:.4f} | "
            f"ema_delta={ema_deltas[-1]:.6f}"
        )

    print(f"[SMOKE COMPLETE] All 3 QAT+JEPA modes passed in {time.time() - t0:.2f}s")


# =============================================================================
# 7. Main Colab GPU QAT + JEPA + Reasoning Distillation Training Loop
# =============================================================================

def train(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    profile = detect_gpu_profile(args.gpu_profile)
    device = torch.device("cuda" if torch.cuda.is_available() and args.gpu_profile != "cpu" else "cpu")
    batch_size = args.batch_size or profile.batch_size
    grad_accum = args.grad_accum or profile.grad_accum
    max_seq_len = args.max_seq_len or profile.max_seq_len

    print(f"[QUILLAN v5.5 COLAB QAT+JEPA] Device={device} | Profile={profile.name} | dtype={profile.dtype}")
    print(f"[CONFIG] quant={args.quant_mode} | act_bits={args.act_bits} | jepa_w={args.jepa_weight} | sigreg_w={args.sigreg_weight}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 200000

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=profile.dtype,
    ).to(device)

    n_qat = inject_qat_layers(
        model,
        quant_mode=args.quant_mode,
        act_bits=args.act_bits,
        littlebit_rank=args.littlebit_rank,
    )
    print(f"[QAT] Injected {n_qat} `{args.quant_mode}` linear layers.")

    if profile.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            print("[MEM] Gradient checkpointing enabled.")
        except Exception as exc:
            print(f"[MEM] Gradient checkpointing skipped: {exc}")

    # Optional LoRA-only mode for 16GB T4 on 1.4B Flagship
    if args.use_lora or (profile.use_lora_only and args.use_lora is None):
        try:
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=args.lora_rank,
                lora_alpha=args.lora_rank * 2,
                target_modules=["c_attn", "c_proj", "c_fc"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_cfg)
            model.print_trainable_parameters()
        except ImportError:
            print("[WARN] `peft` not installed; falling back to full-parameter QAT.")

    hidden_dim = int(getattr(model.config, "hidden_size", getattr(model.config, "hidden_dim", 2048)))
    jepa_head = JEPALatentHead(
        hidden_dim=hidden_dim,
        latent_dim=args.jepa_latent_dim,
        ema_momentum=args.ema_momentum,
        sigreg_slices=args.sigreg_slices,
    ).to(device)
    hook = FinalNormHook(model)

    dataset = SamuraiReasoningJEPADataset(
        jsonl_path=args.dataset_path,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        max_samples=args.max_samples,
    )
    print(f"[DATA] Loaded {len(dataset)} reasoning traces from {args.dataset_path}")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=lambda b: collate_jepa_batch(b, pad_id=dataset.pad_id),
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad] + [
        p for p in jepa_head.parameters() if p.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    total_steps = args.max_steps if args.max_steps > 0 else max(1, (len(loader) * args.epochs) // grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and profile.dtype == torch.float16))

    model.train()
    jepa_head.train()
    global_step = 0
    micro_step = 0
    optimizer.zero_grad(set_to_none=True)
    t_start = time.time()

    for epoch in range(args.epochs):
        for batch in loader:
            micro_step += 1
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            v1_ids = batch["view1_ids"].to(device)
            v1_mask = batch["view1_mask"].to(device)
            v2_ids = batch["view2_ids"].to(device)
            v2_mask = batch["view2_mask"].to(device)

            use_amp = device.type == "cuda"
            with torch.amp.autocast(device_type=device.type, dtype=profile.dtype, enabled=use_amp):
                out = model(input_ids=input_ids, labels=labels)
                ce_loss = out.loss

                # JEPA good-view latent alignment
                _ = model(input_ids=v1_ids)
                h1 = hook.masked_mean_pool(v1_mask)
                with torch.no_grad():
                    _ = model(input_ids=v2_ids)
                    h2 = hook.masked_mean_pool(v2_mask)

                jepa_loss, j_metrics = jepa_head(h1, h2, sigreg_weight=args.sigreg_weight)
                loss = (ce_loss + args.jepa_weight * jepa_loss) / grad_accum

            scaler.scale(loss).backward()

            if micro_step % grad_accum == 0:
                scaler.unscale_(optimizer)
                # Gradient clipping max_norm=1.0 is essential to prevent SIGReg collapse (Table 8)
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                ema_delta = jepa_head.update_ema()
                global_step += 1

                if global_step % args.log_every == 0 or global_step == 1:
                    elapsed = time.time() - t_start
                    print(
                        f"step={global_step:5d}/{total_steps} | ce={ce_loss.item():.4f} | "
                        f"jepa_pred={j_metrics['jepa_pred_loss']:.4f} | sigreg={j_metrics['jepa_sigreg_loss']:.4f} | "
                        f"gnorm={gnorm:.3f} | ema_d={ema_delta:.5f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"t={elapsed:.1f}s"
                    )

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    hook.remove()
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[SAVE] Writing trained checkpoint to {out_dir}")

    # Merge LoRA if active before saving/exporting
    save_model = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
    save_model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    torch.save(jepa_head.state_dict(), str(out_dir / "jepa_head.pt"))

    if args.export_qlon:
        qlon_path = pathlib.Path(args.export_qlon)
        export_qlon_v2_from_model(save_model, qlon_path, max_seq_len=max_seq_len)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Quillan-Ronin v5.5-ONI Colab GPU QAT + JEPA Trainer")
    p.add_argument("--smoke-test", action="store_true", help="Run fast (<5s) CPU smoke test of JEPA+QAT+EMA.")
    p.add_argument("--model-path", type=str, default="exports/v55_phi4_mini", help="HF model dir or Hub repo.")
    p.add_argument("--dataset-path", type=str, default="samurai_clean_reasoning_v1.jsonl", help="Reasoning JSONL.")
    p.add_argument("--output-dir", type=str, default="outputs/quillan_v55_jepa_qat", help="Output HF checkpoint dir.")
    p.add_argument("--export-qlon", type=str, default="", help="Optional path to export Quillan.cpp QLON v2 binary.")
    p.add_argument("--gpu-profile", type=str, default="auto", choices=["auto", "t4", "l4", "a100", "cpu"])
    p.add_argument("--quant-mode", type=str, default="bitnet158", choices=["bitnet158", "bitnet_v2", "littlebit_v2", "none"])
    p.add_argument("--act-bits", type=int, default=8, choices=[4, 8], help="Activation QAT bit-width (4 for BitNet v2).")
    p.add_argument("--littlebit-rank", type=int, default=8, help="Latent factorization rank for littlebit_v2.")
    p.add_argument("--jepa-weight", type=float, default=0.25, help="Weight on JEPA latent predictive loss.")
    p.add_argument("--sigreg-weight", type=float, default=0.02, help="LeJEPA SIGReg anti-collapse weight (Table 8).")
    p.add_argument("--jepa-latent-dim", type=int, default=256, help="JEPA projection/predictor latent dim.")
    p.add_argument("--ema-momentum", type=float, default=0.992, help="EMA target encoder momentum.")
    p.add_argument("--sigreg-slices", type=int, default=64, help="Random 1D projection slices for SIGReg.")
    p.add_argument("--lr", type=float, default=1.5e-4, help="Peak learning rate (1e-4 to 2e-4 per Table 8).")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=500, help="Optimizer steps (<=0 for full epoch).")
    p.add_argument("--batch-size", type=int, default=0, help="Override auto GPU profile micro-batch size.")
    p.add_argument("--grad-accum", type=int, default=0, help="Override auto GPU profile grad accum steps.")
    p.add_argument("--max-seq-len", type=int, default=0, help="Override auto GPU profile sequence length.")
    p.add_argument("--max-samples", type=int, default=None, help="Cap dataset samples for quick runs.")
    p.add_argument("--use-lora", action="store_true", default=None, help="Force PEFT LoRA adapters (recommended on T4).")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--log-every", type=int, default=10)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.smoke_test:
        run_smoke_test()
        return
    train(args)


if __name__ == "__main__":
    main()
