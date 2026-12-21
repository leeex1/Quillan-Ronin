#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quillan-Ronin v5.5-ONI — Stage 2 Fast A100 BitNet 1.58b Reasoning Polish & Standalone .qlon Parity

Refines Stage 1 Scale-In WSP checkpoints using exact BitNet b1.58 STE QAT on backbone
projections while keeping Scale-In modules (NineVectorPrism, 34-Expert Council,
ThroneSwarm, TristackLoop) in full BF16:
  - Alternating 50% `body_carrier_mode=True` (standalone 1.58b `.qlon` CPU backbone)
    and 50% `body_carrier_mode=False` (full Scale-In HF model).
  - Strictly held-out 192-sample validation gate + best-checkpoint CPU snapshot + early stopping.
  - Bit-exact `.qlon` v2 `I2_S` export BEFORE folding `BackboneQATLinear` -> `nn.Linear(tri * scales)`.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import shutil
import struct
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


QLON_MAGIC = 0x514C4F4E
QLON_VERSION = 2


# =============================================================================
# 1. BitNet 1.58b STE Quantization, QAT Injection & Bit-Exact QLON v2 Export
# =============================================================================

@torch.no_grad()
def bitnet158_quantize_pair(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute BitNet b1.58 absmean ternary matrix and exact row scales."""
    wf = w.detach().float()
    row_scales = wf.abs().mean(dim=1, keepdim=True).clamp(min=1e-8)
    tri = torch.clamp(torch.round(wf / row_scales), -1.0, 1.0)
    return tri * row_scales, row_scales, tri.to(torch.int8)


def pack_i2s_interleaved(weight_fp32: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize [out_dim, in_dim] FP32 matrix to BitNet I2_S 2-bit interleaved 128-stride bytes."""
    _, row_scales, tri_i8 = bitnet158_quantize_pair(weight_fp32)
    tri_np = (tri_i8.cpu().numpy().astype(np.int16) + 1).astype(np.uint8)
    out_dim, in_dim = int(tri_np.shape[0]), int(tri_np.shape[1])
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

    return row_scales.squeeze(1).cpu().numpy().astype(np.float32), packed


class BackboneQATLinear(nn.Module):
    """Progressive scale-invariant BitNet b1.58 absmean STE wrapper matching `pack_i2s_interleaved` 1:1."""

    def __init__(self, linear: nn.Module) -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        with torch.no_grad():
            if hasattr(linear, "unpack_to_float"):
                wf = linear.unpack_to_float(dtype=torch.float32).detach()
                ref_dtype = torch.float32
            else:
                wf = linear.weight.detach().float()
                ref_dtype = linear.weight.dtype
                nz_mask = wf.abs() > 1e-6
                nz_count = nz_mask.sum(dim=1, keepdim=True)
                has_nz = (nz_count > 0).squeeze(1)
                if bool(has_nz.any()):
                    abs_w = wf.abs()
                    row_max = abs_w.amax(dim=1, keepdim=True)
                    row_min = torch.where(nz_mask, abs_w, row_max).amin(dim=1, keepdim=True)
                    rel_spread = ((row_max - row_min) / row_max.clamp(min=1e-8)).squeeze(1)
                    is_folded_ternary = float((rel_spread[has_nz] < 0.05).float().mean().item()) >= 0.95
                else:
                    is_folded_ternary = False
                if is_folded_ternary:
                    p_nz = nz_mask.float().mean(dim=1, keepdim=True).clamp(min=0.05)
                    wf = wf / p_nz
            s0 = wf.abs().mean(dim=1, keepdim=True).clamp(min=1e-6)
        self.register_buffer("row_norm", s0.to(wf.device))
        self.weight = nn.Parameter((wf / s0).to(dtype=ref_dtype, device=wf.device))
        self.quant_lambda: float = 1.0
        bias = getattr(linear, "bias", None)
        if bias is not None:
            self.bias: Optional[nn.Parameter] = nn.Parameter(bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    @torch.no_grad()
    def effective_weight(self) -> torch.Tensor:
        return self.weight.detach().float() * self.row_norm.float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = self.weight.float() * self.row_norm.float()
        lam = float(self.quant_lambda)
        if lam <= 0.0:
            w_ste = w_eff.to(x.dtype)
        else:
            with torch.no_grad():
                wf = w_eff.detach()
                row_scales = wf.abs().mean(dim=1, keepdim=True).clamp(min=1e-8)
                w_q = torch.clamp(torch.round(wf / row_scales), -1.0, 1.0) * row_scales
                w_target = w_q if lam >= 1.0 else ((1.0 - lam) * wf + lam * w_q)
            w_ste = (w_eff + (w_target - w_eff).detach()).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w_ste, b)


def set_qat_lambda(model: nn.Module, lam: float) -> None:
    """Set progressive BitNet quantization blending factor across all BackboneQATLinear layers."""
    lam_f = float(lam)
    for mod in model.modules():
        if isinstance(mod, BackboneQATLinear):
            mod.quant_lambda = lam_f


def inject_backbone_qat_layers(model: nn.Module) -> int:
    """Wrap backbone ternary projections (attn.c_attn, attn.c_proj, moe.c_fc, moe.c_proj)."""
    core = getattr(model, "model", model)
    count = 0
    for blk in core.h:
        for parent, attr in (
            (blk.attn, "c_attn"),
            (blk.attn, "c_proj"),
            (blk.moe, "c_fc"),
            (blk.moe, "c_proj"),
        ):
            mod = getattr(parent, attr, None)
            if isinstance(mod, nn.Linear) or hasattr(mod, "unpack_to_float"):
                setattr(parent, attr, BackboneQATLinear(mod))
                count += 1
    return count


@torch.no_grad()
def fold_backbone_qat_to_linear(model: nn.Module) -> int:
    """Fold BackboneQATLinear wrappers into nn.Linear holding bit-exact `tri * row_scales`."""
    core = getattr(model, "model", model)
    folded = 0
    for blk in core.h:
        for parent, attr in (
            (blk.attn, "c_attn"),
            (blk.attn, "c_proj"),
            (blk.moe, "c_fc"),
            (blk.moe, "c_proj"),
        ):
            mod = getattr(parent, attr, None)
            if isinstance(mod, BackboneQATLinear):
                w_q, _, _ = bitnet158_quantize_pair(mod.effective_weight())
                lin = nn.Linear(
                    mod.in_features,
                    mod.out_features,
                    bias=(mod.bias is not None),
                    device=mod.weight.device,
                    dtype=mod.weight.dtype,
                )
                lin.weight.copy_(w_q.to(device=mod.weight.device, dtype=mod.weight.dtype))
                if mod.bias is not None and lin.bias is not None:
                    lin.bias.copy_(mod.bias.detach())
                setattr(parent, attr, lin)
                folded += 1
    return folded


def _write_qlon_matrix(f: Any, mod: nn.Module) -> None:
    w = mod.effective_weight() if hasattr(mod, "effective_weight") else mod.weight.detach().float()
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
    """Export QuillanOniForCausalLM directly to QLON v2 for Quillan.cpp."""
    core = getattr(model, "model", model)
    cfg = getattr(core, "cfg", None) or getattr(core, "config", None) or getattr(model, "config", None)
    if cfg is None or not hasattr(core, "h") or not hasattr(core, "wte"):
        raise RuntimeError("export_qlon_v2_from_model requires a QuillanRoninOni backbone.")

    vocab_size = int(getattr(cfg, "vocab_size"))
    hidden_dim = int(getattr(cfg, "hidden_dim", None) or getattr(cfg, "hidden_size"))
    ffn_dim = int(getattr(cfg, "ffn_dim", None) or getattr(cfg, "intermediate_size"))
    n_layer = int(getattr(cfg, "n_layer", None) or getattr(cfg, "num_hidden_layers"))
    n_head = int(getattr(cfg, "n_head", None) or getattr(cfg, "num_attention_heads"))
    n_kv = int(
        getattr(cfg, "num_key_value_heads", None)
        or getattr(cfg, "n_kv_head", None)
        or (getattr(core.h[0].attn, "n_kv_head", None) if len(core.h) > 0 else None)
        or n_head
    )
    head_dim = int(getattr(cfg, "head_dim", None) or (hidden_dim // n_head))
    rope_theta = float(getattr(cfg, "rope_base", None) or getattr(cfg, "rope_theta", 500000.0))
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
# 2. Reasoning Dataset & Anti-Overfitting Split (`samurai_clean_reasoning_v1.jsonl`)
# =============================================================================

def _extract_fields(obj: Dict[str, Any]) -> Optional[Tuple[str, str, str]]:
    user = str(obj.get("prompt") or obj.get("question") or obj.get("instruction") or obj.get("user") or "").strip()
    think = str(obj.get("think") or obj.get("reasoning") or obj.get("cot") or "").strip()
    answer = str(obj.get("answer") or obj.get("response") or obj.get("output") or "").strip()

    msgs = obj.get("messages") or obj.get("conversations")
    if isinstance(msgs, list) and not (user and answer):
        for m in msgs:
            role = str(m.get("role") or m.get("from") or "").lower()
            content = str(m.get("content") or m.get("value") or "")
            if role in ("user", "human") and content.strip():
                user = content.strip()
            elif role in ("assistant", "gpt", "model") and content.strip():
                if "<think>" in content and "</think>" in content:
                    t0 = content.split("<think>", 1)[1]
                    tp, ap = t0.split("</think>", 1)
                    think = tp.strip()
                    answer = ap.strip()
                else:
                    answer = content.strip()

    if not user and not answer:
        return None
    if not answer:
        answer = think
        think = ""
    return user, think, answer


def _encode_polish_example(
    u_txt: str, th_txt: str, a_txt: str, tokenizer: Any, max_seq_len: int, eos_id: int
) -> Tuple[List[int], List[int]]:
    """Encode prompt + complete `<think>...</think>\\n{answer}<eos>` with `< 200000` guard."""
    prompt = f"User: {u_txt}\nAssistant:\n"
    p_ids = [i for i in tokenizer.encode(prompt, add_special_tokens=False) if i < 200000][: max_seq_len // 3]
    if th_txt:
        open_ids = [i for i in tokenizer.encode("<think>\n", add_special_tokens=False) if i < 200000]
        close_ans = [i for i in tokenizer.encode(f"\n</think>\n{a_txt}", add_special_tokens=False) if i < 200000][: max_seq_len // 3] + [eos_id]
        rem = max(0, max_seq_len - len(p_ids) - len(open_ids) - len(close_ans))
        th_ids = [i for i in tokenizer.encode(th_txt, add_special_tokens=False) if i < 200000]
        if len(th_ids) > rem:
            head_n = rem // 2
            tail_n = rem - head_n
            th_ids = (th_ids[:head_n] + th_ids[-tail_n:]) if tail_n > 0 else th_ids[:head_n]
        c_ids = open_ids + th_ids + close_ans
    else:
        c_ids = [i for i in tokenizer.encode(a_txt, add_special_tokens=False) if i < 200000][: max(1, max_seq_len - len(p_ids) - 1)] + [eos_id]
    seq = (p_ids + c_ids)[:max_seq_len]
    lbl = ([-100] * len(p_ids) + c_ids)[:max_seq_len]
    return seq, lbl


class ReasoningPolishDataset(Dataset):
    """Unpacked reasoning traces with strict `< 200000` ID guard (used for validation)."""

    def __init__(self, records: List[Tuple[str, str, str]], tokenizer: Any, max_seq_len: int = 512) -> None:
        self.records = records
        self.tok = tokenizer
        self.max_seq_len = int(max_seq_len)
        raw_eos = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 199999
        self.eos_id = raw_eos if raw_eos < 200000 else 199999
        self.pad_id = self.eos_id

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        u_txt, th_txt, a_txt = self.records[idx]
        seq, lbl = _encode_polish_example(u_txt, th_txt, a_txt, self.tok, self.max_seq_len, self.eos_id)
        if len(seq) < self.max_seq_len:
            pad_n = self.max_seq_len - len(seq)
            seq = seq + [self.pad_id] * pad_n
            lbl = lbl + [-100] * pad_n
        return torch.tensor(seq, dtype=torch.long), torch.tensor(lbl, dtype=torch.long)


class PackedReasoningDataset(Dataset):
    """Pre-tokenized zero-pad packed `[N_chunks, max_seq_len]` reasoning dataset."""

    def __init__(
        self,
        records: List[Tuple[str, str, str]],
        tokenizer: Any,
        max_seq_len: int = 512,
        min_valid: int = 32,
    ) -> None:
        self.max_seq_len = int(max_seq_len)
        raw_eos = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 199999
        eos_id = raw_eos if raw_eos < 200000 else 199999

        buf_x: List[int] = []
        buf_y: List[int] = []
        for u_txt, th_txt, a_txt in records:
            seq, lbl = _encode_polish_example(u_txt, th_txt, a_txt, tokenizer, self.max_seq_len, eos_id)
            buf_x.extend(seq)
            buf_y.extend(lbl)

        chunks_x: List[List[int]] = []
        chunks_y: List[List[int]] = []
        n_full = len(buf_x) // self.max_seq_len
        for c in range(n_full):
            s = c * self.max_seq_len
            e = s + self.max_seq_len
            cy = buf_y[s:e]
            if sum(1 for v in cy if v != -100) >= int(min_valid):
                chunks_x.append(buf_x[s:e])
                chunks_y.append(cy)

        if not chunks_x and buf_x:
            pad_n = (self.max_seq_len - (len(buf_x) % self.max_seq_len)) % self.max_seq_len
            chunks_x.append((buf_x + [eos_id] * pad_n)[: self.max_seq_len])
            chunks_y.append((buf_y + [-100] * pad_n)[: self.max_seq_len])

        self.x = torch.tensor(chunks_x, dtype=torch.long)
        self.y = torch.tensor(chunks_y, dtype=torch.long)
        self.total_valid_tokens = int((self.y != -100).sum().item())

    def __len__(self) -> int:
        return int(self.x.size(0))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


def load_train_val_datasets(
    jsonl_path: str,
    tokenizer: Any,
    max_seq_len: int = 512,
    val_count: int = 192,
    seed: int = 42,
    pack_train: bool = True,
    think_only: bool = False,
) -> Tuple[Dataset, ReasoningPolishDataset]:
    records: List[Tuple[str, str, str]] = []
    with open(jsonl_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            rec = _extract_fields(obj)
            if rec is not None:
                if think_only and not rec[1]:
                    continue
                records.append(rec)
    rng = random.Random(seed)
    rng.shuffle(records)
    n_val = min(val_count, max(16, len(records) // 10))
    train_recs = records[:-n_val]
    val_recs = records[-n_val:]
    train_ds: Dataset = (
        PackedReasoningDataset(train_recs, tokenizer, max_seq_len=max_seq_len)
        if pack_train
        else ReasoningPolishDataset(train_recs, tokenizer, max_seq_len=max_seq_len)
    )
    return train_ds, ReasoningPolishDataset(val_recs, tokenizer, max_seq_len=max_seq_len)


def chunked_kd_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: Optional[torch.Tensor] = None,
    kd_alpha: float = 0.7,
    kd_temp: float = 2.0,
    kd_topk: int = 128,
    chunk_size: int = 1024,
    label_smoothing: float = 0.0,
) -> Tuple[torch.Tensor, float, float]:
    """Memory-safe shifted CE + Top-K teacher logit KL avoiding full logit/softmax bloat."""
    shift_lg = logits[:, :-1, :].contiguous()
    shift_lb = labels[:, 1:].contiguous()
    flat_lg = shift_lg.view(-1, shift_lg.size(-1))
    flat_lb = shift_lb.view(-1)
    valid = flat_lb != -100
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return shift_lg.sum() * 0.0, 0.0, 0.0

    v_lg = flat_lg[valid]
    v_lb = flat_lb[valid]
    v_common = 0
    t_valid: Optional[torch.Tensor] = None
    if teacher_logits is not None:
        v_common = min(int(logits.size(-1)), int(teacher_logits.size(-1)))
        t_valid = teacher_logits[:, :-1, :v_common].contiguous().view(-1, v_common)[valid]

    ce_sum = shift_lg.new_zeros((), dtype=torch.float32)
    kl_sum = shift_lg.new_zeros((), dtype=torch.float32)
    k_use = min(int(kd_topk), v_common) if v_common > 0 else 0
    inv_t = 1.0 / float(kd_temp)
    temp_sq = float(kd_temp) * float(kd_temp)

    for c0 in range(0, v_lg.size(0), chunk_size):
        s_c = v_lg[c0 : c0 + chunk_size].float()
        y_c = v_lb[c0 : c0 + chunk_size]
        ce_sum = ce_sum + F.cross_entropy(s_c, y_c, reduction="sum", label_smoothing=float(label_smoothing))
        if t_valid is not None and k_use > 0:
            t_c = t_valid[c0 : c0 + chunk_size].float()
            t_vals, t_idx = torch.topk(t_c, k=k_use, dim=-1)
            log_p_s = F.log_softmax(s_c[:, :v_common] * inv_t, dim=-1)
            s_g = torch.gather(log_p_s, dim=-1, index=t_idx)
            p_t = F.softmax(t_vals * inv_t, dim=-1)
            log_p_t = F.log_softmax(t_vals * inv_t, dim=-1)
            kl_sum = kl_sum + (p_t * (log_p_t - s_g)).sum() * temp_sq

    ce_mean = ce_sum / float(n_valid)
    if t_valid is not None and k_use > 0:
        kl_mean = kl_sum / float(n_valid)
        total = (1.0 - float(kd_alpha)) * ce_mean + float(kd_alpha) * kl_mean
        return total, float(ce_mean.detach().item()), float(kl_mean.detach().item())
    return ce_mean, float(ce_mean.detach().item()), 0.0


def chunked_ce_loss(logits: torch.Tensor, labels: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
    """Memory-safe shifted CE avoiding huge FP32 logit tensor materialization."""
    return chunked_kd_ce_loss(logits, labels, teacher_logits=None, chunk_size=chunk_size)[0]


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    body_carrier_mode: bool,
) -> float:
    core = getattr(model, "model", model)
    cfg = getattr(core, "cfg", None)
    prev_mode = getattr(cfg, "body_carrier_mode", False) if cfg is not None else False
    if cfg is not None:
        cfg.body_carrier_mode = bool(body_carrier_mode)
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    amp_on = device.type == "cuda"
    for xb, yb in val_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            out = model(input_ids=xb, compute_aux=False, use_cache=False)
            logits = out.logits if hasattr(out, "logits") else out[0]
        shift_lg = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
        shift_lb = yb[:, 1:].contiguous().view(-1)
        valid = shift_lb != -100
        nv = int(valid.sum().item())
        if nv > 0:
            v_lg = shift_lg[valid]
            v_lb = shift_lb[valid]
            for c0 in range(0, nv, 128):
                tot_loss += float(F.cross_entropy(v_lg[c0 : c0 + 128].float(), v_lb[c0 : c0 + 128], reduction="sum").item())
            tot_tok += nv
    if cfg is not None:
        cfg.body_carrier_mode = prev_mode
    return tot_loss / max(1, tot_tok)


# =============================================================================
# 3. CPU Smoke Test (`--smoke-test`)
# =============================================================================

class _TinyAttn(nn.Module):
    def __init__(self, h: int, nh: int, nkv: int, hd: int) -> None:
        super().__init__()
        self.n_head, self.n_kv_head, self.head_dim = nh, nkv, hd
        self.c_attn = nn.Linear(h, (nh + 2 * nkv) * hd, bias=False)
        self.c_proj = nn.Linear(nh * hd, h, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.c_attn(x)[..., : self.n_head * self.head_dim])


class _TinyMoE(nn.Module):
    def __init__(self, h: int, ffn: int) -> None:
        super().__init__()
        self.c_fc = nn.Linear(h, ffn * 2, bias=False)
        self.c_proj = nn.Linear(ffn, h, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, a = self.c_fc(x).chunk(2, dim=-1)
        return self.c_proj(F.silu(g) * a)


class _TinyBlk(nn.Module):
    def __init__(self, h: int, ffn: int, nh: int, nkv: int, hd: int) -> None:
        super().__init__()
        self.ln_1 = nn.RMSNorm(h)
        self.attn = _TinyAttn(h, nh, nkv, hd)
        self.ln_2 = nn.RMSNorm(h)
        self.moe = _TinyMoE(h, ffn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.moe(self.ln_2(x))


class _TinyCore(nn.Module):
    def __init__(self, vocab: int = 256, h: int = 64, ffn: int = 128, n_layer: int = 2) -> None:
        super().__init__()
        self.cfg = argparse.Namespace(
            vocab_size=vocab, hidden_dim=h, ffn_dim=ffn, n_layer=n_layer,
            n_head=4, n_kv_head=2, head_dim=16, rope_base=10000.0, rms_norm_eps=1e-6,
            body_carrier_mode=False,
        )
        self.wte = nn.Embedding(vocab, h)
        self.h = nn.ModuleList([_TinyBlk(h, ffn, 4, 2, 16) for _ in range(n_layer)])
        self.ln_f = nn.RMSNorm(h)
        self.lm_head = nn.Linear(h, vocab, bias=False)
        self.lm_head.weight = self.wte.weight

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> argparse.Namespace:
        x = self.wte(input_ids)
        for blk in self.h:
            x = blk(x)
        return argparse.Namespace(logits=self.lm_head(self.ln_f(x)))


def run_smoke_test() -> None:
    t0 = time.time()
    torch.manual_seed(0)
    model = _TinyCore()
    n_qat = inject_backbone_qat_layers(model)
    assert n_qat == 8, f"Expected 8 QAT layers, got {n_qat}"

    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    losses: List[float] = []
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        x = torch.randint(1, 250, (4, 16))
        y = x.clone()
        y[:, :4] = -100
        loss = chunked_ce_loss(model(x).logits, y, chunk_size=32)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    w_probe = model.h[0].attn.c_attn.effective_weight()
    sc_np, _ = pack_i2s_interleaved(w_probe)
    _, sc_th, _ = bitnet158_quantize_pair(w_probe)
    sc_diff = float(np.max(np.abs(sc_np - sc_th.squeeze(1).numpy())))
    assert sc_diff < 1e-6

    n_folded = fold_backbone_qat_to_linear(model)
    assert n_folded == n_qat
    rem = sum(1 for m in model.modules() if isinstance(m, BackboneQATLinear))
    assert rem == 0

    w_mat = model.h[0].attn.c_attn.weight.detach().clone()
    inject_backbone_qat_layers(model)
    set_qat_lambda(model, 0.0)
    w_eff_0 = model.h[0].attn.c_attn.effective_weight()
    w_q_0, _, _ = bitnet158_quantize_pair(w_eff_0)
    mat_diff = float((w_q_0.float() - w_mat.float()).abs().max().item())
    assert mat_diff < 1e-5, f"Folded ternary QAT reload quantization drift detected: {mat_diff:.3e}"

    # Verify Top-K KD loss + progressive lambda=(0.5, 1.0) forward/backward and pack parity
    x_kd = torch.randint(1, 250, (2, 12))
    y_kd = x_kd.clone()
    y_kd[:, :3] = -100
    t_lg = torch.randn(2, 12, 256 + 8)
    for lam_chk in (0.5, 1.0):
        model.zero_grad(set_to_none=True)
        set_qat_lambda(model, lam_chk)
        s_lg = model(x_kd).logits
        kd_loss, kd_ce, kd_kl = chunked_kd_ce_loss(
            s_lg, y_kd, teacher_logits=t_lg, kd_alpha=0.7, kd_temp=2.0, kd_topk=64, chunk_size=16, label_smoothing=0.05
        )
        assert torch.isfinite(kd_loss) and kd_ce > 0.0 and kd_kl > 0.0
        kd_loss.backward()
        grad_norms = [float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and max(grad_norms) > 0.0

    w_chk = model.h[0].attn.c_attn.effective_weight()
    sc_np2, _ = pack_i2s_interleaved(w_chk)
    _, sc_th2, _ = bitnet158_quantize_pair(w_chk)
    assert float(np.max(np.abs(sc_np2 - sc_th2.squeeze(1).numpy()))) < 1e-6
    def _encode_pack_tok():
        class _DummyTok:
            eos_token_id = 199999
            def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
                return [min(249, (ord(ch) % 240) + 1) for ch in text] + [200001]

        recs = [("Solve " + ("x " * 10), "think " * 15, "42") for _ in range(4)]
        pds = PackedReasoningDataset(recs, _DummyTok(), max_seq_len=64, min_valid=32)
        assert len(pds) >= 1 and pds.x.ndim == 2 and pds.x.size(1) == 64
        assert int((pds.x >= 200000).sum().item()) == 0
        assert int((pds.y[0] != -100).sum().item()) >= 32

    _encode_pack_tok()

    # Verify PackedTernaryLinear-like unpack_to_float wrapping preserves exact weights at lam=0
    class _MockPacked(nn.Module):
        def __init__(self, in_f: int, out_f: int) -> None:
            super().__init__()
            self.in_features, self.out_features = in_f, out_f
            self.register_buffer("buf", torch.randn(out_f, in_f))
        def unpack_to_float(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return self.buf.to(dtype)

    mock_packed = _MockPacked(64, 192)
    old_c_attn = model.h[0].attn.c_attn
    model.h[0].attn.c_attn = mock_packed
    fold_backbone_qat_to_linear(model)
    assert inject_backbone_qat_layers(model) == n_qat
    assert isinstance(model.h[0].attn.c_attn, BackboneQATLinear)
    set_qat_lambda(model, 0.0)
    assert float((model.h[0].attn.c_attn.effective_weight() - mock_packed.buf).abs().max().item()) < 1e-5
    model.h[0].attn.c_attn = old_c_attn
    fold_backbone_qat_to_linear(model)
    with torch.no_grad():
        logits_folded = model(x_kd).logits.detach().clone()
    inject_backbone_qat_layers(model)
    set_qat_lambda(model, 1.0)
    with torch.no_grad():
        logits_reloaded = model(x_kd).logits.detach().clone()
    reload_diff = float((logits_folded - logits_reloaded).abs().max().item())
    assert reload_diff < 1e-3, f"Folded-ternary reload parity failed: {reload_diff:.3e}"
    fold_backbone_qat_to_linear(model)
    print(f"[STAGE2 SMOKE PASS] n_qat={n_qat} | folded={n_folded} | loss={losses[0]:.4f}->{losses[-1]:.4f} | scale_diff={sc_diff:.2e} | reload_diff={reload_diff:.2e} | {time.time()-t0:.2f}s")


# =============================================================================
# 4. Stage 2 Training & Export Pipeline
# =============================================================================

def train_stage2(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp_on = device.type == "cuda"

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.eos_token_id is None or int(tokenizer.eos_token_id) >= 200000:
        tokenizer.eos_token_id = 199999
    tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        dtype=torch.float32,
        low_cpu_mem_usage=False,
    ).to(device)

    core = getattr(model, "model", model)
    if hasattr(core, "wte") and hasattr(core, "lm_head"):
        core.lm_head.weight = core.wte.weight
    cfg = getattr(core, "cfg", None)
    if cfg is not None:
        cfg.body_carrier_mode = False

    graft_dir = str(getattr(args, "graft_council_from", "") or "").strip()
    if graft_dir:
        from safetensors.torch import load_file as _load_sf
        sf_path = pathlib.Path(graft_dir) / "model.safetensors"
        if not sf_path.is_file():
            raise FileNotFoundError(f"--graft-council-from missing model.safetensors: {sf_path}")
        donor_sd = _load_sf(str(sf_path))
        tags = (".experts.", ".prism.", ".swarm.", ".pull_gate.", ".router.", ".gru.")
        dst_params = {(n[6:] if n.startswith("model.") else n): p for n, p in model.named_parameters()}
        copied_council = 0
        with torch.no_grad():
            for k, src_t in donor_sd.items():
                kn = k[6:] if k.startswith("model.") else k
                if any(t in kn for t in tags) and kn in dst_params and tuple(dst_params[kn].shape) == tuple(src_t.shape):
                    dst_params[kn].copy_(src_t.to(device=dst_params[kn].device, dtype=dst_params[kn].dtype))
                    copied_council += 1
        del donor_sd
        if cfg is not None:
            cfg.moe_routed_scaling_factor = 0.05
            cfg.moe_expert_output_rms_norm = True
        print(f"[GRAFT 4-DONOR COUNCIL] copied {copied_council} tensors from {sf_path} (moe_scale=0.05, moe_rms=True)")

    def _activate_oni_hyper_loop(target_cfg: Any, source_cfg: Any = None) -> None:
        """Lock 100% dense-pull EvoMoE, ONI paper flags, and 2-pass recurrence on target_cfg."""
        ref = source_cfg if source_cfg is not None else target_cfg
        target_cfg.router_mode = "dense_pull"
        target_cfg.moe_routing_method = "dense_pull"
        target_cfg.num_experts = 34
        target_cfg.num_experts_per_tok = 34
        target_cfg.moe_expert_output_rms_norm = True
        target_cfg.moe_routed_scaling_factor = max(0.05, float(getattr(ref, "moe_routed_scaling_factor", 0.05)))
        lmf_base = getattr(ref, "lean_module_flags", None)
        lmf = dict(lmf_base) if isinstance(lmf_base, dict) else {}
        for flag in (
            "use_tristack",
            "use_ste_scaling",
            "use_bitnet_optimizer",
            "use_evo_moe",
            "use_mor",
            "use_diverse_moe",
            "use_mod",
            "use_grt",
            "use_abductive",
        ):
            setattr(target_cfg, flag, True)
            if flag != "use_tristack":
                lmf[flag] = True
        target_cfg.lean_module_flags = lmf
        if isinstance(getattr(ref, "tristack_loop", None), dict):
            tl = dict(ref.tristack_loop)
            tl["enabled"] = True
            tl["recirculation"] = True
            tl["grt_recurrent_core"] = True
            tl["council_swarm_gru"] = True
            target_cfg.tristack_loop = tl
        if isinstance(getattr(ref, "loop_config", None), dict):
            lc = dict(ref.loop_config)
            lc["num_passes"] = 2
            target_cfg.loop_config = lc
        target_cfg.recirc_enabled = True
        target_cfg.recirculation = True
        target_cfg.num_passes = 2

    if getattr(args, "enable_hyper_loop", False) and cfg is not None:
        p_before = sum(p.numel() for p in model.parameters())
        _activate_oni_hyper_loop(cfg)
        p_after = sum(p.numel() for p in model.parameters())
        assert p_after == p_before, f"Parameter growth forbidden: {p_before} -> {p_after}"
        print(
            f"[DENSE-PULL EVO-MOE + HYPER-LOOP ACTIVE] router_mode={cfg.router_mode} | use_evo_moe={cfg.use_evo_moe} | "
            f"moe_scale={cfg.moe_routed_scaling_factor} | num_passes={cfg.num_passes} | "
            f"recirc_enabled={cfg.recirc_enabled} | full_mode_every={args.full_mode_every} | params={p_before} (delta=0)"
        )

    n_qat = inject_backbone_qat_layers(model)
    for p in model.parameters():
        if p.is_floating_point():
            p.requires_grad_(True)

    teacher: Optional[nn.Module] = None
    if getattr(args, "teacher_model", ""):
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_model,
            dtype=torch.bfloat16 if amp_on else torch.float32,
            trust_remote_code=True,
        ).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[TEACHER KD] loaded={args.teacher_model} | alpha={args.kd_alpha} | temp={args.kd_temp} | topk={args.kd_topk}")

    train_ds, val_ds = load_train_val_datasets(
        args.dataset_path,
        tokenizer,
        max_seq_len=args.max_seq_len,
        val_count=192,
        pack_train=True,
        think_only=bool(getattr(args, "think_only", False)),
    )
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=pin)
    n_vtok = getattr(train_ds, "total_valid_tokens", 0)
    print(f"[STAGE 2 INIT] device={device} | n_qat={n_qat} | packed_chunks={len(train_ds)} (valid_toks={n_vtok}) | val={len(val_ds)} | bs={args.batch_size}x{args.grad_accum} | steps={args.steps}")

    set_qat_lambda(model, 0.0)
    base_cont_ce = evaluate_split(model, val_loader, device, body_carrier_mode=False)
    set_qat_lambda(model, 1.0)
    base_full_ce = evaluate_split(model, val_loader, device, body_carrier_mode=False)
    base_bb_ce = evaluate_split(model, val_loader, device, body_carrier_mode=True)
    print(f"[BASELINE VAL] cont_full_ce={base_cont_ce:.4f} | q_full_ce={base_full_ce:.4f} | q_backbone_qlon_ce={base_bb_ce:.4f}")

    qat_param_ids = {id(m.weight) for m in model.modules() if isinstance(m, BackboneQATLinear)}
    qat_params: List[nn.Parameter] = []
    wte_params: List[nn.Parameter] = []
    scalein_decay: List[nn.Parameter] = []
    scalein_nodecay: List[nn.Parameter] = []
    seen_ids = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if id(p) in qat_param_ids:
            qat_params.append(p)
        elif "wte" in name or "lm_head" in name:
            wte_params.append(p)
        elif p.ndim >= 2:
            scalein_decay.append(p)
        else:
            scalein_nodecay.append(p)

    param_groups: List[Dict[str, Any]] = []
    if qat_params:
        param_groups.append({"params": qat_params, "lr": args.lr_qat, "base_lr": args.lr_qat, "weight_decay": 0.0})
    if wte_params:
        param_groups.append({"params": wte_params, "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.01})
    if scalein_decay:
        param_groups.append({"params": scalein_decay, "lr": args.lr_scale_in, "base_lr": args.lr_scale_in, "weight_decay": 0.01})
    if scalein_nodecay:
        param_groups.append({"params": scalein_nodecay, "lr": args.lr_scale_in, "base_lr": args.lr_scale_in, "weight_decay": 0.0})

    fused_ok = device.type == "cuda"
    try:
        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=fused_ok)
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    warmup_steps = max(30, int(args.steps * 0.06))

    def _lr_scale(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = float(st - warmup_steps) / float(max(1, args.steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def _qat_lambda(st: int) -> float:
        if args.qat_end_frac <= 0.0:
            return 1.0
        s0 = int(args.steps * args.qat_start_frac)
        s1 = max(s0 + 1, int(args.steps * args.qat_end_frac))
        if st < s0:
            return 0.0
        if st >= s1:
            return 1.0
        return float(st - s0) / float(s1 - s0)

    best_full_ce = base_full_ce if base_full_ce >= 1.02 else float("inf")
    best_bb_ce = base_bb_ce
    best_step = 0
    best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bad_evals = 0
    history: List[Dict[str, Any]] = []

    train_iter = iter(train_loader)
    step = 0
    opt.zero_grad(set_to_none=True)
    ce_acc = 0.0
    kl_acc = 0.0

    while step < args.steps:
        model.eval()
        lam_now = _qat_lambda(step)
        set_qat_lambda(model, lam_now)
        lr_s = _lr_scale(step)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_s

        ce_acc = 0.0
        kl_acc = 0.0
        with torch.enable_grad():
            for micro in range(args.grad_accum):
                try:
                    xb, yb = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    xb, yb = next(train_iter)
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                t_out = None
                t_logits = None
                if teacher is not None:
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                        t_out = teacher(input_ids=xb, use_cache=False)
                        t_logits = t_out.logits
                if cfg is not None:
                    cfg.body_carrier_mode = bool((micro % max(1, args.full_mode_every)) != 0)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                    out = model(input_ids=xb, compute_aux=False, use_cache=False)
                    logits = out.logits if hasattr(out, "logits") else out[0]
                    loss_raw, ce_val, kl_val = chunked_kd_ce_loss(
                        logits,
                        yb,
                        teacher_logits=t_logits,
                        kd_alpha=args.kd_alpha,
                        kd_temp=args.kd_temp,
                        kd_topk=args.kd_topk,
                        chunk_size=1024,
                        label_smoothing=args.label_smoothing,
                    )
                    loss = loss_raw / float(args.grad_accum)
                loss.backward()
                ce_acc += ce_val / float(args.grad_accum)
                kl_acc += kl_val / float(args.grad_accum)
                del out, logits, loss_raw, loss, t_out, t_logits

        if cfg is not None:
            cfg.body_carrier_mode = False
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step in (1, 5) or step % 10 == 0:
            print(
                f"[STEP {step:4d}/{args.steps}] lam={lam_now:.2f} | train_ce={ce_acc:.4f} | train_kl={kl_acc:.4f} | "
                f"lr_qat={args.lr_qat * lr_s:.2e} | lr={args.lr * lr_s:.2e} | lr_si={args.lr_scale_in * lr_s:.2e} | "
                f"gnorm={gnorm:.2f} | t={time.time()-t0:.1f}s"
            )

        hit_train_floor = lam_now >= 1.0 and ce_acc <= 1.02
        if step % args.eval_every == 0 or step == args.steps or hit_train_floor:
            set_qat_lambda(model, lam_now)
            val_cont = evaluate_split(model, val_loader, device, body_carrier_mode=False)
            set_qat_lambda(model, 1.0)
            val_full = evaluate_split(model, val_loader, device, body_carrier_mode=False)
            val_bb = evaluate_split(model, val_loader, device, body_carrier_mode=True)
            set_qat_lambda(model, lam_now)
            improved = val_full >= 1.02 and val_full < best_full_ce - 1e-3
            if improved:
                best_full_ce = val_full
                best_bb_ce = val_bb
                best_step = step
                best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_evals = 0
                tag = "BEST"
            elif lam_now >= 1.0:
                bad_evals += 1
                tag = f"NO_IMP({bad_evals})"
            else:
                tag = f"WARM(lam={lam_now:.2f})"
            val_ppl = math.exp(min(20.0, val_full))
            bb_ppl = math.exp(min(20.0, val_bb))
            print(
                f"[VAL step={step:4d} lam={lam_now:.2f}] {tag} | cont_ce={val_cont:.4f} | "
                f"q_full_ce={val_full:.4f} (PPL={val_ppl:.2f}, best={best_full_ce:.4f}@{best_step}) | "
                f"q_bb_ce={val_bb:.4f} (PPL={bb_ppl:.2f})"
            )
            history.append({
                "step": step,
                "lam": round(lam_now, 4),
                "train_ce": round(ce_acc, 5),
                "train_kl": round(kl_acc, 5),
                "val_cont_ce": round(val_cont, 5),
                "val_full_ce": round(val_full, 5),
                "val_full_ppl": round(val_ppl, 4),
                "val_bb_ce": round(val_bb, 5),
                "val_bb_ppl": round(bb_ppl, 4),
            })
            if lam_now >= 1.0 and (val_full <= args.min_loss_floor or hit_train_floor):
                print(f"[LOSS FLOOR REACHED] val_full={val_full:.4f} (PPL={val_ppl:.2f}) >= 1.0 — stopping cleanly to prevent overfitting.")
                break
            if lam_now >= 1.0 and step >= int(args.steps * args.qat_end_frac) + args.eval_every and bad_evals >= 2:
                print(f"[EARLY STOP] Stopping at step {step} (patience=2) to prevent overfitting.")
                break

    if teacher is not None:
        del teacher
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Restore best state dict before export & fold
    model.load_state_dict({k: v.to(device) for k, v in best_state_cpu.items()}, strict=True)
    del best_state_cpu
    set_qat_lambda(model, 1.0)
    if cfg is not None:
        cfg.body_carrier_mode = False
    if hasattr(core, "wte") and hasattr(core, "lm_head"):
        core.lm_head.weight = core.wte.weight

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.export_qlon:
        export_qlon_v2_from_model(model, pathlib.Path(args.export_qlon), max_seq_len=args.qlon_max_seq)

    n_folded = fold_backbone_qat_to_linear(model)
    final_full_ce = evaluate_split(model, val_loader, device, body_carrier_mode=False)
    final_bb_ce = evaluate_split(model, val_loader, device, body_carrier_mode=True)
    final_full_ppl = math.exp(min(20.0, final_full_ce))
    final_bb_ppl = math.exp(min(20.0, final_bb_ce))
    print(f"[FINAL FOLDED] folded={n_folded} | full_ce={final_full_ce:.4f} (PPL={final_full_ppl:.2f}) | backbone_qlon_ce={final_bb_ce:.4f} (PPL={final_bb_ppl:.2f})")

    if hasattr(model, "config") and model.config is not None:
        model.config.use_packed_ternary = False
        if cfg is not None:
            model.config.moe_expert_output_rms_norm = bool(getattr(cfg, "moe_expert_output_rms_norm", True))
            model.config.moe_routed_scaling_factor = float(getattr(cfg, "moe_routed_scaling_factor", 0.005))
            if getattr(args, "enable_hyper_loop", False):
                _activate_oni_hyper_loop(model.config, cfg)
        model.config.body_carrier_mode = False
        model.config.quantization_config = None
        for rkey in ("rope_scaling", "rope_parameters"):
            rd = getattr(model.config, rkey, None)
            if isinstance(rd, dict) and str(rd.get("rope_type", "")).lower() == "longrope":
                if "short_factor" in rd and "long_factor" not in rd:
                    rd["long_factor"] = list(rd["short_factor"])
        model.config.ignore_keys_at_rope_validation = {"rotary_dim", "mscale"}

    save_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model.to(dtype=save_dtype)
    for mod in model.modules():
        tw = getattr(mod, "_tied_weights_keys", None)
        if isinstance(tw, list):
            atw = getattr(mod, "all_tied_weights_keys", None)
            mod._tied_weights_keys = dict(atw) if (isinstance(atw, dict) and atw) else {k: "model.wte.weight" for k in tw}

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    src_dir = pathlib.Path(args.model_path)
    if src_dir.is_dir():
        copied = 0
        for py_file in src_dir.glob("*.py"):
            shutil.copy2(py_file, out_dir / py_file.name)
            copied += 1
        print(f"[SAVE] Copied {copied} *.py files into {out_dir}")

    report = {
        "method": "wsp_stage1_plus_bitnet158_stage2_polish",
        "quant_mode": "bitnet158",
        "n_qat_layers": n_qat,
        "n_folded_layers": n_folded,
        "steps_completed": step,
        "best_step": best_step,
        "baseline_full_val_ce": round(base_full_ce, 5),
        "baseline_backbone_qlon_ce": round(base_bb_ce, 5),
        "final_full_val_ce": round(final_full_ce, 5),
        "final_full_val_ppl": round(final_full_ppl, 4),
        "final_backbone_qlon_ce": round(final_bb_ce, 5),
        "final_backbone_qlon_ppl": round(final_bb_ppl, 4),
        "history": history,
        "total_elapsed_s": round(time.time() - t0, 2),
    }
    with open(out_dir / "stage2_polish_report.json", "w", encoding="utf-8") as rf:
        json.dump(report, rf, indent=2)
    print(f"[COMPLETE] Saved final HF + QLON + stage2_polish_report.json to {out_dir} in {time.time()-t0:.1f}s")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Quillan-Ronin v5.5 Stage 2 BitNet 1.58b Reasoning Polish")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--model-path", type=str, default="outputs/v55_phi4_mini_wsp_gpu")
    p.add_argument("--dataset-path", type=str, default="samurai_clean_reasoning_v1.jsonl")
    p.add_argument("--output-dir", type=str, default="outputs/v55_phi4_mini_final")
    p.add_argument("--export-qlon", type=str, default="")
    p.add_argument("--qlon-max-seq", type=int, default=2048)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-qat", type=float, default=3e-3)
    p.add_argument("--lr-scale-in", type=float, default=5e-5)
    p.add_argument("--full-mode-every", type=int, default=1)
    p.add_argument("--qat-start-frac", type=float, default=0.50)
    p.add_argument("--qat-end-frac", type=float, default=0.80)
    p.add_argument("--teacher-model", type=str, default="")
    p.add_argument("--kd-alpha", type=float, default=0.5)
    p.add_argument("--kd-temp", type=float, default=1.0)
    p.add_argument("--kd-topk", type=int, default=128)
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument("--graft-council-from", type=str, default="")
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--min-loss-floor", type=float, default=1.05)
    p.add_argument("--enable-hyper-loop", action="store_true")
    p.add_argument("--think-only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.smoke_test:
        run_smoke_test()
        return
    train_stage2(args)


if __name__ == "__main__":
    main()
