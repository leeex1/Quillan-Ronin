#!/usr/bin/env python3
"""ID 3 Proxy-KD teacher wiring -- declared fail-loud stub.

No teacher is wired in the build tree yet. This module is the wiring
point: a real teacher callable supplies (proxy_logits, proxy_loglik);
the loss is quillan_p1_losses.proxy_kd_components (sample-weighted
KL(pi_proxy || pi_student) + hard NLL, alpha caller-declared, no T^2).

Honesty contract (conditional-inert declaration, plan §B row 3):
with no teacher but targets supplied, the loss is EXACT hard CE
(status="inert_no_teacher_exact_ce", telemetry["proxy_kd_active"]=False,
a RuntimeWarning is emitted -- loud, never silent), identical in value
and gradient to plain cross-entropy. With no teacher and no targets
there is no CE to fall back to: DECLARED SKIP (loss=None) only when the
caller opts in via allow_skip=True, else loud
ProxyKDTeacherUnavailable. Logits are never fabricated (no
zeros/uniform/self-distillation fakes), and a teacher returning
None/mismatched/non-finite tensors fails loud.
"""
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F

from quillan_p1_losses import proxy_kd_components

__all__ = ["ProxyKDTeacherUnavailable", "ProxyKDResult", "ProxyKDTeacher",
           "proxy_kd_teacher_loss"]


class ProxyKDTeacherUnavailable(RuntimeError):
    """Raised when Proxy-KD is requested but no real teacher is wired."""


@dataclass
class ProxyKDResult:
    # "computed" | "inert_no_teacher_exact_ce" | "skipped_no_teacher"
    status: str
    loss: Optional[torch.Tensor]     # None iff declared skip
    components: Optional[Dict[str, torch.Tensor]] = None
    reason: str = ""
    telemetry: Dict = field(default_factory=dict)


def _exact_ce(student_logits, targets, mask):
    """Plain hard CE, same reduction as proxy_kd_components' NLL term."""
    if student_logits.dim() == 3:
        if targets.shape != student_logits.shape[:2]:
            raise ValueError("targets must be [B, T] for [B, T, V] logits")
        nll_token = F.cross_entropy(
            student_logits.float().reshape(-1, student_logits.shape[-1]),
            targets.reshape(-1), reduction="none").reshape(targets.shape)
        if mask is None:
            return nll_token.mean()
        m = mask.float().to(nll_token.device)
        if m.shape != targets.shape or float(m.sum()) <= 0:
            raise ValueError("mask must match targets with >0 valid tokens")
        return (nll_token * m).sum() / m.sum()
    if student_logits.dim() == 2:
        if mask is not None:
            raise ValueError("mask only applies to [B, T, V] logits")
        if targets.shape != (student_logits.shape[0],):
            raise ValueError("targets must be [B] for [B, V] logits")
        return F.cross_entropy(student_logits.float(), targets)
    raise ValueError("student_logits must be [B, V] or [B, T, V]")


class ProxyKDTeacher:
    """teacher: callable(inputs) -> (proxy_logits, proxy_loglik) or
    {"proxy_logits": ..., "proxy_loglik": ...}. proxy_logits must match
    student_logits shape [B, V]/[B, T, V]; proxy_loglik is [B]
    log pi_proxy(y|x). Teacher output is detached inside proxy_kd."""

    def __init__(self, teacher: Optional[Callable] = None, alpha: float = 1.0,
                 mu: Optional[float] = None, gamma: Optional[float] = None):
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.teacher = teacher
        self.alpha, self.mu, self.gamma = alpha, mu, gamma

    @property
    def wired(self) -> bool:
        return self.teacher is not None

    def compute_loss(self, student_logits: torch.Tensor, inputs=None,
                     targets: Optional[torch.Tensor] = None,
                     mask: Optional[torch.Tensor] = None,
                     allow_skip: bool = False) -> ProxyKDResult:
        if self.teacher is None:
            if targets is not None:
                warnings.warn(
                    "Proxy-KD INERT: no teacher wired (ID3); loss is exact "
                    "hard CE, zero distillation signal", RuntimeWarning,
                    stacklevel=2)
                ce = _exact_ce(student_logits, targets, mask)
                return ProxyKDResult(
                    status="inert_no_teacher_exact_ce", loss=ce,
                    components={"loss": ce, "nll": ce},
                    reason="no proxy teacher wired; conditional-inert "
                           "exact CE (declared, ID3)",
                    telemetry={"proxy_kd_active": False,
                               "teacher_wired": False,
                               "fallback": "exact_ce"})
            if allow_skip:
                return ProxyKDResult(
                    status="skipped_no_teacher", loss=None,
                    reason="no proxy teacher wired (declared skip, ID3); "
                           "no logits fabricated",
                    telemetry={"proxy_kd_active": False,
                               "teacher_wired": False,
                               "fallback": "declared_skip"})
            raise ProxyKDTeacherUnavailable(
                "Proxy-KD requested with no teacher wired (ID3 declared "
                "stub); pass a real teacher, targets for exact-CE inert "
                "fallback, or allow_skip=True -- fake logits are never "
                "substituted")
        out = self.teacher(inputs)
        if out is None:
            raise ProxyKDTeacherUnavailable(
                "teacher returned None; refusing to fabricate proxy logits")
        if isinstance(out, dict):
            proxy_logits, proxy_loglik = out.get("proxy_logits"), out.get("proxy_loglik")
        else:
            proxy_logits, proxy_loglik = out
        if proxy_logits is None or proxy_loglik is None:
            raise ProxyKDTeacherUnavailable(
                "teacher output missing proxy_logits/proxy_loglik")
        if not torch.is_tensor(proxy_logits) or not torch.is_tensor(proxy_loglik):
            raise TypeError("teacher must return tensors")
        if proxy_logits.shape != student_logits.shape:
            raise ValueError(
                f"proxy_logits {tuple(proxy_logits.shape)} != student_logits "
                f"{tuple(student_logits.shape)}")
        if proxy_loglik.reshape(-1).shape != (student_logits.shape[0],):
            raise ValueError("proxy_loglik must be [B]")
        for name, t in (("proxy_logits", proxy_logits),
                        ("proxy_loglik", proxy_loglik)):
            if not bool(torch.isfinite(t.detach().float()).all()):
                raise ValueError(f"{name} contains non-finite values")
        components = proxy_kd_components(
            student_logits, proxy_logits, proxy_loglik, alpha=self.alpha,
            targets=targets, mask=mask, mu=self.mu, gamma=self.gamma)
        return ProxyKDResult(
            status="computed", loss=components["loss"],
            components=components,
            telemetry={"proxy_kd_active": self.alpha > 0,
                       "teacher_wired": True, "alpha": self.alpha})


def proxy_kd_teacher_loss(student_logits: torch.Tensor,
                          teacher: Optional[Callable] = None, **kwargs) -> ProxyKDResult:
    """Convenience: alpha/mu/gamma/inputs/targets/mask/allow_skip kwargs."""
    alpha = kwargs.pop("alpha", 1.0)
    mu, gamma = kwargs.pop("mu", None), kwargs.pop("gamma", None)
    return ProxyKDTeacher(teacher, alpha=alpha, mu=mu, gamma=gamma) \
        .compute_loss(student_logits, **kwargs)
