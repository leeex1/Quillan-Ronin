"""LEGACY helpers (2026-12-16 missing-fixes) -- NOT the direct papers.

Canonical direct math lives in quillan_p1_losses:
  [49] CCRL  = ccrl_loss_from_expert_costs / ccrl_components
               (sum_e alpha_e*(lambdaV*C_VIR,e + lambdaE*E_ICE,e) - beta*H)
  [74] GRPO  = group_advantages ([G,n], population std) + grpo_loss
               (clipped surrogate + beta_kl * Schulman k3 KL estimator)
  [71] DAPO / [77] DGPO likewise.

What remains here, kept only for existing importers:
  council_agreement / ccrl_reward / ccrl_loss -- the old value-head
  reward-prediction form. It is NOT row 49, must never be counted as
  CCRL integration, and must not be stacked with the p1 CCRL term
  (audit_aux_single_count rejects ccrl_value+ccrl_loss together).
  group_advantages / grpo_loss -- thin single-group forms, now aligned
  with p1 conventions: population std (ddof=0), zero-variance group
  gives exactly 0 advantage, optional k3 KL term.

CCRL outlier calibration (EMA baseline + old-pull snapshot) lives in
quillan_p1_losses.CCRLCalibrator -- it enforces advantage-vs-prior-EMA
and per-batch old-pull identity. Do not re-implement that ordering
here or at call sites.
"""
import math
import torch
import torch.nn.functional as F


def council_agreement(router_probs: torch.Tensor) -> torch.Tensor:
    """1 - normalized entropy of mean router distribution, in [0,1]."""
    p = router_probs.reshape(-1, router_probs.size(-1)).mean(dim=0)
    p = p / p.sum().clamp_min(1e-12)
    ent = -(p * torch.log(p + 1e-10)).sum()
    return (1.0 - ent / math.log(p.numel())).clamp(0.0, 1.0)


def ccrl_reward(batch_ce_detached: torch.Tensor, baseline_ce: float,
                agreement: torch.Tensor) -> torch.Tensor:
    """LEGACY value-head reward target; not row-49 CCRL (see module doc)."""
    return torch.tanh(torch.as_tensor(float(baseline_ce))
                      - batch_ce_detached.detach()) * agreement.detach()


def ccrl_loss(value: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:
    """LEGACY MSE of value prediction vs reward; not row-49 CCRL."""
    return F.mse_loss(value.float().reshape(-1),
                      reward.float().expand(value.numel()).reshape(-1))


def group_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """[74] single-group advantage (r - mean) / (population_std + eps).
    Zero-variance group -> exactly 0 (never NaN, never amplified noise).
    Multi-group form: quillan_p1_losses.group_advantages."""
    r = rewards.float().detach().reshape(-1)
    std = r.std(unbiased=False)
    if float(std) == 0.0:
        return torch.zeros_like(r)
    return (r - r.mean()) / (std + 1e-8)


def grpo_loss(logp: torch.Tensor, old_logp: torch.Tensor,
              advantages: torch.Tensor, clip_eps: float = 0.2,
              ref_logp: torch.Tensor = None,
              beta_kl: float = 0.0) -> torch.Tensor:
    """[74] clipped surrogate + optional beta_kl * k3 KL estimator
    (k3 = exp(ref-logp) - (ref-logp) - 1 >= 0, unbiased for
    KL(pi || pi_ref)). old/ref logp are detached snapshots; passing
    logp.detach() is the old inert bug (ratio == 1 by construction)."""
    if beta_kl < 0:
        raise ValueError("beta_kl must be >= 0")
    if beta_kl > 0 and ref_logp is None:
        raise ValueError("beta_kl > 0 requires ref_logp")
    ratio = torch.exp(logp.float() - old_logp.float().detach())
    adv = advantages.float().detach()
    if adv.dim() < ratio.dim():
        adv = adv.reshape(-1, *([1] * (ratio.dim() - 1))).expand_as(ratio)
    unclipped = ratio * adv
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv
    per_token = -torch.min(unclipped, clipped)
    if beta_kl > 0:
        log_r = ref_logp.float().detach() - logp.float()
        per_token = per_token + beta_kl * (torch.exp(log_r) - log_r - 1.0)
    return per_token.mean()
