#!/usr/bin/env python3
"""Coverage lane 3: direct implementations for map IDs
104, 105, 106, 109, 110, 118, 160, 15, 7 and the no-training parts of
3, 22, 57, 60 (ALL-PAPERS-INTEGRATION-MAP.md rows).

Binding rules honoured throughout:
- Dense-pull all 34 council experts, every token. No top-k, no token/KV
  skipping, no depth routing anywhere in this module.
- Strict ternary where a weight matrix is introduced (quantize_weight
  STE from quillan_ternary; bias=False). Routers/pull gates stay fp32
  (declared exception in quillan_ternary.EXCEPTION_RULES).
- Flag-gated, identity-at-init: every component is off / zero-coeff by
  default and is an exact identity (or declared no-op) until enabled.
  Enabling it must change outputs/loss/gradients -- tests fail if inert.
- No fabricated metrics, logits, timings or scores: harness/planner
  inputs are measured/logged values supplied by the caller, and missing
  inputs fail loud instead of being invented.
- Nothing here is wired into oni.py or the runner (separate step, JD
  approval); these are the direct implementations + their contracts.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from quillan_ternary import quantize_activation_int4_absmean, quantize_weight

NUM_EXPERTS = 34


@dataclass
class CoverageLane3Config:
    """One flag per ID, all off by default (identity-at-init)."""
    use_104_cluster_pull: bool = False
    use_105_recursion_kv: bool = False
    use_106_aux_local_ce: bool = False
    use_109_benchmark_harness: bool = False
    use_110_dfa_credit: bool = False
    use_118_protrain_grid: bool = False
    use_160_zero_offload: bool = False
    use_15_mla: bool = False
    use_7_hetero_allocator: bool = False
    use_3_proxy_kd_teacher: bool = False
    use_22_reflection_data: bool = False
    use_57_fisher_inputs: bool = False
    use_60_int4_sites: bool = False

    def declaration(self) -> Dict[str, bool]:
        return dict(vars(self))


# ======================================================================
# 104 Mixture of Heterogeneous Grouped Experts (MoHGE)
# Cluster-factorized dense pull w = w_cluster x w_within, heterogeneous
# expert ranks at fixed sum(rank), group aux losses. All 34 experts
# contribute to every token (dense-pull); no expert is ever dropped.
# ======================================================================

def heterogeneous_ranks(n_experts: int = NUM_EXPERTS, mean_rank: int = 4) -> List[int]:
    """Heterogeneous ranks, min 1, sum == n_experts*mean_rank exactly."""
    if n_experts < 1 or mean_rank < 1:
        raise ValueError("n_experts/mean_rank must be >= 1")
    # Complementary pairs (mean+d, mean-d) keep the sum exact by construction.
    ranks: List[int] = []
    d = min(mean_rank - 1, 3)
    while len(ranks) + 2 <= n_experts:
        ranks += [mean_rank + d, mean_rank - d]
        d = d - 1 if d > 0 else min(mean_rank - 1, 3)
    if len(ranks) < n_experts:
        ranks.append(mean_rank)
    assert sum(ranks) == n_experts * mean_rank and min(ranks) >= 1
    return ranks


class ClusterFactorizedPull(nn.Module):
    """w_e propto w_cluster[c(e)] * w_within[e|c(e)] * correction_e.

    correction_e = baseline_e * C * size_c makes the zero-init gates
    reproduce the baseline dense pull exactly (step-0 parity, any
    cluster sizes), while trained gates genuinely factorize the pull.
    Gates are fp32 router params (declared ternary exception), zero-init.
    """

    def __init__(self, hidden_dim: int, cluster_sizes: Sequence[int] = (17, 17),
                 mean_rank: int = 4, enabled: bool = False,
                 aux_cluster_weight: float = 0.01, aux_within_weight: float = 0.01,
                 z_weight: float = 0.001):
        super().__init__()
        if sum(cluster_sizes) != NUM_EXPERTS or min(cluster_sizes) < 1:
            raise ValueError(f"cluster_sizes must partition {NUM_EXPERTS}, got {cluster_sizes}")
        self.hidden_dim, self.enabled = hidden_dim, enabled
        self.cluster_sizes = list(cluster_sizes)
        self.n_clusters = len(cluster_sizes)
        self.ranks = heterogeneous_ranks(NUM_EXPERTS, mean_rank)
        self.mean_rank = mean_rank
        self.aux_cluster_weight = aux_cluster_weight
        self.aux_within_weight = aux_within_weight
        self.z_weight = z_weight
        self.cluster_gate = nn.Linear(hidden_dim, self.n_clusters, bias=False)
        self.within_gate = nn.Linear(hidden_dim, NUM_EXPERTS, bias=False)
        nn.init.zeros_(self.cluster_gate.weight)
        nn.init.zeros_(self.within_gate.weight)
        cluster_of = []
        for c, s in enumerate(self.cluster_sizes):
            cluster_of += [c] * s
        self.register_buffer("cluster_of", torch.tensor(cluster_of, dtype=torch.long))
        self.register_buffer("cluster_size_of",
                             torch.tensor([self.cluster_sizes[c] for c in cluster_of],
                                          dtype=torch.float32))

    def rank_report(self) -> Dict[str, object]:
        return {"ranks": list(self.ranks), "sum_rank": sum(self.ranks),
                "uniform_sum_rank": NUM_EXPERTS * self.mean_rank,
                "heterogeneous": len(set(self.ranks)) > 1,
                "lora_params": sum(2 * self.hidden_dim * r for r in self.ranks)}

    def forward(self, x: torch.Tensor,
                baseline_pull: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """x [B,T,H] (or [N,H]); baseline_pull [...,34] dense pull.
        Returns (pull [...,34] rows sum 1, all >0; aux loss dict)."""
        flat = x.reshape(-1, self.hidden_dim).float()
        if baseline_pull is None:
            base = torch.full((flat.shape[0], NUM_EXPERTS), 1.0 / NUM_EXPERTS,
                              device=x.device, dtype=torch.float32)
        else:
            base = baseline_pull.reshape(-1, NUM_EXPERTS).float()
            if base.shape[0] != flat.shape[0] or (base <= 0).any():
                raise ValueError("baseline_pull must be dense (>0) [...,34] matching x")
            base = base / base.sum(-1, keepdim=True)
        shape = x.shape[:-1] + (NUM_EXPERTS,)
        if not self.enabled:
            zero = torch.zeros((), device=x.device)
            exact = base if baseline_pull is None else \
                baseline_pull.reshape(-1, NUM_EXPERTS).float()
            return exact.reshape(shape), {"cluster_balance": zero, "within_balance": zero,
                                          "z_loss": zero, "aux_total": zero}
        scale = 1.0 / math.sqrt(self.hidden_dim)
        c_logits = self.cluster_gate(flat) * scale            # [N,C]
        w_logits = self.within_gate(flat) * scale             # [N,34]
        w_cluster = F.softmax(c_logits, dim=-1)
        # Within-cluster softmax: mask other clusters per expert row-wise via
        # segment logsumexp computed cluster by cluster (C is small).
        w_within = torch.empty_like(w_logits)
        start = 0
        for s in self.cluster_sizes:
            w_within[:, start:start + s] = F.softmax(w_logits[:, start:start + s], dim=-1)
            start += s
        correction = base * self.n_clusters * self.cluster_size_of
        raw = w_cluster[:, self.cluster_of] * w_within * correction
        pull = raw / raw.sum(-1, keepdim=True)
        # Group aux losses: balance cluster mass and within-cluster mass
        # toward uniform (dense form: N * sum(pbar^2) - 1, min 0).
        pbar = pull.mean(0)
        cluster_mass = torch.zeros(self.n_clusters, device=x.device)
        cluster_mass.index_add_(0, self.cluster_of, pbar)
        cluster_balance = self.n_clusters * (cluster_mass ** 2).sum() - 1.0
        within_terms, start = [], 0
        for c, s in enumerate(self.cluster_sizes):
            cond = pbar[start:start + s] / cluster_mass[c].clamp_min(1e-12)
            within_terms.append(s * (cond ** 2).sum() - 1.0)
            start += s
        within_balance = torch.stack(within_terms).mean()
        z_loss = (torch.logsumexp(c_logits, -1) ** 2).mean() + \
                 (torch.logsumexp(w_logits, -1) ** 2).mean()
        aux_total = (self.aux_cluster_weight * cluster_balance
                     + self.aux_within_weight * within_balance
                     + self.z_weight * z_loss)
        return pull.reshape(shape), {"cluster_balance": cluster_balance,
                                     "within_balance": within_balance,
                                     "z_loss": z_loss, "aux_total": aux_total}

    @staticmethod
    def combine(expert_outputs: torch.Tensor, pull: torch.Tensor) -> torch.Tensor:
        """expert_outputs [...,34,H], pull [...,34] -> [...,H]. Every expert
        contributes (pull > 0); changing any expert changes the output."""
        if expert_outputs.shape[-2] != NUM_EXPERTS or pull.shape != expert_outputs.shape[:-1]:
            raise ValueError("expert_outputs [...,34,H] and pull [...,34] required")
        return torch.einsum("...e,...eh->...h", pull.float(), expert_outputs.float())


# ======================================================================
# 105 Mixture-of-Recursions: fixed R for ALL tokens (no depth routing),
# recursion-wise KV slots. Disabled = single pass (identity vs baseline).
# ======================================================================

class RecursionWiseKVCache:
    """One KV slot per (block_idx, recursion_step). shared=True collapses
    every step onto step 0 -- only for the parity check the map demands
    (shared adopted only if max |dlogit| < 1e-3 vs recursion-wise)."""

    def __init__(self, shared: bool = False):
        self.shared = shared
        self._slots: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _key(self, block_idx: int, step: int) -> Tuple[int, int]:
        return (block_idx, 0 if self.shared else step)

    def append(self, block_idx: int, step: int,
               k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """k,v [B,H,Tnew,D]; returns full cached (K,V) for this slot."""
        if k.shape != v.shape or k.dim() != 4:
            raise ValueError("k,v must both be [B,H,T,D]")
        key = self._key(block_idx, step)
        if key in self._slots:
            k0, v0 = self._slots[key]
            k, v = torch.cat([k0, k], dim=2), torch.cat([v0, v], dim=2)
        self._slots[key] = (k, v)
        return k, v

    def get(self, block_idx: int, step: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._slots[self._key(block_idx, step)]

    @property
    def slot_count(self) -> int:
        return len(self._slots)

    def cached_bytes(self, dtype_bytes: int = 2) -> int:
        return sum((k.numel() + v.numel()) * dtype_bytes
                   for k, v in self._slots.values())


def recursion_kv_slot_count(n_layer: int, R: int, prelude: int = 1, coda: int = 1) -> int:
    """Slots = executed block passes (prelude + R*core + coda)."""
    if R < 1 or n_layer < 1:
        raise ValueError("n_layer>=1, R>=1")
    pre = min(prelude, n_layer - 1)
    cod = min(coda, n_layer - pre - 1)
    return pre + R * (n_layer - pre - cod) + cod


class FixedRecursion(nn.Module):
    """Shared block applied exactly R times to every token. No router,
    no per-token depth, train/inference identical. Adds zero parameters
    (params identical to the single block). enabled=False -> 1 pass."""

    def __init__(self, block: nn.Module, R: int = 2, enabled: bool = False):
        super().__init__()
        if R < 1:
            raise ValueError("R >= 1 (fixed depth for every token)")
        self.block, self.R, self.enabled = block, R, enabled

    def forward(self, x: torch.Tensor, return_hidden: bool = False):
        steps = self.R if self.enabled else 1
        h, hiddens = x, []
        for _ in range(steps):
            h = self.block(h)
            hiddens.append(h)
        return (h, hiddens) if return_hidden else h


# ======================================================================
# 106 NITRO-D integer training, direct form per map: auxiliary local CE
# per council block + amplification-normalized adapter updates, coeff
# 0-init. (The discarded-output NITRODQuantizer is renamed away: there
# is no quantizer here and nothing computed is thrown away.)
# ======================================================================

class AuxLocalCE(nn.Module):
    """loss = coeff * mean_b CE(h_b @ W_head^T, targets), W_head shared
    (passed in, no new head params). coeff is a 0-init parameter:
    identity at init, gradient wrt coeff = mean CE > 0, and once coeff
    != 0 every block hidden receives gradient (not inert)."""

    def __init__(self, enabled: bool = False):
        super().__init__()
        self.enabled = enabled
        self.coeff = nn.Parameter(torch.zeros(1))

    def forward(self, block_hiddens: Sequence[torch.Tensor],
                head_weight: torch.Tensor, targets: torch.Tensor
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not block_hiddens:
            raise ValueError("need >=1 council block hidden")
        per_block = []
        for h in block_hiddens:
            if h.dim() != 3 or targets.shape != h.shape[:2]:
                raise ValueError("hiddens [B,T,H], targets [B,T] required")
            logits = F.linear(h.float(), head_weight.float())
            per_block.append(F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)))
        mean_ce = torch.stack(per_block).mean()
        if not self.enabled:
            return torch.zeros((), device=mean_ce.device), {
                "mean_aux_ce": mean_ce.detach(), "coeff": self.coeff.detach()}
        return self.coeff[0] * mean_ce, {
            "mean_aux_ce": mean_ce.detach(), "coeff": self.coeff.detach(),
            "per_block_ce": torch.stack(per_block).detach()}


def amplification_factors(block_hiddens: Sequence[torch.Tensor]) -> List[float]:
    """a_b = RMS(h_{b+1}) / RMS(h_b), measured, clamped [0.1, 10]."""
    rms = [float(h.detach().float().pow(2).mean().sqrt()) for h in block_hiddens]
    return [min(10.0, max(0.1, rms[i + 1] / max(rms[i], 1e-12)))
            for i in range(len(rms) - 1)]


def amplification_normalized_updates(grads: Sequence[torch.Tensor],
                                     amplifications: Sequence[float],
                                     lr: float) -> List[torch.Tensor]:
    """update_b = -lr * g_b / a_b: a block whose signal is amplified a_b x
    downstream takes a proportionally smaller local step, so effective
    step sizes equalize. Direction preserved exactly (cosine 1)."""
    if len(grads) != len(amplifications) or not grads:
        raise ValueError("one amplification per grad required")
    if any((not math.isfinite(a)) or a <= 0 for a in amplifications):
        raise ValueError("amplifications must be finite > 0 (measured, not invented)")
    return [-lr * g.float() / float(a) for g, a in zip(grads, amplifications)]


# ======================================================================
# 110 PocketNN / DFA: seeded regenerable direct-feedback credit wired
# to council adapters, coeff 0-init, zero DFA bytes in any checkpoint
# (the feedback matrix is regenerated from seed, never stored).
# ======================================================================

class SeededDFACredit(nn.Module):
    """credit_b = error @ B_b, B_b ~ N(0, 1/H) regenerated from
    (seed, block_idx) on every call. Only state is the 0-init coeff."""

    def __init__(self, seed: int = 20261216, enabled: bool = False):
        super().__init__()
        self.seed, self.enabled = int(seed), enabled
        self.coeff = nn.Parameter(torch.zeros(1))

    def credit(self, output_error: torch.Tensor, hidden_dim: int,
               block_idx: int = 0) -> torch.Tensor:
        """output_error [...,E] -> credit [...,H], deterministic in seed."""
        gen = torch.Generator(device="cpu").manual_seed(
            (self.seed + 1000003 * int(block_idx)) & 0x7FFFFFFF)
        b = torch.randn(output_error.shape[-1], hidden_dim, generator=gen)
        b = b / math.sqrt(hidden_dim)
        return output_error.float().cpu() @ b

    @staticmethod
    def adapter_grads(A: torch.Tensor, B: torch.Tensor, input_mean: torch.Tensor,
                      credit_mean: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact grads of credit . (A @ B @ x) wrt adapter factors A[H,r],
        B[r,H]: gA = outer(credit, B x), gB = outer(A^T credit, x)."""
        gA = torch.outer(credit_mean.float(), B.float() @ input_mean.float())
        gB = torch.outer(A.float().t() @ credit_mean.float(), input_mean.float())
        return gA, gB

    @torch.no_grad()
    def apply_to_adapters(self, adapters: Sequence[Tuple[torch.Tensor, torch.Tensor]],
                          inputs: Sequence[torch.Tensor], output_error: torch.Tensor,
                          lr: float) -> Dict[str, float]:
        """In-place adapter update scaled by coeff. coeff=0 or disabled is
        an exact identity; coeff != 0 moves every adapter with signal."""
        if len(adapters) != len(inputs) or not adapters:
            raise ValueError("one input per adapter required")
        coeff = float(self.coeff.detach()) if self.enabled else 0.0
        moved = 0.0
        for i, ((A, B), x) in enumerate(zip(adapters, inputs)):
            credit = self.credit(output_error, A.shape[0], block_idx=i)
            gA, gB = self.adapter_grads(A, B, x.float().reshape(-1, x.shape[-1]).mean(0),
                                        credit.reshape(-1, credit.shape[-1]).mean(0))
            if coeff != 0.0:
                A.add_(-lr * coeff * gA.to(A.dtype))
                B.add_(-lr * coeff * gB.to(B.dtype))
                moved += float(gA.norm() + gB.norm())
        return {"coeff": coeff, "grad_norm_total": moved,
                "dfa_state_bytes": sum(t.numel() * t.element_size()
                                       for t in self.state_dict().values())}

    @staticmethod
    def alignment(credit: torch.Tensor, true_grad: torch.Tensor) -> float:
        """Cosine diagnostic vs true gradient; reported, never assumed."""
        c, g = credit.float().flatten(), true_grad.float().flatten()
        denom = float(c.norm() * g.norm())
        return float(c @ g) / denom if denom > 0 else 0.0


# ======================================================================
# 109 Peer Review of Quillan prompt (JD-own, helps): benchmark/ablation
# harness. The fabricated fidelity metric is deleted by construction --
# every number below is computed from logged per-item outputs, and a
# condition with no logged outputs has no score (fail loud).
# ======================================================================

@dataclass
class EvalRecord:
    condition: str
    item_id: str
    correct: bool
    latency_ms: float
    identity_ok: Optional[bool] = None      # identity probe outcome
    robustness: Optional[float] = None      # per-item robustness score [0,1]

    def __post_init__(self):
        if not self.condition or not self.item_id:
            raise ValueError("condition/item_id required")
        if not (math.isfinite(self.latency_ms) and self.latency_ms >= 0):
            raise ValueError("latency_ms must be finite >= 0 (measured)")
        if self.robustness is not None and not (0.0 <= self.robustness <= 1.0):
            raise ValueError("robustness in [0,1]")


def _wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    if n == 0:
        raise ValueError("CI needs n >= 1 logged items")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _mean_ci(xs: Sequence[float], z: float = 1.959964) -> Tuple[float, float, float]:
    n = len(xs)
    if n == 0:
        raise ValueError("CI needs >= 1 logged value")
    mean = sum(xs) / n
    if n == 1:
        return mean, mean, mean
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    half = z * math.sqrt(var / n)
    return mean, mean - half, mean + half


class BenchmarkHarness:
    """Ablation harness: >=3 conditions, n>=min_n per condition (default
    100 per map), accuracy/identity/latency/robustness with 95% CIs,
    pairwise accuracy differences vs a named baseline, and a content
    hash so any summary is reproducible from the logged outputs alone."""

    def __init__(self, baseline: str, min_conditions: int = 3, min_n: int = 100,
                 enabled: bool = False):
        self.baseline, self.min_conditions, self.min_n = baseline, min_conditions, min_n
        self.enabled = enabled
        self.records: List[EvalRecord] = []
        self._seen = set()

    def add(self, record: EvalRecord) -> None:
        key = (record.condition, record.item_id)
        if key in self._seen:
            raise ValueError(f"duplicate logged output {key}; refusing to double-count")
        self._seen.add(key)
        self.records.append(record)

    def run_conditions(self, conditions: Dict[str, Callable[[str], EvalRecord]],
                       item_ids: Sequence[str]) -> int:
        """Actually execute each condition callable per item and log its
        returned record. A callable returning None / wrong condition
        fails loud -- no score without an executed, logged output."""
        if not self.enabled:
            raise RuntimeError("109 harness disabled (flag-gated); enable to run")
        n = 0
        for name, fn in conditions.items():
            for item in item_ids:
                rec = fn(item)
                if rec is None or rec.condition != name or rec.item_id != item:
                    raise ValueError(f"condition {name!r} item {item!r}: bad logged record")
                self.add(rec)
                n += 1
        return n

    def records_hash(self) -> str:
        canon = json.dumps([vars(r) for r in sorted(
            self.records, key=lambda r: (r.condition, r.item_id))],
            sort_keys=True).encode()
        return hashlib.sha256(canon).hexdigest()

    def to_json(self) -> str:
        return json.dumps({"baseline": self.baseline, "min_n": self.min_n,
                           "records": [vars(r) for r in self.records]}, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> "BenchmarkHarness":
        d = json.loads(payload)
        h = cls(d["baseline"], min_n=d["min_n"], enabled=True)
        for r in d["records"]:
            h.add(EvalRecord(**r))
        return h

    def summary(self) -> Dict[str, object]:
        by_cond: Dict[str, List[EvalRecord]] = {}
        for r in self.records:
            by_cond.setdefault(r.condition, []).append(r)
        if len(by_cond) < self.min_conditions:
            raise ValueError(f"need >={self.min_conditions} conditions, got {sorted(by_cond)}")
        if self.baseline not in by_cond:
            raise ValueError(f"baseline {self.baseline!r} has no logged outputs")
        for name, recs in by_cond.items():
            if len(recs) < self.min_n:
                raise ValueError(f"condition {name!r}: n={len(recs)} < min_n={self.min_n}")
        # Paired items: every condition must cover the baseline item set.
        base_items = {r.item_id for r in by_cond[self.baseline]}
        for name, recs in by_cond.items():
            if {r.item_id for r in recs} != base_items:
                raise ValueError(f"condition {name!r} item set != baseline (unpaired ablation)")
        out: Dict[str, object] = {"baseline": self.baseline,
                                  "records_hash": self.records_hash(), "conditions": {}}
        base_k = sum(r.correct for r in by_cond[self.baseline])
        base_n = len(by_cond[self.baseline])
        for name, recs in sorted(by_cond.items()):
            n = len(recs)
            k = sum(r.correct for r in recs)
            acc_lo, acc_hi = _wilson_ci(k, n)
            lat_mean, lat_lo, lat_hi = _mean_ci([r.latency_ms for r in recs])
            entry: Dict[str, object] = {
                "n": n, "accuracy": k / n, "accuracy_ci95": (acc_lo, acc_hi),
                "latency_ms_mean": lat_mean, "latency_ci95": (lat_lo, lat_hi)}
            id_recs = [r for r in recs if r.identity_ok is not None]
            if id_recs:
                ik = sum(bool(r.identity_ok) for r in id_recs)
                entry["identity_probe_rate"] = ik / len(id_recs)
                entry["identity_ci95"] = _wilson_ci(ik, len(id_recs))
            rob = [r.robustness for r in recs if r.robustness is not None]
            if rob:
                m, lo, hi = _mean_ci(rob)
                entry["robustness_mean"], entry["robustness_ci95"] = m, (lo, hi)
            if name != self.baseline:
                # Newcombe-style diff CI from the two Wilson intervals.
                p1, p2 = k / n, base_k / base_n
                b_lo, b_hi = _wilson_ci(base_k, base_n)
                diff = p1 - p2
                lo = diff - math.sqrt((p1 - acc_lo) ** 2 + (b_hi - p2) ** 2)
                hi = diff + math.sqrt((acc_hi - p1) ** 2 + (p2 - b_lo) ** 2)
                entry["accuracy_diff_vs_baseline"] = diff
                entry["accuracy_diff_ci95"] = (lo, hi)
            out["conditions"][name] = entry  # type: ignore[index]
        return out


# ======================================================================
# 118 ProTrain memory management: profiler grid over checkpoint
# granularity x optimizer placement x micro-batch under a VRAM budget,
# cost-table pick. All rates are measured inputs; nothing hard-coded.
# ======================================================================

@dataclass
class ProTrainProfile:
    """Measured/declared inputs for one model+box. Bytes are exact from
    shapes; times/bandwidth must come from profiling (ID 1 harness)."""
    n_layer: int
    hidden_dim: int
    seq_len: int
    param_count: int                 # trainable params in gradient lane
    activation_bytes_per_token_layer: int  # saved activations, no checkpoint
    fwd_ms_per_layer: float          # measured, per micro-batch sample-set below
    bwd_ms_per_layer: float          # measured
    profile_micro_batch: int         # micro-batch the ms figures were measured at
    cpu_transfer_gb_s: float         # measured pinned H2D/D2H bandwidth
    nvme_transfer_gb_s: float = 0.0  # 0 = NVMe placement unavailable

    def __post_init__(self):
        if min(self.n_layer, self.hidden_dim, self.seq_len, self.param_count,
               self.profile_micro_batch) < 1:
            raise ValueError("profile dims must be >= 1")
        if min(self.fwd_ms_per_layer, self.bwd_ms_per_layer, self.cpu_transfer_gb_s) <= 0:
            raise ValueError("measured ms/bandwidth must be > 0 (profile first, ID 1)")


@dataclass
class ProTrainConfig:
    checkpoint_every: int            # 0 = none, k = checkpoint each k layers
    optimizer_placement: str         # "gpu" | "cpu" | "nvme"
    micro_batch: int
    predicted_peak_bytes: int = 0
    predicted_step_ms: float = 0.0


class ProTrainGrid:
    """Memory model (gradient lane, fp32 master + Adam m/v = 12 B/param,
    fp32 grad 4 B/param, ternary packed weights 0.25 B/param):
    peak = weights + grads + optimizer(if GPU) + activations.
    Activations: no checkpoint -> L * tokens * act; checkpoint every k
    -> (ceil(L/k) boundaries + k recompute workspace) * tokens * act.
    Time: fwd+bwd scaled by micro-batch, + recompute fwd for
    checkpointed layers, + optimizer-state transfer if offloaded."""

    def __init__(self, profile: ProTrainProfile, budget_bytes: int = int(3.8e9),
                 enabled: bool = False):
        self.p, self.budget_bytes, self.enabled = profile, budget_bytes, enabled

    def _evaluate(self, cfg: ProTrainConfig) -> ProTrainConfig:
        p = self.p
        tokens = cfg.micro_batch * p.seq_len
        weights = math.ceil(p.param_count * 0.25)
        grads = p.param_count * 4
        optim = p.param_count * 12
        if cfg.checkpoint_every == 0:
            act_layers, recompute_frac = p.n_layer, 0.0
        else:
            k = cfg.checkpoint_every
            act_layers = math.ceil(p.n_layer / k) + k
            recompute_frac = 1.0
        activations = act_layers * tokens * p.activation_bytes_per_token_layer
        peak = weights + grads + activations + (optim if cfg.optimizer_placement == "gpu" else 0)
        scale = cfg.micro_batch / p.profile_micro_batch
        step_ms = p.n_layer * (p.fwd_ms_per_layer + p.bwd_ms_per_layer) * scale
        step_ms += recompute_frac * p.n_layer * p.fwd_ms_per_layer * scale
        if cfg.optimizer_placement != "gpu":
            bw = p.cpu_transfer_gb_s if cfg.optimizer_placement == "cpu" else p.nvme_transfer_gb_s
            if bw <= 0:
                raise ValueError(f"placement {cfg.optimizer_placement}: no measured bandwidth")
            # Master+states round trip per step: 12 B/param each way is
            # pessimistic; declared model moves grad out + update back (8 B).
            step_ms += (p.param_count * 8) / (bw * 1e9) * 1000.0
        cfg.predicted_peak_bytes, cfg.predicted_step_ms = int(peak), float(step_ms)
        return cfg

    def grid(self, micro_batches: Sequence[int] = (1, 2, 4, 8),
             checkpoint_options: Optional[Sequence[int]] = None,
             placements: Sequence[str] = ("gpu", "cpu")) -> List[ProTrainConfig]:
        if checkpoint_options is None:
            checkpoint_options = sorted({0, 1, 2, 3, 4, 6, self.p.n_layer})
        rows = []
        for mb in micro_batches:
            for ck in checkpoint_options:
                for pl in placements:
                    if pl == "nvme" and self.p.nvme_transfer_gb_s <= 0:
                        continue
                    rows.append(self._evaluate(ProTrainConfig(ck, pl, mb)))
        return rows

    def pick(self, **grid_kw) -> Tuple[ProTrainConfig, List[ProTrainConfig]]:
        """Fastest config with predicted peak <= budget; fail loud if none.
        Disabled -> baseline (no checkpoint, GPU optimizer, micro=1)."""
        rows = self.grid(**grid_kw)
        if not self.enabled:
            base = [r for r in rows if r.checkpoint_every == 0
                    and r.optimizer_placement == "gpu" and r.micro_batch == 1][0]
            return base, rows
        fits = [r for r in rows if r.predicted_peak_bytes <= self.budget_bytes]
        if not fits:
            smallest = min(rows, key=lambda r: r.predicted_peak_bytes)
            raise RuntimeError(
                f"no ProTrain config fits {self.budget_bytes} B; smallest peak "
                f"{smallest.predicted_peak_bytes} B ({smallest}) -- shrink seq/micro "
                f"or raise budget, do not OOM silently")
        # Throughput objective: ms per sample (transfer overhead amortizes
        # over micro-batch; activation memory is the binding constraint).
        return min(fits, key=lambda r: r.predicted_step_ms / r.micro_batch), rows

    @staticmethod
    def prediction_error(predicted_bytes: int, measured_bytes: int) -> Dict[str, object]:
        """Map gate: |predicted-measured|/measured <= 5% on real hardware."""
        if measured_bytes <= 0:
            raise ValueError("measured peak must be > 0 (measure it, ID 1)")
        err = abs(predicted_bytes - measured_bytes) / measured_bytes
        return {"predicted": predicted_bytes, "measured": measured_bytes,
                "rel_error": err, "within_5pct": err <= 0.05}


# ======================================================================
# 160 ZeRO-Infinity: gradient-lane only. Pinned-RAM fp32 master weights
# + Adam states offloaded from GPU, per-layer prefetch. WSP/ternary
# latent lane is refused here (untouched). Disabled = no offload.
# ======================================================================

class ZeroInfinityOffload:
    """CPU-resident master/optimizer state with exact Adam semantics
    (matches torch.optim.Adam wd=0), so loss over steps is identical to
    the on-device reference; only placement changes."""

    def __init__(self, lr: float = 1e-3, betas: Tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, enabled: bool = False):
        self.lr, self.betas, self.eps, self.enabled = lr, betas, eps, enabled
        self._master: Dict[str, torch.Tensor] = {}
        self._m: Dict[str, torch.Tensor] = {}
        self._v: Dict[str, torch.Tensor] = {}
        self._step: Dict[str, int] = {}
        self._prefetched: Dict[str, torch.Tensor] = {}
        self.pinned = False

    def register(self, name: str, param: torch.Tensor, lane: str = "gradient") -> None:
        if lane != "gradient":
            raise ValueError(f"160 is gradient-lane only; {name!r} lane={lane!r} refused "
                             "(WSP/ternary latent lane untouched)")
        if name in self._master:
            raise ValueError(f"duplicate offload registration {name!r}")
        master = param.detach().float().cpu().clone()
        if self.enabled and torch.cuda.is_available():
            try:
                master = master.pin_memory()
                self.pinned = True
            except RuntimeError:
                self.pinned = False  # declared fallback, never claimed pinned
        self._master[name] = master
        self._m[name] = torch.zeros_like(master)
        self._v[name] = torch.zeros_like(master)
        self._step[name] = 0

    def offloaded_bytes(self) -> int:
        """Master + m + v = 12 B/param kept off GPU."""
        return sum(t.numel() * 12 for t in self._master.values())

    def prefetch(self, name: str, device: Optional[torch.device] = None) -> torch.Tensor:
        """Stage master weights for the next layer (non-blocking H2D on
        CUDA when pinned; plain copy otherwise)."""
        if name not in self._master:
            raise KeyError(f"unregistered offload layer {name!r}")
        dev = device or (torch.device("cuda") if torch.cuda.is_available()
                         else torch.device("cpu"))
        staged = self._master[name].to(dev, non_blocking=self.pinned)
        self._prefetched[name] = staged
        return staged

    def step_layer(self, name: str, grad: torch.Tensor) -> torch.Tensor:
        """One exact Adam step on CPU master state; returns updated master
        (CPU tensor). Disabled -> returns master unchanged (identity)."""
        if name not in self._master:
            raise KeyError(f"unregistered offload layer {name!r}")
        if not self.enabled:
            return self._master[name]
        g = grad.detach().float().cpu()
        if g.shape != self._master[name].shape or not torch.isfinite(g).all():
            raise ValueError(f"{name}: grad shape/finite check failed")
        self._step[name] += 1
        t = self._step[name]
        b1, b2 = self.betas
        self._m[name].mul_(b1).add_(g, alpha=1 - b1)
        self._v[name].mul_(b2).addcmul_(g, g, value=1 - b2)
        m_hat = self._m[name] / (1 - b1 ** t)
        v_hat = self._v[name] / (1 - b2 ** t)
        self._master[name].addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.lr)
        self._prefetched.pop(name, None)
        return self._master[name]

    def master(self, name: str) -> torch.Tensor:
        return self._master[name]


# ======================================================================
# 15 MLA (Multi-head Latent Attention): latent-KV as param-neutral
# W_K/W_V factorization, ternary factors, separate decoupled RoPE slice.
# Cache stores c_KV + k_R only. Residual gate 0-init / flag-gated.
# ======================================================================

def _apply_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """x [..., T, D] D even; rotate pairs by position-dependent angles."""
    d = x.shape[-1]
    if d % 2:
        raise ValueError("RoPE dim must be even")
    freqs = 1.0 / (10000.0 ** (torch.arange(0, d, 2, device=x.device).float() / d))
    ang = positions.float().unsqueeze(-1) * freqs          # [T, D/2]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    out = torch.empty_like(x, dtype=torch.float32)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.to(x.dtype)


class MLALatentAttention(nn.Module):
    """Param budget vs MHA (4H^2): Q H*(H+nh*rope) + O H^2 +
    KV 3*H*d_c + H*rope <= 4H^2  =>  d_c = floor((2H - rope*(nh+1))/3).
    KV bytes/token: (d_c + rope) vs MHA 2H (same dtype) -- >=40% cut
    for shipped shapes (H=1024, nh=16, rope=32: d_c=501, -74%).
    All factors ternary (STE), bias=False. forward returns
    x + tanh(gate)*attn(x), gate 0-init: identity until opened."""

    def __init__(self, hidden_dim: int, n_head: int, rope_dim: int = 32,
                 latent_dim: Optional[int] = None, enabled: bool = False,
                 gamma_mode: str = "per_row"):
        super().__init__()
        if hidden_dim % n_head:
            raise ValueError("hidden_dim must divide by n_head")
        self.H, self.nh, self.rope = hidden_dim, n_head, rope_dim
        self.head_dim = hidden_dim // n_head
        auto = (2 * hidden_dim - rope_dim * (n_head + 1)) // 3
        self.d_c = int(latent_dim) if latent_dim is not None else int(auto)
        if self.d_c < 1:
            raise ValueError(f"latent_dim {self.d_c} < 1: rope too large for H={hidden_dim}")
        if self.param_count() > self.mha_param_count():
            raise ValueError(f"MLA params {self.param_count()} exceed MHA "
                             f"{self.mha_param_count()}: not param-neutral")
        self.enabled, self.gamma_mode = enabled, gamma_mode
        self.w_q = nn.Parameter(torch.randn(hidden_dim + n_head * rope_dim, hidden_dim) * 0.02)
        self.w_dkv = nn.Parameter(torch.randn(self.d_c, hidden_dim) * 0.02)
        self.w_uk = nn.Parameter(torch.randn(hidden_dim, self.d_c) * 0.02)
        self.w_uv = nn.Parameter(torch.randn(hidden_dim, self.d_c) * 0.02)
        self.w_kr = nn.Parameter(torch.randn(rope_dim, hidden_dim) * 0.02)
        self.w_o = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.02)
        self.gate = nn.Parameter(torch.zeros(1))

    def param_count(self) -> int:
        H, nh, r = self.H, self.nh, self.rope
        return H * (H + nh * r) + H * H + 3 * H * self.d_c + H * r + 1

    def mha_param_count(self) -> int:
        return 4 * self.H * self.H

    def kv_bytes_per_token(self, dtype_bytes: int = 2) -> Dict[str, object]:
        mla = (self.d_c + self.rope) * dtype_bytes
        mha = 2 * self.H * dtype_bytes
        return {"mla": mla, "mha": mha, "reduction_frac": 1.0 - mla / mha}

    def _q(self, x: torch.Tensor, positions: torch.Tensor):
        q = F.linear(x.float(), quantize_weight(self.w_q, self.gamma_mode))
        q_c = q[..., :self.H].view(*x.shape[:2], self.nh, self.head_dim).transpose(1, 2)
        q_r = q[..., self.H:].view(*x.shape[:2], self.nh, self.rope).transpose(1, 2)
        return q_c, _apply_rope(q_r, positions)

    def _kv_from_latent(self, c_kv: torch.Tensor, k_r: torch.Tensor):
        """c_kv [B,T,d_c], k_r [B,T,rope] (already RoPE'd) -> K,V per head.
        k_r is shared across heads (decoupled RoPE slice)."""
        B, T = c_kv.shape[:2]
        k_c = F.linear(c_kv.float(), quantize_weight(self.w_uk, self.gamma_mode))
        v = F.linear(c_kv.float(), quantize_weight(self.w_uv, self.gamma_mode))
        k_c = k_c.view(B, T, self.nh, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.nh, self.head_dim).transpose(1, 2)
        k_rh = k_r.float().unsqueeze(1).expand(B, self.nh, T, self.rope)
        return torch.cat([k_c, k_rh], dim=-1), v

    def latent(self, x: torch.Tensor, positions: torch.Tensor):
        """The cached quantities: c_KV [B,T,d_c] and RoPE'd k_R [B,T,rope]."""
        c_kv = F.linear(x.float(), quantize_weight(self.w_dkv, self.gamma_mode))
        k_r = F.linear(x.float(), quantize_weight(self.w_kr, self.gamma_mode))
        return c_kv, _apply_rope(k_r, positions)

    def _attend(self, q_c, q_r, k, v, causal: bool) -> torch.Tensor:
        q = torch.cat([q_c.float(), q_r.float()], dim=-1)
        scale = 1.0 / math.sqrt(self.head_dim + self.rope)
        scores = (q @ k.transpose(-1, -2)) * scale
        if causal and q.shape[2] > 1:
            Tq, Tk = q.shape[2], k.shape[2]
            mask = torch.ones(Tq, Tk, dtype=torch.bool, device=q.device).triu(
                diagonal=Tk - Tq + 1)
            scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = attn @ v.float()                       # [B,nh,T,head_dim]
        B, _, T, _ = out.shape
        return out.transpose(1, 2).reshape(B, T, self.H)

    def forward(self, x: torch.Tensor, positions: Optional[torch.Tensor] = None,
                cache: Optional[Dict[str, torch.Tensor]] = None):
        """x [B,T,H]. With cache dict, appends latent KV and returns
        (y, cache); decode T=1 against the latent cache equals full
        forward (tested). Disabled or gate=0 -> identity residual."""
        B, T, _ = x.shape
        if positions is None:
            start = cache["c_kv"].shape[1] if cache and "c_kv" in cache else 0
            positions = torch.arange(start, start + T, device=x.device)
        if not self.enabled:
            return (x, cache) if cache is not None else x
        q_c, q_r = self._q(x, positions)
        c_kv, k_r = self.latent(x, positions)
        if cache is not None:
            if "c_kv" in cache:
                c_kv = torch.cat([cache["c_kv"], c_kv], dim=1)
                k_r = torch.cat([cache["k_r"], k_r], dim=1)
            cache = {"c_kv": c_kv, "k_r": k_r}
        k, v = self._kv_from_latent(c_kv, k_r)
        attn_out = self._attend(q_c, q_r, k, v, causal=True)
        y = x + torch.tanh(self.gate) * F.linear(
            attn_out, quantize_weight(self.w_o, self.gamma_mode)).to(x.dtype)
        return (y, cache) if cache is not None else y


# ======================================================================
# 7 GPU+CPU evolutionary workloads: population-chunk allocator for the
# EGGROLL fitness loop, fed by measured ms/member. Default GPU-only;
# no invented timings (unmeasured CPU => CPU gets nothing).
# ======================================================================

@dataclass
class Allocation:
    n: int
    n_gpu: int
    n_cpu: int
    predicted_ms: float
    best_single_ms: float
    chunks: List[Tuple[str, int, int]]   # (device, start, count), covers [0,N) once


class PopulationChunkAllocator:
    """Searches every split n_cpu in [0,N]; predicted wall-clock
    max(n_cpu*cpu_ms, n_gpu*gpu_ms) + overhead(if split). Because both
    single-device splits are in the search, the chosen split is never
    worse than the best single device under the measured model."""

    def __init__(self, gpu_ms_per_member: Optional[float] = None,
                 cpu_ms_per_member: Optional[float] = None,
                 split_overhead_ms: float = 0.0, enabled: bool = False):
        self.enabled = enabled
        self.split_overhead_ms = float(split_overhead_ms)
        self.gpu_ms = self.cpu_ms = None
        if gpu_ms_per_member is not None or cpu_ms_per_member is not None:
            self.update_measurements(gpu_ms_per_member, cpu_ms_per_member)

    def update_measurements(self, gpu_ms_per_member: Optional[float],
                            cpu_ms_per_member: Optional[float]) -> None:
        for name, v in (("gpu", gpu_ms_per_member), ("cpu", cpu_ms_per_member)):
            if v is not None and not (math.isfinite(v) and v > 0):
                raise ValueError(f"{name} ms/member must be measured finite > 0")
        self.gpu_ms, self.cpu_ms = gpu_ms_per_member, cpu_ms_per_member

    def allocate(self, n: int) -> Allocation:
        if n < 1:
            raise ValueError("population N >= 1")
        # Default GPU-only: disabled, or CPU unmeasured.
        if not self.enabled or self.cpu_ms is None:
            if self.gpu_ms is None and self.cpu_ms is None:
                raise ValueError("no measured ms/member: profile first (ID 1), "
                                 "allocator invents no timings")
            if self.cpu_ms is not None and self.gpu_ms is None and self.enabled:
                ms = n * self.cpu_ms
                return Allocation(n, 0, n, ms, ms, [("cpu", 0, n)])
            ms = n * (self.gpu_ms or 0.0)
            return Allocation(n, n, 0, ms, ms, [("gpu", 0, n)])
        if self.gpu_ms is None:
            ms = n * self.cpu_ms
            return Allocation(n, 0, n, ms, ms, [("cpu", 0, n)])
        best_single = min(n * self.gpu_ms, n * self.cpu_ms)
        best = None
        for n_cpu in range(n + 1):
            n_gpu = n - n_cpu
            ms = max(n_cpu * self.cpu_ms, n_gpu * self.gpu_ms)
            if 0 < n_cpu < n:
                ms += self.split_overhead_ms
            # Tie-break toward GPU (fewer CPU members).
            key = (ms, n_cpu)
            if best is None or key < best[0]:
                best = (key, n_cpu, ms)
        _, n_cpu, ms = best
        n_gpu = n - n_cpu
        chunks: List[Tuple[str, int, int]] = []
        if n_gpu:
            chunks.append(("gpu", 0, n_gpu))
        if n_cpu:
            chunks.append(("cpu", n_gpu, n_cpu))
        return Allocation(n, n_gpu, n_cpu, ms, best_single, chunks)

    def execute(self, population: Sequence, gpu_fn: Callable, cpu_fn: Callable) -> list:
        """Run fitness chunks on their devices, reassemble in population
        order. Both fns receive a list slice and return a list."""
        alloc = self.allocate(len(population))
        out: list = [None] * alloc.n
        for device, start, count in alloc.chunks:
            fn = gpu_fn if device == "gpu" else cpu_fn
            results = fn(list(population[start:start + count]))
            if len(results) != count:
                raise ValueError(f"{device} chunk returned {len(results)} != {count}")
            out[start:start + count] = results
        return out


# ======================================================================
# 3 Proxy-KD (partial: teacher-logit wiring interface only -- no real
# teacher exists in the build tree yet, and none is fabricated here).
# Sample-weighted KL(pi_proxy || pi_student), declared alpha/k, no T^2.
# ======================================================================

class TeacherUnavailable(RuntimeError):
    """Proxy-KD requested with no real teacher wired. Declared skip is
    available only when the caller explicitly opts in."""


@dataclass
class ProxyKDResult:
    status: str                              # "computed" | "skipped_no_teacher"
    loss: Optional[torch.Tensor]
    components: Optional[Dict[str, torch.Tensor]] = None
    reason: str = ""


class TeacherLogitInterface:
    """teacher: callable(inputs) -> (proxy_logits, proxy_loglik) or dict
    with those keys. proxy_logits matches student [B,V]/[B,T,V];
    proxy_loglik is [B] log pi_proxy(y|x). k = declared proxy ensemble
    size the teacher averages over (recorded, validated >= 1); alpha =
    KL weight. Weights w_i = sigmoid((loglik_i - mu)/gamma), mu/gamma
    declared or batch statistics. Teacher output is detached."""

    def __init__(self, teacher: Optional[Callable] = None, alpha: float = 1.0,
                 k: int = 1, mu: Optional[float] = None,
                 gamma: Optional[float] = None, enabled: bool = False):
        if alpha < 0 or k < 1:
            raise ValueError("alpha >= 0, k >= 1 (declared, per map row 3)")
        self.teacher, self.alpha, self.k = teacher, alpha, k
        self.mu, self.gamma, self.enabled = mu, gamma, enabled

    @property
    def wired(self) -> bool:
        return self.teacher is not None

    def declaration(self) -> Dict[str, object]:
        return {"alpha": self.alpha, "k": self.k, "mu": self.mu,
                "gamma": self.gamma, "teacher_wired": self.wired,
                "temperature": None}  # no invented T^2

    def compute_loss(self, student_logits: torch.Tensor, inputs=None,
                     targets: Optional[torch.Tensor] = None,
                     mask: Optional[torch.Tensor] = None,
                     allow_skip: bool = False) -> ProxyKDResult:
        if not self.enabled:
            return ProxyKDResult("skipped_no_teacher", None,
                                 reason="ID3 flag off (identity: no KD term)")
        if self.teacher is None:
            if allow_skip:
                return ProxyKDResult("skipped_no_teacher", None,
                                     reason="no proxy teacher wired (declared skip); "
                                            "logits are never fabricated")
            raise TeacherUnavailable(
                "Proxy-KD enabled with no teacher wired; pass a real teacher "
                "or allow_skip=True -- fake logits are never substituted")
        out = self.teacher(inputs)
        if out is None:
            raise TeacherUnavailable("teacher returned None; refusing to fabricate logits")
        if isinstance(out, dict):
            proxy_logits, proxy_loglik = out.get("proxy_logits"), out.get("proxy_loglik")
        else:
            proxy_logits, proxy_loglik = out
        if not torch.is_tensor(proxy_logits) or not torch.is_tensor(proxy_loglik):
            raise TeacherUnavailable("teacher must return (proxy_logits, proxy_loglik) tensors")
        if proxy_logits.shape != student_logits.shape or student_logits.dim() not in (2, 3):
            raise ValueError("proxy/student logits must match [B,V] or [B,T,V]")
        B = student_logits.shape[0]
        if proxy_loglik.reshape(-1).shape != (B,):
            raise ValueError(f"proxy_loglik must be [B]={B}")
        if not (torch.isfinite(proxy_logits).all() and torch.isfinite(proxy_loglik).all()):
            raise ValueError("teacher logits/loglik must be finite")
        log_p_proxy = F.log_softmax(proxy_logits.float().detach(), dim=-1)
        log_p_student = F.log_softmax(student_logits.float(), dim=-1)
        kl_token = (log_p_proxy.exp() * (log_p_proxy - log_p_student)).sum(-1)
        if student_logits.dim() == 3:
            m = torch.ones_like(kl_token) if mask is None else mask.float()
            if m.shape != kl_token.shape:
                raise ValueError("mask must be [B,T]")
            kl_sample = (kl_token * m).sum(-1) / m.sum(-1).clamp_min(1.0)
        else:
            kl_sample = kl_token
        ll = proxy_loglik.float().detach().reshape(-1)
        mu = ll.mean() if self.mu is None else torch.tensor(float(self.mu))
        gamma = (ll.std(unbiased=False) if ll.numel() > 1 else torch.zeros(())) \
            if self.gamma is None else torch.tensor(float(self.gamma))
        weights = torch.full_like(ll, 0.5) if float(gamma) <= 0 \
            else torch.sigmoid((ll - mu) / gamma)
        weighted_kl = (weights * kl_sample).mean()
        nll = torch.zeros((), dtype=kl_sample.dtype)
        if targets is not None:
            nll = F.cross_entropy(student_logits.float().reshape(-1, student_logits.shape[-1]),
                                  targets.reshape(-1))
        loss = nll + self.alpha * weighted_kl
        return ProxyKDResult("computed", loss, {
            "nll": nll.detach(), "weighted_kl": weighted_kl.detach(),
            "kl_per_sample": kl_sample.detach(), "weights": weights.detach()})


# ======================================================================
# 22 Synthetic Persona Pretraining (partial: data pipeline only -- no
# persona embedding/gate, no parameters). Reflection-annotation records,
# <assistant> tokens loss-masked, 5% continual replay.
# ======================================================================

IGNORE_INDEX = -100
REPLAY_FRACTION = 0.05


class ReflectionDataPipeline:
    """tokenize: caller-supplied str -> list[int] (real tokenizer; none
    invented). Example = persona + reflection + <assistant> spans;
    labels mask assistant tokens to IGNORE_INDEX, reflection/persona
    tokens carry the loss. Empty spans / overlong records fail loud."""

    def __init__(self, tokenize: Callable[[str], List[int]], max_len: int = 2048,
                 replay_fraction: float = REPLAY_FRACTION, seed: int = 20261216,
                 enabled: bool = False):
        if not (0.0 <= replay_fraction < 1.0):
            raise ValueError("replay_fraction in [0,1)")
        self.tokenize, self.max_len = tokenize, max_len
        self.replay_fraction, self.seed, self.enabled = replay_fraction, seed, enabled

    def build_example(self, persona: str, reflection: str, assistant: str) -> Dict:
        if not reflection.strip() or not assistant.strip():
            raise ValueError("reflection and assistant spans must be non-empty")
        p_ids = list(self.tokenize(persona)) if persona.strip() else []
        r_ids, a_ids = list(self.tokenize(reflection)), list(self.tokenize(assistant))
        if not r_ids or not a_ids:
            raise ValueError("tokenizer produced empty reflection/assistant span")
        input_ids = p_ids + r_ids + a_ids
        if len(input_ids) > self.max_len:
            raise ValueError(f"example len {len(input_ids)} > max_len {self.max_len} "
                             "(rejected, never silently truncated)")
        assistant_mask = [0] * (len(p_ids) + len(r_ids)) + [1] * len(a_ids)
        labels = [IGNORE_INDEX if m else t for t, m in zip(input_ids, assistant_mask)]
        return {"input_ids": input_ids, "labels": labels,
                "assistant_mask": assistant_mask,
                "n_loss_tokens": sum(1 for l in labels if l != IGNORE_INDEX),
                "sha256": hashlib.sha256(json.dumps(input_ids).encode()).hexdigest()}

    def build_dataset(self, records: Sequence[Dict],
                      continual_pool: Optional[Sequence[Dict]] = None) -> Dict:
        """records: {persona, reflection, assistant}; continual_pool:
        prebuilt examples {input_ids, labels} for replay. Replay count
        makes replay ~= replay_fraction of the final dataset. Dedup by
        content hash; seeded shuffle. Disabled -> declared empty."""
        if not self.enabled:
            return {"examples": [], "n_reflection": 0, "n_replay": 0,
                    "replay_fraction_realized": 0.0, "status": "disabled"}
        examples, seen = [], set()
        for r in records:
            ex = self.build_example(r.get("persona", ""), r["reflection"], r["assistant"])
            if ex["sha256"] in seen:
                continue
            seen.add(ex["sha256"])
            examples.append(ex)
        n_replay = 0
        if continual_pool and self.replay_fraction > 0:
            want = int(round(len(examples) * self.replay_fraction
                             / (1.0 - self.replay_fraction)))
            rng = random.Random(self.seed)
            pool = list(continual_pool)
            rng.shuffle(pool)
            replay = pool[:min(want, len(pool))]
            n_replay = len(replay)
            examples = examples + [dict(e) for e in replay]
        random.Random(self.seed + 1).shuffle(examples)
        total = len(examples)
        return {"examples": examples, "n_reflection": total - n_replay,
                "n_replay": n_replay,
                "replay_fraction_realized": (n_replay / total) if total else 0.0,
                "status": "built"}

    @staticmethod
    def collate(examples: Sequence[Dict], pad_id: int = 0) -> Dict[str, torch.Tensor]:
        if not examples:
            raise ValueError("collate needs >= 1 example")
        T = max(len(e["input_ids"]) for e in examples)
        B = len(examples)
        input_ids = torch.full((B, T), pad_id, dtype=torch.long)
        labels = torch.full((B, T), IGNORE_INDEX, dtype=torch.long)
        attn = torch.zeros(B, T, dtype=torch.long)
        for i, e in enumerate(examples):
            n = len(e["input_ids"])
            input_ids[i, :n] = torch.tensor(e["input_ids"])
            labels[i, :n] = torch.tensor(e["labels"])
            attn[i, :n] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}

    @staticmethod
    def masked_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Causal shifted CE over non-masked labels; assistant positions
        get exactly zero gradient. All-masked fails loud (inert)."""
        if logits.dim() != 3 or labels.shape != logits.shape[:2]:
            raise ValueError("logits [B,T,V], labels [B,T] required")
        shifted_logits, shifted_labels = logits[:, :-1], labels[:, 1:]
        if int((shifted_labels != IGNORE_INDEX).sum()) == 0:
            raise ValueError("all labels masked: loss would be inert")
        return F.cross_entropy(shifted_logits.float().reshape(-1, logits.shape[-1]),
                               shifted_labels.reshape(-1), ignore_index=IGNORE_INDEX)


# ======================================================================
# 57 Beyond 1.58 Bits (partial: Fisher inputs computation feeding the
# existing exact-equal bit-budget reallocation; dense-pull/ternary
# locked -- only the budget moves).
# ======================================================================

def compute_empirical_fisher(named_params: Sequence[Tuple[str, torch.Tensor]],
                             loss_fn: Callable[[object], torch.Tensor],
                             batches: Sequence) -> Dict[str, Dict[str, float]]:
    """Diagonal empirical Fisher per parameter: mean over batches of
    squared gradients. Params are not modified; grads are cleared.
    A parameter the loss does not depend on gets Fisher exactly 0."""
    if not batches:
        raise ValueError("Fisher needs >= 1 batch (measured, not assumed)")
    params = [(n, p) for n, p in named_params if p.requires_grad]
    if not params:
        raise ValueError("no grad-requiring parameters supplied")
    accum = {n: torch.zeros_like(p, dtype=torch.float64) for n, p in params}
    for batch in batches:
        for _, p in params:
            p.grad = None
        loss = loss_fn(batch)
        if not torch.is_tensor(loss) or loss.dim() != 0 or not torch.isfinite(loss):
            raise ValueError("loss_fn must return a finite scalar tensor")
        grads = torch.autograd.grad(loss, [p for _, p in params],
                                    allow_unused=True)
        for (n, _), g in zip(params, grads):
            if g is not None:
                accum[n] += g.detach().double() ** 2
    out = {}
    for n, p in params:
        fisher = accum[n] / len(batches)
        out[n] = {"fisher_total": float(fisher.sum()),
                  "fisher_mean": float(fisher.mean()),
                  "params": int(p.numel())}
        p.grad = None
    return out


def fisher_site_inputs(fisher: Dict[str, Dict[str, float]],
                       site_of: Callable[[str], str],
                       kind: str = "lora_rank") -> List[Dict[str, object]]:
    """Aggregate per-parameter Fisher into budget sites (shape matches
    quillan_p1_quant.BudgetSite). Site Fisher = sum of member totals."""
    sites: Dict[str, Dict[str, object]] = {}
    for name, row in fisher.items():
        site = site_of(name)
        s = sites.setdefault(site, {"name": site, "params": 0, "fisher": 0.0, "kind": kind})
        s["params"] = int(s["params"]) + int(row["params"])      # type: ignore[arg-type]
        s["fisher"] = float(s["fisher"]) + float(row["fisher_total"])  # type: ignore[arg-type]
    if not sites:
        raise ValueError("no Fisher sites")
    return [sites[k] for k in sorted(sites)]


def fisher_from_ablation(baseline_ce: float,
                         ablated_ce: Dict[str, float]) -> Dict[str, float]:
    """Ablation sensitivity input: max(0, CE_ablated - CE_baseline) per
    site. Negative deltas clamp to 0 (site does not help; declared)."""
    if not math.isfinite(baseline_ce):
        raise ValueError("baseline CE must be finite (measured)")
    out = {}
    for site, ce in ablated_ce.items():
        if not math.isfinite(ce):
            raise ValueError(f"ablated CE for {site!r} must be finite (measured)")
        out[site] = max(0.0, ce - baseline_ce)
    return out


# ======================================================================
# 60 BitNet a4.8 (partial: INT4 site declaration). Per-site INT4-absmean
# inputs / INT8 intermediates, dense over every element (TopK rejected:
# no token/element skipping). Unknown site fails loud; toggling a site
# must change output (tested, not inert).
# ======================================================================

def _quantize_int8_absmax(x: torch.Tensor) -> torch.Tensor:
    scale = 127.0 / x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    xs = x * scale
    q = torch.round(torch.clamp(xs, -127.0, 127.0))
    inside = ((xs.detach() >= -127.0) & (xs.detach() <= 127.0)).to(xs.dtype)
    proxy = xs * inside + xs.detach() * (1.0 - inside)
    return (proxy + (q - torch.clamp(xs, -127.0, 127.0)).detach()) / scale


@dataclass
class INT4Site:
    name: str
    bits: int = 4            # 4 = INT4-absmean input, 8 = INT8 intermediate
    kind: str = "input"      # "input" | "intermediate"
    enabled: bool = False    # flag-gated: identity until declared on

    def __post_init__(self):
        if self.bits not in (4, 8):
            raise ValueError(f"site {self.name}: bits {self.bits} not in (4, 8)")
        if self.kind not in ("input", "intermediate"):
            raise ValueError(f"site {self.name}: kind {self.kind!r}")
        if self.kind == "input" and self.bits != 4:
            raise ValueError(f"site {self.name}: a4.8 inputs are INT4")
        if self.kind == "intermediate" and self.bits != 8:
            raise ValueError(f"site {self.name}: a4.8 intermediates are INT8")


class INT4SiteDeclaration:
    """Registry of declared a4.8 sites. Applying an undeclared site is a
    loud error (undeclared FP pass-through is the inert-wiring failure)."""

    def __init__(self, sites: Sequence[INT4Site]):
        self.sites = {s.name: s for s in sites}
        if len(self.sites) != len(sites) or not sites:
            raise ValueError("sites must be non-empty with unique names")

    @classmethod
    def for_layers(cls, n_layer: int, enabled: bool = False) -> "INT4SiteDeclaration":
        """Canonical BitLinear sites per block: attn/ffn INT4 inputs,
        attn/ffn INT8 intermediates."""
        sites = []
        for i in range(n_layer):
            sites += [INT4Site(f"h.{i}.attn_in", 4, "input", enabled),
                      INT4Site(f"h.{i}.attn_mid", 8, "intermediate", enabled),
                      INT4Site(f"h.{i}.ffn_in", 4, "input", enabled),
                      INT4Site(f"h.{i}.ffn_mid", 8, "intermediate", enabled)]
        return cls(sites)

    def apply(self, site: str, x: torch.Tensor) -> torch.Tensor:
        if site not in self.sites:
            raise KeyError(f"undeclared INT4 site {site!r}; declared: {sorted(self.sites)}")
        s = self.sites[site]
        if not s.enabled:
            return x
        return quantize_activation_int4_absmean(x) if s.bits == 4 \
            else _quantize_int8_absmax(x)

    def set_enabled(self, site: str, enabled: bool) -> None:
        if site not in self.sites:
            raise KeyError(f"undeclared INT4 site {site!r}")
        self.sites[site].enabled = bool(enabled)

    def declaration(self) -> Dict[str, Dict[str, object]]:
        return {n: {"bits": s.bits, "kind": s.kind, "enabled": s.enabled}
                for n, s in sorted(self.sites.items())}

    def audit_coverage(self, expected_sites: Sequence[str]) -> Dict[str, object]:
        declared, expected = set(self.sites), set(expected_sites)
        return {"declared": len(declared), "expected": len(expected),
                "missing": sorted(expected - declared),
                "extra": sorted(declared - expected),
                "complete": declared == expected,
                "enabled": sorted(n for n, s in self.sites.items() if s.enabled)}
