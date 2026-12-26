"""Wave 2 batch C direct implementations, Dec 23 2026.

IDs implemented direct (no hooks/sidecars/registry): 4 Memo, 7 GPU+CPU
evolutionary, 9 Memory Gap, 11 APEX, 40 CompoundingKernel, 44 PocketRL
ActGRA, 102 CPU-GPU collaborative MoE, 111 Predatory Stacking ALA loss,
120 Next Gen Agentic MoE, 132 Deepdive Audit MoE, 142 Swarm Arbitration
HMoE, 145 Sovereign Cognition MoE. Plus corrected ID23 sustained-graph
function (exact patch for the pack file is in wave2c report; the pack
file itself is outside new-file scope).

Declared-no-mechanism (evidence in DECLARED_NO_MECHANISM, no fake
module): 121, 127, 135.

Bindings: dense pull over all 34 council experts wherever experts
appear (softmax pull > 0, no top-k, no skipping); ternary latent
projections via direct_dec23 TernaryLinear; engine pieces add 0 model
params and refuse invented timings (measured inputs only). Param
arithmetic in param_arithmetic() dicts, asserted by tests.
"""
from __future__ import annotations

import hashlib
import math
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from direct_dec23_attention_recurrence import TernaryLinear

NUM_EXPERTS = 34

DECLARED_NO_MECHANISM = {
    121: "Cognitive Synthesis Blueprint: image-only deck, 0 extracted "
         "words, RecursiveUplift/TurboQuant undefined on slide "
         "(quillan_remaining_lane1 DECLARED_NONE); registry NONE_IDS + "
         "HONEST_LABEL_NONE_IDS; audit stub. No mechanism to implement "
         "without inventing it.",
    127: "Advanced Cognitive Engine HNMoE deck: claim deck, 488 words, "
         "no equations/hyperparams/results; allocation top-4 sparse "
         "3.0B conflicts dense-pull/scale-in "
         "(quillan_remaining_lane2 DECLARED_NONE); registry NONE_IDS "
         "(model-slot declared-none). HNMoE mechanism itself is 126/145.",
    135: "Architecting a Mind: Quillan Protocol: protocol essay, "
         "registry HONEST_LABEL_NONE_IDS; wave34 declared-no-mechanism "
         "(deliberation mechanism itself is 124 Structured "
         "Deliberation, protocol-proven). No distinct mechanism.",
}

__all__ = [
    "DECLARED_NO_MECHANISM", "MemoSkeletalRecompute",
    "EvoWorkloadAllocator", "MemoryGapScheduler", "ApexPlacement",
    "CompoundingKernel", "ActGRAOptimizer", "CollaborativeMoEInference",
    "PredatoryStackingALA", "NextGenAgenticMoE", "DeepdiveAuditMoE",
    "SwarmArbitrationHMoE", "SovereignCognitionMoE",
    "sustained_message_graph",
]


def _pull34(pull):
    if pull.shape[-1] != NUM_EXPERTS:
        raise ValueError(f"dense-pull binding: last dim 34, got {pull.shape[-1]}")
    return pull


# ------------------------------------------------------------------ ID23 fix
def sustained_message_graph(message_counts, agents, min_messages=2):
    """ID23 corrected: edge iff >= min_messages in ONE direction.

    Pack code summed both directions, so 1+1 reciprocal greetings made
    an edge the paper filters. Here max(c_fwd, c_bwd) >= min_messages.
    """
    adj = {a: set() for a in agents}
    pairs = {tuple(sorted(p)) for p in message_counts}
    for a, b in pairs:
        if a == b or a not in adj or b not in adj:
            continue
        if max(message_counts.get((a, b), 0),
               message_counts.get((b, a), 0)) >= min_messages:
            adj[a].add(b)
            adj[b].add(a)
    return adj


# ------------------------------------------------------------------ 4 Memo
class MemoSkeletalRecompute:
    """Paper 4 Memo: token/layer-wise skeletal activation storage.

    Store every alpha-th layer activation (skeletal set); intermediates
    recomputed exactly in the backward-equivalent pass instead of
    stored. alpha chosen from a byte budget: smallest alpha whose
    skeletal bytes fit (more recompute only when memory forces it).
    0 model params; state = skeletal tensors only.
    Stored count for L layers: floor(L/alpha)+1 vs L+1 full.
    """

    def __init__(self, alpha: int = 1):
        if alpha < 1:
            raise ValueError("alpha >= 1")
        self.alpha = alpha
        self.stored = {}

    @staticmethod
    def stored_count(n_layers: int, alpha: int) -> int:
        return n_layers // alpha + 1

    @classmethod
    def alpha_for_budget(cls, n_layers, act_bytes, budget_bytes):
        """Smallest alpha with skeletal bytes <= budget; refuse if even
        alpha=L (input+output only) does not fit."""
        for alpha in range(1, n_layers + 1):
            if cls.stored_count(n_layers, alpha) * act_bytes <= budget_bytes:
                return alpha
        raise ValueError("budget below skeletal minimum (2 activations)")

    def forward(self, layers, x):
        self.stored = {0: x}
        for i, f in enumerate(layers):
            x = f(x)
            if (i + 1) % self.alpha == 0:
                self.stored[i + 1] = x
        return x

    def recompute_to(self, layers, target: int):
        """Exact activation after `target` layers, recomputing from the
        nearest stored skeletal activation at or before target."""
        start = max(k for k in self.stored if k <= target)
        x = self.stored[start]
        for i in range(start, target):
            x = layers[i](x)
        return x

    def param_arithmetic(self):
        return {"model_params": 0, "total": 0}


# ------------------------------------------------- 7 GPU+CPU evolutionary
class EvoWorkloadAllocator:
    """Paper 7: heterogeneous GPU+CPU evolutionary workload split.

    Measured ms/member per device (never invented); exhaustive split
    search minimizing max(n_cpu*cpu_ms, n_gpu*gpu_ms)+overhead, so the
    chosen split is never worse than best single device under the
    measured model. execute() reassembles fitness in population order.
    0 model params.
    """

    def __init__(self, gpu_ms=None, cpu_ms=None, split_overhead_ms=0.0):
        for name, v in (("gpu", gpu_ms), ("cpu", cpu_ms)):
            if v is not None and not (math.isfinite(v) and v > 0):
                raise ValueError(f"{name} ms/member must be measured > 0")
        self.gpu_ms, self.cpu_ms = gpu_ms, cpu_ms
        self.overhead = float(split_overhead_ms)

    def allocate(self, n: int):
        if n < 1:
            raise ValueError("population >= 1")
        if self.gpu_ms is None and self.cpu_ms is None:
            raise ValueError("no measured ms/member: profile first")
        if self.cpu_ms is None:
            return {"n_gpu": n, "n_cpu": 0, "predicted_ms": n * self.gpu_ms,
                    "best_single_ms": n * self.gpu_ms}
        if self.gpu_ms is None:
            return {"n_gpu": 0, "n_cpu": n, "predicted_ms": n * self.cpu_ms,
                    "best_single_ms": n * self.cpu_ms}
        best_single = min(n * self.gpu_ms, n * self.cpu_ms)
        best = min(
            ((max(k * self.cpu_ms, (n - k) * self.gpu_ms)
              + (self.overhead if 0 < k < n else 0.0), k)
             for k in range(n + 1)))
        ms, n_cpu = best
        return {"n_gpu": n - n_cpu, "n_cpu": n_cpu, "predicted_ms": ms,
                "best_single_ms": best_single}

    def execute(self, population, gpu_fn, cpu_fn):
        a = self.allocate(len(population))
        out = [None] * len(population)
        for device, fn, lo, hi in (
                ("gpu", gpu_fn, 0, a["n_gpu"]),
                ("cpu", cpu_fn, a["n_gpu"], len(population))):
            if hi > lo:
                res = fn(list(population[lo:hi]))
                if len(res) != hi - lo:
                    raise ValueError(f"{device} chunk size mismatch")
                out[lo:hi] = res
        return out

    def param_arithmetic(self):
        return {"model_params": 0, "total": 0}


# ------------------------------------------------------- 9 Mind Memory Gap
class MemoryGapScheduler:
    """Paper 9: large-batch inference memory wall.

    KV cache bytes/token = 2(K,V)*layers*kv_heads*head_dim*bytes.
    Max batch = floor((mem - weights) / (kv_per_token*seq)); batch
    choice = max measured throughput subject to SLO and memory cap.
    Unmeasured batches are never chosen (no invented latencies).
    0 model params.
    """

    def __init__(self, layers, kv_heads, head_dim, bytes_per=2,
                 mem_bytes=None, weight_bytes=0, slo_ms=None):
        self.kv_per_token = 2 * layers * kv_heads * head_dim * bytes_per
        self.mem_bytes, self.weight_bytes = mem_bytes, weight_bytes
        self.slo_ms = slo_ms
        self.measured = {}

    def max_batch(self, seq_len: int) -> int:
        if self.mem_bytes is None:
            raise ValueError("mem_bytes required for max_batch")
        avail = self.mem_bytes - self.weight_bytes
        if avail <= 0:
            return 0
        return avail // (self.kv_per_token * seq_len)

    def record(self, batch: int, latency_ms: float):
        if not (math.isfinite(latency_ms) and latency_ms > 0):
            raise ValueError("measured latency > 0")
        self.measured[int(batch)] = float(latency_ms)

    def choose(self, seq_len: int) -> int:
        cap = self.max_batch(seq_len) if self.mem_bytes else None
        ok = {b: l for b, l in self.measured.items()
              if (cap is None or b <= cap)
              and (self.slo_ms is None or l <= self.slo_ms)}
        if not ok:
            raise ValueError("no measured batch fits memory+SLO")
        return max(ok, key=lambda b: b / ok[b])  # max throughput

    def param_arithmetic(self):
        return {"model_params": 0, "total": 0,
                "kv_bytes_per_token": self.kv_per_token}


# ------------------------------------------------------------------ 11 APEX
class ApexPlacement:
    """Paper 11 APEX: profiling-informed CPU-GPU placement.

    Per-layer measured t_cpu/t_gpu; switching device between adjacent
    layers pays transfer_ms. Exact DP minimizing total time (not the
    greedy per-layer rule, which transfer costs can make suboptimal).
    0 model params; unmeasured layers refuse.
    """

    def __init__(self, transfer_ms: float):
        if transfer_ms < 0:
            raise ValueError("transfer_ms >= 0")
        self.transfer_ms = float(transfer_ms)

    def place(self, t_cpu, t_gpu):
        if len(t_cpu) != len(t_gpu) or not t_cpu:
            raise ValueError("per-layer measured times required")
        if any(v is None or v <= 0 for v in list(t_cpu) + list(t_gpu)):
            raise ValueError("all layer times must be measured > 0")
        # dp[device] = (cost, path); device 0=cpu 1=gpu
        dp = [(t_cpu[0], ["cpu"]), (t_gpu[0], ["gpu"])]
        for i in range(1, len(t_cpu)):
            times = (t_cpu[i], t_gpu[i])
            dp = [min((dp[p][0] + times[d]
                       + (self.transfer_ms if p != d else 0.0),
                       dp[p][1] + ["cpu" if d == 0 else "gpu"])
                      for p in (0, 1)) for d in (0, 1)]
        cost, path = min(dp)
        return {"placement": path, "total_ms": cost,
                "all_cpu_ms": sum(t_cpu), "all_gpu_ms": sum(t_gpu)}

    def param_arithmetic(self):
        return {"model_params": 0, "total": 0}


# ------------------------------------------------------ 40 CompoundingKernel
class CompoundingKernel:
    """Paper 40: exact ternary kernel + compounding lineage registry.

    Kernel = int32-accumulated GEMM on strict ternary weights
    {-1,0,1}, bit-exact vs float reference. Compounding: a child
    kernel composes parent kernels; lineage hash chains parent hashes
    + own name, so tampering/reordering changes the hash. verify()
    re-runs cases bit-exact; a wrong kernel fails. No speedup claimed
    (hardware gate). 0 model params.
    """

    def __init__(self):
        self.entries = {}

    @staticmethod
    def ternary_gemm(x_int8, w_ternary):
        if not set(torch.unique(w_ternary).tolist()) <= {-1, 0, 1}:
            raise ValueError("strict ternary weights only")
        return x_int8.to(torch.int32) @ w_ternary.to(torch.int32).t()

    def register(self, name, fn, parents=()):
        parent_hashes = [self.entries[p]["hash"] for p in parents]
        h = hashlib.sha256(
            (name + "|" + "|".join(parent_hashes)).encode()).hexdigest()[:16]
        self.entries[name] = {"fn": fn, "hash": h, "parents": list(parents)}
        return h

    def compound(self, name, parent_names):
        """Child kernel applying parents in sequence (each parent maps
        (x,w)->y; composition feeds y as next x with same w)."""
        fns = [self.entries[p]["fn"] for p in parent_names]

        def composed(x, w):
            for fn in fns:
                x = fn(x, w)
            return x
        return self.register(name, composed, parents=parent_names)

    def verify(self, name, cases, reference=None):
        fn = self.entries[name]["fn"]
        ref = reference or self.ternary_gemm
        return all(torch.equal(fn(x, w), ref(x, w)) for x, w in cases)

    def param_arithmetic(self):
        return {"model_params": 0, "total": 0}


# -------------------------------------------------------- 44 PocketRL ActGRA
class ActGRAOptimizer:
    """Paper 44 PocketRL ActGRA: activation-QR gradient routing.

    Gradient projected onto activation row-space basis Q (rank<=128):
    G_proj = G^T X Q Q^T. Projected gradient accumulates in a float
    residual (training-side only); ternary cells flip when residual
    crosses threshold. Shipped weight is strict ternary int8 x scale,
    never the float residual. Retention = ||proj||/||full|| reported,
    not assumed. 0 added model params (state: residual same shape as
    the weight it optimizes, training-side).
    """

    def __init__(self, weight, rank=128, threshold=0.5, lr=1.0):
        if rank > 128:
            raise ValueError("ActGRA rank cap is 128")
        self.rank, self.threshold, self.lr = rank, threshold, lr
        w = weight.detach().float()
        self.scale = float(w.abs().mean().clamp_min(1e-12))
        self.ternary = torch.clamp(
            torch.round(w / self.scale), -1, 1).to(torch.int8)
        self.residual = torch.zeros_like(w)

    def shipped_weight(self):
        return self.ternary.float() * self.scale

    def projected_gradient(self, activations, grad_output):
        Q, _ = torch.linalg.qr(activations.T.float(), mode="reduced")
        Q = Q[:, :self.rank]
        full = grad_output.T.float() @ activations.float()
        proj = (full @ Q) @ Q.T
        retention = float(proj.norm() / full.norm().clamp_min(1e-12))
        return proj, full, retention

    def step(self, activations, grad_output):
        proj, _, retention = self.projected_gradient(
            activations, grad_output)
        self.residual -= self.lr * proj
        step = torch.zeros_like(self.ternary)
        up = (self.residual > self.threshold) & (self.ternary < 1)
        dn = (self.residual < -self.threshold) & (self.ternary > -1)
        step[up], step[dn] = 1, -1
        self.ternary = (self.ternary + step).to(torch.int8)
        self.residual = self.residual - step.float() * self.threshold
        return {"flips": int(step.abs().sum()), "retention": retention}

    def param_arithmetic(self):
        return {"model_params": 0, "total": 0,
                "residual_state_elems": int(self.residual.numel()),
                "shipped_ternary_elems": int(self.ternary.numel())}


# ------------------------------------------- 102 CPU-GPU collaborative MoE
class CollaborativeMoEInference:
    """Paper 102: CPU-GPU collaborative MoE inference, dense-pull form.

    All 34 experts compute every token (no skipping): GPU-resident
    experts (LRU cache, capacity C) compute on GPU path, misses
    compute on CPU path with identical math (parity), then pull-
    weighted combine. Residency changes where math runs, never which
    experts run. 0 model params (expert weights owned by caller).
    """

    def __init__(self, capacity: int, n_experts: int = NUM_EXPERTS):
        if capacity < 0:
            raise ValueError("capacity >= 0")
        self.capacity, self.n = capacity, n_experts
        self.cache = OrderedDict()
        self.hits = self.misses = 0

    def _expert(self, eid, loader):
        if eid in self.cache:
            self.hits += 1
            self.cache.move_to_end(eid)
            return self.cache[eid], "gpu"
        self.misses += 1
        w = loader(eid)
        if self.capacity > 0:
            self.cache[eid] = w
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        return w, "cpu"  # miss computes CPU-side this call

    def residency_step(self, expert_ids, loader):
        """Integration2 call-site: touch experts in the given order
        through the LRU residency cache (loader(eid) -> resident
        object, e.g. the expert module itself). Returns device list
        per expert id ('gpu' resident hit / 'cpu' miss-streamed).
        Compute is the caller's, unchanged for every expert (dense
        pull, parity by construction); this owns residency only."""
        return [self._expert(int(eid), loader)[1] for eid in expert_ids]

    def forward(self, x, pull, loader):
        """x [...,d], pull [...,34] dense; loader(eid)->weight [d_out,d].
        Returns (combined, devices list per expert)."""
        _pull34(pull)
        outs, devices = [], []
        for eid in range(self.n):
            w, dev = self._expert(eid, loader)
            devices.append(dev)
            outs.append(F.linear(x.float(), w.float()))
        stacked = torch.stack(outs, dim=-2)          # [...,34,d_out]
        combined = (pull.float().unsqueeze(-1) * stacked).sum(-2)
        return combined, devices

    def param_arithmetic(self):
        return {"model_params": 0, "total": 0, "capacity": self.capacity}


# ------------------------------------------------- 111 Predatory Stacking ALA
class PredatoryStackingALA(nn.Module):
    """JD-own 111: Adaptive Link Alignment danger loss.

    Phi_ij = mean_t pull_i*pull_j (co-activation danger from real pull
    logs). Loss L = gate * pbar^T Phi pbar, gate zero-init = identity
    (no penalty until trained/enabled); gradient pushes mean pull
    away from high-Phi pairs. ALA rewiring: greedy-swap permutation
    minimizing absorbed danger E(pi)=sum_edges Phi(pi(u),pi(v)) --
    exact objective, monotone improvement, identity if no swap helps.
    Params: gate 1 FP. Phi is a detached buffer [34,34]=1156 elems.
    """

    def __init__(self, phi=None):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(1))
        self.register_buffer(
            "phi", torch.zeros(NUM_EXPERTS, NUM_EXPERTS)
            if phi is None else phi.float().detach())

    @staticmethod
    def coactivation_phi(pull):
        _pull34(pull)
        p = pull.float().reshape(-1, NUM_EXPERTS)
        return (p.T @ p) / p.shape[0]

    def forward(self, pull):
        _pull34(pull)
        pbar = pull.float().reshape(-1, NUM_EXPERTS).mean(0)
        return self.gate[0].float() * (pbar @ self.phi.float().to(pbar.device) @ pbar)

    @staticmethod
    def absorbed_danger(phi, edges, perm):
        return float(sum(phi[perm[u], perm[v]] for u, v in edges))

    @classmethod
    def ala_rewire(cls, phi, edges, max_passes=50):
        n = phi.shape[0]
        perm = list(range(n))
        cur = cls.absorbed_danger(phi, edges, perm)
        for _ in range(max_passes):
            improved = False
            for i in range(n):
                for j in range(i + 1, n):
                    perm[i], perm[j] = perm[j], perm[i]
                    e = cls.absorbed_danger(phi, edges, perm)
                    if e < cur - 1e-12:
                        cur, improved = e, True
                    else:
                        perm[i], perm[j] = perm[j], perm[i]
            if not improved:
                break
        return perm, cur

    def param_arithmetic(self):
        return {"gate_fp": 1, "phi_buffer_elems": NUM_EXPERTS ** 2,
                "total": 1}


# ----------------------------------------------------- 120 Next Gen Agentic
class NextGenAgenticMoE(nn.Module):
    """JD-own 120: prism-routed dense-pull agentic MoE router.

    9-vector prism: h -> ternary d->9 -> ternary 9->34 logits;
    pull = softmax(logits/tau) over ALL 34 (dense). Isolation blend:
    alpha(layer)=layer/(L-1) mixes pull toward uniform early layers
    (isolation) to full pull late -- exact endpoints alpha(0)=0
    uniform, alpha(L-1)=1 raw pull. Consensus value = pull-weighted
    expert evals. Params: d*9 + 9*34 ternary latent.
    d=1024: 9216+306=9522.
    """

    def __init__(self, d: int = 1024, tau: float = 1.0):
        super().__init__()
        self.d, self.tau = d, tau
        self.prism = TernaryLinear(d, 9)
        self.router = TernaryLinear(9, NUM_EXPERTS)

    @staticmethod
    def isolation_alpha(layer: int, n_layers: int) -> float:
        if n_layers < 2:
            return 1.0
        return layer / (n_layers - 1)

    def forward(self, h, layer=0, n_layers=1):
        logits = self.router(torch.tanh(self.prism(h.float())))
        pull = F.softmax(logits / self.tau, dim=-1)
        a = self.isolation_alpha(layer, n_layers)
        uniform = torch.full_like(pull, 1.0 / NUM_EXPERTS)
        return (1 - a) * uniform + a * pull

    @staticmethod
    def consensus_value(pull, expert_evals):
        _pull34(pull)
        return (pull.float() * expert_evals.float()).sum(-1)

    def param_arithmetic(self):
        parts = {"prism": self.d * 9, "router": 9 * NUM_EXPERTS}
        parts["total"] = sum(parts.values())
        return parts


# ------------------------------------------------------ 132 Deepdive Audit
class DeepdiveAuditMoE(nn.Module):
    """JD-own 132: audit-gated dense pull (visual-read thresholds).

    Per-expert flaw prior (zero-init = exact identity on logits) and
    vigil isolation: experts whose flaw score exceeds threshold have
    pull scaled by floor_factor then renormalized -- pull stays > 0
    for all 34 (isolation is damping, never dropping). Params: 34 FP
    flaw priors (declared router-class exception).
    """

    def __init__(self, threshold: float = 0.7, floor_factor: float = 0.1):
        super().__init__()
        self.threshold, self.floor_factor = threshold, floor_factor
        self.flaw_prior = nn.Parameter(torch.zeros(NUM_EXPERTS))

    def forward(self, logits, flaw_scores=None):
        _pull34(logits)
        pull = F.softmax(logits.float() - self.flaw_prior.float(), dim=-1)
        if flaw_scores is not None:
            _pull34(flaw_scores)
            damp = torch.where(
                flaw_scores.float() > self.threshold,
                torch.full_like(pull, self.floor_factor),
                torch.ones_like(pull))
            pull = pull * damp
            pull = pull / pull.sum(-1, keepdim=True)
        return pull

    def param_arithmetic(self):
        return {"flaw_prior_fp": NUM_EXPERTS, "total": NUM_EXPERTS}


# ------------------------------------------------- 142 Swarm Arbitration HMoE
class SwarmArbitrationHMoE(nn.Module):
    """JD-own 142: humility-weighted swarm arbitration.

    Confidence per agent Conf = sigmoid(-alpha * KL(p_agent || q_consensus)),
    alpha=softplus(raw_alpha), raw zero-init => alpha=ln2. Arbitration
    weights w prop. pull * Conf (all agents keep w>0), consensus =
    sum w_i vote_i. Identical distributions => KL=0 => Conf=0.5 for
    all => weights reduce to pull exactly (identity contrast).
    Params: raw_alpha 1 FP.
    """

    def __init__(self):
        super().__init__()
        self.raw_alpha = nn.Parameter(torch.zeros(1))

    @property
    def alpha(self):
        return F.softplus(self.raw_alpha[0])

    @staticmethod
    def kl(p, q):
        return (p * (p.clamp_min(1e-12).log()
                     - q.clamp_min(1e-12).log())).sum(-1)

    def forward(self, votes, pull, agent_dists, consensus_dist):
        """votes [N,D], pull [N], agent_dists [N,K], consensus [K]."""
        conf = torch.sigmoid(-self.alpha * self.kl(
            agent_dists.float(), consensus_dist.float()))
        w = pull.float() * conf
        w = w / w.sum().clamp_min(1e-12)
        return (w.unsqueeze(-1) * votes.float()).sum(0), w, conf

    def param_arithmetic(self):
        return {"raw_alpha_fp": 1, "total": 1}


# ------------------------------------------------- 145 Sovereign Cognition
class SovereignCognitionMoE(nn.Module):
    """JD-own 145: hierarchical H-NMoE dense pull beyond context
    bottleneck: cluster router (4 clusters) then member router (34),
    combined pull_e = cluster_pull[cluster(e)] * within-cluster
    softmax(member logits). Every expert pull > 0 (dense); sums to 1
    exactly. Affinity/capacity: logits_e += log_affinity_e - capacity_e,
    zero-init = identity. Params: d*4 + d*34 ternary + 68 FP.
    d=1024: 4096+34816+68=38980.
    """

    def __init__(self, d: int = 1024, n_clusters: int = 4):
        super().__init__()
        self.d, self.n_clusters = d, n_clusters
        self.cluster_router = TernaryLinear(d, n_clusters)
        self.member_router = TernaryLinear(d, NUM_EXPERTS)
        self.log_affinity = nn.Parameter(torch.zeros(NUM_EXPERTS))
        self.capacity = nn.Parameter(torch.zeros(NUM_EXPERTS))
        # fixed round-robin cluster assignment, buffer not param
        self.register_buffer(
            "cluster_of", torch.arange(NUM_EXPERTS) % n_clusters)

    def forward(self, h):
        cluster_pull = F.softmax(self.cluster_router(h.float()), dim=-1)
        member_logits = (self.member_router(h.float())
                         + self.log_affinity - self.capacity)
        # within-cluster softmax via masked logits
        pull = torch.zeros_like(member_logits)
        for c in range(self.n_clusters):
            mask = self.cluster_of == c
            pull[..., mask] = (cluster_pull[..., c:c + 1]
                               * F.softmax(member_logits[..., mask], dim=-1))
        return pull

    def param_arithmetic(self):
        parts = {"cluster_router": self.d * self.n_clusters,
                 "member_router": self.d * NUM_EXPERTS,
                 "affinity_capacity_fp": 2 * NUM_EXPERTS}
        parts["total"] = sum(parts.values())
        return parts
