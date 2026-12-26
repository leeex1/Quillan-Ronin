#!/usr/bin/env python3
"""Coverage lane 1: direct implementations for ALL-PAPERS-INTEGRATION-MAP
rows 2, 17, 18, 21, 23, 25, 26, 32, 36, 39, 41, 42.

Build-tree only; nothing here is wired into oni.py or the runner, and no
sidecar pack is blended in.  Each class/function below is the mechanism the
map's "Integration work" column names, in its declared home:

  [2]  harness   hypothesis ledger {claim, kill-condition}; no learned head
  [17] loss      OPD reverse KL D_KL(student||teacher), cascaded teachers,
                 compatibility gate, trajectory-quality filter
  [18] harness   offline steering extraction/ablation/steer tools only;
                 NOT an nn.Module, no persona-probe loss in any model graph
  [21] harness   real (hashing) embedder + versioned index, capped rerank
  [23] harness   coordination metrics from real message/file events
  [25] harness   pure planning calculator outside the model graph;
                 coefficients are caller-supplied, never invented here
  [26] recurrence raw-trace store + selective re-read refinement
  [32] MoE       PoEM low-rank council policy heads, log-pi composition,
                 ridge-fit alpha, coverage gate with abstention
  [36] loss      Procrustes rotation (identity-init Q=I, Cayley-orthogonal)
                 + auxiliary JEPA loss capped at 0.05 of CE weight
  [39] harness   ternary weight code + <=200-word spec, hidden-set eval,
                 rebuild-from-spec audit
  [41] harness   WSP-compile procedural council logic, decompilable spec,
                 WARDEN poison/shuffle audit
  [42] harness   sparse fact rows in RAM, Prism-key read, zero-init gate
                 beside the ternary LM, BM25 baseline

Bindings: dense-pull all-34 wherever council experts appear (softmax pull
> 0 for every expert; no top-k, no token skipping); strict ternary wherever
weights are written ({-1, 0, +1} enforced); model-facing pieces are
flag-gated and identity-at-init (32, 36, 39-insert, 42), so enabling the
module changes no logits until its gate/parameters move.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

N_COUNCIL = 34

__all__ = [
    "HypothesisLedger", "Hypothesis",                      # 2
    "reverse_kl", "TeacherSpec", "CascadedOPD",            # 17
    "SteeringHarness",                                     # 18
    "HashingEmbedder", "VersionedIndex", "HybridRetriever",  # 21
    "CoordEvent", "coordination_metrics", "summarize_runs",  # 23
    "abra_tpp_map", "abra_optimal_split",                  # 25
    "RawTraceStore", "DynamicRecurrentCompressor",         # 26
    "PoEMHeads", "ridge_fit_alpha", "coverage_gate",       # 32
    "procrustes_Q", "OrthogonalRotation", "jepa_aux_loss", "retrieval_r1",  # 36
    "TernaryProgram", "TernaryInsert",                     # 39
    "CouncilRule", "WSPCompiler", "warden_audit",          # 41
    "SparseFactTable", "bm25_rank", "FactGate",            # 42
]


# --------------------------------------------------------------------- [2]
@dataclass
class Hypothesis:
    claim: str
    kill_condition: str
    provenance: str = ""
    status: str = "open"          # open | killed | survived
    evidence: list = field(default_factory=list)


class HypothesisLedger:
    """[2] LLMs Can't Jump: abduction lives in the harness as a ledger of
    {claim, kill-condition} pairs.  A proposal without a falsifiable kill
    condition is rejected outright -- that rejection is the mechanism."""

    def __init__(self):
        self._items: list[Hypothesis] = []
        self.rejected = 0

    def propose(self, claim: str, kill_condition: str,
                provenance: str = "") -> Hypothesis:
        claim = (claim or "").strip()
        kill = (kill_condition or "").strip()
        if not claim or not kill or kill.lower() == claim.lower():
            self.rejected += 1
            raise ValueError(
                "proposal rejected: every claim needs a distinct, "
                "non-empty kill condition")
        h = Hypothesis(claim, kill, provenance)
        self._items.append(h)
        return h

    def record_test(self, index: int, *, kill_condition_met: bool,
                    evidence: str) -> Hypothesis:
        h = self._items[index]
        if h.status != "open":
            raise ValueError(f"hypothesis {index} already {h.status}")
        h.status = "killed" if kill_condition_met else "survived"
        h.evidence.append(evidence)
        return h

    def audit(self) -> dict:
        counts = {"open": 0, "killed": 0, "survived": 0}
        for h in self._items:
            counts[h.status] += 1
        return {**counts, "rejected": self.rejected, "total": len(self._items)}


# -------------------------------------------------------------------- [17]
def reverse_kl(student_logits: torch.Tensor,
               teacher_logits: torch.Tensor) -> torch.Tensor:
    """[17] OPD direction, fixed: D_KL(student || teacher), per token.

    = sum_a p_s(a) * (log p_s(a) - log p_t(a)).  Teacher is detached:
    gradient flows to the student only.  (The sidecar had this reversed.)
    """
    log_ps = F.log_softmax(student_logits, dim=-1)
    log_pt = F.log_softmax(teacher_logits.detach(), dim=-1)
    return (log_ps.exp() * (log_ps - log_pt)).sum(dim=-1)


@dataclass(frozen=True)
class TeacherSpec:
    name: str
    vocab_size: int
    state_format: str            # e.g. "chatml-v1"; must match the student


class CascadedOPD(nn.Module):
    """[17] Cascaded teachers behind a compatibility gate, with a
    trajectory-quality filter.  An incompatible teacher (vocab or state
    format mismatch) is blocked at registration, never silently distilled.
    Cascade order = registration order; stage weights must sum to 1."""

    def __init__(self, student_vocab: int, student_state_format: str,
                 quality_threshold: float = 0.0):
        super().__init__()
        self.student_vocab = student_vocab
        self.student_state_format = student_state_format
        self.quality_threshold = quality_threshold
        self.teachers: list[TeacherSpec] = []
        self.weights: list[float] = []

    def add_teacher(self, spec: TeacherSpec, weight: float) -> None:
        if spec.vocab_size != self.student_vocab:
            raise ValueError(
                f"teacher {spec.name} blocked: vocab {spec.vocab_size} "
                f"!= student {self.student_vocab}")
        if spec.state_format != self.student_state_format:
            raise ValueError(
                f"teacher {spec.name} blocked: state format "
                f"{spec.state_format!r} != student "
                f"{self.student_state_format!r}")
        if weight <= 0:
            raise ValueError("cascade weight must be > 0")
        self.teachers.append(spec)
        self.weights.append(float(weight))

    def forward(self, student_logits: torch.Tensor,
                teacher_logits: list[torch.Tensor],
                trajectory_quality: torch.Tensor) -> torch.Tensor:
        """student_logits [B,T,V]; teacher_logits one [B,T,V] per cascade
        stage; trajectory_quality [B] in [0,1].  Only trajectories at or
        above the quality threshold contribute; if none pass, returns a
        zero loss that still carries student gradient graph (exactly 0)."""
        if len(teacher_logits) != len(self.teachers):
            raise ValueError("need one teacher logit tensor per cascade stage")
        w = torch.tensor(self.weights, dtype=student_logits.dtype,
                         device=student_logits.device)
        w = w / w.sum()
        per_traj = torch.zeros(student_logits.shape[0],
                               dtype=student_logits.dtype,
                               device=student_logits.device)
        for wi, tl in zip(w, teacher_logits):
            per_traj = per_traj + wi * reverse_kl(student_logits, tl).mean(dim=1)
        keep = trajectory_quality >= self.quality_threshold
        if not bool(keep.any()):
            return student_logits.sum() * 0.0
        return per_traj[keep].mean()


# -------------------------------------------------------------------- [18]
class SteeringHarness:
    """[18] Consciousness-assertion steering as OFFLINE harness tools only:
    extract a direction from contrast activations, sweep alpha, ablate the
    direction.  Deliberately not an nn.Module and holds no parameters, so
    nothing here can enter the shipped model graph or a training loss.
    There is no refusal-ablation path: ablation here means removing the
    extracted assertion direction from an activation for measurement."""

    @staticmethod
    def extract_direction(positive: torch.Tensor,
                          negative: torch.Tensor) -> torch.Tensor:
        d = positive.mean(dim=0) - negative.mean(dim=0)
        return d / d.norm().clamp_min(1e-12)

    @staticmethod
    def steer(h: torch.Tensor, direction: torch.Tensor,
              alpha: float) -> torch.Tensor:
        return h + alpha * direction

    @staticmethod
    def ablate(h: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        d = direction / direction.norm().clamp_min(1e-12)
        return h - (h @ d).unsqueeze(-1) * d

    @staticmethod
    def probe_score(h: torch.Tensor, probe_weight: torch.Tensor) -> torch.Tensor:
        return h @ probe_weight

    def alpha_sweep(self, h: torch.Tensor, direction: torch.Tensor,
                    probe_weight: torch.Tensor,
                    alphas: list[float]) -> list[float]:
        return [float(self.probe_score(self.steer(h, direction, a),
                                        probe_weight).mean())
                for a in alphas]


# -------------------------------------------------------------------- [21]
_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class HashingEmbedder:
    """[21] A real small embedder: hashed bag-of-tokens (unigrams+bigrams)
    into a fixed dim, L2-normalized.  Deterministic, no invented rates;
    it actually embeds text and retrieval quality is measurable."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, text: str) -> torch.Tensor:
        v = torch.zeros(self.dim)
        toks = _tokens(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) % 2 == 0 else -1.0
        return v / v.norm().clamp_min(1e-12)


class VersionedIndex:
    """[21] Versioned index: every rebuild bumps the version; querying a
    stale version is an error, not a silent wrong answer."""

    def __init__(self, embedder: HashingEmbedder):
        self.embedder = embedder
        self.version = 0
        self.docs: list[str] = []
        self.matrix: torch.Tensor | None = None

    def build(self, docs: list[str]) -> int:
        self.docs = list(docs)
        self.matrix = torch.stack([self.embedder.embed(d) for d in docs])
        self.version += 1
        return self.version

    def search(self, query: str, k: int, version: int) -> list[tuple[int, float]]:
        if self.matrix is None or version != self.version:
            raise ValueError(
                f"stale index version {version}, current {self.version}")
        sims = self.matrix @ self.embedder.embed(query)
        top = torch.topk(sims, min(k, len(self.docs)))
        return [(int(i), float(s)) for i, s in zip(top.indices, top.values)]


class HybridRetriever:
    """[21] Embedder shortlist + Quillan rerank capped by task class.
    The reranker is a caller callable (query, doc) -> score; its token
    cost is len(doc tokens) per reranked doc and the per-class cap is
    enforced before spending.  Every query appends a complete route log."""

    DEFAULT_CAPS = {"lookup": 200, "research": 2000, "chat": 500}

    def __init__(self, index: VersionedIndex, reranker,
                 caps: dict | None = None):
        self.index = index
        self.reranker = reranker
        self.caps = dict(caps or self.DEFAULT_CAPS)
        self.route_log: list[dict] = []

    def retrieve(self, query: str, k: int, task_class: str,
                 shortlist: int = 20) -> list[tuple[int, float]]:
        if task_class not in self.caps:
            raise ValueError(f"unknown task class {task_class!r}")
        cap = self.caps[task_class]
        cands = self.index.search(query, shortlist, self.index.version)
        spent, reranked = 0, []
        for idx, sim in cands:
            cost = len(_tokens(self.index.docs[idx]))
            if spent + cost > cap:
                continue
            spent += cost
            reranked.append((idx, float(self.reranker(query,
                                                       self.index.docs[idx]))))
        reranked.sort(key=lambda t: -t[1])
        self.route_log.append({
            "query": query, "task_class": task_class, "cap": cap,
            "tokens_spent": spent, "shortlist": len(cands),
            "reranked": len(reranked), "index_version": self.index.version})
        return reranked[:k]


# -------------------------------------------------------------------- [23]
@dataclass(frozen=True)
class CoordEvent:
    sender: str
    receiver: str
    kind: str                    # "message" | "file"
    tokens: int
    timestamp: float = 0.0


def coordination_metrics(events: list[CoordEvent]) -> dict:
    """[23] When Agents Coordinate: metrics from real Council message/file
    events with token costs.  Pull-weight is NOT a coordination metric and
    is not an input anywhere here."""
    nodes = sorted({e.sender for e in events} | {e.receiver for e in events})
    edges: dict[tuple[str, str], dict] = {}
    split = {k: {"count": 0, "tokens": 0} for k in ("message", "file")}
    for e in events:
        if e.kind not in split:
            raise ValueError(f"unknown event kind {e.kind!r}")
        split[e.kind]["count"] += 1
        split[e.kind]["tokens"] += e.tokens
        d = edges.setdefault((e.sender, e.receiver),
                             {"count": 0, "tokens": 0})
        d["count"] += 1
        d["tokens"] += e.tokens
    n = len(nodes)
    possible = n * (n - 1)
    reciprocal = sum(1 for (a, b) in edges if (b, a) in edges)
    return {
        "nodes": nodes, "n_nodes": n, "n_events": len(events),
        "n_edges": len(edges),
        "density": (len(edges) / possible) if possible else 0.0,
        "reciprocity": (reciprocal / len(edges)) if edges else 0.0,
        "total_tokens": sum(e.tokens for e in events),
        "split": split,
        "edges": {f"{a}->{b}": v for (a, b), v in sorted(edges.items())},
        "span_seconds": (max(e.timestamp for e in events)
                         - min(e.timestamp for e in events)) if events else 0.0,
    }


def summarize_runs(runs: list[list[CoordEvent]]) -> dict:
    """Per-task summary over repeated runs: mean AND variance shown for
    every headline metric (map activation test: >=10 runs/task)."""
    if not runs:
        raise ValueError("no runs")
    per = [coordination_metrics(r) for r in runs]
    out = {"n_runs": len(runs)}
    for key in ("density", "reciprocity", "total_tokens", "n_edges"):
        vals = torch.tensor([float(m[key]) for m in per], dtype=torch.float64)
        out[key] = {"mean": float(vals.mean()),
                    "variance": float(vals.var(unbiased=False))}
    out["message_tokens_mean"] = float(torch.tensor(
        [m["split"]["message"]["tokens"] for m in per],
        dtype=torch.float64).mean())
    out["file_tokens_mean"] = float(torch.tensor(
        [m["split"]["file"]["tokens"] for m in per],
        dtype=torch.float64).mean())
    return out


# -------------------------------------------------------------------- [25]
def abra_optimal_split(compute: float, *, a: float, b: float, alpha: float,
                       beta: float, c: float = 6.0) -> dict:
    """[25] ABRA diffusion-scaling planning calculator, OUTSIDE the model
    graph (pure floats, no nn.Module, no parameters).

    Loss model L(N, D) = a * N^-alpha + b * D^-beta under the compute
    constraint C = c * N * D (c=6 transformer FLOPs/token/param; pass the
    diffusion step-cost factor for ABRA runs).  The optimum is exact
    algebra: at the constrained minimum alpha*a*N^-alpha = beta*b*D^-beta,
    giving the tokens-per-parameter (TPP) map below.  ALL coefficients are
    caller-supplied from the paper/fit -- this module invents none; which
    published coefficient set to pin is a JD decision (see report)."""
    if min(compute, a, b, alpha, beta, c) <= 0:
        raise ValueError("all calculator inputs must be > 0")
    # D = C/(cN); optimum alpha*a*N^-alpha = beta*b*D^-beta
    #   =>  N^(alpha+beta) = alpha*a*C^beta / (beta*b*c^beta)
    n_opt = (alpha * a * (compute ** beta)
             / (beta * b * (c ** beta))) ** (1.0 / (alpha + beta))
    d_opt = compute / (c * n_opt)
    return {"compute": compute, "n_params": n_opt, "n_tokens": d_opt,
            "tpp": d_opt / n_opt,
            "loss": a * n_opt ** -alpha + b * d_opt ** -beta}


def abra_tpp_map(compute_budgets: list[float], **coeffs) -> list[dict]:
    """The TPP map: optimal split for each compute budget, exactly."""
    return [abra_optimal_split(c, **coeffs) for c in compute_budgets]


# -------------------------------------------------------------------- [26]
class RawTraceStore:
    """[26] Raw-trace store: chunks kept verbatim in RAM so the recurrent
    state can selectively re-read the raw trace instead of only its own
    lossy compression."""

    def __init__(self):
        self.chunks: list[torch.Tensor] = []

    def append(self, chunk: torch.Tensor) -> int:
        self.chunks.append(chunk.detach().clone())
        return len(self.chunks) - 1

    def read(self, indices: list[int]) -> torch.Tensor:
        return torch.stack([self.chunks[i] for i in indices])

    def __len__(self):
        return len(self.chunks)


class DynamicRecurrentCompressor(nn.Module):
    """[26] Dynamic compression, harness slice: fixed-size state refined by
    selective re-reads of the raw trace.  Each pass re-reads only chunks
    whose residual against the current state exceeds `threshold` and moves
    the state toward their mean; passes repeat until the residual is
    below threshold or `passes` is exhausted.  Single-pass baseline
    (online decay, no re-read) is provided for the equal-state-size
    comparison the map demands.  Model state-revision wiring is a
    separate measured build, per the map -- not done here."""

    def __init__(self, state_dim: int, threshold: float = 1e-3,
                 passes: int = 8):
        super().__init__()
        self.state_dim = state_dim
        self.threshold = threshold
        self.passes = passes
        # learned per-dim re-read gain, identity-scale at init (ones)
        self.gain = nn.Parameter(torch.ones(state_dim))

    def refine(self, store: RawTraceStore) -> tuple[torch.Tensor, dict]:
        raw = store.read(list(range(len(store))))       # [K, state_dim]
        state = raw[0].clone()
        reads = 1
        for _ in range(self.passes):
            residual = (raw - state).norm(dim=-1)       # per chunk
            sel = (residual > self.threshold).nonzero().flatten().tolist()
            if not sel:
                break
            reads += len(sel)
            # correction = mean residual over the selectively re-read
            # chunks only; gain=1 with full selection lands exactly on
            # the true trace mean in one pass
            correction = (store.read(sel) - state).mean(dim=0)
            if float(correction.norm()) < self.threshold:
                break
            state = state + self.gain * correction
        return state, {"reads": reads, "chunks": len(store)}

    def single_pass(self, store: RawTraceStore,
                    decay: float = 0.5) -> torch.Tensor:
        """Equal state size, no re-read: online decayed average (forgets)."""
        state = store.chunks[0].clone()
        for chunk in store.chunks[1:]:
            state = decay * state + (1 - decay) * chunk
        return state


# -------------------------------------------------------------------- [32]
def ridge_fit_alpha(features: torch.Tensor, targets: torch.Tensor,
                    lam: float = 1.0) -> torch.Tensor:
    """[32] Closed-form ridge: alpha_raw = (X^T X + lam I)^-1 X^T y.
    features [n, 34] per-expert log-pi of the target action (or outcome
    features); targets [n] outcome.  Exact solve, no iterative fit."""
    if lam <= 0:
        raise ValueError("ridge lambda must be > 0")
    d = features.shape[1]
    gram = features.T @ features + lam * torch.eye(
        d, dtype=features.dtype, device=features.device)
    return torch.linalg.solve(gram, features.T @ targets)


def coverage_gate(coverage: float) -> str:
    """[32] Coverage gate: >=0.5 proceed, <0.3 abstain, between = proceed
    only with the abstention flag visible to the caller ('marginal')."""
    if coverage < 0.3:
        return "abstain"
    if coverage >= 0.5:
        return "proceed"
    return "marginal"


class PoEMHeads(nn.Module):
    """[32] PoEM: low-rank policy head per council expert (all 34, dense),
    product-of-experts log-pi composition
        log pi(a) = log_softmax_a( sum_e alpha_e * log pi_e(a) ),
    alpha = softmax(ridge-fit coefficients) so every expert's pull is
    > 0 (dense-pull, no top-k).  Low-rank B zero-init + flag gate =>
    identity at init: disabled or freshly built, output == base logits.
    Coverage gate abstains instead of composing on thin support."""

    def __init__(self, hidden: int, vocab: int, rank: int = 4,
                 n_experts: int = N_COUNCIL, enabled: bool = False):
        super().__init__()
        self.enabled = enabled
        self.n_experts = n_experts
        self.A = nn.Parameter(torch.randn(n_experts, hidden, rank) * 0.02)
        self.B = nn.Parameter(torch.zeros(n_experts, rank, vocab))
        self.alpha_raw = nn.Parameter(torch.zeros(n_experts))

    def expert_log_pi(self, h: torch.Tensor) -> torch.Tensor:
        """h [B,H] -> [B,34,V] per-expert log policies."""
        low = torch.einsum("bh,ehr->ber", h, self.A)
        logits = torch.einsum("ber,erv->bev", low, self.B)
        return F.log_softmax(logits, dim=-1)

    def set_alpha_from_ridge(self, features: torch.Tensor,
                             targets: torch.Tensor, lam: float = 1.0):
        with torch.no_grad():
            self.alpha_raw.copy_(ridge_fit_alpha(features, targets, lam))

    def forward(self, h: torch.Tensor, base_logits: torch.Tensor,
                coverage: float = 1.0) -> tuple[torch.Tensor, str]:
        verdict = coverage_gate(coverage)
        if not self.enabled or verdict == "abstain":
            return base_logits, verdict if self.enabled else "disabled"
        alpha = F.softmax(self.alpha_raw, dim=0)        # all 34 > 0
        composed = torch.einsum("e,bev->bv", alpha, self.expert_log_pi(h))
        # residual vs uniform: log pi - log(1/V); exactly 0 when every
        # head is at its zero-init uniform policy (identity-at-init in
        # logits, not just in softmax), gradient still flows to B
        residual = F.log_softmax(composed, dim=-1) \
            + math.log(composed.shape[-1])
        return base_logits + residual, verdict


# -------------------------------------------------------------------- [36]
def procrustes_Q(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """[36] Orthogonal Procrustes: Q = argmin_{Q^T Q=I} ||X Q - Y||_F,
    closed form via SVD of X^T Y = U S V^T, Q = U V^T."""
    U, _, Vt = torch.linalg.svd(X.T @ Y)
    return U @ Vt


class OrthogonalRotation(nn.Module):
    """[36] Learnable rotation between expert embedding spaces, identity
    at init (Q=I exactly) and orthogonal for all parameter values via the
    Cayley map Q = (I+S)^-1 (I-S), S skew-symmetric, S=0 at init.
    Flag-gated: disabled => exact identity pass-through."""

    def __init__(self, dim: int, enabled: bool = False):
        super().__init__()
        self.enabled = enabled
        self.raw = nn.Parameter(torch.zeros(dim, dim))

    def Q(self) -> torch.Tensor:
        S = self.raw - self.raw.T
        I = torch.eye(S.shape[0], dtype=S.dtype, device=S.device)
        return torch.linalg.solve(I + S, I - S)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        return x @ self.Q()


def jepa_aux_loss(context_emb: torch.Tensor, target_emb: torch.Tensor,
                  predictor: nn.Module, ce_loss: torch.Tensor,
                  weight: float = 0.05) -> torch.Tensor:
    """[36] Auxiliary JEPA loss: predict the (stop-grad) target embedding
    from context; total = CE + weight * MSE(pred, sg(target)), with the
    map's cap enforced: weight <= 0.05, never a second primary loss."""
    if not 0.0 <= weight <= 0.05:
        raise ValueError("JEPA aux weight must be in [0, 0.05] (map cap)")
    pred = predictor(context_emb)
    jepa = F.mse_loss(pred, target_emb.detach())
    return ce_loss + weight * jepa


def retrieval_r1(query: torch.Tensor, gallery: torch.Tensor,
                 targets: torch.Tensor) -> float:
    """Held-out retrieval R@1 by cosine similarity (map activation test)."""
    q = F.normalize(query, dim=-1)
    g = F.normalize(gallery, dim=-1)
    return float((q @ g.T).argmax(dim=1).eq(targets).float().mean())


# -------------------------------------------------------------------- [39]
class TernaryProgram:
    """[39] Interpretable weight-space programming: an agent-written
    ternary weight program plus a <=200-word spec.  The spec carries
    machine-readable `W[i,j]=v` lines (v in {-1,0,1}) inside the word
    budget, so the rebuild-from-spec audit reconstructs the exact matrix
    from the spec alone and compares hidden-set accuracy."""

    _LINE = re.compile(r"W\[(\d+),(\d+)\]=(-?1|0)")

    def __init__(self, weights: torch.Tensor, spec: str):
        if weights.dim() != 2:
            raise ValueError("ternary program weights must be a matrix")
        vals = set(weights.detach().flatten().tolist())
        if not vals <= {-1.0, 0.0, 1.0}:
            raise ValueError(f"strict ternary violated: values {sorted(vals)}")
        if len(spec.split()) > 200:
            raise ValueError("spec exceeds 200 words")
        self.weights = weights.detach().clone().float()
        self.spec = spec

    @classmethod
    def from_ops(cls, shape: tuple[int, int],
                 ops: list[tuple[int, int, int]], rationale: str):
        W = torch.zeros(shape)
        lines = []
        for i, j, v in ops:
            if v not in (-1, 0, 1):
                raise ValueError("strict ternary violated in op")
            W[i, j] = v
            lines.append(f"W[{i},{j}]={v}")
        return cls(W, rationale.strip() + " " + " ".join(lines))

    def rebuild_from_spec(self) -> torch.Tensor:
        W = torch.zeros_like(self.weights)
        for i, j, v in self._LINE.findall(self.spec):
            W[int(i), int(j)] = int(v)
        return W

    def audit(self, hidden_X: torch.Tensor,
              hidden_y: torch.Tensor) -> dict:
        rebuilt = self.rebuild_from_spec()
        return {
            "matrix_exact": bool(torch.equal(rebuilt, self.weights)),
            "accuracy": self.accuracy(hidden_X, hidden_y, self.weights),
            "rebuild_accuracy": self.accuracy(hidden_X, hidden_y, rebuilt),
        }

    @staticmethod
    def accuracy(X: torch.Tensor, y: torch.Tensor,
                 W: torch.Tensor) -> float:
        return float((X @ W.T).argmax(dim=1).eq(y).float().mean())


class TernaryInsert(nn.Module):
    """[39] Inserted ternary module beside the LM: logits + gate*(h@W^T),
    W strict-ternary buffer, gate zero-init + flag => identity at init
    (delta-PPL 0 until the gate is deliberately opened)."""

    def __init__(self, weights: torch.Tensor, enabled: bool = False):
        super().__init__()
        TernaryProgram(weights, "insert")     # validates strict ternary
        self.enabled = enabled
        self.register_buffer("W", weights.detach().clone().float())
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, h: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return logits
        return logits + self.gate * (h @ self.W.T)


# -------------------------------------------------------------------- [41]
@dataclass(frozen=True)
class CouncilRule:
    state: tuple          # enumerated discrete state, e.g. (vir_ok, ice_hi)
    action: int


class WSPCompiler:
    """[41] WSP replication/audit: compile procedural council logic
    (state -> action rules over enumerated states) into a strict-ternary
    weight matrix (one-hot state rows), with a decompilable spec: the
    rules are recoverable from the matrix alone, and agreement is checked
    over every enumerated state."""

    def __init__(self, states: list[tuple], n_actions: int):
        self.states = list(states)
        self.n_actions = n_actions
        self.index = {s: i for i, s in enumerate(self.states)}

    def compile(self, rules: list[CouncilRule]) -> torch.Tensor:
        W = torch.zeros(self.n_actions, len(self.states))
        for r in rules:
            W[:, self.index[r.state]] = -1.0
            W[r.action, self.index[r.state]] = 1.0
        return W                              # strict ternary by construction

    def decompile(self, W: torch.Tensor) -> list[CouncilRule]:
        return [CouncilRule(s, int(W[:, i].argmax()))
                for i, s in enumerate(self.states)]

    def agreement(self, W: torch.Tensor,
                  rules: list[CouncilRule]) -> float:
        got = {r.state: r.action for r in self.decompile(W)}
        return sum(got[r.state] == r.action for r in rules) / len(rules)


def warden_audit(compiler: WSPCompiler, W: torch.Tensor,
                 spec_rules: list[CouncilRule],
                 seed: int = 0) -> dict:
    """[41] WARDEN audit: (a) poison scan -- any enumerated state where the
    compiled matrix disagrees with the spec rules is a seeded-poison hit;
    (b) input-layer shuffle -- permuting state inputs must collapse
    accuracy to ~chance, proving the logic reads its inputs rather than
    emitting a constant."""
    spec = {r.state: r.action for r in spec_rules}
    poisoned = [s for s in compiler.states
                if int(W[:, compiler.index[s]].argmax()) != spec[s]]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(compiler.states), generator=g)
    shuffled_correct = sum(
        int(W[:, int(perm[compiler.index[s]])].argmax()) == spec[s]
        for s in compiler.states)
    return {
        "poisoned_states": poisoned,
        "poison_detected": len(poisoned) > 0,
        "clean_accuracy": 1.0 - len(poisoned) / len(compiler.states),
        "shuffle_accuracy": shuffled_correct / len(compiler.states),
        "chance": 1.0 / compiler.n_actions,
    }


# -------------------------------------------------------------------- [42]
def bm25_rank(query: str, docs: list[str], k1: float = 1.5,
              b: float = 0.75) -> list[tuple[int, float]]:
    """[42] Real BM25 baseline over the fact rows (the bar the fact table
    must beat by >=2pp before its gate may open)."""
    doc_toks = [_tokens(d) for d in docs]
    n = len(docs)
    avg_len = sum(len(d) for d in doc_toks) / max(n, 1)
    df: dict[str, int] = {}
    for toks in doc_toks:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    scores = []
    for i, toks in enumerate(doc_toks):
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        s = 0.0
        for t in _tokens(query):
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * (k1 + 1) / (
                tf[t] + k1 * (1 - b + b * len(toks) / avg_len))
        scores.append((i, s))
    return sorted(scores, key=lambda t: -t[1])


class SparseFactTable:
    """[42] Sparse fact rows in RAM with Prism-key read: the key is the
    hashing-embedder vector of the fact's subject+relation (the Prism
    sharding key), read by cosine over rows.  Rows are deletable and
    deletion is local: unrelated reads are bit-identical afterwards."""

    def __init__(self, embedder: HashingEmbedder | None = None):
        self.embedder = embedder or HashingEmbedder()
        self.rows: dict[int, dict] = {}
        self._next = 0

    def add(self, subject: str, relation: str, value: str) -> int:
        rid = self._next
        self._next += 1
        self.rows[rid] = {
            "subject": subject, "relation": relation, "value": value,
            "key": self.embedder.embed(f"{subject} {relation}"),
            "text": f"{subject} {relation} {value}"}
        return rid

    def read(self, query: str, k: int = 1) -> list[tuple[int, float, str]]:
        q = self.embedder.embed(query)
        scored = [(rid, float(row["key"] @ q), row["value"])
                  for rid, row in self.rows.items()]
        return sorted(scored, key=lambda t: -t[1])[:k]

    def delete(self, row_id: int) -> None:
        del self.rows[row_id]

    def qa_accuracy(self, qa: list[tuple[str, str]]) -> float:
        return sum(self.read(q)[0][2] == ans for q, ans in qa) / len(qa)

    def bm25_qa_accuracy(self, qa: list[tuple[str, str]]) -> float:
        ids = list(self.rows)
        docs = [self.rows[i]["text"] for i in ids]
        hits = 0
        for q, ans in qa:
            top = bm25_rank(q, docs)[0][0]
            hits += self.rows[ids[top]]["value"] == ans
        return hits / len(qa)


class FactGate(nn.Module):
    """[42] Zero-init gate beside the ternary LM: logits + gate*fact_logits.
    Gate opens only if fact-QA beats BM25 by >=2pp; otherwise it stays
    exactly 0 (map rule), whatever the caller asks."""

    def __init__(self, enabled: bool = False):
        super().__init__()
        self.enabled = enabled
        self.gate = nn.Parameter(torch.zeros(()))

    def maybe_open(self, fact_acc: float, bm25_acc: float,
                   open_value: float = 1.0) -> bool:
        if fact_acc - bm25_acc >= 0.02:
            with torch.no_grad():
                self.gate.fill_(open_value)
            return True
        with torch.no_grad():
            self.gate.zero_()
        return False

    def forward(self, logits: torch.Tensor,
                fact_logits: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return logits
        return logits + self.gate * fact_logits
