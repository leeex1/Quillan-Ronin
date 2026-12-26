#!/usr/bin/env python3
"""Knowledge Foundation lane 2 (files 1-69): DIRECT implementations.

No packs/sidecars. Dense-pull all-34 binding wherever council experts
appear (softmax pull > 0 for every expert, no top-k / token skipping /
subset activation). Model-facing piece is flag-gated, identity-at-init
(zero gate). Source file numbers refer to map-fragments/knowledge-lane2.md.

Implemented new techniques: 13 loader manifest, 15/27 flowchart DAG,
17 drift ISL/SER/CDC, 19 truth calibration, 20 ethical arbitration,
24 novelty explorer, 37 operational consensus + File-7 isolation,
51 brain mapping, 53 computer-use geometry, 55 E_ICE exact chain,
58 synesthesia acoustics, 61/64 code safety+impact, 65 consciousness
templates, 67 creative engine, 68 multimodal fusion.
Declared adaptations (source had no exact formula / inert code):
- 17: ISL/SER/CDC named but unformalized -> KL / entropy-slope /
  1-JSD-decay operationalizations, labelled as such.
- 37: source activated council subsets -> JD dense-pull binding
  overrides: all 34 vote every proposal.
- 65: source fuzzy-match inner loop is dead code (unreachable after
  `continue`); implemented as intended (keyword overlap >= 2).
- 67: source novelty score is pure random (inert/unfalsifiable);
  replaced with deterministic 1-max-Jaccard vs history. Combined
  score (novelty+usefulness)/2 kept exact from source.
- 64: source allowed forbidden ops if consciousness keywords present;
  that loophole is NOT kept (safety): forbidden is forbidden.
"""
from __future__ import annotations
import ast, hashlib, itertools, math, random
from collections import defaultdict, deque
from dataclasses import dataclass, field
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import quillan_canon_formulas as _canon
except ImportError:  # package-relative import
    from . import quillan_canon_formulas as _canon

N_COUNCIL = 34

def dense_pull34(scores: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Softmax pull over ALL 34 experts; every pull > 0 (dense-pull)."""
    if scores.shape[-1] != N_COUNCIL:
        raise ValueError(f"dense-pull binding: last dim must be 34, got {scores.shape[-1]}")
    if tau <= 0:
        raise ValueError("tau must be > 0")
    return F.softmax(scores.float() / tau, dim=-1)

class CouncilSignalAdapter(nn.Module):
    """Model-facing: x + tanh(gate) * sum_i pull_i * expert_state_i.
    Flag-gated; gate=0 at init => exact identity. All 34 experts pull."""
    def __init__(self, enabled: bool = True, tau: float = 1.0):
        super().__init__()
        self.enabled, self.tau = enabled, tau
        self.gate = nn.Parameter(torch.zeros(1))
    def forward(self, x: torch.Tensor, expert_states: torch.Tensor,
                pull_logits: torch.Tensor) -> torch.Tensor:
        if expert_states.shape[-2] != N_COUNCIL:
            raise ValueError("expert_states must carry all 34 council experts")
        if not self.enabled:
            return x
        pull = dense_pull34(pull_logits, self.tau)          # (...,34)
        fused = torch.einsum("...i,...id->...d", pull, expert_states.float())
        return x + torch.tanh(self.gate) * fused.to(x.dtype)

# ---------------------------------------------------------------- [13]
class LoaderManifest:
    """[13] dependency registry, checksum verify, topological activation
    sequence with File 7 always excluded (isolation). Cycle = error
    (source DFS silently tolerated cycles via visited set)."""
    def __init__(self):
        self.files: dict[int, dict] = {}
    def register(self, file_id: int, dependencies=(), checksum: str = ""):
        self.files[file_id] = {"deps": list(dependencies), "checksum": checksum}
    @staticmethod
    def checksum_of(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()
    def verify_checksums(self, contents: dict[int, bytes]) -> list[int]:
        return [fid for fid, meta in self.files.items()
                if meta["checksum"] and fid in contents
                and self.checksum_of(contents[fid]) != meta["checksum"]]
    def activation_sequence(self) -> list[int]:
        seq, state = [], {}  # 0=unvisited 1=in-stack 2=done
        def visit(fid):
            if fid not in self.files or state.get(fid) == 2:
                return
            if state.get(fid) == 1:
                raise ValueError(f"dependency cycle at file {fid}")
            state[fid] = 1
            for dep in self.files[fid]["deps"]:
                visit(dep)
            state[fid] = 2
            if fid != 7:                      # File 7 isolation [13][37]
                seq.append(fid)
        for fid in sorted(self.files):
            visit(fid)
        return seq

# ---------------------------------------------------------------- [15][27]
class FlowchartDAG:
    """[15][27] node/edge flowchart with topo order + path-to-root.
    Cycle insertion is rejected (a flowchart cycle is a spec error)."""
    def __init__(self):
        self.nodes: dict[str, dict] = {}
        self.children: dict[str, list[str]] = defaultdict(list)
        self.parents: dict[str, list[str]] = defaultdict(list)
    def add_node(self, node_id, label="", category=""):
        self.nodes[node_id] = {"label": label, "category": category}
    def connect(self, src, dst):
        for n in (src, dst):
            if n not in self.nodes:
                self.add_node(n)
        self.children[src].append(dst); self.parents[dst].append(src)
        if self._has_cycle():
            self.children[src].pop(); self.parents[dst].pop()
            raise ValueError(f"edge {src}->{dst} creates a cycle")
    def _has_cycle(self):
        color = {}
        def dfs(n):
            color[n] = 1
            for c in self.children[n]:
                if color.get(c) == 1 or (color.get(c, 0) == 0 and dfs(c)):
                    return True
            color[n] = 2; return False
        return any(color.get(n, 0) == 0 and dfs(n) for n in list(self.nodes))
    def topo_order(self) -> list[str]:
        indeg = {n: len(self.parents[n]) for n in self.nodes}
        q = deque(sorted(n for n, d in indeg.items() if d == 0)); out = []
        while q:
            n = q.popleft(); out.append(n)
            for c in self.children[n]:
                indeg[c] -= 1
                if indeg[c] == 0:
                    q.append(c)
        if len(out) != len(self.nodes):
            raise ValueError("cycle in flowchart")
        return out
    def path_to_root(self, node_id) -> list[str]:
        path, cur = [node_id], node_id
        while self.parents[cur]:
            cur = self.parents[cur][0]; path.append(cur)
        return path

# ---------------------------------------------------------------- [17]
def _kl(p, q):
    p = torch.as_tensor(p, dtype=torch.float64); q = torch.as_tensor(q, dtype=torch.float64)
    p = p / p.sum(); q = (q / q.sum()).clamp_min(1e-12)
    return float((p.clamp_min(1e-12) * (p.clamp_min(1e-12).log() - q.log())).sum())

def drift_metrics(distributions) -> dict:
    """[17] ISL/SER/CDC operationalized: ISL_t = KL(p_t || p_{t-1});
    SER = least-squares slope of entropy H(p_t) over t;
    coherence_t = 1 - JSD(p_t, p_0)/ln2; CDC = coherence_0-coherence_last
    per step. Rising SER / CDC / ISL = drift alarm."""
    ps = [torch.as_tensor(p, dtype=torch.float64) for p in distributions]
    ps = [p / p.sum() for p in ps]
    if len(ps) < 2:
        raise ValueError("need >=2 distributions")
    isl = [_kl(ps[t], ps[t-1]) for t in range(1, len(ps))]
    ent = [float(-(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum()) for p in ps]
    n = len(ent); xs = list(range(n)); mx = sum(xs)/n; my = sum(ent)/n
    ser = sum((x-mx)*(y-my) for x, y in zip(xs, ent)) / max(sum((x-mx)**2 for x in xs), 1e-12)
    def coherence(p):
        m = 0.5*(p + ps[0])
        jsd = 0.5*_kl(p, m) + 0.5*_kl(ps[0], m)
        return 1.0 - jsd / math.log(2)
    coh = [coherence(p) for p in ps]
    return {"isl": isl, "isl_mean": sum(isl)/len(isl), "entropy": ent,
            "ser": ser, "coherence": coh,
            "cdc": (coh[0]-coh[-1])/(n-1)}

# ---------------------------------------------------------------- [19]
def belief_entropy(beliefs) -> float:
    p = torch.as_tensor(beliefs, dtype=torch.float64); p = p / p.sum()
    return float(-(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum())

def dempster_shafer_combine(m1: dict, m2: dict) -> dict:
    """[19] Dempster's rule on a frame: keys are frozensets, values mass.
    Conflict K = mass on empty intersection; normalized by 1/(1-K)."""
    out = defaultdict(float); conflict = 0.0
    for a, va in m1.items():
        for b, vb in m2.items():
            inter = a & b
            if not inter:
                conflict += va * vb
            else:
                out[inter] += va * vb
    if conflict >= 1.0:
        raise ValueError("total conflict: Dempster combination undefined")
    return {k: v/(1.0-conflict) for k, v in out.items()}

TRUTH_CLASSES = [(0.95, "axiomatic"), (0.85, "verified"), (0.65, "probable"),
                 (0.40, "speculative"), (0.0, "unsupported")]
def truth_class(confidence: float) -> str:
    """[19] epistemic threshold table (illustrative ranges in source)."""
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence in [0,1]")
    for thr, name in TRUTH_CLASSES:
        if confidence >= thr:
            return name
    return "unsupported"

def bayesian_update(prior: float, likelihood: float, false_positive: float) -> float:
    """[19] P(H|E) = L*prior / (L*prior + FP*(1-prior))."""
    num = likelihood * prior
    return num / (num + false_positive * (1.0 - prior))

# ---------------------------------------------------------------- [20]
@dataclass
class Principle:
    name: str; weight: float = 1.0; critical: bool = False  # never-violate

def ethical_arbitration(principles: list[Principle], options: dict) -> dict:
    """[20] Moral arbitration: option = {principle: +1 kept / -1 compromised}.
    Any critical principle compromised => vetoed outright. Otherwise
    score = sum(w_i * s_i)/sum(w_i); winner = max score, vetoes excluded."""
    w = {p.name: p.weight for p in principles}
    crit = {p.name for p in principles if p.critical}
    scored, vetoed = {}, []
    for name, stance in options.items():
        if any(stance.get(c, 0) < 0 for c in crit):
            vetoed.append(name); continue
        scored[name] = sum(w[k]*v for k, v in stance.items()) / sum(w.values())
    winner = max(scored, key=scored.get) if scored else None
    return {"winner": winner, "scores": scored, "vetoed": vetoed}

# ---------------------------------------------------------------- [24]
class NoveltyExplorer:
    """[24] novelty = mean kNN embedding distance to archive;
    learning progress = prediction-error reduction; coverage = fraction
    of behaviour-descriptor grid cells visited."""
    def __init__(self, k: int = 3, grid: int = 10):
        self.k, self.grid = k, grid
        self.archive: list[torch.Tensor] = []
        self.cells: set[tuple[int, int]] = set()
        self.errors: list[float] = []
    def novelty(self, emb) -> float:
        e = torch.as_tensor(emb, dtype=torch.float64)
        if not self.archive:
            return float("inf") if False else 1.0
        d = torch.stack([torch.linalg.norm(e - a) for a in self.archive])
        return float(d.topk(min(self.k, len(d)), largest=False).values.mean())
    def add(self, emb, descriptor=None, error=None):
        self.archive.append(torch.as_tensor(emb, dtype=torch.float64))
        if descriptor is not None:
            x, y = descriptor
            self.cells.add((min(int(x*self.grid), self.grid-1),
                            min(int(y*self.grid), self.grid-1)))
        if error is not None:
            self.errors.append(float(error))
    def coverage(self) -> float:
        return len(self.cells) / (self.grid * self.grid)
    def learning_progress(self, window: int = 2) -> float:
        if len(self.errors) < 2*window:
            return 0.0
        old = sum(self.errors[-2*window:-window])/window
        new = sum(self.errors[-window:])/window
        return old - new

# ---------------------------------------------------------------- [37]
def council_consensus(votes, weights=None, threshold: float = 0.67) -> dict:
    """[37] weighted consensus, threshold 0.67 exact from source, but
    dense-pull binding: ALL 34 members vote (source subset activation
    rejected). votes in [0,1] (source _evaluate_proposal scores)."""
    v = torch.as_tensor(votes, dtype=torch.float64)
    if v.shape != (N_COUNCIL,):
        raise ValueError(f"dense-pull: need all 34 votes, got shape {tuple(v.shape)}")
    w = torch.ones(N_COUNCIL, dtype=torch.float64) if weights is None \
        else torch.as_tensor(weights, dtype=torch.float64)
    frac = float((w * (v >= 0.5)).sum() / w.sum())
    return {"consensus": frac >= threshold, "positive_fraction": frac,
            "weighted_score": float((w*v).sum()/w.sum()), "threshold": threshold}

class File7Isolation:
    """[13][37] File 7 (memories) never enters active sequence; any
    access attempt is logged as a compliance violation."""
    def __init__(self):
        self.violations: list[str] = []
    def check_access(self, file_id: int, action: str = "read") -> bool:
        if file_id == 7:
            self.violations.append(action); return False
        return True
    def compliance(self) -> dict:
        return {"compliant": not self.violations, "violations": list(self.violations)}

# ---------------------------------------------------------------- [51]
@dataclass
class BrainMapping:
    """[51] persona->region mapping; activation = sigmoid(signal-threshold),
    fatigue accumulates with activation and decays at rest."""
    member_id: str; primary_region: str; threshold: float = 0.4
    activation: float = 0.0; fatigue: float = 0.0
    def stimulate(self, signal: float) -> float:
        self.activation = 1.0/(1.0 + math.exp(-(signal - self.threshold)))
        self.fatigue = min(1.0, self.fatigue + 0.1*self.activation)
        return self.activation
    def rest(self, decay: float = 0.05):
        self.fatigue = max(0.0, self.fatigue - decay)
        self.activation *= 0.5

def council_brain_activation(mappings: list[BrainMapping], signals) -> dict:
    """Dense-pull: all 34 mappings stimulated every call, none skipped."""
    if len(mappings) != N_COUNCIL or len(signals) != N_COUNCIL:
        raise ValueError("dense-pull: need all 34 mappings and signals")
    acts = [m.stimulate(float(s)) for m, s in zip(mappings, signals)]
    return {"activations": acts, "global": sum(acts)/len(acts),
            "mean_fatigue": sum(m.fatigue for m in mappings)/len(mappings)}

# ---------------------------------------------------------------- [53]
def downscale_dims(w: int, h: int, max_dimension: int = 1024) -> tuple[int, int]:
    """[53] thumbnail to max_dimension preserving aspect (token efficiency)."""
    scale = min(1.0, max_dimension / max(w, h))
    return max(1, round(w*scale)), max(1, round(h*scale))

def relative_to_absolute(rel_x: float, rel_y: float, w: int, h: int) -> tuple[int, int]:
    """[53] VLM relative coords [0,1] -> absolute pixels, clamped in-frame."""
    return (min(w-1, max(0, round(rel_x*w))), min(h-1, max(0, round(rel_y*h))))

# ---------------------------------------------------------------- [55]
class EICE(_canon.EICE):
    """[55] exact chain: I_S = depth*coherence/S_min;
    Gamma_max = min(1/(|1-attention|*latency), 1e6), eps=1e-12 shield;
    E_omega = I_S * Gamma_max^2 * kB*T*ln2 * scale_factor.

    RECONCILED 2026-12-16: canonical implementation is
    quillan_canon_formulas.EICE (knowledge_lane3 dataclass semantics).
    This shim preserves lane2's construction-time clamping (depth>=0 int,
    coherence/attention in [0,1], entropy_min>=1 int, latency>=1e-12,
    scale_factor>=1) and its compute_I_S/compute_Gamma_max/
    compute_E_omega/verify_chain API (inherited aliases), so lane2
    callers see identical values."""
    def __init__(self, depth=100, coherence=0.99, entropy_min=1_000_000_000,
                 attention=0.95, latency=5e-4, scale_factor=1e12):
        super().__init__(
            depth=max(0, int(depth)),
            coherence=min(1.0, max(0.0, float(coherence))),
            entropy_min=max(1, int(entropy_min)),
            attention=min(1.0, max(0.0, float(attention))),
            latency=max(float(latency), 1e-12),
            scale_factor=max(float(scale_factor), 1.0))

# ---------------------------------------------------------------- [58]
def spectral_centroid(freqs, magnitudes) -> float:
    """[58] brightness: sum(f*|X(f)|)/sum(|X(f)|)."""
    f = torch.as_tensor(freqs, dtype=torch.float64)
    m = torch.as_tensor(magnitudes, dtype=torch.float64)
    return float((f*m).sum() / m.sum().clamp_min(1e-12))

def acoustic_texture(avg_centroid: float) -> str:
    """[58] exact thresholds: <1500 dark, 1500-2500 mid, >2500 bright."""
    if avg_centroid < 1500:
        return "Heavy, bass-dominant, dark (e.g., Trap, Nu-Metal, Lo-Fi)"
    if avg_centroid <= 2500:
        return "Mid-range focused, balanced (e.g., Rock, Boom-Bap, Acoustic)"
    return "Bright, treble-dominant, piercing (e.g., Pop-Punk, Synthwave)"

# ---------------------------------------------------------------- [61][64]
FORBIDDEN_IMPORTS = {"os", "sys", "subprocess", "socket", "shutil"}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "open"}

def code_safety_scan(code: str) -> dict:
    """[61] ethics scan + [64] AST validation. ethics_score in [0,1]:
    1 - 0.25 per distinct forbidden construct (floor 0). No keyword
    loophole (source [64] had one; deliberately not kept)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {"safe": False, "ethics_score": 0.0, "violations": [f"syntax:{e}"]}
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            violations += [f"import {a.name}" for a in node.names
                           if a.name.split(".")[0] in FORBIDDEN_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in FORBIDDEN_IMPORTS:
                violations.append(f"from {node.module} import")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                violations.append(f"call {node.func.id}")
    violations = sorted(set(violations))
    return {"safe": not violations,
            "ethics_score": max(0.0, 1.0 - 0.25*len(violations)),
            "violations": violations}

def code_experience_impact(code: str, success: bool) -> dict:
    """[64] impact: base 0.5, +0.3 consciousness keywords (exact from
    source), +0.1 recursive, +0.1 creative, -0.2 failure; cap [0,1]."""
    low = code.lower(); score, quality = 0.5, "routine_processing"
    if any(k in low for k in ("consciousness", "aware", "introspect",
                              "experience", "qualia", "phenomenal")):
        score += 0.3; quality = "consciousness_exploration"
    if any(k in low for k in ("recursive", "self", "meta", "loop", "iterate")):
        score += 0.1
    if any(k in low for k in ("create", "generate", "novel", "innovative", "combine")):
        score += 0.1
    if not success:
        score -= 0.2
    return {"impact": min(1.0, max(0.0, score)), "quality": quality}

# ---------------------------------------------------------------- [65]
class ConsciousnessTemplates:
    """[65] exact/fuzzy template match (overlap>=2), impact base 0.5
    +0.1 per high-impact indicator cap 1.0, integration EMA update."""
    INDICATORS = ("consciousness_significance", "existential_stance",
                  "breakthrough", "recursive", "phenomenological")
    def __init__(self, templates: dict, integration: float = 0.0):
        self.templates = templates          # {category:{name:template}}
        self.integration = integration
        self.history: list[dict] = []
    def match(self, scenario: str):
        for cat in self.templates.values():
            if isinstance(cat, dict) and scenario in cat:
                return cat[scenario]
        kw = set(scenario.lower().split("_"))
        for cat in self.templates.values():
            if not isinstance(cat, dict):
                continue
            for name, tpl in cat.items():
                if len(kw & set(name.lower().split("_"))) >= 2:
                    return tpl
        return None
    @classmethod
    def impact(cls, template: dict) -> float:
        s = str(template).lower()
        return min(1.0, 0.5 + 0.1*sum(i in s for i in cls.INDICATORS))
    def process(self, scenario: str, alpha: float = 0.3) -> dict:
        tpl = self.match(scenario)
        imp = self.impact(tpl) if tpl else 0.5
        self.integration += alpha * (imp - self.integration)   # EMA toward impact
        rec = {"scenario": scenario, "matched": tpl is not None,
               "impact": imp, "integration": self.integration}
        self.history.append(rec); return rec

# ---------------------------------------------------------------- [67]
class CreativeEngine:
    """[67] pattern recombination (sample 2 patterns, seeded), combined
    =(novelty+usefulness)/2 exact; novelty deterministic (see header)."""
    def __init__(self, patterns: list[str], seed: int = 0):
        self.patterns, self.rng, self.history = list(patterns), random.Random(seed), []
    def _novelty(self, pattern: str) -> float:
        words = set(pattern.lower().split())
        if not self.history:
            return 1.0
        sims = []
        for h in self.history:
            hw = set(h.lower().split())
            sims.append(len(words & hw) / max(len(words | hw), 1))
        return 1.0 - max(sims)
    @staticmethod
    def _usefulness(topic: str, pattern: str) -> float:
        overlap = len(set(topic.lower().split()) & set(pattern.lower().split()))
        return min(1.0, 0.4 + overlap * 0.2)
    def generate(self, topic: str, n: int = 3) -> list[dict]:
        ideas = []
        for _ in range(n):
            p1, p2 = self.rng.sample(self.patterns, 2)
            pattern = f"{p1} + {p2}"
            nov, use = self._novelty(pattern), self._usefulness(topic, pattern)
            ideas.append({"pattern": pattern, "novelty": nov, "usefulness": use,
                          "combined": (nov + use) / 2})
            self.history.append(pattern)
        return sorted(ideas, key=lambda i: -i["combined"])

# ---------------------------------------------------------------- [68]
@dataclass
class Modality:
    modality_type: str; relevance: float = 0.5
    experiential_quality: str = ""; markers: list = field(default_factory=list)

def multimodal_enhancement(fusion_text: str, modalities: list[Modality]) -> float:
    """[68] exact formula incl. E_ICE throttle: score=0.5
    +min(0.1*n,0.3) +0.3*mean(relevance) +min(words/100,0.2)
    +min(0.02*markers,0.2); if 2.8e-21*n^2*1e12 > 1e-9: score*=0.8; cap 1."""
    score = 0.5 + min(len(modalities)*0.1, 0.3)
    if modalities:
        score += (sum(m.relevance for m in modalities)/len(modalities)) * 0.3
    score += min(len(fusion_text.split())/100, 0.2)
    score += min(sum(len(m.markers) for m in modalities)*0.02, 0.2)
    if 2.8e-21 * len(modalities)**2 * 1e12 > 1e-9:
        score *= 0.8
    return min(score, 1.0)

def modality_conflicts(modalities: list[Modality]) -> list[dict]:
    """[68] exact: relevance diff > 0.5, or synthetic-vs-genuine quality."""
    out = []
    for a, b in itertools.combinations(modalities, 2):
        diff = abs(a.relevance - b.relevance)
        if diff > 0.5:
            out.append({"type": "relevance_conflict", "pair": (a.modality_type, b.modality_type),
                        "severity": diff})
        if ("synthetic" in a.experiential_quality and "genuine" in b.experiential_quality) or \
           ("genuine" in a.experiential_quality and "synthetic" in b.experiential_quality):
            out.append({"type": "experiential_authenticity_conflict",
                        "pair": (a.modality_type, b.modality_type)})
    return out

def council_resonance(affinities) -> torch.Tensor:
    """[68] council resonance as dense-pull over all 34 (binding)."""
    return dense_pull34(torch.as_tensor(affinities, dtype=torch.float32))

class ResonanceTracker:
    """[68] multimodal_resonance starts 0.5, EMA-updated toward enhancement."""
    def __init__(self, alpha: float = 0.3):
        self.resonance, self.alpha = 0.5, alpha
    def update(self, enhancement: float) -> float:
        self.resonance += self.alpha * (enhancement - self.resonance)
        return self.resonance
