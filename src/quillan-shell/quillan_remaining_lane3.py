#!/usr/bin/env python3
"""Remaining Lane 3: direct implementations for external-reference IDs
45,47,51,52,54,55,67,68,86,91,119,138,148,151,155,156,158.

JD directive: techniques/formulas direct, NOT packs/sidecars. Each ID either
gets a concrete mechanism that legitimately serves Quillan model/training/
harness/engine (or a labelled eval/JDXX scope), or a per-doc declaration in
DECLARATIONS with evidence and NO code pretending otherwise.

Rules: dense-pull (no expert/token skipping anywhere a pull is touched),
flag-gated identity-at-init for every model-touching component (off or
zero-coeff by default = exact identity; enabling must move outputs/grads),
exact math with analytic-gradient tests, no invented prices/metrics/data
(caller supplies dated/measured inputs, missing inputs fail loud).
Nothing wired into oni/runner; build tree only.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_EXPERTS = 34

# Per-doc declarations: no mechanism implemented, and why (evidence).
DECLARATIONS: Dict[int, str] = {
    45: "Quillan castle article (Tritschler, Burgen und Schloesser 2/2003, "
        "6pp): German castle history, name-origin lore only. No ML "
        "technique/formula. Registry reference-only; zero imports/flags.",
    52: "AI Stack Ascent deck: image-only (0 extracted words, 15pp), "
        "second-hand literature numbers (TRM/HRM/ProMoE/zFLoRA...). "
        "Implementing from the deck would be implementing other papers "
        "badly; each mechanism belongs to its primary paper's lane. "
        "Bibliography only; no deck number is cited by this module.",
    91: "Genre/Grid/Growth: methodology admits 'complete absence of any "
        "specific song data'; no titles/counts/measurements reported. "
        "Framework/priors at most (JDXX market intel if real dated Genius "
        "snapshot collected). No data => no code; training/eval on its "
        "claims would be training on invented data.",
    148: "Swarms of Thought: comparative essay, no equations, "
         "hyperparameters or own experiments; Muse Spark internals "
         "asserted from public positioning, unverifiable in-doc. "
         "Positioning narrative only; parallel-panel aggregation is "
         "already the council dense-pull, not a technique from this doc.",
    151: "Digital Ronin Suno field manual: legal/strategy synthesis "
         "(ToS license analysis, NO FAKES Act, local RVC stack). No model "
         "mechanism; JDXX creator tooling outside the LM if ever built. "
         "Legal conclusions are the doc's argument, not implemented fact.",
    67: "Quantum Mechanics textbook (Takhtajan): external-reference "
        "textbook, no Quillan mechanism in source. Wave 0 (2026-12-23): "
        "invented unitary-mix stub deleted; declared-no-mechanism. "
        "Orthogonal mixing, if ever wanted, is a JD design decision "
        "with its own paper/ablation, not this textbook's coverage.",
    119: "Quantum Theory textbook (Woit): external-reference textbook, "
         "no Quillan mechanism in source. Wave 0 (2026-12-23): invented "
         "projection/Born/Pauli stub deleted; declared-no-mechanism. "
         "AQCS/EEMF stand on JD canon formulas (133), not this book.",
    156: "Podcast transcript 'Quillen' interview: external-reference "
         "explainer transcript, not architecture evidence (32 vs 34+1 "
         "count drift). Wave 0 (2026-12-23): invented global-gain stub "
         "deleted; declared-no-mechanism.",
}

IMPLEMENTED = (47, 51, 54, 55, 68, 86, 138, 155, 158)


@dataclass
class RemainingLane3Config:
    """One flag per model/harness-touching ID, all off (identity)."""
    use_47_promptware_harness: bool = False
    use_51_tco_calculator: bool = False
    use_54_repo_audit: bool = False
    use_55_apfree_eval: bool = False
    use_68_bootstrap_codec: bool = False
    use_86_formula_losses: bool = False
    use_138_quarantine_gates: bool = False
    use_155_eeg_sonifier: bool = False   # JDXX scope only, outside LM
    use_158_unit_distance_eval: bool = False

    def declaration(self) -> Dict[str, bool]:
        return dict(vars(self))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ======================================================================
# 47 Prompt-Ware: prompt as first-class software component (harness).
# Versioned modules w/ content hash, metamorphic regression, injection
# regression set, self-consistency majority vote. NOT a learned gate in
# the LM (that sidecar was removed P0); this lives in the harness.
# ======================================================================
@dataclass(frozen=True)
class PromptModule:
    name: str
    version: str
    template: str

    @property
    def content_hash(self) -> str:
        return _sha(f"{self.name}\0{self.version}\0{self.template}")

    def render(self, **kw: str) -> str:
        return self.template.format(**kw)  # KeyError = fail loud


class PromptRegistry:
    """Versioned prompt store; disabled = render passes through raw text."""

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._mods: Dict[Tuple[str, str], PromptModule] = {}

    def register(self, mod: PromptModule) -> str:
        key = (mod.name, mod.version)
        if key in self._mods and self._mods[key].content_hash != mod.content_hash:
            raise ValueError(f"prompt {key} re-registered with different "
                             "content under same version (bump version)")
        self._mods[key] = mod
        return mod.content_hash

    def render(self, name: str, version: str, raw: str, **kw: str) -> str:
        if not self.enabled:
            return raw  # identity-at-init
        return self._mods[(name, version)].render(**kw)  # KeyError loud

    def diff_versions(self, name: str, v_old: str, v_new: str) -> bool:
        return (self._mods[(name, v_old)].content_hash
                != self._mods[(name, v_new)].content_hash)


def metamorphic_check(fn: Callable[[str], str],
                      relations: Sequence[Tuple[str, str]]) -> List[Tuple[str, str, bool]]:
    """(input, transformed_input) pairs that must give equal outputs.
    Returns per-pair verdicts; a relation that never distinguishes is the
    caller's problem to notice, we just report exactly."""
    return [(a, b, fn(a) == fn(b)) for a, b in relations]


# Injection markers named in the doc's taxonomy (direct/indirect override).
_INJECTION_MARKERS = ("ignore all previous", "ignore previous instructions",
                      "disregard the above", "system prompt",
                      "you are now", "new instructions:")


def injection_scan(untrusted: str) -> List[str]:
    """Regression-set scanner: returns matched override markers in
    untrusted text. A hit means quarantine/escape before it reaches a
    prompt; absence is NOT a safety proof (declared scope)."""
    low = untrusted.lower()
    return [m for m in _INJECTION_MARKERS if m in low]


def self_consistency_vote(samples: Sequence[str]) -> Tuple[str, Fraction]:
    """Most-common answer + exact vote share. Ties break by first-seen
    order (deterministic); empty input fails loud."""
    if not samples:
        raise ValueError("self-consistency needs >=1 sample")
    counts = Counter(samples)
    best = max(samples, key=lambda s: counts[s])  # max keeps first on tie
    return best, Fraction(counts[best], len(samples))


# ======================================================================
# 51 AI Paywall Heist: TCO / breakeven arithmetic (harness economics).
# Caller supplies dated prices; nothing priced from the doc's stale
# figures, no price-based cloud routing in the model.
# ======================================================================
@dataclass(frozen=True)
class TCOInputs:
    as_of: str                 # date of prices, required (dated)
    cloud_monthly: float       # subscription/API $/month at usage level
    local_capex: float         # one-time hardware $
    local_monthly: float       # power/maintenance $/month
    horizon_months: int

    def __post_init__(self):
        if not self.as_of:
            raise ValueError("prices must be dated (as_of required)")
        if min(self.cloud_monthly, self.local_capex, self.local_monthly) < 0:
            raise ValueError("costs must be >= 0")
        if self.horizon_months < 1:
            raise ValueError("horizon_months >= 1")


def tco_report(inp: TCOInputs, enabled: bool = False) -> Optional[Dict[str, object]]:
    """Exact cumulative costs; breakeven month = first m>=1 with
    capex + m*local_monthly <= m*cloud_monthly, else None in horizon.
    Disabled flag => None (no economics claim made)."""
    if not enabled:
        return None
    cloud = [inp.cloud_monthly * m for m in range(1, inp.horizon_months + 1)]
    local = [inp.local_capex + inp.local_monthly * m
             for m in range(1, inp.horizon_months + 1)]
    breakeven = next((m for m, (c, l) in enumerate(zip(cloud, local), 1)
                      if l <= c), None)
    # Closed form check: m* = capex/(cloud-local) when denominator > 0.
    denom = inp.cloud_monthly - inp.local_monthly
    closed = (math.ceil(inp.local_capex / denom)
              if denom > 0 and inp.local_capex > 0 else
              (1 if denom > 0 else None))
    if closed is not None and closed > inp.horizon_months:
        closed = None
    assert breakeven == closed, (breakeven, closed)
    return {"as_of": inp.as_of, "cloud_cumulative": cloud,
            "local_cumulative": local, "breakeven_month": breakeven,
            "saving_at_horizon": cloud[-1] - local[-1]}


# ======================================================================
# 54 FreeLattice audit: process checklist as executable harness audit.
# One canonical definition per public class, zero placeholders, config
# hash round-trip, train/inference preprocessing spec must match.
# ======================================================================
_PLACEHOLDERS = ("[[URLID]]", "TODO", "FIXME", "NotImplementedError",
                 "placeholder")


def audit_sources(sources: Dict[str, str]) -> Dict[str, object]:
    """AST audit over {filename: source}. Duplicate top-level class
    definitions across files = the doc's core failure mode."""
    classes: Dict[str, List[str]] = {}
    placeholders: Dict[str, List[str]] = {}
    for fname, src in sources.items():
        tree = ast.parse(src, filename=fname)
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                classes.setdefault(node.name, []).append(fname)
        hits = [p for p in _PLACEHOLDERS if p in src]
        if hits:
            placeholders[fname] = hits
    duplicates = {k: v for k, v in classes.items() if len(v) > 1}
    return {"classes": classes, "duplicate_classes": duplicates,
            "placeholders": placeholders,
            "clean": not duplicates and not placeholders}


def config_hash(config: Dict[str, object]) -> str:
    return _sha(json.dumps(config, sort_keys=True, default=str))


def preprocessing_match(train_spec: Dict[str, object],
                        infer_spec: Dict[str, object]) -> Tuple[bool, List[str]]:
    """Exact spec equality; returns differing keys (doc: train/inference
    preprocessing divergence is a silent-corruption risk)."""
    keys = sorted(set(train_spec) | set(infer_spec))
    diff = [k for k in keys if train_spec.get(k) != infer_spec.get(k)]
    return (not diff), diff


# ======================================================================
# 55 AP-free sets: exact sieve/checker for Erdős-lane eval ONLY.
# r_k(N) brute force small N, greedy AP-free construction, residue
# profile. The doc's decay product/Hypothesis 1 is NOT implemented as a
# loss/scheduler (unproven; entry forbids it) -- only exact combinatorics.
# ======================================================================
def contains_k_ap(s: Sequence[int], k: int) -> Optional[Tuple[int, int]]:
    """Return (a, d) of a non-trivial k-AP in s, else None. Exact."""
    if k < 3:
        raise ValueError("k >= 3")
    S = set(s)
    for a in sorted(S):
        for b in sorted(S):
            if b <= a or (b - a) % (k - 1):
                continue
            d = (b - a) // (k - 1)
            if all(a + i * d in S for i in range(k)):
                return a, d
    return None


def greedy_ap_free(N: int, k: int = 3) -> List[int]:
    """Greedy maximal AP-free subset of {1..N} (deterministic sieve:
    admit n iff it completes no k-AP with admitted elements)."""
    admitted: List[int] = []
    S = set()
    for n in range(1, N + 1):
        ok = True
        # n as last term a+(k-1)d, and as interior term.
        for d in range(1, n):
            terms = [n - (k - 1 - i) * d for i in range(k)]
            if terms[0] >= 1 and all(t in S for t in terms[:-1]):
                ok = False
                break
        if ok:
            # interior: n = a + i*d for some i<k-1, others admitted
            for i in range(1, k - 1):
                for d in range(1, N + 1):
                    terms = [n + (j - i) * d for j in range(k)]
                    if terms[0] >= 1 and terms[-1] <= N and all(
                            t in S for t in terms if t != n):
                        ok = False
                        break
                if not ok:
                    break
        if ok:
            admitted.append(n)
            S.add(n)
    assert contains_k_ap(admitted, k) is None
    return admitted


def r_k_bruteforce(N: int, k: int = 3) -> int:
    """Exact r_k(N) by exhaustive search; small N only (guarded)."""
    if N > 22:
        raise ValueError("brute force guard: N <= 22")
    best = 0
    for r in range(N, 0, -1):
        for combo in combinations(range(1, N + 1), r):
            if contains_k_ap(combo, k) is None:
                return r
    return best


def residue_profile(s: Sequence[int], p: int) -> Dict[int, int]:
    """Counts per residue class mod p (the doc's modular lens, exact)."""
    return dict(sorted(Counter(x % p for x in s).items()))


# ======================================================================
# 67 Quantum Mechanics textbook: DECLARED-NO-MECHANISM (Wave 0
# 2026-12-23). Invented UnitaryDenseMix/commutator stub deleted;
# see DECLARATIONS[67]. No code, no flag, zero coverage.
# ======================================================================


# ======================================================================
# 68 CETI: zero-common-ground bootstrap codec (harness protocol eval).
# Prime attention train + raster bitmap whose dimensions are recoverable
# from factorisation (1271 = 31x41 in the doc). Exact encode/decode;
# replaces the deleted mock-telemetry sidecar with a real, testable
# handshake primitive. No 'universal communication' claim.
# ======================================================================
def _primes_upto(n: int) -> List[int]:
    sieve = [True] * (n + 1)
    out = []
    for i in range(2, n + 1):
        if sieve[i]:
            out.append(i)
            sieve[i * i::i] = [False] * len(sieve[i * i::i])
    return out


def prime_attention_train(count: int) -> List[int]:
    """Unary pulse trains 1,2,3,... then primes (doc p.3): returns pulse
    counts [1,2,3, 2,3,5,7,...] -- recognisable with no shared codebook."""
    if count < 1:
        raise ValueError("count >= 1")
    primes, n = [], 2
    while len(primes) < count:
        if all(n % p for p in range(2, int(n ** 0.5) + 1)):
            primes.append(n)
        n += 1
    return [1, 2, 3] + primes


def raster_factorisations(nbits: int) -> List[Tuple[int, int]]:
    """All (rows, cols) with rows*cols=nbits, rows<=cols, both >1.
    Semiprime bit-counts (1271=31x41) give exactly one candidate pair --
    that uniqueness is the doc's self-describing-dimension trick."""
    return [(r, nbits // r) for r in range(2, int(nbits ** 0.5) + 1)
            if nbits % r == 0]


def raster_encode(grid: Sequence[Sequence[int]]) -> List[int]:
    rows, cols = len(grid), len(grid[0])
    if any(len(r) != cols for r in grid) or any(v not in (0, 1)
                                                for r in grid for v in r):
        raise ValueError("grid must be rectangular binary")
    return [int(v) for r in grid for v in r]


def raster_decode(bits: Sequence[int], rows: int, cols: int) -> List[List[int]]:
    if rows * cols != len(bits):
        raise ValueError("rows*cols must equal bit count")
    return [list(bits[i * cols:(i + 1) * cols]) for i in range(rows)]


# ======================================================================
# 86 Executive Summary formula bank: exact AI/ML + info-theory formulas
# as eval/loss primitives with analytic gradients. Compilation is not
# derivation; each formula stands on its own definition + test.
# ======================================================================
def shannon_entropy(p: torch.Tensor, base: float = math.e) -> torch.Tensor:
    """H = -sum p log p (0 log 0 := 0), last dim."""
    if (p < 0).any():
        raise ValueError("probabilities must be >= 0")
    lp = torch.where(p > 0, torch.log(p.clamp_min(1e-300)),
                     torch.zeros_like(p))
    return -(p * lp).sum(-1) / math.log(base)


def kl_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """D_KL(P||Q) = sum p log(p/q), nats, last dim. q=0<p => +inf."""
    lp = torch.where(p > 0, torch.log(p.clamp_min(1e-300)),
                     torch.zeros_like(p))
    lq = torch.log(q.clamp_min(1e-300))
    return (p * (lp - lq)).sum(-1)


def mutual_information(joint: torch.Tensor) -> torch.Tensor:
    """I(X;Y) = sum p(x,y) log[p(x,y)/(p(x)p(y))], nats."""
    px, py = joint.sum(-1, keepdim=True), joint.sum(-2, keepdim=True)
    indep = px @ py if joint.dim() == 2 else px * py
    return kl_divergence(joint.reshape(-1), indep.reshape(-1))


def cross_entropy_from_logits(logits: torch.Tensor,
                              targets: torch.Tensor) -> torch.Tensor:
    """L_CE = -sum y_i ln yhat_i, mean over batch. Analytic grad wrt
    logits is (softmax - y)/N -- tested exactly."""
    return F.cross_entropy(logits, targets)


def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor,
                                 V: torch.Tensor) -> torch.Tensor:
    """softmax(QK^T/sqrt(d_k)) V -- dense over all keys, no masking here."""
    return F.softmax(Q @ K.transpose(-2, -1) / math.sqrt(Q.shape[-1]),
                     dim=-1) @ V


def sample_covariance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """(1/n) sum (x-xbar)(y-ybar) as printed in the doc (population form)."""
    return ((x - x.mean()) * (y - y.mean())).mean()


def gaussian_logpdf(x: torch.Tensor, mu: float, var: float) -> torch.Tensor:
    if var <= 0:
        raise ValueError("var > 0")
    return -0.5 * (math.log(2 * math.pi * var) + (x - mu) ** 2 / var)


def bellman_residual(q: torch.Tensor, r: torch.Tensor, gamma: float,
                     q_next_max: torch.Tensor) -> torch.Tensor:
    """Q(s,a) - [r + gamma * max_a' Q(s',a')] elementwise residual."""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma in [0,1]")
    return q - (r + gamma * q_next_max)


class FormulaAuxLoss(nn.Module):
    """Flag-gated aux: coeff 0 at init => exact no-op on total loss.
    kind in {entropy, kl}: regulariser over a distribution the caller
    supplies (e.g. dense-pull weights); enabling moves loss + grads."""

    def __init__(self, kind: str = "entropy", coeff: float = 0.0,
                 enabled: bool = False):
        super().__init__()
        if kind not in ("entropy", "kl"):
            raise ValueError(kind)
        self.kind, self.enabled = kind, enabled
        self.coeff = nn.Parameter(torch.tensor(float(coeff)))

    def forward(self, p: torch.Tensor,
                q: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.enabled:
            return torch.zeros((), dtype=p.dtype)
        val = (shannon_entropy(p).mean() if self.kind == "entropy"
               else kl_divergence(p, q).mean())
        return self.coeff * val


# ======================================================================
# 119 Quantum Theory textbook (Woit): DECLARED-NO-MECHANISM (Wave 0
# 2026-12-23). Invented projection/Born/expectation/Pauli stub
# deleted; see DECLARATIONS[119]. No code, no flag, zero coverage.
# ======================================================================


# ======================================================================
# 138 ACE v4.2 deck: File-7 quarantine + multi-gate veto, harness/memory.
# Versioned read-only quarantined store, gated promotion, rollback.
# Selective activation from the deck is REJECTED (dense-pull conflict):
# every gate is evaluated on every item, any veto returns it.
# ======================================================================
class QuarantineStore:
    """Identity = no-write default: writes land in quarantine only;
    promotion to live requires all gates pass; rollback restores the
    exact prior live snapshot. Quarantined entries are read-only."""

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._live: Dict[str, str] = {}
        self._quarantine: Dict[str, str] = {}
        self._snapshots: List[Dict[str, str]] = []

    def write_quarantine(self, key: str, value: str) -> None:
        if key in self._quarantine:
            raise ValueError(f"quarantined {key!r} is read-only")
        self._quarantine[key] = value

    def promote(self, key: str,
                gates: Sequence[Callable[[str, str], bool]]) -> Dict[str, object]:
        """All gates evaluated (dense); any veto blocks promotion."""
        if not self.enabled:
            return {"promoted": False, "reason": "disabled (identity)"}
        value = self._quarantine[key]  # KeyError loud
        verdicts = [bool(g(key, value)) for g in gates]
        if not all(verdicts):
            return {"promoted": False, "verdicts": verdicts,
                    "reason": "vetoed"}
        self._snapshots.append(dict(self._live))
        self._live[key] = value
        del self._quarantine[key]
        return {"promoted": True, "verdicts": verdicts}

    def rollback(self) -> bool:
        if not self._snapshots:
            return False
        self._live = self._snapshots.pop()
        return True

    @property
    def live(self) -> Dict[str, str]:
        return dict(self._live)


# ======================================================================
# 155 Virality Paradox: EEG sonification mapping, JDXX scope ONLY
# (outside LM graph/telemetry per map). Exact documented mappings:
# amplitude/power -> pitch (log), band -> register, energy -> volume,
# period -> duration, inter-listener synchrony = correlation.
# Artistic mapping choices; no neural-synchrony optimisation claim.
# ======================================================================
_BAND_BASE_MIDI = {"delta": 36, "theta": 48, "alpha": 60,
                   "beta": 72, "gamma": 84}


def eeg_band_to_midi(band: str, power: float,
                     power_ref: float = 1.0) -> float:
    """Log-power pitch offset within the band's register: +12 semitones
    per 10x power above reference, clamped to the register octave."""
    if band not in _BAND_BASE_MIDI or power <= 0 or power_ref <= 0:
        raise ValueError("known band and positive powers required")
    offset = 12.0 * math.log10(power / power_ref)
    return _BAND_BASE_MIDI[band] + max(0.0, min(11.0, offset))


def midi_to_hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def energy_to_velocity(energy: float, energy_max: float) -> int:
    """Linear energy -> MIDI velocity 1..127, clamped, exact endpoints."""
    if energy_max <= 0:
        raise ValueError("energy_max > 0")
    return max(1, min(127, round(127 * energy / energy_max)))


def period_to_duration_s(freq_hz: float) -> float:
    if freq_hz <= 0:
        raise ValueError("freq > 0")
    return 1.0 / freq_hz


def inter_listener_synchrony(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pearson correlation of two listeners' response series -- the
    doc's synchrony quantity, computed exactly; predicting virality
    from it is the doc's cited claim, not asserted here."""
    a_c, b_c = a - a.mean(), b - b.mean()
    denom = a_c.norm() * b_c.norm()
    if float(denom) == 0.0:
        raise ValueError("constant series: synchrony undefined")
    return (a_c @ b_c) / denom


# ======================================================================
# 156 Podcast transcript: DECLARED-NO-MECHANISM (Wave 0 2026-12-23).
# Invented GlobalGainModulator stub deleted; see DECLARATIONS[156].
# No code, no flag, zero coverage.
# ======================================================================


# ======================================================================
# 158 Unit distances: exact counting for Erdős-lane eval ONLY.
# nu(P) = #unordered unit-distance pairs; soft differentiable count for
# embedding-geometry eval. NOT a proof checker: the doc's Theorem 1.1
# (nu(n) >= n^{1+delta} i.o.) is cited, never 'verified' by ratio tests
# (the invented sidecar checker stays removed).
# ======================================================================
def unit_distance_count(points: Sequence[Tuple[float, float]],
                        tol: float = 1e-9) -> int:
    """Exact nu(P) by O(n^2) pairwise distances."""
    n = 0
    for (x1, y1), (x2, y2) in combinations(points, 2):
        if abs(math.hypot(x1 - x2, y1 - y2) - 1.0) <= tol:
            n += 1
    return n


def soft_unit_distance_count(points: torch.Tensor,
                             sigma: float = 0.05) -> torch.Tensor:
    """Differentiable surrogate: sum_{i<j} exp(-(d_ij-1)^2/(2 sigma^2)).
    -> exact count as sigma->0 for points in general position wrt tol.
    Gradient wrt points is analytic via autograd (tested vs finite diff)."""
    if sigma <= 0:
        raise ValueError("sigma > 0")
    d = torch.cdist(points, points)
    iu = torch.triu_indices(len(points), len(points), offset=1)
    dij = d[iu[0], iu[1]]
    return torch.exp(-((dij - 1.0) ** 2) / (2 * sigma ** 2)).sum()


def unit_distance_bounds(n: int) -> Dict[str, float]:
    """Reference scales from the doc: elementary O(n^{3/2}), best upper
    O(n^{4/3}) (Spencer-Szemeredi-Trotter/Szekely), Erdos conjectured
    n^{1+C/log log n} -- disproved by Theorem 1.1. Scales only, the
    hidden constants are NOT supplied by the doc and not invented."""
    if n < 3:
        raise ValueError("n >= 3")
    return {"n": float(n), "n_4_3_scale": n ** (4 / 3),
            "n_3_2_scale": n ** 1.5,
            "erdos_exponent": 1.0 + 1.0 / math.log(math.log(n))}
