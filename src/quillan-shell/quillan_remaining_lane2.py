#!/usr/bin/env python3
"""Remaining lane 2: DIRECT implementations for JD-own map rows
124,126,127,128,129,131,132,134,135,136,137,139,140,141,142,143,145,150,154.

Build-tree only; not wired into oni/runner; no pack/sidecar blended.
Bindings: dense-pull all-34 wherever council experts appear (softmax
pull >0 for every expert, no top-k/token skipping); model-facing
pieces flag-gated and identity-at-init (zero-init gate/bias/amplitude).
Already direct elsewhere, only missing pieces added here:
 124 quillan_p3_harness.StructuredDeliberation (single-tau machine);
     here the paper's exact s0..s6 FSM, tau_v/tau_a, ledger schema,
     Halt rule and accuracy-per-FLOP accounting incl. discarded cost.
 126 dense_pull embodied in oni (router_mode default) + pull losses in
     quillan_dense_pull; here missing wave modulation + Jaccard filter.
 129 TristackLoop/deliberate embodied; here the extracted loop
     parameters (RCI<=5, conf<0.90 trigger, WoT>=20, 9-vector prism).
 150 quillan_p3_harness.TokenBudgetGate (commit budget, split
     counters); here Eq.1 phantom-acceleration + mmap-spill policy.
Declared-none (no concrete mechanism in source; implementing would
invent it): 127, 154, plus Wave 0 (2026-12-23) invented-stub
deletions 128/131/136 -- see DECLARED_NONE. Image-only rows
132/135 implement only the concrete thresholds/mechanisms
recorded in the map entries' visual read, flagged as such.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import torch
import torch.nn as nn
import torch.nn.functional as F

N_COUNCIL = 34
DECLARED_NONE = {
    127: "claim deck, 488 words, no equations/hyperparams/results "
         "(entry 07); allocation is top-4 sparse 3.0B, conflicts "
         "dense-pull/scale-in; nothing concrete to implement",
    154: "image-only deck, 0 extracted words (15B text); TurboQuant "
         "named with no codebook/bits/error bound, PMP/phase-"
         "transition unformalized (entry 07); specifying it here "
         "would invent the algorithm",
    128: "AGI Cognitive Symphony: image-only deck; truth-tier "
         "thresholds/ECE/temperature stub was invented attribution "
         "(no mechanism text in source). Wave 0 (2026-12-23) deleted; "
         "declared-no-mechanism. Calibration, if wanted, needs its "
         "own JD design + held-out ECE evidence.",
    131: "Quillan v4.2 Parliament of Minds: image-only deck; Belnap "
         "FOUR + MoralParliament stub was a canonical formalization "
         "chosen by the lane, not a mechanism in the source. Wave 0 "
         "(2026-12-23) deleted; declared-no-mechanism. Council vote "
         "is dense-pull in oni, not this deck's coverage.",
    136: "Next Gen Agentic Behavior announcement: announcement row, "
         "no mechanism. E_ICE/Landauer/Lee-Mach6 stub deleted Wave 0 "
         "(2026-12-23); declared-no-mechanism. The real governor is "
         "LeeMach6Governor in quillan_v5_4_oni (JD canon), and "
         "e_ice_penalty under 122 in quillan_remaining_lane1 -- "
         "neither is this announcement's coverage.",
}

def _pull34(pull):
    if pull.shape[-1] != N_COUNCIL:
        raise ValueError(f"dense-pull binding: last dim must be 34, got {pull.shape[-1]}")
    return pull

# ---------------------------------------------------------------- [124]
class StructuredDeliberationProtocol:
    """[124] exact FSM S={s0 perceive,s1 hypothesize,s2 verify,
    s3 challenge,s4 backtrack,s5 synthesize,s6 emit}; evidence tuple
    (c,v,a); s2->s3 iff c>=tau_v else s2->s4; Halt iff exists verified
    h with agreement(h)>=tau_a, or backtrack budget b==0 (emit
    best-surviving, flagged insufficient). Ledger rows carry
    (h,status,agreement,contradictions). Cost counts ALL tokens
    including discarded branches (accuracy-per-FLOP denominator)."""
    STATES = ("perceive", "hypothesize", "verify", "challenge",
              "backtrack", "synthesize", "emit")
    def __init__(self, tau_v=0.7, tau_a=0.67, backtrack_budget=3, enabled=True):
        self.tau_v, self.tau_a, self.enabled = tau_v, tau_a, enabled
        self.b_max = backtrack_budget
        self.ledger, self.trace, self.total_cost = [], [], 0
    def _go(self, state):
        self.trace.append(state); return state
    def run(self, hypothesize, verify, challenge, synthesize):
        """Callables return (value, tokens). verify(h)->((c,v),tok);
        challenge(h)->((concurs:bool,contradiction|None),tok)."""
        if not self.enabled:  # identity pass-through: single synthesis
            ans, tok = synthesize([])
            return {"answer": ans, "halt": "disabled", "ledger": [],
                    "trace": ["emit"], "total_cost": tok,
                    "insufficient_confidence": False}
        b = self.b_max
        self._go("perceive")
        while True:
            self._go("hypothesize")
            h, tok = hypothesize(list(self.ledger)); self.total_cost += tok
            row = {"h": h, "status": "active", "agreement": 0.0,
                   "contradictions": [], "passes": 0, "concurs": 0}
            self.ledger.append(row)
            self._go("verify")
            (c, v), tok = verify(h); self.total_cost += tok
            row["passes"] += 1; row["concurs"] += int(bool(v))
            if c >= self.tau_v and v:
                row["status"] = "verified"
                self._go("challenge")
                (concurs, contradiction), tok = challenge(h)
                self.total_cost += tok
                row["passes"] += 1; row["concurs"] += int(bool(concurs))
                if contradiction:
                    row["contradictions"].append(contradiction)
                    row["status"] = "contradicted"
            else:
                row["status"] = "rejected"
            row["agreement"] = row["concurs"] / row["passes"]
            verified = [r for r in self.ledger if r["status"] == "verified"]
            if any(r["agreement"] >= self.tau_a for r in verified):
                self._go("synthesize")
                ans, tok = synthesize(verified); self.total_cost += tok
                self._go("emit")
                return {"answer": ans, "halt": "agreement",
                        "ledger": self.ledger, "trace": self.trace,
                        "total_cost": self.total_cost,
                        "insufficient_confidence": False}
            if b == 0:
                self._go("synthesize")
                pool = verified or self.ledger
                ans, tok = synthesize(pool); self.total_cost += tok
                self._go("emit")
                return {"answer": ans, "halt": "budget_exhausted",
                        "ledger": self.ledger, "trace": self.trace,
                        "total_cost": self.total_cost,
                        "insufficient_confidence": True}
            b -= 1; self._go("backtrack")

def accuracy_per_flop(correct, total_cost):
    """[124] Accuracy@1 per total generation cost incl. discarded."""
    if total_cost <= 0: raise ValueError("total_cost>0")
    return (sum(correct) / len(correct)) / total_cost

# ---------------------------------------------------------------- [126]
class WaveModulation(nn.Module):
    """[126] §3.5 wave modulation h*(1+alpha*sin(omega*t+phi)) for
    phase-sync communication. alpha zero-init => exact identity."""
    def __init__(self, d_model, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.alpha = nn.Parameter(torch.zeros(d_model))
        self.omega = nn.Parameter(torch.ones(d_model))
        self.phi = nn.Parameter(torch.zeros(d_model))
    def forward(self, h, t=0.0):
        if not self.enabled: return h
        return h * (1.0 + self.alpha * torch.sin(self.omega * t + self.phi))

def jaccard(a, b):
    """[126] §3.7 Jaccard lexical diversity: |A n B| / |A u B|."""
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0

def jaccard_diversity_filter(clones, max_similarity=0.8):
    """Keep clones whose token-set Jaccard vs every kept clone is
    <= max_similarity (inter-clone diversity enforcement)."""
    kept = []
    for c in clones:
        if all(jaccard(c, k) <= max_similarity for k in kept):
            kept.append(c)
    return kept

# ---------------------------------------------------------------- [128]
# DECLARED-NO-MECHANISM (Wave 0 2026-12-23): invented truth-tier/
# ECE/TemperatureScaler stub deleted; see DECLARED_NONE[128].

# ---------------------------------------------------------------- [129]
@dataclass
class SamuraiLoopController:
    """[129] extracted loop parameters (entry 09 fix spec): 9-vector
    prism -> WoT >=20 branches -> 34 council -> gate -> collapse;
    RCI recurse max 5 rounds, confidence <0.90 triggers RCI.
    Superseded strings (Top-3, 3.32B, capacity clipping) NOT used."""
    rci_max: int = 5
    confidence_trigger: float = 0.90  # TODO-gate: threshold only — must read measured confidence signal, no placeholder confidence (JD Dec 24 2026)
    wot_min_branches: int = 20
    prism_vectors: int = 9
    log: list = field(default_factory=list)
    def should_recurse(self, confidence, round_idx):
        go = confidence < self.confidence_trigger and round_idx < self.rci_max
        self.log.append({"round": round_idx, "confidence": confidence,
                         "recurse": go})
        return go
    def check_branches(self, n_branches):
        if n_branches < self.wot_min_branches:
            raise ValueError(f"WoT branches {n_branches} < {self.wot_min_branches}")
        return True
    def prism_shard(self, items):
        """Shard items round-robin into exactly 9 prism vectors."""
        shards = [[] for _ in range(self.prism_vectors)]
        for i, it in enumerate(items): shards[i % self.prism_vectors].append(it)
        return shards

# ---------------------------------------------------------------- [131]
# DECLARED-NO-MECHANISM (Wave 0 2026-12-23): invented Belnap/
# MoralParliament stub deleted; see DECLARED_NONE[131].

# ---------------------------------------------------------------- [132]
# Image-only deck; per-persona flaws from entry 07 visual read.
PERSONA_FLAWS = {"praxis": "over-optimizes", "echo": "over-weights past",
                 "warden": "obstructs", "kaido": "sacrifices depth"}
class PersonaFlawPriors(nn.Module):
    """[132] persona-flaw trade-offs as pull-logit prior modulation
    only: pull=softmax(logits+prior), prior zero-init => identity.
    All 34 pull >0 always (dense). Floor check = map gate."""
    def __init__(self, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.prior = nn.Parameter(torch.zeros(N_COUNCIL))
    def forward(self, pull_logits):
        _pull34(pull_logits)
        if not self.enabled: return torch.softmax(pull_logits, dim=-1)
        return torch.softmax(pull_logits + self.prior, dim=-1)
    @staticmethod
    def min_pull_share(pull):
        return pull.mean(dim=tuple(range(pull.dim() - 1))).min()

# ---------------------------------------------------------------- [134]
class VigilIsolationGate:
    """[134] concrete thresholds only: E_ICE floor 0.82 enforced;
    C19-VIGIL isolation until cooperation >=0.92. Rest of the
    deliverable (4.57B/Top-4 config) is superseded prompt packaging,
    declared not implemented."""
    E_ICE_FLOOR = 0.82
    COOPERATION_RELEASE = 0.92
    def __init__(self, enabled=True):
        self.enabled, self.isolated, self.log = enabled, False, []
    def step(self, e_ice, cooperation):
        if not self.enabled: return {"isolated": False, "e_ice_ok": True}
        e_ice_ok = e_ice >= self.E_ICE_FLOOR
        if not e_ice_ok: self.isolated = True
        if self.isolated and cooperation >= self.COOPERATION_RELEASE and e_ice_ok:
            self.isolated = False
        rec = {"isolated": self.isolated, "e_ice_ok": e_ice_ok,
               "e_ice": e_ice, "cooperation": cooperation}
        self.log.append(rec); return rec

# ---------------------------------------------------------------- [135]
# Image-only deck; paraconsistent quarantine from entry 07 visual read.
class ParaconsistentQuarantineStore:
    """[135] contradictory entries are quarantined, not overwritten
    and not allowed to poison the main store; snapshot/rollback is
    byte-exact. LHP elicitation itself is prompt policy, declared
    not a model mechanism."""
    def __init__(self):
        self.main, self.quarantine = {}, {}
    def put(self, key, value: bytes, contradicts=False):
        if contradicts and key in self.main and self.main[key] != value:
            self.quarantine.setdefault(key, []).append(value)
            return "quarantined"
        self.main[key] = value; return "stored"
    def snapshot(self):
        return ({k: bytes(v) for k, v in self.main.items()},
                {k: [bytes(x) for x in v] for k, v in self.quarantine.items()})
    def rollback(self, snap):
        self.main = {k: bytes(v) for k, v in snap[0].items()}
        self.quarantine = {k: [bytes(x) for x in v] for k, v in snap[1].items()}

def identity_anchor_ce(logits, anchor_ids):
    """[135] identity-anchor cross-entropy probe (pre/post continual
    update comparison metric; entry verification test)."""
    return F.cross_entropy(logits, anchor_ids)

# ---------------------------------------------------------------- [136]
# DECLARED-NO-MECHANISM (Wave 0 2026-12-23): invented E_ICE/
# Landauer/Lee-Mach6 stub deleted; see DECLARED_NONE[136]. Real
# governor: quillan_v5_4_oni.LeeMach6Governor (JD canon).

# ---------------------------------------------------------------- [137]
class DenseConsensusGate:
    """[137] supermajority >=67% over ALL 34 (template's Top-4
    routers rejected as skipping); recursion cap 12; compaction
    trigger L>4096 reported only -- no tokens dropped here."""
    def __init__(self, threshold=0.67, recursion_cap=12, enabled=True):
        self.threshold, self.cap, self.enabled = threshold, recursion_cap, enabled
    def consensus(self, pull, agree):
        """pull-weighted agreement fraction; pull must cover 34."""
        _pull34(pull); _pull34(agree)
        frac = (pull * agree).sum(-1) / pull.sum(-1)
        return frac, bool((frac >= self.threshold).all()) if self.enabled else True
    def recursion_ok(self, depth): return depth <= self.cap
    @staticmethod
    def compaction_trigger(seq_len): return seq_len > 4096
def label_template_placeholders(text):
    """[137] {{...}} status values are TEMPLATE placeholders, never
    metrics: returns them explicitly labeled."""
    import re
    return [{"placeholder": m, "kind": "TEMPLATE_NOT_METRIC"}
            for m in re.findall(r"\{\{[^}]+\}\}", text)]

# ---------------------------------------------------------------- [139]
def label_extrapolated_rows(rows, factor=4.69, tol=0.02):
    """[139] Table-1 mechanism: row is extrapolated (not measured)
    if claimed ~= base*factor within tol, or uncapped claim >100%.
    rows: [{model, base, claimed}]."""
    out = []
    for r in rows:
        ratio = r["claimed"] / r["base"] if r["base"] else float("inf")
        extrapolated = abs(ratio - factor) / factor <= tol or r["claimed"] > 100.0
        out.append({**r, "ratio": ratio,
                    "label": "extrapolated" if extrapolated else "measured_or_other"})
    return out

class MemoryIsolation:
    """[139] safe memory isolation: named segments; a reader may
    read only its own segment (cross-segment read denied)."""
    def __init__(self):
        self.segments = {}
    def write(self, segment, key, value):
        self.segments.setdefault(segment, {})[key] = value
    def read(self, reader_segment, segment, key):
        if reader_segment != segment:
            raise PermissionError(f"isolation: {reader_segment} cannot read {segment}")
        return self.segments[segment][key]

# ---------------------------------------------------------------- [140]
REACTIVE_STEPS = ("input_analysis", "council_activation",
    "initial_deliberation", "cross_validation", "ethical_review",
    "quality_assessment", "synthesis", "final_validation",
    "tree_of_thought", "reasoning_chain", "micro_swarm_refinement",
    "output_finalization")
class ReactiveLoop:
    """[140] 12-step reactive human-in-loop FSM; ethical_review may
    veto (path rejected, loop stops); human checkpoint callback at
    synthesis. Disabled => direct pass-through (identity)."""
    def __init__(self, enabled=True):
        self.enabled, self.trace = enabled, []
    def run(self, step_fn, human_checkpoint=None):
        """step_fn(step, state)->state; ethical_review state may set
        state['veto']=True."""
        if not self.enabled:
            return {"state": step_fn("output_finalization", {}),
                    "trace": ["output_finalization"], "vetoed": False}
        state = {}
        for step in REACTIVE_STEPS:
            self.trace.append(step)
            state = step_fn(step, state)
            if step == "ethical_review" and state.get("veto"):
                return {"state": state, "trace": self.trace, "vetoed": True}
            if step == "synthesis" and human_checkpoint is not None:
                if not human_checkpoint(state):
                    return {"state": state, "trace": self.trace,
                            "vetoed": False, "human_halted": True}
        return {"state": state, "trace": self.trace, "vetoed": False}

# ---------------------------------------------------------------- [141]
def stability_index(emb_a, emb_b):
    """[141] Stability Index: embedding cosine across sessions."""
    return F.cosine_similarity(emb_a, emb_b, dim=-1)
def emergence_score(unpredictable, coherent):
    """[141] rate of unpredictable-yet-coherent responses."""
    u, c = torch.as_tensor(unpredictable, dtype=torch.float64), \
        torch.as_tensor(coherent, dtype=torch.float64)
    return (u * c).mean()
def user_perception_rate(perceived):
    """[141] fraction of sessions self-tagged as perceiving."""
    return torch.as_tensor(perceived, dtype=torch.float64).mean()

# ---------------------------------------------------------------- [142]
def kl_divergence(p, q):
    """[142] D_KL(P||Q) = sum_i P(i) log(P(i)/Q(i)), exact."""
    return (p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum(-1)
class KLHumilityGate(nn.Module):
    """[142] Conf = sigmoid(-alpha * D_KL(P||Q)); alpha via softplus
    of zero-init raw => alpha=ln2 at init; flag off => Conf=1
    (identity: no confidence reduction). Extra RCI round decision
    is budget-capped by caller-supplied cap."""
    def __init__(self, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.raw_alpha = nn.Parameter(torch.zeros(1))
    @property
    def alpha(self): return F.softplus(self.raw_alpha)
    def forward(self, p, q):
        if not self.enabled: return torch.ones_like(p[..., 0])
        return torch.sigmoid(-self.alpha * kl_divergence(p, q))
    def needs_extra_round(self, p, q, rounds_used, round_cap, conf_floor=0.5):
        return bool(self.forward(p, q).min() < conf_floor
                    and rounds_used < round_cap)

class BeliefMDPArbitration:
    """[142] stochastic PMP (partially Markovian process) action
    selection: exact belief update b'(s') prop. O(o|s',a) *
    sum_s T(s'|s,a) b(s); one-step-lookahead Q(b,a)=r(b,a)+
    gamma*sum_o P(o|b,a) V(b_{a,o})."""
    def __init__(self, T, O, R, gamma=0.95):
        # T[s,a,s'], O[s',a,o], R[s,a]
        self.T, self.O, self.R, self.gamma = T, O, R, gamma
    def belief_update(self, b, a, o):
        pred = b @ self.T[:, a, :]              # (s',)
        post = pred * self.O[:, a, o]
        return post / post.sum()
    def obs_prob(self, b, a):
        pred = b @ self.T[:, a, :]
        return pred @ self.O[:, a, :]           # (o,)
    def q_values(self, b, value_fn):
        qs = []
        for a in range(self.R.shape[1]):
            r = float(b @ self.R[:, a])
            po = self.obs_prob(b, a)
            future = sum(float(po[o]) * value_fn(self.belief_update(b, a, o))
                         for o in range(len(po)) if po[o] > 0)
            qs.append(r + self.gamma * future)
        return qs
    def act(self, b, value_fn):
        qs = self.q_values(b, value_fn)
        return max(range(len(qs)), key=lambda a: qs[a]), qs

class MemoryPruneRollback:
    """[142] episodic gating: memories with low predictive value
    are pruned, not overwritten -- prune moves to archive and a
    snapshot rollback restores byte-exact state."""
    def __init__(self):
        self.store, self.archive = {}, {}
    def put(self, key, value: bytes, predictive_value):
        self.store[key] = (value, predictive_value)
    def prune(self, min_predictive_value):
        pruned = [k for k, (_, v) in self.store.items()
                  if v < min_predictive_value]
        for k in pruned: self.archive[k] = self.store.pop(k)
        return pruned
    def snapshot(self):
        return (dict(self.store), dict(self.archive))
    def rollback(self, snap):
        self.store, self.archive = dict(snap[0]), dict(snap[1])

# ---------------------------------------------------------------- [143]
def audit_eval_sheet(rows):
    """[143] every % needs checkpoint, n, dataset, date, log;
    Track-A (harness-on-third-party) must be labeled adjacent;
    factor-extrapolated rows flagged. Returns orphan list."""
    required = ("checkpoint", "n", "dataset", "date", "log")
    orphans = []
    for r in rows:
        missing = [k for k in required if not r.get(k)]
        if r.get("track") == "A" and not r.get("track_a_labeled"):
            missing.append("track_a_label")
        if r.get("extrapolated") and not r.get("extrapolation_labeled"):
            missing.append("extrapolation_label")
        if missing: orphans.append({"row": r.get("name"), "missing": missing})
    return {"orphans": orphans, "pass": not orphans}

# ---------------------------------------------------------------- [145]
class KuramotoDQSO(nn.Module):
    """[145] Eq.11 dtheta_i/dt = omega_i + (K/N) sum_j c_j
    sin(theta_j-theta_i+phi_bias); consensus weighted by field
    energy/confidence c_j. K zero-init => phases drift at omega
    only (identity coupling at init)."""
    def __init__(self, n=N_COUNCIL, enabled=True):
        super().__init__()
        self.enabled, self.n = enabled, n
        self.raw_k = nn.Parameter(torch.zeros(1))
        self.phi_bias = nn.Parameter(torch.zeros(1))
    def derivative(self, theta, omega, confidence):
        if not self.enabled: return omega
        diff = theta.unsqueeze(-2) - theta.unsqueeze(-1)  # theta_j-theta_i
        coupling = (confidence.unsqueeze(-2)
                    * torch.sin(diff + self.phi_bias)).sum(-1)
        return omega + (self.raw_k / self.n) * coupling
    def step(self, theta, omega, confidence, dt=0.1):
        return theta + dt * self.derivative(theta, omega, confidence)
    @staticmethod
    def order_parameter(theta):
        """Phase coherence |mean exp(i theta)| in [0,1]."""
        return torch.abs(torch.exp(1j * theta.to(torch.complex128)).mean(-1))

class AffinityCapacityDensePull(nn.Module):
    """[145] Eq.12 r_i = exp((s_i*A_i - C_i)/tau)/sum_j ... over
    ALL 34 (dense; capacity term is a logit penalty, never a drop).
    A=1, C=0 at init => r = softmax(s/tau) exactly."""
    def __init__(self, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.log_affinity = nn.Parameter(torch.zeros(N_COUNCIL))
        self.capacity = nn.Parameter(torch.zeros(N_COUNCIL))
    def forward(self, scores, tau=1.0):
        _pull34(scores)
        if not self.enabled: return torch.softmax(scores / tau, dim=-1)
        logits = (scores * self.log_affinity.exp() - self.capacity) / tau
        return torch.softmax(logits, dim=-1)

def dvve_free_energy(q, p, p_eth, log_p_o, beta=1.0):
    """[145] Eq.15 F_Q = KL[q||p] - ln p(o) + beta*KL[q||p_eth]."""
    return kl_divergence(q, p) - log_p_o + beta * kl_divergence(q, p_eth)

PRE_OUTPUT_THRESHOLDS = {"logic": 0.95, "truth": 0.98, "clarity": 0.95,
                         "paradox": 0.92, "ethics": 1.00}
def pre_output_gate(scores, enabled=True):
    """[145] Phase-6 quality gates; ethics 100% is a hard stop."""
    if not enabled: return {"pass": True, "failed": [], "hard_stop": False}
    failed = [k for k, thr in PRE_OUTPUT_THRESHOLDS.items()
              if scores.get(k, 0.0) < thr]
    return {"pass": not failed, "failed": failed,
            "hard_stop": "ethics" in failed}

# ---------------------------------------------------------------- [150]
def phantom_aggregate_tps(s_tps, branching, multipliers):
    """[150] Eq.1 V_agg = S * sum_i (B_i * M_i) over experts --
    simulated branch steps, NEVER generated tokens."""
    if len(branching) != len(multipliers):
        raise ValueError("B and M per-expert lists must align")
    return s_tps * sum(b * m for b, m in zip(branching, multipliers))
def is_phantom(reported_tps, generated_tps, tol=0.2):
    """Phantom iff reported exceeds timed generated tps by >tol."""
    return reported_tps > generated_tps * (1.0 + tol)
class MmapSpillPolicy:
    """[150] no mmap/pagefile spill to removable/untrusted volumes;
    commit refused pre-allocation when it would spill."""
    def __init__(self, trusted_volumes):
        self.trusted = set(trusted_volumes)
    def check(self, volume, nbytes, ram_free_bytes):
        if nbytes > ram_free_bytes and volume not in self.trusted:
            raise MemoryError(
                f"spill of {nbytes}B to untrusted {volume} refused pre-allocation")
        return True
