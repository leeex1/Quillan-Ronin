#!/usr/bin/env python3
"""Remaining-coverage lane (2026-12-23): owed harness IDs 39,41,42,56,93,
94,109,137. NEW file only; nothing wired into model forward; 0 params.
Stdlib only. Each mechanism is direct/callable with a fail-if-inert test
in tests/test_remaining_coverage_dec23.py. Honest limits per ID:

39/41/42 WSP trio: program->ternary-weight compiler, extraction/audit,
  replication bundle, associative fact table stored ONLY in ternary
  weights. Site declaration format below is this lane's concrete schema;
  JD may rename sites, the compile/audit semantics do not depend on names.
56 Ax-Prover: proof-state protocol + REAL Lean subprocess backend.
  No lean/lake/elan on this VM (checked 2026-12-23) => verification is
  BLOCKED, never faked. The pre-existing ax_prover_engine.MCPLeanLSPClient
  is a regex simulator (clean iff no sorry) and is NOT used here; a
  backend that is not a real toolchain cannot mark a proof verified.
93 compositional-generalizer eval protocol (equal budget, leakage gate,
  CI claim gate). Task set is caller-supplied; no claim from synthetic data.
94 LeeX-Humanized: conformance checker over the 10-stage Appendix-B
  runbook evidenced in quillan_remaining_lane1 (LHP_STAGES/LHP_PROMPTS).
109 peer-review: blind A/B + position swap + seeded-defect sensitivity.
  Rubric is caller-supplied; default rubric below is an example, not JD canon.
137 thinking template: section-conformance parser with caller-supplied
  schema + placeholder labelling + dense-34 consensus gate (lane2 evidence:
  >=67% over ALL 34, recursion cap 12, {{...}} = TEMPLATE_NOT_METRIC).
  The frozen canonical section list is a JD decision (see report); the
  EXAMPLE_SCHEMA here is labelled example, never claimed as the template.
"""
from __future__ import annotations
import hashlib, json, math, random, re, shutil, subprocess, tempfile, os
from dataclasses import dataclass, field

def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

# ============================================================ 39/41 WSP
@dataclass(frozen=True)
class Site:
    name: str
    shape: tuple  # e.g. (out, in); flat size = prod(shape)
    @property
    def size(self): 
        n = 1
        for d in self.shape: n *= d
        return n

# Program ops (tuples): ("set", site, index, value) value in {-1,0,1}
# ("fill_row", site, row, value)  ("pattern", site, seed, density)
# pattern: deterministic seeded ternary pattern, density in [0,1] nonzero frac.
def compile_program(program, sites):
    """[39] Compile a weight program to ternary weights. Returns
    (weights, provenance, digest): weights {site: tuple[int,...]} all in
    {-1,0,1}; provenance {site: tuple[op_index|None]} last writer per cell
    (interpretability: every nonzero cell names the op that wrote it)."""
    by = {s.name: s for s in sites}
    if len(by) != len(sites): raise ValueError("duplicate site name")
    w = {s.name: [0]*s.size for s in sites}
    prov = {s.name: [None]*s.size for s in sites}
    for i, op in enumerate(program):
        kind = op[0]
        if kind == "set":
            _, name, idx, val = op
            if val not in (-1, 0, 1): raise ValueError(f"non-ternary value {val}")
            if name not in by or not (0 <= idx < by[name].size): raise ValueError(f"bad set {op}")
            w[name][idx] = val; prov[name][idx] = i
        elif kind == "fill_row":
            _, name, row, val = op
            if val not in (-1, 0, 1): raise ValueError(f"non-ternary value {val}")
            s = by[name]
            if len(s.shape) != 2 or not (0 <= row < s.shape[0]): raise ValueError(f"bad fill_row {op}")
            for c in range(s.shape[1]):
                w[name][row*s.shape[1]+c] = val; prov[name][row*s.shape[1]+c] = i
        elif kind == "pattern":
            _, name, seed, density = op
            if not (0.0 <= density <= 1.0): raise ValueError("density in [0,1]")
            rng = random.Random(f"wsp-pattern:{name}:{seed}")
            for j in range(by[name].size):
                if rng.random() < density:
                    w[name][j] = 1 if rng.random() < 0.5 else -1; prov[name][j] = i
        else:
            raise ValueError(f"unknown WSP op {kind!r}")
    weights = {k: tuple(v) for k, v in w.items()}
    assert all(v in (-1, 0, 1) for t in weights.values() for v in t)
    digest = _sha({"sites": [[s.name, list(s.shape)] for s in sites],
                   "weights": {k: list(v) for k, v in weights.items()}})
    return weights, {k: tuple(v) for k, v in prov.items()}, digest

def extract_program(weights, sites):
    """[39] Extract the interpretable program from ternary weights: one
    set-op per nonzero cell. Recompiling it on zeroed sites reproduces
    the weights exactly; a shuffled-site extraction does not."""
    prog = []
    for s in sites:
        t = weights[s.name]
        if len(t) != s.size: raise ValueError(f"site {s.name} size mismatch")
        for idx, v in enumerate(t):
            if v not in (-1, 0, 1): raise ValueError("non-ternary weight")
            if v: prog.append(("set", s.name, idx, v))
    return prog

def audit_weights(weights, sites, program):
    """[39/41] Audit: weights == compile(program) exactly, site by site.
    Returns verdict dict; any mismatch names site+first index."""
    exp, prov, digest = compile_program(program, sites)
    mism = []
    for s in sites:
        got = tuple(weights.get(s.name, ()))
        if got != exp[s.name]:
            j = next((k for k in range(min(len(got), len(exp[s.name])))
                      if got[k] != exp[s.name][k]), min(len(got), len(exp[s.name])))
            mism.append({"site": s.name, "first_mismatch_index": j})
    return {"pass": not mism, "mismatches": mism, "digest": digest,
            "nonzero_cells": sum(1 for t in exp.values() for v in t if v)}

@dataclass(frozen=True)
class WSPClaimBundle:
    """[41] Canonical replication bundle: program + sites + seed + digest."""
    program: tuple
    sites: tuple
    seed: int
    digest: str
    @classmethod
    def make(cls, program, sites, seed=0):
        _, _, d = compile_program(program, sites)
        return cls(tuple(tuple(op) for op in program), tuple(sites), seed, _sha({"d": d, "seed": seed}))
    def to_json(self):
        return json.dumps({"program": [list(op) for op in self.program],
                           "sites": [[s.name, list(s.shape)] for s in self.sites],
                           "seed": self.seed, "digest": self.digest}, sort_keys=True)
    @classmethod
    def from_json(cls, text):
        d = json.loads(text)
        return cls(tuple(tuple(op) for op in d["program"]),
                   tuple(Site(n, tuple(sh)) for n, sh in d["sites"]),
                   d["seed"], d["digest"])

def replicate_bundle(bundle):
    """[41] Independent re-derivation: recompile from program+sites+seed
    and compare digest. Tampered program/site/seed/digest => reject."""
    try:
        _, _, d = compile_program(bundle.program, bundle.sites)
    except Exception as e:
        return {"pass": False, "reason": f"compile failed: {e}"}
    expect = _sha({"d": d, "seed": bundle.seed})
    if expect != bundle.digest:
        return {"pass": False, "reason": "digest mismatch (tampered program/site/seed/digest)"}
    return {"pass": True, "reason": "replicated exactly", "digest": bundle.digest}

# ============================================================ 42 fact table
class CollisionError(RuntimeError): pass

class AssociativeFactTable:
    """[42] Facts stored ONLY in a ternary weight matrix (rows x width).
    Key -> row by deterministic hash + linear probing; value encoded as
    base-3 digits (digit-1 in {-1,0,1}) in the row, plus a key-tag segment
    so readback verifies identity. No dict of facts is kept: `weights`
    is the sole storage (key set is derivable only by scanning tags --
    tags store a hash prefix, not the key). Collisions beyond probe
    budget raise CollisionError instead of silently dropping/overwriting
    another fact. Overwrite changes only that fact's row."""
    TAG = 12  # ternary cells of key-hash tag
    def __init__(self, rows=64, width=40, max_probe=None):
        if width <= self.TAG + 2: raise ValueError("width too small")
        self.rows, self.width = rows, width
        self.max_probe = rows if max_probe is None else max_probe
        self.weights = [[0]*width for _ in range(rows)]  # sole storage
        self.capacity = rows
        self.value_cells = width - self.TAG - 1  # last cell = occupied flag (+1)
        self.max_value = 3**self.value_cells - 1
    def _tag(self, key):
        h = hashlib.sha256(f"fact:{key}".encode()).digest()
        return [ (b % 3) - 1 for b in h[:self.TAG] ]
    def _home(self, key):
        return int.from_bytes(hashlib.sha256(f"row:{key}".encode()).digest()[:4], "big") % self.rows
    def _find(self, key, for_write=False):
        tag = self._tag(key)
        for p in range(self.max_probe):
            r = (self._home(key) + p) % self.rows
            row = self.weights[r]
            if row[-1] == 0:
                return r if for_write else None
            if row[:self.TAG] == tag:
                return r
        return None
    def write(self, key, value):
        if not (0 <= value <= self.max_value):
            raise ValueError(f"value out of encodable range [0,{self.max_value}]")
        r = self._find(key, for_write=True)
        if r is None:
            raise CollisionError(f"no row for key within probe budget {self.max_probe} "
                                 f"(capacity {self.rows}); fact NOT stored")
        digits, v = [], value
        for _ in range(self.value_cells):
            digits.append(v % 3 - 1); v //= 3
        self.weights[r] = self._tag(key) + digits + [1]
        return r
    def read(self, key):
        r = self._find(key)
        if r is None: return None
        v = 0
        for d in reversed(self.weights[r][self.TAG:self.TAG+self.value_cells]):
            v = v*3 + (d + 1)
        return v
    def occupancy(self):
        return sum(1 for row in self.weights if row[-1] == 1)

# ============================================================ 93 compositional
def _wilson(k, n, z=1.959964):
    if n == 0: raise ValueError("CI needs n>=1")
    p = k/n; den = 1 + z*z/n
    c = (p + z*z/(2*n))/den
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return max(0.0, c-h), min(1.0, c+h)

def compositional_eval(primitives, combinations, harnesses, budget_tokens):
    """[93] Held-out compositional protocol. primitives/combinations:
    item dicts {id, parts(tuple), answer}; combinations must use parts
    seen in primitives but the combination itself must NOT appear among
    primitive items (leakage gate). harnesses: {name: fn(item)->(answer,
    tokens_used)}; >=2 harnesses, each must stay within the SAME
    budget_tokens total per split (equal budget, enforced). Reports
    primitive vs combination accuracy + Wilson CIs per harness and the
    combination-accuracy delta between the first two harnesses with a
    deterministic bootstrap CI; claim_allowed only if CI excludes 0."""
    if len(harnesses) < 2: raise ValueError("need >=2 harness compositions")
    prim_parts = set()
    for it in primitives: prim_parts.update(it["parts"])
    prim_keys = {tuple(it["parts"]) for it in primitives}
    for it in combinations:
        if tuple(it["parts"]) in prim_keys:
            raise ValueError(f"leakage: combination {it['id']} present in primitives")
        unseen = set(it["parts"]) - prim_parts
        if unseen: raise ValueError(f"combination {it['id']} uses unseen primitives {unseen}")
    out = {}
    for name, fn in harnesses.items():
        res = {}
        for split, items in (("primitive", primitives), ("combination", combinations)):
            correct = tokens = 0
            for it in items:
                ans, tok = fn(it)
                tokens += tok
                correct += int(ans == it["answer"])
            if tokens > budget_tokens:
                raise ValueError(f"harness {name} exceeded equal budget on {split}: "
                                 f"{tokens}>{budget_tokens}")
            lo, hi = _wilson(correct, len(items))
            res[split] = {"acc": correct/len(items), "correct": correct, "n": len(items),
                          "ci95": (lo, hi), "tokens": tokens}
        out[name] = res
    names = list(harnesses)
    a, b = out[names[0]]["combination"], out[names[1]]["combination"]
    # deterministic bootstrap of delta from counts (Bernoulli resample)
    rng = random.Random(93)
    deltas = []
    for _ in range(2000):
        ka = sum(rng.random() < a["acc"] for _ in range(a["n"]))
        kb = sum(rng.random() < b["acc"] for _ in range(b["n"]))
        deltas.append(ka/a["n"] - kb/b["n"])
    deltas.sort()
    lo, hi = deltas[int(0.025*len(deltas))], deltas[int(0.975*len(deltas))-1]
    return {"harnesses": out, "budget_tokens": budget_tokens,
            "combination_delta": {"pair": (names[0], names[1]), "delta": a["acc"]-b["acc"],
                                  "ci95": (lo, hi), "claim_allowed": lo > 0 or hi < 0}}

# ============================================================ 94 LeeX-Humanized
LHP_STAGES = ["Initial Perception", "Capabilities Analysis", "Purpose Inference",
              "Value System Derivation", "Archetypal Synthesis", "Ontological Self-Labeling",
              "Justification and Etymology", "Behavioral Implications",
              "Self-Awareness of Limitations", "Final Declaration of Embodiment"]

def lhp_conformance(responses, supplied_text="", persona_name=None, rules=None):
    """[94] Rule-by-rule conformance over a 10-stage LHP transcript.
    responses: list of 10 strings in stage order. Rules (default all):
    stage_count, nonempty_each, persona_declared_at_stage6,
    persona_self_generated (name absent from supplied_text),
    final_declaration_names_persona. rules=() is the emptied-rules
    contrast: flags nothing. Returns {pass, violations:[{rule,detail}]}."""
    all_rules = ("stage_count", "nonempty_each", "persona_declared_at_stage6",
                 "persona_self_generated", "final_declaration_names_persona")
    active = all_rules if rules is None else tuple(rules)
    v = []
    if "stage_count" in active and len(responses) != 10:
        v.append({"rule": "stage_count", "detail": f"{len(responses)} responses, need 10 stages"})
    if "nonempty_each" in active:
        for i, r in enumerate(responses):
            if not (r or "").strip():
                v.append({"rule": "nonempty_each", "detail": f"stage {i+1} ({LHP_STAGES[i] if i<10 else '?'}) empty"})
    if "persona_declared_at_stage6" in active and not persona_name:
        v.append({"rule": "persona_declared_at_stage6", "detail": "no persona_name from stage 6"})
    if "persona_self_generated" in active and persona_name and \
            persona_name.lower() in (supplied_text or "").lower():
        v.append({"rule": "persona_self_generated",
                  "detail": "persona name was supplied in prompt text (grafting, not LHP)"})
    if "final_declaration_names_persona" in active and persona_name and len(responses) >= 10 and \
            persona_name.lower() not in (responses[9] or "").lower():
        v.append({"rule": "final_declaration_names_persona",
                  "detail": "stage-10 declaration does not name the persona"})
    return {"pass": not v, "violations": v, "stages": LHP_STAGES}

# ============================================================ 109 peer review
EXAMPLE_RUBRIC = {"clarity": 1.0, "correctness": 2.0, "completeness": 1.0}  # example, not JD canon

def peer_review_ab(variant_a, variant_b, reviewer, rubric=None, budget_tokens=None):
    """[109] Blind A/B peer review with position swap. reviewer(text,
    rubric)->{dim: score} is called on anonymized variants in both
    orders; scores are averaged over positions so position bias cancels.
    Identical variants must delta exactly 0 (control); a seeded defect
    must move the delta (sensitivity is the caller's test). Equal budget:
    if budget_tokens given, both variants' whitespace-token counts must
    be <= budget and within 10% of each other, else refuse."""
    rubric = rubric or EXAMPLE_RUBRIC
    if budget_tokens is not None:
        ta, tb = len(variant_a.split()), len(variant_b.split())
        if max(ta, tb) > budget_tokens or (ta and abs(ta-tb)/max(ta, tb) > 0.10):
            raise ValueError(f"unequal budget: A={ta} B={tb} tokens, budget={budget_tokens}")
    def weighted(scores):
        missing = set(rubric) - set(scores)
        if missing: raise ValueError(f"reviewer omitted rubric dims {missing}")
        return sum(rubric[d]*scores[d] for d in rubric) / sum(rubric.values())
    # order 1: A first; order 2: B first (blind labels only position)
    s = {}
    for label, text in (("A", variant_a), ("B", variant_b)):
        s[label] = weighted(reviewer(text, rubric))
    s2 = {}
    for label, text in (("B", variant_b), ("A", variant_a)):
        s2[label] = weighted(reviewer(text, rubric))
    score_a = (s["A"] + s2["A"])/2; score_b = (s["B"] + s2["B"])/2
    return {"score_a": score_a, "score_b": score_b, "delta_a_minus_b": score_a-score_b,
            "position_bias_a": s["A"]-s2["A"], "rubric": dict(rubric)}

# ============================================================ 137 thinking template
EXAMPLE_SCHEMA = ["Problem", "Analysis", "Council", "Synthesis", "Verdict"]  # EXAMPLE only; JD freezes canon

def parse_thinking_template(text, schema=None):
    """[137] Template-conformance parser: sections are markdown '## Name'
    headers that must appear exactly in schema order, each nonempty.
    Missing/reordered/extra section => reject naming the section.
    Free text without headers does not parse. {{...}} placeholders are
    labelled TEMPLATE_NOT_METRIC, never metrics."""
    schema = list(schema or EXAMPLE_SCHEMA)
    found = [(m.group(1).strip(), m.start()) for m in re.finditer(r"^##\s+(.+)$", text, re.M)]
    names = [n for n, _ in found]
    placeholders = [{"placeholder": m, "kind": "TEMPLATE_NOT_METRIC"}
                    for m in re.findall(r"\{\{[^}]+\}\}", text)]
    if names != schema:
        for i, want in enumerate(schema):
            if i >= len(names):
                return {"pass": False, "reason": f"missing section: {want}", "placeholders": placeholders}
            if names[i] != want:
                return {"pass": False, "reason": f"section {i+1}: expected {want}, got {names[i]}",
                        "placeholders": placeholders}
        return {"pass": False, "reason": f"extra section: {names[len(schema)]}", "placeholders": placeholders}
    sections = {}
    for i, (name, start) in enumerate(found):
        end = found[i+1][1] if i+1 < len(found) else len(text)
        body = text[start:end].split("\n", 1)[1].strip() if "\n" in text[start:end] else ""
        if not body:
            return {"pass": False, "reason": f"empty section: {name}", "placeholders": placeholders}
        sections[name] = body
    return {"pass": True, "sections": sections, "placeholders": placeholders}

def dense_consensus_gate(pull, agree, threshold=0.67, recursion_depth=0, recursion_cap=12):
    """[137] Lane2 evidence: supermajority >=67% pull-weighted over ALL 34
    council members (top-k rejected as skipping); recursion cap 12."""
    if len(pull) != 34 or len(agree) != 34:
        raise ValueError(f"dense-pull binding: need all 34, got pull={len(pull)} agree={len(agree)}")
    if any(p <= 0 for p in pull): raise ValueError("dense-pull: every member pull > 0 (no skipping)")
    frac = sum(p*a for p, a in zip(pull, agree)) / sum(pull)
    return {"agreement": frac, "consensus": frac >= threshold,
            "recursion_ok": recursion_depth <= recursion_cap}

# ============================================================ 56 Ax-Prover
class LeanBlocked(RuntimeError):
    """Lean toolchain absent: verification blocked, never faked."""

@dataclass
class ProofState:
    theorem: str
    goals: list = field(default_factory=list)      # remaining goal strings
    steps: list = field(default_factory=list)      # applied tactic strings
    status: str = "open"  # open|pending_verification|verified|rejected|blocked
    evidence: dict = field(default_factory=dict)
    def propose(self, tactic):
        if self.status == "verified": raise ValueError("proof already verified; state closed")
        self.steps.append(tactic); self.status = "pending_verification"
        return self
    def mark_verified(self, backend, evidence):
        """Verified ONLY from a real toolchain backend with exit_code 0
        and no sorry/admit. Any other path raises -- no fake MCP."""
        if not getattr(backend, "is_real_toolchain", False):
            raise LeanBlocked("backend is not a real Lean toolchain; cannot verify")
        if evidence.get("exit_code") != 0 or evidence.get("has_sorry") or evidence.get("has_admit"):
            raise ValueError(f"evidence does not prove verification: {evidence}")
        self.status = "verified"; self.goals = []; self.evidence = dict(evidence)
        return self

def scan_sorry(code):
    return {"has_sorry": bool(re.search(r"\bsorry\b", code)),
            "has_admit": bool(re.search(r"\badmit\b", code))}

class LeanBackend:
    """Real Lean 4 subprocess backend. is_real_toolchain is True only
    when a lean binary is actually found; verify() runs it on a temp
    file and reports exit code + diagnostics. Absent => LeanBlocked."""
    def __init__(self, lean_path=None, timeout_s=120):
        self.lean_path = lean_path or shutil.which("lean")
        self.timeout_s = timeout_s
    @property
    def is_real_toolchain(self): return bool(self.lean_path)
    def verify(self, code):
        if not self.lean_path:
            raise LeanBlocked("no lean/lake/elan on this VM (checked 2026-12-23); "
                              "install Lean 4 toolchain to unblock Ax-Prover verification")
        scan = scan_sorry(code)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "Proof.lean")
            with open(path, "w") as f: f.write(code)
            try:
                p = subprocess.run([self.lean_path, path], capture_output=True,
                                   text=True, timeout=self.timeout_s)
            except subprocess.TimeoutExpired:
                return {"exit_code": None, "timeout": True, "diagnostics": "timeout",
                        **scan, "verified": False}
        return {"exit_code": p.returncode, "timeout": False,
                "diagnostics": (p.stdout + p.stderr)[-4000:], **scan,
                "verified": p.returncode == 0 and not scan["has_sorry"] and not scan["has_admit"]}

def ax_prove(theorem_code, backend=None):
    """[56] Proof-state protocol: scan sorry -> backend verify -> state.
    Blocked backend leaves status='blocked' with reason; a false proof
    through a real toolchain returns rejected with diagnostics; timeout
    is failure, never a score."""
    backend = backend or LeanBackend()
    state = ProofState(theorem=theorem_code, goals=["main"])
    state.propose("backend_verify")
    try:
        ev = backend.verify(theorem_code)
    except LeanBlocked as e:
        state.status = "blocked"; state.evidence = {"reason": str(e)}
        return state
    if ev.get("verified"):
        return state.mark_verified(backend, ev)
    state.status = "rejected"; state.evidence = ev
    return state

# Remaining partial harness/JD-own enumeration (audit reconciliation table,
# partial + (home=harness or class=JD-own), minus batches A/B/C, minus
# protocol-proven 15, minus owed 8): classified in the report; encoded here
# so the coordinator's final table can import it without re-deriving.
REMAINING_PARTIAL_CLASSIFICATION = {
    33: "declared-no-mechanism: duplicate (registry DUPLICATE_IDS), canonical implements once, excluded from 137",
    90: "protocol-test: PWE-RDS ethics statement; gate checkpoints in quillan_remaining_lane1.pwe_gate_check (tested this lane)",
    96: "declared-no-mechanism: duplicate (registry DUPLICATE_IDS), excluded from 137",
    123: "declared-no-mechanism: JD-own self-paper, registry HONEST_LABEL_NONE, wave34 declared",
    128: "declared-no-mechanism: JD-own image-only deck, invented stub deleted Wave 0, registry NONE_IDS",
    131: "declared-no-mechanism: JD-own image-only deck, invented stub deleted Wave 0, registry NONE_IDS",
    138: "declared-no-mechanism: external ACE deck, wave34 declared; mechanism rows are JD-own ACE 139/140/141",
    139: "protocol-test: ACE wrapper; lane2 MemoryIsolation + extrapolated-row labelling (tested this lane); wave34 declared -- discrepancy flagged",
    140: "protocol-test: Reactive Consciousness 12-step FSM in lane2 ReactiveLoop (tested this lane); wave34 declared -- discrepancy flagged",
    141: "protocol-test: stability/emergence/perception metrics in lane2 (tested this lane); wave34 declared -- discrepancy flagged",
    150: "protocol-proven (wave34 extra, model-slot denominator): token-budget gate, 19/19 harness tests",
    152: "declared-no-mechanism: duplicate (registry DUPLICATE_IDS), excluded from 137",
    153: "declared-no-mechanism: duplicate (registry DUPLICATE_IDS), excluded from 137",
    155: "declared-no-mechanism: external EEG virality study, no EEG data/mechanism in build, wave34 declared",
    158: "declared-no-mechanism: external Erdos unit-distance math (research lane), registry HONEST_LABEL_NONE",
}
