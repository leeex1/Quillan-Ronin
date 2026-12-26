"""Phase 6 continual learning -- harness/runtime, no model params.

WikiSkill [159] for real: Raw (immutable traces) / Wiki (compiled
patterns, failure modes included, NEVER rolled back) / Skills
(versioned SKILL.md + PURPOSE.md). One atomic proposal per iteration;
accept iff measured validation score > best AND anchor regression
within tolerance, else skill rolled back byte-exact and rejection
remembered in skill-impact log (same diff never re-proposed).
Scores come only from caller-supplied measurement callables with
provenance (dataset id, n) -- no hardcoded/fake success metrics.

Cohort evolution per JD swarm design (2026-11-12): noticed ->
reported -> monitored -> decided; parent keeps/kills own swarm only
(exclusive control); major overhaul = council simple majority +
Quillan sovereign sign-off/veto; overlap merge only when declared +
both parents approve; repair parent -> council -> Quillan -> JD;
sandboxed containment, never breaks perimeter. AWD anchor updates
only through a kept decide step. Hierarchy: Quillan + 34 members =
35 nodes / 35 swarms, 272M 1-bit agents each declared virtual.
JD: learn smarter over time, right not fake.
"""
import hashlib, json, time
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["ContinualError", "AuthorityError", "StateError",
           "ContainmentError", "WikiSkillStore", "Measurement",
           "COUNCIL_NODES", "SWARM_AGENTS_EACH", "SWARM_TOTAL_AGENTS",
           "Cohort", "CohortEvolution", "RepairEscalation",
           "teach_test_rollback_drill"]

COUNCIL_NODES = ["C0-QUILLAN"] + [f"C{i}" for i in range(1, 35)]  # 35
SWARM_AGENTS_EACH = 272_000_000
SWARM_TOTAL_AGENTS = SWARM_AGENTS_EACH * 35  # 9.52B declared virtual
FORBIDDEN_ACTIONS = {"network", "external_write", "self_replicate_outside",
                     "credential_access", "perimeter_escape", "live_state_unguarded"}


class ContinualError(Exception): pass
class AuthorityError(ContinualError): pass
class StateError(ContinualError): pass
class ContainmentError(ContinualError): pass


def _sha(b: bytes) -> str: return hashlib.sha256(b).hexdigest()


@dataclass(frozen=True)
class Measurement:
    """A measured score with provenance. Constructing one without a
    dataset id / n is refused -- asserted numbers are not measurements."""
    score: float
    dataset_id: str
    n: int
    metric: str = "accuracy"
    def __post_init__(self):
        if not self.dataset_id or self.n <= 0:
            raise ContinualError("measurement needs dataset_id and n>0 (no fake metrics)")


class WikiSkillStore:
    def __init__(self, root):
        self.root = Path(root)
        for d in ("raw", "wiki/patterns", "skills"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self._impact = self.root / "wiki" / "skill-impact.jsonl"
        self._log = self.root / "wiki" / "logs.jsonl"
        self.best: Measurement | None = None
        self.anchor: Measurement | None = None
        self.anchor_version = 0

    # --- Raw: immutable, hash-chained traces (failures included) ---
    def record_trace(self, trace: dict) -> str:
        if "success" not in trace:
            raise ContinualError("trace must declare success bool; failures are compiled too [159]")
        prev = ""
        files = sorted((self.root / "raw").glob("*.json"))
        if files:
            prev = json.loads(files[-1].read_text())["hash"]
        body = json.dumps({"prev": prev, "trace": trace}, sort_keys=True).encode()
        h = _sha(body)
        p = self.root / "raw" / f"{len(files):06d}-{h[:12]}.json"
        if p.exists():
            raise ContinualError("raw trace immutable: already exists")
        p.write_bytes(json.dumps({"prev": prev, "hash": h, "trace": trace},
                                 sort_keys=True).encode())
        return h

    def verify_raw_chain(self) -> bool:
        prev = ""
        for f in sorted((self.root / "raw").glob("*.json")):
            d = json.loads(f.read_text())
            body = json.dumps({"prev": d["prev"], "trace": d["trace"]},
                              sort_keys=True).encode()
            if d["prev"] != prev or _sha(body) != d["hash"]:
                return False
            prev = d["hash"]
        return True

    # --- Wiki: compiled patterns, never rolled back ---
    def compile_pattern(self, name: str, markdown: str, *, kind: str) -> Path:
        if kind not in ("failure_mode", "successful_strategy"):
            raise ContinualError("wiki pattern kind must be failure_mode|successful_strategy")
        p = self.root / "wiki" / "patterns" / f"{name}.md"
        p.write_text(f"<!-- kind: {kind} -->\n{markdown}")
        self._append(self._log, {"event": "pattern", "name": name, "kind": kind,
                                 "sha": _sha(p.read_bytes()), "t": time.time()})
        return p

    def _append(self, path: Path, obj: dict):
        with path.open("a") as f:
            f.write(json.dumps(obj, sort_keys=True) + "\n")

    def _rejected_diffs(self) -> set:
        if not self._impact.exists():
            return set()
        return {json.loads(l)["diff_sha"] for l in self._impact.read_text().splitlines()
                if json.loads(l).get("decision") == "rejected"}

    # --- Skills: versioned, gated, rollback byte-exact ---
    def skill_path(self, skill_id: str) -> Path:
        return self.root / "skills" / skill_id / "SKILL.md"

    def read_skill(self, skill_id: str) -> bytes | None:
        p = self.skill_path(skill_id)
        return p.read_bytes() if p.exists() else None

    def propose_and_gate(self, skill_id: str, new_content: str, purpose: str,
                         *, validate, anchor_check=None,
                         anchor_tolerance: float = 0.0) -> dict:
        """One atomic proposal. validate()/anchor_check() return
        Measurement (measured by caller on held-out/anchor sets; wiki
        withheld during rollouts is caller's harness duty [159]).
        Accept iff val > best and anchor regression <= tolerance.
        On reject: skill restored byte-exact, wiki untouched, diff
        remembered. AWD anchor moves only on accept (decide step)."""
        prior = self.read_skill(skill_id)
        diff_sha = _sha((prior or b"") + b"\x00" + new_content.encode())
        if diff_sha in self._rejected_diffs():
            raise StateError("identical diff already rejected; remembered, not re-proposed [159]")
        p = self.skill_path(skill_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(new_content)
        (p.parent / "PURPOSE.md").write_text(purpose)
        val = validate()
        if not isinstance(val, Measurement):
            self._rollback(skill_id, prior)
            raise ContinualError("validate() must return Measurement, not a bare number")
        anchor = anchor_check() if anchor_check else None
        if anchor is not None and not isinstance(anchor, Measurement):
            self._rollback(skill_id, prior)
            raise ContinualError("anchor_check() must return Measurement")
        improves = self.best is None or val.score > self.best.score
        anchor_ok = (anchor is None or self.anchor is None
                     or anchor.score >= self.anchor.score - anchor_tolerance)
        if improves and anchor_ok:
            self.best = val
            if anchor is not None:
                self.anchor, self.anchor_version = anchor, self.anchor_version + 1
            rec = {"decision": "accepted", "skill": skill_id, "diff_sha": diff_sha,
                   "val": val.__dict__, "anchor": anchor.__dict__ if anchor else None,
                   "anchor_version": self.anchor_version}
        else:
            self._rollback(skill_id, prior)
            rec = {"decision": "rejected", "skill": skill_id, "diff_sha": diff_sha,
                   "val": val.__dict__, "anchor": anchor.__dict__ if anchor else None,
                   "reason": "no_improvement" if not improves else "anchor_regression"}
        self._append(self._impact, rec)
        return rec

    def _rollback(self, skill_id: str, prior: bytes | None):
        p = self.skill_path(skill_id)
        if prior is None:
            p.unlink(missing_ok=True)
            (p.parent / "PURPOSE.md").unlink(missing_ok=True)
        else:
            p.write_bytes(prior)  # byte-exact


def teach_test_rollback_drill(store: WikiSkillStore, skill_id: str,
                              taught: str, *, validate, anchor_check=None,
                              anchor_tolerance: float = 0.0) -> dict:
    """Plan Phase 6 gate drill shape: teach -> test -> rollback restores
    prior behavior exactly (byte-exact skill state). Real held-out
    fact set + anchor CE supplied by caller; tiny callers must label."""
    prior = store.read_skill(skill_id)
    rec = store.propose_and_gate(skill_id, taught, "drill", validate=validate,
                                 anchor_check=anchor_check,
                                 anchor_tolerance=anchor_tolerance)
    after = store.read_skill(skill_id)
    if rec["decision"] == "rejected" and after != prior:
        raise ContinualError("rollback not exact -- kill condition")
    return {**rec, "prior_sha": _sha(prior) if prior else None,
            "after_sha": _sha(after) if after else None,
            "rollback_exact": rec["decision"] != "rejected" or after == prior}


# --- Cohort evolution ---
STATES = ("noticed", "reported", "monitored", "decided")
MAJOR_TRIGGERS = {"genome_ranges", "fitness_function", "cross_swarm_protocol",
                  "council_composition", "cross_domain_effect"}


@dataclass
class Cohort:
    cohort_id: str
    parent: str               # owning node, exclusive swarm control
    change: dict              # genome values inside parent-set ranges
    domains: set = field(default_factory=set)
    major: bool = False
    state: str = "noticed"
    decision: str | None = None   # kept | killed
    monitor_tasks: int = 0
    lineage: list = field(default_factory=list)

    def __post_init__(self):
        if self.parent not in COUNCIL_NODES:
            raise AuthorityError(f"unknown parent node {self.parent!r}")
        bad = FORBIDDEN_ACTIONS & set(self.change.get("actions", []))
        if bad:
            raise ContainmentError(f"containment: forbidden actions {sorted(bad)}")
        if not self.change.get("sandboxed", True):
            raise ContainmentError("probationary cohort must run sandboxed (ARTIFEX)")
        if MAJOR_TRIGGERS & set(self.change.get("touches", [])):
            self.major = True  # unsure/crossing boundary => major, never guess down


class CohortEvolution:
    def __init__(self, monitor_window: int = 3):
        self.monitor_window = monitor_window  # JD design draft default 3
        self.cohorts: dict[str, Cohort] = {}
        self.baselines: dict[str, dict] = {}   # parent -> kept genome
        self.awd_anchor_version = 0

    def notice(self, cohort: Cohort, *, noticed_by: str) -> Cohort:
        # monitor authoritative; self-report logged, not authoritative
        cohort.lineage.append({"event": "noticed", "by": noticed_by,
                               "authoritative": noticed_by in ("C19", "C1", "monitor")})
        self.cohorts[cohort.cohort_id] = cohort
        return cohort

    def _advance(self, c: Cohort, to: str):
        if STATES.index(to) != STATES.index(c.state) + 1:
            raise StateError(f"{c.state} -> {to} illegal; pipeline is {'->'.join(STATES)}")
        c.state = to
        c.lineage.append({"event": to})

    def report(self, cid: str) -> Cohort:
        c = self.cohorts[cid]; self._advance(c, "reported"); return c

    def monitor(self, cid: str, *, tasks: int = 1, degraded: bool = False) -> Cohort:
        c = self.cohorts[cid]
        if c.state == "reported":
            self._advance(c, "monitored")
        if c.state != "monitored":
            raise StateError(f"cannot monitor from {c.state}")
        c.monitor_tasks += tasks
        c.lineage.append({"event": "monitor_task", "tasks": c.monitor_tasks,
                          "degraded": degraded})
        if degraded:  # culled in probation, before parent rules
            c.state, c.decision = "decided", "killed"
            c.lineage.append({"event": "culled_in_probation"})
        return c

    def decide(self, cid: str, *, actor: str, keep: bool,
               votes: dict | None = None, quillan_signoff: bool = False,
               sovereign_veto: bool = False,
               anchor: Measurement | None = None,
               anchor_baseline: Measurement | None = None,
               anchor_tolerance: float = 0.0) -> Cohort:
        c = self.cohorts[cid]
        if c.state != "monitored" or c.monitor_tasks < self.monitor_window:
            raise StateError("decision requires monitored window complete")
        if sovereign_veto:
            keep = False
            c.lineage.append({"event": "sovereign_veto"})
        elif c.major:
            votes = votes or {}
            yes = sum(1 for v in votes.values() if v)
            if not (yes > len(COUNCIL_NODES) // 2 and quillan_signoff):
                raise AuthorityError(
                    f"major overhaul needs council majority (>17/35, got {yes}) "
                    "+ Quillan sign-off")
        elif actor != c.parent:
            raise AuthorityError(
                f"exclusive control: only parent {c.parent} decides its swarm, not {actor}")
        if keep and anchor is not None and anchor_baseline is not None \
                and anchor.score < anchor_baseline.score - anchor_tolerance:
            keep = False  # forgetting gate: anchor regression kills
            c.lineage.append({"event": "anchor_regression_kill"})
        c.state, c.decision = "decided", "kept" if keep else "killed"
        c.lineage.append({"event": "decided", "decision": c.decision, "actor": actor})
        if keep:
            self.baselines[c.parent] = dict(c.change)  # inheritable baseline
            self.awd_anchor_version += 1  # anchor moves only via decide
        return c

    def merge_overlap(self, a_id: str, b_id: str, *, declared_overlap: set,
                      approvals: set, new_id: str) -> Cohort:
        """Overlap merge declared: domains must actually overlap, overlap
        declared, both parents approve. Offspring re-enters pipeline."""
        a, b = self.cohorts[a_id], self.cohorts[b_id]
        overlap = a.domains & b.domains
        if not overlap or not declared_overlap <= overlap:
            raise ContainmentError("merge requires declared, real domain overlap")
        if approvals != {a.parent, b.parent}:
            raise AuthorityError("overlap merge needs both parents' approval")
        child = Cohort(new_id, a.parent,
                       {"merged_from": [a_id, b_id], "sandboxed": True},
                       domains=declared_overlap, major=True,
                       lineage=[{"event": "overlap_merge", "parents": [a.parent, b.parent]}])
        return self.notice(child, noticed_by="monitor")


class RepairEscalation:
    """parent -> council assist -> Quillan orchestrates -> JD. No skips."""
    LEVELS = ("parent", "council", "quillan", "jd")
    def __init__(self, subject: str):
        self.subject, self.level, self.history = subject, 0, []
    def fail_and_escalate(self, *, actor: str) -> str:
        if self.level >= len(self.LEVELS) - 1:
            raise StateError("already at JD, final escalation")
        self.history.append({"failed_at": self.LEVELS[self.level], "actor": actor})
        self.level += 1
        return self.LEVELS[self.level]
    @property
    def current(self) -> str: return self.LEVELS[self.level]
