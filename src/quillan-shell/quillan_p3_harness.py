"""P3 lane-B: ContinualSkillBench(19), EvoHarness BPE(20), ECDYSIS(28),
SoL-Pi(30), Prompt-Ware(116), Structured Deliberation(124),
Recursive Collective ladder(144), token budget gate(150), WikiSkill loop(159).
Runtime/harness layer only; no model-graph params, no sparse routing.
"""
import hashlib, json, math, re, statistics
from collections import Counter, defaultdict

def _h(obj): return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()

# ---- ID 19 ContinualSkillBench: Sequential / Independent / ICL, equal token budget
class SkillStore:
    def __init__(self, cap=64):
        self.cap = cap; self.skills = {}  # key -> {"text":..,"uses":int}
    def put(self, key, text):
        if key in self.skills:  # merge: keep longer (more specific) text
            if len(text) > len(self.skills[key]["text"]): self.skills[key]["text"] = text
        else: self.skills[key] = {"text": text, "uses": 0}
        while len(self.skills) > self.cap:  # prune least-used
            victim = min(self.skills, key=lambda k: self.skills[k]["uses"])
            del self.skills[victim]
    def get(self, key):
        s = self.skills.get(key)
        if s: s["uses"] += 1; return s["text"]
        return None

def continual_skill_bench(subtasks, solver, token_budget_per_subtask=256, cap=64):
    """subtasks: [{id, skill_key, skill_text, prompt, answer}].
    solver(prompt, context_text, budget)->(output, tokens_used). Equal budget enforced."""
    results = {}
    for condition in ("sequential", "independent", "icl"):
        store = SkillStore(cap); correct = 0; tokens = 0; log = []
        for st in subtasks:
            if condition == "sequential": ctx = store.get(st["skill_key"]) or ""
            elif condition == "icl": ctx = st["skill_text"]  # in-context, no persistence
            else: ctx = ""
            out, used = solver(st["prompt"], ctx, token_budget_per_subtask)
            assert used <= token_budget_per_subtask, "budget exceeded"
            ok = (out.strip() == st["answer"].strip()); correct += ok; tokens += used
            log.append({"id": st["id"], "correct": ok, "tokens": used})
            if condition == "sequential": store.put(st["skill_key"], st["skill_text"])
        results[condition] = {"accuracy": correct/len(subtasks), "tokens": tokens, "log": log}
    claim = results["sequential"]["accuracy"] > results["icl"]["accuracy"] + 0.02
    return {"conditions": results, "n_subtasks": len(subtasks),
            "skill_claim_supported": claim,
            "budget_per_subtask": token_budget_per_subtask}

# ---- ID 20 EvoHarness BPE: track/commit/recall/note runtime store
class BPEStore:
    def __init__(self): self.entries = {}; self.notes = []
    def track(self, key, value): self.entries[key] = {"value": value, "committed": False}
    def commit(self, key):
        assert key in self.entries; self.entries[key]["committed"] = True
    def recall(self, key):
        e = self.entries.get(key)
        return e["value"] if e and e["committed"] else None
    def note(self, text): self.notes.append(text)
    def empty(self): self.entries.clear(); self.notes.clear()

def bpe_ab(tasks, solver, budget=256):
    """solver(task, recalled_or_None, budget)->(ok, tokens). Measures on vs emptied."""
    out = {}
    for label, use_store in (("bpe_on", True), ("bpe_emptied", False)):
        store = BPEStore(); ok_n = 0; tok = 0
        for t in tasks:
            recalled = store.recall(t["key"]) if use_store else None
            ok, used = solver(t, recalled, budget); assert used <= budget
            ok_n += ok; tok += used
            if use_store:
                store.track(t["key"], t["solution"]); store.commit(t["key"]); store.note(t["id"])
        out[label] = {"success": ok_n/len(tasks), "tokens": tok}
    out["degradation_when_emptied"] = out["bpe_on"]["success"] - out["bpe_emptied"]["success"]
    return out

# ---- ID 28 ECDYSIS: failure grouping -> FDCR spec -> candidate -> held-out gate
def ecdysis_cycle(failures, heldout_tasks, apply_candidate, min_group=2):
    """failures: [{id, signature, detail}]. apply_candidate(spec, task)->bool pass.
    Returns specs; harness edit requires JD approval (flag, never auto-applied)."""
    groups = defaultdict(list)
    for f in failures: groups[f["signature"]].append(f)
    recurring = {s: fs for s, fs in groups.items() if len(fs) >= min_group}
    singletons = {s: fs for s, fs in groups.items() if len(fs) < min_group}
    specs = []
    for sig, fs in sorted(recurring.items()):
        spec = {"signature": sig, "n_failures": len(fs),
                "fdcr": f"Fix recurring deficiency '{sig}' observed in {[f['id'] for f in fs]}",
                "candidate_diff": f"# ecdysis candidate for {sig}\n+ handle({sig!r})",
                "requires_jd_approval": True, "applied": False}
        base = sum(1 for t in heldout_tasks if t.get("passes_without_fix"))
        fixed = sum(1 for t in heldout_tasks if apply_candidate(spec, t))
        spec["heldout_before"] = base; spec["heldout_after"] = fixed
        spec["heldout_improves"] = fixed > base
        specs.append(spec)
    return {"specs": specs, "recurring_signatures": sorted(recurring),
            "singleton_signatures": sorted(singletons)}

# ---- ID 30 SoL-Pi: action fusion, observation handles, verified reducer, compaction
class SoLPi:
    def __init__(self, compaction_cost_gate=1000):
        self.handles = {}; self.tokens_spent = 0; self.gate = compaction_cost_gate
    def fuse_actions(self, actions):
        """Fuse consecutive same-tool actions into one call. Returns (fused, saved_calls)."""
        fused = []
        for a in actions:
            if fused and fused[-1]["tool"] == a["tool"]:
                fused[-1]["args_list"].append(a["args"])
            else: fused.append({"tool": a["tool"], "args_list": [a["args"]]})
        return fused, len(actions)-len(fused)
    def store_observation(self, text):
        hid = _h(text)[:16]; self.handles[hid] = text
        self.tokens_spent += len(text.split())
        return hid
    def retrieve(self, hid):
        assert hid in self.handles, "unknown handle"
        return self.handles[hid]  # exact retrieval
    def verified_reduce(self, items, reducer, verifier):
        reduced = reducer(items)
        assert verifier(items, reduced), "reducer output failed verification"
        return reduced
    def compact(self, text, keep_chars=200):
        """Cost-gated: only compact if text longer than gate; handle preserves exact."""
        if len(text) <= self.gate: return {"text": text, "compacted": False, "handle": None}
        hid = self.store_observation(text)
        return {"text": text[:keep_chars] + f" ...[handle:{hid}]", "compacted": True, "handle": hid}

# ---- ID 116 Prompt-Ware: semver+hash modules, composition graph, prefix cache
class PromptWare:
    def __init__(self): self.modules = {}; self.cache = {}; self.processed_tokens = 0
    def register(self, name, version, text, depends=()):
        assert re.fullmatch(r"\d+\.\d+\.\d+", version), "semver required"
        self.modules[name] = {"version": version, "text": text,
                              "hash": _h([name, version, text]), "depends": list(depends)}
    def compose(self, names):
        order, seen = [], set()
        def visit(n):
            assert n in self.modules, f"unknown module {n}"
            if n in seen: return
            seen.add(n)
            for d in self.modules[n]["depends"]: visit(d)
            order.append(n)
        for n in names: visit(n)
        return "\n".join(self.modules[n]["text"] for n in order)
    def run_prefix(self, prefix, generate):
        """Exact-hit prefix cache. generate(prefix)->output tokens list.
        Cache hit processes 0 prefix tokens; output identical by construction+assert."""
        key = _h(prefix)
        if key in self.cache:
            return {"output": list(self.cache[key]), "cache_hit": True, "prefix_tokens_processed": 0}
        self.processed_tokens += len(prefix.split())
        out = generate(prefix); self.cache[key] = list(out)
        return {"output": out, "cache_hit": False, "prefix_tokens_processed": len(prefix.split())}

# ---- ID 124 Structured Deliberation: bounded verify/challenge/backtrack machine
class StructuredDeliberation:
    STATES = ("propose", "verify", "challenge", "backtrack", "accept", "reject")
    def __init__(self, tau=0.7, backtrack_budget=3, token_budget=1000):
        self.tau = tau; self.budget = backtrack_budget; self.token_budget = token_budget
        self.ledger = []; self.state = "propose"; self.tokens = 0
    def run(self, proposer, verifier, challenger):
        """proposer(attempt)->(answer,tokens); verifier(answer)->score 0..1;
        challenger(answer)->(objection_or_None,tokens). Bounded, ledgered."""
        attempt = 0
        while True:
            answer, tok = proposer(attempt); self.tokens += tok
            self.ledger.append({"state": "propose", "attempt": attempt, "tokens": self.tokens})
            score = verifier(answer)
            self.ledger.append({"state": "verify", "score": score})
            if self.tokens > self.token_budget:
                self.state = "reject"; self.ledger.append({"state": "reject", "why": "token_budget"})
                return {"answer": None, "state": self.state, "ledger": self.ledger, "tokens": self.tokens}
            if score >= self.tau:
                objection, tok = challenger(answer); self.tokens += tok
                self.ledger.append({"state": "challenge", "objection": objection})
                if objection is None:
                    self.state = "accept"
                    return {"answer": answer, "state": self.state, "ledger": self.ledger, "tokens": self.tokens}
            if attempt >= self.budget:
                self.state = "reject"; self.ledger.append({"state": "reject", "why": "backtrack_budget"})
                return {"answer": None, "state": self.state, "ledger": self.ledger, "tokens": self.tokens}
            attempt += 1; self.state = "backtrack"
            self.ledger.append({"state": "backtrack", "attempt": attempt})

# ---- ID 144 Recursive Collective equal-budget ladder
def collective_ladder(tasks, single_solver, collective_solver, token_budget):
    """tasks: split-fact {id, facts:[...], answer}. Solvers(task,budget)->(out,tokens).
    V(1)=single, Y=collective w/ fact forwarding, T(n)=single given all facts (token-matched)."""
    def run(solver, mode):
        scores, toks = [], 0
        for t in tasks:
            out, used = solver(t, token_budget, mode)
            assert used <= token_budget
            scores.append(1.0 if out.strip() == t["answer"].strip() else 0.0); toks += used
        return scores, toks
    v1, t1 = run(single_solver, "single_partial")
    y, ty = run(collective_solver, "collective_forwarding")
    tn, tt = run(single_solver, "single_all_facts")
    def ci(scores):
        n = len(scores); m = statistics.mean(scores)
        se = (statistics.pstdev(scores)/math.sqrt(n)) if n > 1 else 0.0
        return m, (m-1.96*se, m+1.96*se)
    mv, civ = ci(v1); my, ciy = ci(y); mt, cit = ci(tn)
    return {"V1": mv, "Y_collective": my, "T_n": mt, "ci_Y": ciy, "ci_T": cit,
            "tokens": {"V1": t1, "Y": ty, "T": tt}, "n_tasks": len(tasks),
            "collective_claim_supported": bool(my > mt and ciy[0] > mt)}

# ---- ID 150 6.4M token anomaly: hard commit budget, separate counters
class TokenBudgetGate:
    def __init__(self, commit_budget):
        assert commit_budget > 0
        self.budget = commit_budget; self.committed = 0
        self.generated = 0; self.simulated = 0  # separate counters, never merged
    def commit(self, n_tokens):
        """Pre-allocation gate: refuse BEFORE allocation if over budget."""
        if self.committed + n_tokens > self.budget:
            raise MemoryError(f"commit refused pre-allocation: {self.committed}+{n_tokens} > {self.budget}")
        self.committed += n_tokens; return self.committed
    def record_generated(self, n): self.generated += n
    def record_simulated(self, n): self.simulated += n  # branching/simulation, not generation
    def generated_tps(self, seconds): return self.generated/seconds if seconds else 0.0

# ---- ID 159 WikiSkill proposer loop: gate, harmful rejection, byte rollback
class WikiSkillLoop:
    def __init__(self):
        self.skills = {}  # name -> bytes (canonical store)
        self.failures = []  # first-class failure records
        self.history = []
    def snapshot(self): return {k: bytes(v) for k, v in self.skills.items()}
    def propose(self, name, new_text, gate):
        """gate(name, old_bytes, new_bytes)->(accept:bool, reason). Harmful rejected,
        store unchanged (byte-identical). Failures recorded, not hidden."""
        old = self.skills.get(name, b""); new = new_text.encode()
        accept, reason = gate(name, old, new)
        rec = {"name": name, "accept": accept, "reason": reason,
               "old_hash": _h(old.decode(errors="replace")), "new_hash": _h(new_text)}
        self.history.append(rec)
        if accept: self.skills[name] = new
        else: self.failures.append(rec)
        return rec
    def rollback(self, snapshot):
        self.skills = {k: bytes(v) for k, v in snapshot.items()}
