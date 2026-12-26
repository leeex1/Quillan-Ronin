"""Phase 8 finish-training harness -- PREPARATION ONLY.

No function in this module launches a real training run on import or by
default.  A real run must pass, in order:

  1. model order gate      Mini -> Flagship -> Dragon (no skipping ahead)
  2. full-architecture gate dense-pull 34, no token skipping, no bypass
  3. WSP-first scope gate   gradient lane needs per-run JD approval
                            (quillan_eggroll.validate_training_scope)
  4. approval-file gate     a JD approval JSON naming THIS run_id, model,
                            lane, scope, epochs and config hash; a boolean
                            flag or env var is never sufficient
  5. checkpoint gate        strict round-trip missing_keys == [] and
                            unexpected_keys == [] (one declared migration
                            drop: ste_pack.dfa.B, Phase 1)
  6. data-audit gate        reasoning corpus audited before spend
  7. CE-probe baseline      recorded before step 1, then per probe point

Dry-run mode exercises the machinery on a tiny/random model and is
labelled as such in every record it emits.  Tiny numbers are NOT quality
numbers (same honesty rule as Phases 1-7).
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from quillan_eggroll import TrainingScope, validate_training_scope
from quillan_gates import assert_roundtrip, roundtrip_gate

VOCAB_SIZE = 200_005
NUM_EXPERTS = 34
MAX_SEQ_LEN_CAP = 4096
PPL_TARGET = 7.0
CE_TARGET = math.log(PPL_TARGET)          # 1.9459...
LOSS_FLOOR = 1.0                          # JD: approach ~1.0, never below
MODEL_ORDER = ("mini", "flagship", "dragon")
# Only declared checkpoint-migration drop (Phase 1: dead, never consumed).
MIGRATION_DROPS = frozenset({"ste_pack.dfa.B"})

# Known v5.5 shapes (verified Dec 16); Dragon shape is NOT verified here.
MODEL_SHAPES = {
    "mini": {"hidden_dim": 896, "n_layer": 24, "baseline_ce": 5.61096,
             "baseline_ppl": 273.4055, "baseline_label":
             "v5.5 stage2 report, not re-measured in build tree"},
    "flagship": {"hidden_dim": 2048, "n_layer": 16, "baseline_ce": 3.66983,
                 "baseline_ppl": 39.2453, "baseline_label":
                 "v5.5 stage2 report, not re-measured in build tree"},
    "dragon": {"hidden_dim": None, "n_layer": None, "baseline_ce": None,
               "baseline_ppl": None, "baseline_label":
               "UNVERIFIED: no Dragon checkpoint inspected in Phases 0-7"},
}


class Phase8GateError(RuntimeError):
    """A Phase 8 gate refused.  The run does not proceed; no fallback."""


# ---------------------------------------------------------------- order
def validate_model_order(model: str,
                         completed_gates: Mapping[str, bool]) -> Dict[str, Any]:
    """Mini proves the recipe, then Flagship, then Dragon (JD direction).

    completed_gates maps earlier model -> its Phase 8 gate passed AND was
    shown to JD.  Anything else (missing, False, truthy non-bool) blocks.
    """
    if model not in MODEL_ORDER:
        raise Phase8GateError(f"unknown model {model!r}; order is {MODEL_ORDER}")
    idx = MODEL_ORDER.index(model)
    blockers = [m for m in MODEL_ORDER[:idx]
                if completed_gates.get(m) is not True]
    if blockers:
        raise Phase8GateError(
            f"{model} blocked: earlier model gate(s) not passed+shown to JD: "
            f"{blockers}. Order is Mini -> Flagship -> Dragon, no skipping.")
    return {"model": model, "order_index": idx, "blockers": []}


# ------------------------------------------------------- full architecture
def _cfg_get(cfg: Any, name: str, default: Any = None) -> Any:
    if isinstance(cfg, Mapping):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def validate_full_arch(cfg: Any) -> Dict[str, Any]:
    """Full architecture every step, checked on the actual run config.

    Rejects every bypass found in the v5.5 audit: body-carrier eval skip,
    --full-mode-every > 1, token skipping (MoD/MoR), sparse routing,
    eval-mode Council skip, compute_aux off, 2M seq-len buffer blowup.
    Unknown extra keys are reported, not silently trusted.
    """
    problems: List[str] = []

    def req(cond: bool, msg: str) -> None:
        if not cond:
            problems.append(msg)

    req(_cfg_get(cfg, "router_mode", "dense_pull") == "dense_pull",
        f"router_mode={_cfg_get(cfg, 'router_mode')!r} != dense_pull")
    req(int(_cfg_get(cfg, "num_experts", NUM_EXPERTS)) == NUM_EXPERTS,
        f"num_experts={_cfg_get(cfg, 'num_experts')} != 34 Council canon")
    req(not _cfg_get(cfg, "body_carrier_mode", False),
        "body_carrier_mode=True banned (Council bypass)")
    req(not _cfg_get(cfg, "use_mod", False), "use_mod token-skip banned")
    req(not _cfg_get(cfg, "use_mor", False), "use_mor token-filter banned")
    req(int(_cfg_get(cfg, "vocab_size", VOCAB_SIZE)) == VOCAB_SIZE,
        f"vocab_size={_cfg_get(cfg, 'vocab_size')} != frozen {VOCAB_SIZE}")
    seq = int(_cfg_get(cfg, "max_seq_len", 512))
    req(0 < seq <= MAX_SEQ_LEN_CAP,
        f"max_seq_len={seq} outside (0,{MAX_SEQ_LEN_CAP}] (2M blowup guard)")
    fme = _cfg_get(cfg, "full_mode_every", 1)
    req(int(fme) == 1,
        f"full_mode_every={fme} != 1 (Antigravity bypass; full arch every step)")
    req(_cfg_get(cfg, "compute_aux", True) is not False,
        "compute_aux=False banned (train forward != eval forward)")
    req(not _cfg_get(cfg, "eval_bypass", False), "eval_bypass banned")
    req(int(_cfg_get(cfg, "grt_recurrence", 2)) >= 1, "grt_recurrence R < 1")
    req(int(_cfg_get(cfg, "tristack_rounds", 1)) >= 1, "tristack_rounds < 1")
    if problems:
        raise Phase8GateError("full-arch gate FAILED: " + "; ".join(problems))
    return {"full_arch_every_step": True, "router_mode": "dense_pull",
            "num_experts": NUM_EXPERTS, "vocab_size": VOCAB_SIZE,
            "max_seq_len": seq, "full_mode_every": 1}


def assert_step_full_arch(model: Any, cfg: Any) -> None:
    """Per-step guard: training mode on, config still full-arch.

    Catches the Stage-2 failure mode (model.eval() every step skipping the
    Council 3/4 micro-batches) at the step it happens, not in a post-mortem.
    """
    validate_full_arch(cfg)
    if hasattr(model, "training") and not model.training:
        raise Phase8GateError(
            "model in eval() during a training step: Council-skip bypass "
            "(Stage-2 failure mode). Refusing step.")


# ------------------------------------------------------------ JD approval
def config_hash(run_cfg: Mapping[str, Any]) -> str:
    blob = json.dumps(run_cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


@dataclass
class RunApproval:
    """Per-run JD approval.  One approval = one run, exactly as named."""
    run_id: str
    model: str
    lane: str                       # "wsp" | "gradient" | "wsp+gradient"
    jd_approved: bool = False
    gradient_scope: str = ""
    gradient_max_epochs: float = 0.0
    approved_config_hash: str = ""
    expires_unix: float = 0.0       # 0 = no expiry declared (flagged)


def load_approval(path: str | pathlib.Path) -> RunApproval:
    p = pathlib.Path(path)
    if not p.exists():
        raise Phase8GateError(f"approval file not found: {p} "
                              "(JD writes/approves this file per run)")
    raw = json.loads(p.read_text(encoding="utf-8-sig"))
    known = {f for f in RunApproval.__dataclass_fields__}
    unknown = set(raw) - known
    if unknown:
        raise Phase8GateError(f"approval file has unknown fields {unknown}; "
                              "refusing to guess their meaning")
    return RunApproval(**raw)


def validate_approval(approval: RunApproval, *, run_id: str, model: str,
                      lane: str, run_cfg: Mapping[str, Any],
                      now: Optional[float] = None) -> Dict[str, Any]:
    """Gradient lane (and any real run) requires JD approval for THIS run.

    Enforced here, not by convention: wrong run_id/model/lane, missing
    jd_approved, config changed since approval (hash mismatch), or an
    expired approval all refuse.  There is no env-var or CLI-flag bypass.
    """
    now = time.time() if now is None else now
    if approval.jd_approved is not True:
        raise Phase8GateError("jd_approved is not true in approval file")
    if approval.run_id != run_id:
        raise Phase8GateError(
            f"approval is for run {approval.run_id!r}, not {run_id!r}; "
            "approval covers exactly the run it was given for")
    if approval.model != model or approval.lane != lane:
        raise Phase8GateError(
            f"approval covers {approval.model}/{approval.lane}, "
            f"not {model}/{lane}")
    if approval.expires_unix and now > approval.expires_unix:
        raise Phase8GateError("approval expired; JD re-approves per run")
    digest = config_hash(run_cfg)
    if approval.approved_config_hash != digest:
        raise Phase8GateError(
            "run config hash does not match approved hash "
            f"({digest[:12]}... vs {approval.approved_config_hash[:12]}...); "
            "config changed after approval -- JD re-approves the exact config")
    gradient = "gradient" in lane
    scope = TrainingScope(
        wsp_compile=True, eggroll_es=True,
        gradient_lane=gradient,
        gradient_scope=approval.gradient_scope,
        gradient_max_epochs=approval.gradient_max_epochs,
        jd_approved_gradient=bool(gradient and approval.jd_approved),
        full_arch_every_step=True)
    verdict = validate_training_scope(scope)   # raises on scope/epoch abuse
    return {"approved": True, "run_id": run_id, "model": model, "lane": lane,
            "config_hash": digest, "scope": verdict,
            "expiry_declared": bool(approval.expires_unix)}


# ------------------------------------------------------------- convergence
@dataclass
class ConvergenceMonitor:
    """Declared-in-advance stopping rules (plan Phase 8 gate/kill).

    Target PPL <= 7 (CE <= ln7 = 1.9459) on held-out, full-arch forward.
    Loss approaching ~1.0 is the goal region; loss < 1.0 is an anomaly:
    stop and investigate (leakage / eval bug / memorised split), never
    celebrate it.  Plateau = no CE improvement >= min_delta over the
    declared patience window after the declared budget floor.
    """
    ppl_target: float = PPL_TARGET
    loss_floor: float = LOSS_FLOOR
    plateau_patience_probes: int = 5
    plateau_min_delta_ce: float = 0.01
    history: List[Dict[str, Any]] = field(default_factory=list)

    def record(self, *, step: int, heldout_ce: float,
               label: str = "heldout") -> Dict[str, Any]:
        if not math.isfinite(heldout_ce):
            verdict = {"action": "kill", "reason": "non-finite held-out CE"}
        elif heldout_ce < self.loss_floor:
            verdict = {"action": "kill",
                       "reason": f"CE {heldout_ce:.4f} < floor {self.loss_floor}: "
                                 "anomaly -- stop, investigate leakage/eval bug"}
        elif heldout_ce <= math.log(self.ppl_target):
            verdict = {"action": "target_met",
                       "reason": f"PPL {math.exp(heldout_ce):.3f} <= {self.ppl_target}"}
        elif self._plateaued(heldout_ce):
            verdict = {"action": "kill",
                       "reason": "plateau above PPL target over declared "
                                 f"patience ({self.plateau_patience_probes} probes, "
                                 f"min delta {self.plateau_min_delta_ce} CE): "
                                 "stop, report, JD decides next lever"}
        else:
            verdict = {"action": "continue", "reason": "above target, improving"}
        rec = {"step": step, "heldout_ce": heldout_ce,
               "heldout_ppl": math.exp(heldout_ce) if math.isfinite(heldout_ce)
               else None, "label": label, **verdict}
        self.history.append(rec)
        return rec

    def _plateaued(self, ce: float) -> bool:
        prior = [h["heldout_ce"] for h in self.history
                 if math.isfinite(h["heldout_ce"])]
        if len(prior) < self.plateau_patience_probes:
            return False
        window = prior[-self.plateau_patience_probes:]
        return min(window) - ce < self.plateau_min_delta_ce


# -------------------------------------------------------------- checkpoint
def checkpoint_gate(model: Any, state_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Strict round-trip: missing == [] and unexpected == [].

    Sole declared exception: ste_pack.dfa.B in old checkpoints (Phase 1
    dead buffer) is dropped and reported.  Any other key mismatch fails.
    """
    sd = {k: v for k, v in state_dict.items() if k not in MIGRATION_DROPS}
    dropped = sorted(set(state_dict) & MIGRATION_DROPS)
    result = roundtrip_gate(model, sd)
    result["migration_dropped"] = dropped
    if not result["passed"]:
        raise Phase8GateError(
            f"checkpoint round-trip gate FAILED: missing={result['missing_keys']} "
            f"unexpected={result['unexpected_keys']} "
            f"(migration-dropped={dropped}). No training on random-init modules.")
    return result


def file_sha256(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------- data
TEXT_FIELDS = ("text", "prompt", "instruction", "question", "input")
TARGET_FIELDS = ("response", "completion", "answer", "output", "target")


def audit_jsonl(path: str | pathlib.Path, *,
                max_records: Optional[int] = None) -> Dict[str, Any]:
    """Reasoning-corpus audit.  The corpus is UNAUDITED until this (or a
    stricter successor) has run on the real file and JD has seen it.

    Reports facts only; pass/fail thresholds for spend are JD's call,
    recorded in PHASE8-PREP.md checklist -- not invented here.
    """
    p = pathlib.Path(path)
    if not p.exists():
        raise Phase8GateError(f"data file not found: {p}")
    n = bad_json = empty = 0
    hashes: Dict[str, int] = {}
    field_counts: Dict[str, int] = {}
    char_lens: List[int] = []
    with p.open(encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            if max_records is not None and n >= max_records:
                break
            line = line.strip()
            if not line:
                continue
            n += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad_json += 1
                continue
            if not isinstance(rec, dict):
                bad_json += 1
                continue
            for k in rec:
                field_counts[k] = field_counts.get(k, 0) + 1
            text = " ".join(str(rec.get(k, "")) for k in
                            TEXT_FIELDS + TARGET_FIELDS).strip()
            if not text:
                empty += 1
            char_lens.append(len(text))
            digest = hashlib.sha256(text.encode()).hexdigest()
            hashes[digest] = hashes.get(digest, 0) + 1
    dupes = sum(c - 1 for c in hashes.values() if c > 1)
    char_lens.sort()
    def pct(q: float) -> Optional[int]:
        return char_lens[min(len(char_lens) - 1, int(q * len(char_lens)))] \
            if char_lens else None
    return {"path": str(p), "records": n, "bad_json_or_nonobject": bad_json,
            "empty_text": empty, "exact_duplicate_records": dupes,
            "unique_texts": len(hashes), "fields": field_counts,
            "has_text_field": any(field_counts.get(k) for k in TEXT_FIELDS),
            "has_target_field": any(field_counts.get(k) for k in TARGET_FIELDS),
            "chars_p50": pct(0.50), "chars_p95": pct(0.95),
            "chars_max": char_lens[-1] if char_lens else None,
            "token_count": None,
            "token_count_note": "NOT counted: needs the real 200,005 tokenizer "
                                "file; char counts are not token counts",
            "audited": True}


def split_overlap(paths: Sequence[str | pathlib.Path]) -> Dict[str, Any]:
    """Exact-text overlap between splits (train/held-out leakage check)."""
    sets: List[set] = []
    for path in paths:
        seen = set()
        with open(path, encoding="utf-8-sig", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict):
                    text = " ".join(str(rec.get(k, "")) for k in
                                    TEXT_FIELDS + TARGET_FIELDS).strip()
                    if text:
                        seen.add(hashlib.sha256(text.encode()).hexdigest())
        sets.append(seen)
    overlaps = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            overlaps.append({"pair": [str(paths[i]), str(paths[j])],
                             "exact_overlap": len(sets[i] & sets[j])})
    return {"overlaps": overlaps,
            "leakage_free_exact": all(o["exact_overlap"] == 0 for o in overlaps),
            "note": "exact-text only; near-duplicate leakage needs a "
                    "separate shingle/embedding pass, not claimed here"}


# ---------------------------------------------------------------- lm_head
def lm_head_bandwidth(hidden_dim: int, vocab: int = VOCAB_SIZE,
                      tok_per_s: float = 100.0) -> Dict[str, Any]:
    """Phase 7 flag: lm_head dtype dominates the ~100 tok/s bar.

    The head is read densely every token (all vocab rows), tied or not.
    Mini FP32: 200,005 x 896 x 4 B = 717 MB/token -> 71.7 GB/s at
    100 tok/s for the head alone.  Decision is JD's, before export.
    """
    rows = vocab * hidden_dim
    options = {}
    for name, bits in (("fp32", 32), ("fp16_bf16", 16), ("int8", 8),
                       ("ternary_i2s_2bit", 2), ("ternary_tl2_1_1.67bit", 1.67)):
        mb = rows * bits / 8 / 1e6
        options[name] = {"mb_per_token": round(mb, 1),
                         "gb_per_s_at_target": round(mb * tok_per_s / 1000, 2)}
    return {"hidden_dim": hidden_dim, "vocab": vocab,
            "tok_per_s_target": tok_per_s, "options": options,
            "note": "head read is dense per token even when tied to "
                    "embeddings; scales/zero-points excluded (small); "
                    "accuracy cost of int8/ternary head is UNMEASURED"}



# --------------------------------------------------------------- CE probe
@dataclass
class CEProbeLedger:
    """CE probe per phase / probe point, baseline before step 1.

    Wraps quillan_ternary.ce_probe (train-graph vs eval-graph CE on fixed
    held-out batches).  A run may not start without a recorded baseline;
    every probe is labelled (tiny/random vs real checkpoint + dataset id)
    so numbers can never be silently promoted.
    """
    model_name: str
    records: List[Dict[str, Any]] = field(default_factory=list)

    def probe(self, model: Any, token_batches: Sequence[Any], *,
              step: int, label: str) -> Dict[str, Any]:
        from quillan_ternary import ce_probe
        if step > 0 and not self.records:
            raise Phase8GateError(
                "CE probe at step>0 with no baseline recorded: baseline "
                "probe at step 0 is required before training spend")
        result = ce_probe(model, token_batches, label=label)
        rec = {"model": self.model_name, "step": step, **result,
               "heldout_ppl_eval_graph": math.exp(result["eval_graph_ce"])}
        self.records.append(rec)
        return rec

    @property
    def has_baseline(self) -> bool:
        return any(r["step"] == 0 for r in self.records)

# --------------------------------------------------------------- dry run
def dry_run(steps: int = 3, seed: int = 0) -> Dict[str, Any]:
    """Tiny/random machinery exercise.  NOT training, NOT a quality number.

    Uses a small synthetic model (declared non-shipped shape) to prove:
    order/full-arch/approval gates refuse correctly, checkpoint gate,
    CE probe recording, convergence monitor, rollback exactness.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    label = "tiny/random dry-run -- NOT training, NOT a quality number"
    log: Dict[str, Any] = {"label": label, "steps": steps, "events": []}

    log["order"] = validate_model_order("mini", {})
    for model, done in (("flagship", {}), ("dragon", {"mini": True})):
        try:
            validate_model_order(model, done)
            raise AssertionError(f"{model} order gate did not refuse")
        except Phase8GateError as exc:
            log["events"].append(f"order gate refused {model}: {exc}")

    cfg = {"router_mode": "dense_pull", "num_experts": 34,
           "body_carrier_mode": False, "use_mod": False, "use_mor": False,
           "vocab_size": VOCAB_SIZE, "max_seq_len": 512,
           "full_mode_every": 1, "compute_aux": True}
    log["full_arch"] = validate_full_arch(cfg)
    for bad in ({"body_carrier_mode": True}, {"full_mode_every": 4},
                {"use_mod": True}, {"router_mode": "gumbel_topk"},
                {"max_seq_len": 2_097_152}):
        try:
            validate_full_arch({**cfg, **bad})
            raise AssertionError(f"full-arch gate accepted {bad}")
        except Phase8GateError:
            log["events"].append(f"full-arch gate refused {bad}")

    run_cfg = {"model": "mini", "lane": "gradient", "steps": steps}
    unapproved = RunApproval(run_id="dry", model="mini", lane="gradient")
    try:
        validate_approval(unapproved, run_id="dry", model="mini",
                          lane="gradient", run_cfg=run_cfg)
        raise AssertionError("unapproved gradient lane accepted")
    except Phase8GateError as exc:
        log["events"].append(f"approval gate refused gradient lane: {exc}")
    approved = RunApproval(
        run_id="dry", model="mini", lane="gradient", jd_approved=True,
        gradient_scope="lora_rank_adapters", gradient_max_epochs=1.0,
        approved_config_hash=config_hash(run_cfg))
    log["approval_mechanics"] = validate_approval(
        approved, run_id="dry", model="mini", lane="gradient",
        run_cfg=run_cfg)
    log["events"].append("approval mechanics OK on synthetic approval "
                         "(proves code path only; not JD approval)")

    tiny = nn.Sequential(nn.Linear(16, 32), nn.Linear(32, 16))
    tiny.train()
    log["checkpoint_gate"] = checkpoint_gate(tiny, tiny.state_dict())
    before = {k: v.clone() for k, v in tiny.state_dict().items()}
    opt = torch.optim.SGD(tiny.parameters(), lr=0.01)
    monitor = ConvergenceMonitor()
    for step in range(steps):
        assert_step_full_arch(tiny, cfg)
        x = torch.randn(4, 16)
        loss = ((tiny(x) - x) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        log["events"].append(
            f"dry step {step}: synthetic MSE {float(loss.detach()):.4f} ({label})")
    # Rollback exactness: restoring `before` must be bit-exact.
    tiny.load_state_dict(before, strict=True)
    log["rollback_exact"] = all(
        torch.equal(before[k], v) for k, v in tiny.state_dict().items())
    # Monitor mechanics on synthetic CE values (labelled, not model CE).
    log["monitor_synthetic"] = [
        monitor.record(step=0, heldout_ce=5.61, label="synthetic"),
        monitor.record(step=1, heldout_ce=0.99, label="synthetic"),
    ]
    log["lm_head_mini"] = lm_head_bandwidth(896)
    log["lm_head_flagship"] = lm_head_bandwidth(2048)
    return log

# ============================================================ EXECUTE (1d)
# Real wiring. Every gate runs BEFORE any training step; any mismatch
# raises Phase8GateError (CLI: exit 2 + ledger entry). Kill criteria stop
# mid-run with status="killed" (CLI exit 3). Tiny/synthetic runs are
# labelled in config, ledger and result -- never quality numbers.
import fnmatch
import os
import re

LANES = ("wsp", "gradient", "wsp+gradient")
# Declared gradient scopes -> parameter-name regexes. An unrecognised
# scope string is treated as comma-separated regexes declared by JD in
# the approved config (still exact-hash bound); empty scope refuses.
SCOPE_PATTERNS = {
    "lora_rank_adapters": [r"lora"],
    "lora+adapters": [r"lora", r"adapter"],
    "adapters": [r"adapter"],
    "norms+lm_head": [r"norm", r"lm_head"],
}
MAX_GRADIENT_TOKENS = 200_000_000   # JD ~200M-token class constraint


class Phase8Kill(RuntimeError):
    """Kill criterion hit mid-run: stop, report, JD decides next lever."""


def scope_patterns(scope: str) -> List[str]:
    if not scope:
        raise Phase8GateError("gradient scope empty: declared scope required")
    return SCOPE_PATTERNS.get(scope, [p.strip() for p in scope.split(",")
                                      if p.strip()])


def select_scoped_params(model: Any, scope: str) -> List[Any]:
    pats = [re.compile(p) for p in scope_patterns(scope)]
    chosen = [(n, p) for n, p in model.named_parameters()
              if any(r.search(n) for r in pats)]
    if not chosen:
        raise Phase8GateError(
            f"gradient scope {scope!r} matches no parameters; refusing "
            "(scoped lane must name real parameters)")
    return chosen


# ------------------------------------------------------------------- data
def extract_text(rec: Any) -> str:
    """Generic samurai_clean_reasoning handling; fail LOUD if unknown.

    Accepts: {text}, {instruction,prompt,question,input}+{response,
    completion,answer,output,target}, {messages:[{role,content}...]},
    {conversations:[{from,value}...]}. Anything else raises -- schema
    is never guessed silently.
    """
    if not isinstance(rec, dict):
        raise Phase8GateError(f"record is not an object: {type(rec).__name__}")
    if isinstance(rec.get("messages"), list) and rec["messages"]:
        parts = []
        for m in rec["messages"]:
            if not isinstance(m, dict) or "content" not in m:
                raise Phase8GateError(f"unrecognized messages entry: {m!r:.120}")
            parts.append(f"{m.get('role','')}: {m['content']}".strip())
        return "\n".join(parts)
    if isinstance(rec.get("conversations"), list) and rec["conversations"]:
        parts = []
        for m in rec["conversations"]:
            if not isinstance(m, dict) or "value" not in m:
                raise Phase8GateError(f"unrecognized conversations entry: {m!r:.120}")
            parts.append(f"{m.get('from','')}: {m['value']}".strip())
        return "\n".join(parts)
    prompt = next((str(rec[k]) for k in TEXT_FIELDS
                   if isinstance(rec.get(k), str) and rec[k].strip()), "")
    target = next((str(rec[k]) for k in TARGET_FIELDS
                   if isinstance(rec.get(k), str) and rec[k].strip()), "")
    if prompt and target:
        return prompt.rstrip() + "\n" + target
    if prompt or target:
        return prompt or target
    raise Phase8GateError(
        f"unrecognized record schema, fields={sorted(rec)}: expected "
        "text / instruction+response / messages / conversations. "
        "Failing loud rather than guessing the corpus format.")


def load_jsonl_records(path: str | pathlib.Path) -> List[Dict[str, Any]]:
    p = pathlib.Path(path)
    if not p.exists():
        raise Phase8GateError(f"data file not found: {p}")
    records, bad = [], 0
    for i, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines()):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        text = extract_text(rec)          # raises loud on unknown schema
        if text.strip():
            records.append({"text": text, "line": i,
                            "hash": hashlib.sha256(text.encode()).hexdigest()})
    if bad:
        raise Phase8GateError(f"{p}: {bad} bad-JSON lines; audit/fix before spend")
    if not records:
        raise Phase8GateError(f"{p}: no usable records")
    return records


def frozen_split(records: Sequence[Dict[str, Any]], *,
                 heldout_frac: float, anchor_frac: float,
                 seed: str = "phase8") -> Dict[str, List[Dict[str, Any]]]:
    """Deterministic hash split: same record -> same split, forever.
    Exact-duplicate texts therefore cannot leak across splits."""
    if not (0 <= heldout_frac < 1 and 0 <= anchor_frac < 1
            and heldout_frac + anchor_frac < 1):
        raise Phase8GateError("split fractions must be in [0,1) and sum < 1")
    out: Dict[str, List[Dict[str, Any]]] = {"train": [], "heldout": [],
                                            "anchor": []}
    for r in records:
        u = int(hashlib.sha256(f"{seed}:{r['hash']}".encode())
                .hexdigest()[:8], 16) / 2**32
        key = ("heldout" if u < heldout_frac else
               "anchor" if u < heldout_frac + anchor_frac else "train")
        out[key].append(r)
    return out


def assert_no_overlap(named: Mapping[str, Sequence[Dict[str, Any]]]) -> None:
    names = list(named)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            both = ({r["hash"] for r in named[names[i]]}
                    & {r["hash"] for r in named[names[j]]})
            if both:
                raise Phase8GateError(
                    f"split leakage: {len(both)} exact texts in both "
                    f"{names[i]} and {names[j]}; refusing before training")


# -------------------------------------------------------------- tokenizers
class ByteTokenizer:
    """TINY/SYNTHETIC ONLY byte tokenizer (ids 0-255). Labelled; using
    it on a real run is refused by execute_run unless cfg declares
    tiny_synthetic=true (which is inside the approved config hash)."""
    label = "byte_synthetic_tiny_only"
    vocab_size = 256

    def encode(self, text: str) -> List[int]:
        return list(text.encode("utf-8", errors="replace")) or [0]

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(int(i) & 0xFF for i in ids).decode("utf-8", "replace")


class VocabJsonTokenizer:
    """Whitespace tokenizer from {token: id} JSON (declared, simple)."""
    label = "vocab_json_whitespace"

    def __init__(self, vocab: Mapping[str, int], unk_id: int = 0):
        self.vocab = dict(vocab); self.unk_id = unk_id
        self.inv = {v: k for k, v in self.vocab.items()}
        self.vocab_size = max(self.vocab.values()) + 1 if self.vocab else 0

    def encode(self, text: str) -> List[int]:
        return [self.vocab.get(t, self.unk_id) for t in text.split()] or [self.unk_id]

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(self.inv.get(int(i), "?") for i in ids)


def load_tokenizer(checkpoint: str | pathlib.Path, *,
                   tiny_synthetic: bool = False) -> Any:
    """Tokenizer from checkpoint dir. Real BPE needs the `tokenizers`
    package + tokenizer.json; absence fails loud (never substitutes a
    fake tokenizer on a real run)."""
    p = pathlib.Path(checkpoint)
    d = p if p.is_dir() else p.parent
    tj = d / "tokenizer.json"
    if tj.exists():
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise Phase8GateError(
                f"{tj} present but `tokenizers` package not installed "
                f"in this venv ({exc}); install it or run where the real "
                "200,005 tokenizer loads. Refusing fake tokenization.")
        tok = Tokenizer.from_file(str(tj))

        class _HF:
            label = f"tokenizer.json:{tj}"
            vocab_size = tok.get_vocab_size()
            def encode(self, text): return tok.encode(text).ids or [0]
            def decode(self, ids): return tok.decode(list(ids))
        return _HF()
    vj = d / "tokenizer_vocab.json"
    if vj.exists():
        return VocabJsonTokenizer(json.loads(vj.read_text(encoding="utf-8-sig")))
    if tiny_synthetic:
        return ByteTokenizer()
    raise Phase8GateError(
        f"no tokenizer.json / tokenizer_vocab.json in {d}; tokenizer "
        "must come from the checkpoint dir (real format unknown until "
        "JD supplies it). Byte tokenizer is tiny/synthetic only.")


def tokenize_records(records, tokenizer, seq_len: int):
    """-> (blocks list[list[int]] length seq_len, total_tokens).
    Records concatenated per-record chunked; short tail padded by
    repeating its own tokens (declared; tiny/real same rule)."""
    blocks, total = [], 0
    for r in records:
        ids = tokenizer.encode(r["text"])
        total += len(ids)
        for s in range(0, max(len(ids), 1), seq_len):
            chunk = ids[s:s + seq_len]
            if len(chunk) < seq_len:
                if len(chunk) < 2:
                    continue
                chunk = (chunk * (seq_len // len(chunk) + 1))[:seq_len]
            blocks.append(chunk)
    if not blocks:
        raise Phase8GateError("tokenization produced no full blocks; "
                              "check seq_len vs record lengths")
    return blocks, total


# ------------------------------------------------------------ tiny model
def make_tiny_synthetic_model(hidden: int = 16, seed: int = 0):
    """Tiny/synthetic LM for machinery tests ONLY. Vocab stays the
    frozen 200,005 so full-arch gates remain honest; hidden/layers are
    NOT Mini shape and it has no Council -- labelled everywhere."""
    import torch
    from torch import nn
    torch.manual_seed(seed)

    class TinySyntheticLM(nn.Module):
        tiny_synthetic = True
        def __init__(self):
            super().__init__()
            self.wte = nn.Embedding(VOCAB_SIZE, hidden)
            self.block = nn.Linear(hidden, hidden)
            self.lora_A = nn.Parameter(torch.randn(hidden, 4) * 0.01)
            self.lora_B = nn.Parameter(torch.randn(4, hidden) * 0.01)
            self.lm_head_bias = nn.Parameter(torch.zeros(VOCAB_SIZE))
            self.config = {"vocab_size": VOCAB_SIZE, "hidden_dim": hidden,
                           "tiny_synthetic": True}
        def forward(self, input_ids):
            h = torch.tanh(self.block(self.wte(input_ids)))
            h = h + (h @ self.lora_A) @ self.lora_B
            return h @ self.wte.weight.T + self.lm_head_bias
    return TinySyntheticLM()


# ------------------------------------------------------------------ ledger
class Ledger:
    def __init__(self, path: str | pathlib.Path):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **fields: Any) -> Dict[str, Any]:
        rec = {"ts": time.time(), "event": event, **fields}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        return rec

    def read(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in
                self.path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ------------------------------------------------------------------ engine
def _logits(model: Any, batch: Any):
    out = model(batch)
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def _ce(model: Any, blocks: Sequence[Sequence[int]], *, batch_size: int,
        device: str, max_batches: int = 8) -> float:
    import torch
    import torch.nn.functional as F
    was_training = getattr(model, "training", False)
    model.eval()
    total, ntok = 0.0, 0
    with torch.no_grad():
        for s in range(0, min(len(blocks), max_batches * batch_size),
                       batch_size):
            b = torch.tensor(blocks[s:s + batch_size], dtype=torch.long,
                             device=device)
            logits = _logits(model, b)
            total += float(F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                b[:, 1:].reshape(-1), reduction="sum"))
            ntok += b[:, 1:].numel()
    model.train(was_training)
    return total / max(ntok, 1)


def gen_check(model: Any, prompt_ids: Sequence[int], *, device: str,
              max_new: int = 12) -> Dict[str, Any]:
    """Greedy generation coherence hook: looping = one token dominating
    or a repeated 4-gram. Reported; kills only if cfg declares it."""
    import torch
    was_training = getattr(model, "training", False)
    model.eval()
    ids = list(prompt_ids)[-64:] or [0]
    out: List[int] = []
    with torch.no_grad():
        for _ in range(max_new):
            b = torch.tensor([ids + out], dtype=torch.long, device=device)
            nxt = int(_logits(model, b)[0, -1].argmax())
            out.append(nxt)
    model.train(was_training)
    dom = max((out.count(t) for t in set(out)), default=0) / max(len(out), 1)
    grams = [tuple(out[i:i + 4]) for i in range(len(out) - 3)]
    looping = dom > 0.8 or len(grams) != len(set(grams))
    return {"generated_ids": out, "dominant_token_frac": dom,
            "looping": bool(looping)}


def save_segment_checkpoint(path, *, model, optimizer, step, run_cfg,
                            extra: Optional[Dict[str, Any]] = None) -> str:
    import torch
    p = pathlib.Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict() if optimizer else None,
                "step": step, "run_cfg": run_cfg,
                "config_hash": config_hash(run_cfg),
                "extra": extra or {}}, p)
    return file_sha256(p)


def execute_run(*, model: Any, tokenizer: Any, run_cfg: Dict[str, Any],
                approval: Optional[RunApproval],
                train_records: List[Dict[str, Any]],
                heldout_records: Optional[List[Dict[str, Any]]] = None,
                anchor_records: Optional[List[Dict[str, Any]]] = None,
                out_dir: str | pathlib.Path,
                completed_gates: Optional[Mapping[str, bool]] = None,
                resume_from: str | pathlib.Path | None = None,
                checkpoint_state_dict: Optional[Mapping[str, Any]] = None,
                ) -> Dict[str, Any]:
    """One segment of a gated Phase 8 run. Gates first, training second.

    run_cfg (all of it inside the approved config hash): model, lane,
    run_id, checkpoint, data, heldout, anchor, compute, max_seq_len,
    router_mode, num_experts, vocab_size, body_carrier_mode, use_mod,
    use_mor, full_mode_every, compute_aux, ppl_target, loss_floor,
    total_steps, max_steps_per_segment, max_minutes_per_segment,
    batch_size, lr, schedule (cosine|linear|constant), warmup_steps,
    grad_clip, precision (bf16|fp16|fp32), gradient_scope,
    gradient_epochs, wsp_sigma, wsp_alpha, wsp_population, wsp_rank,
    wsp_patterns (comma regexes for matrices), probe_every,
    plateau_patience_probes, plateau_min_delta_ce,
    anchor_max_degradation_ce, gen_check_kill, tiny_synthetic,
    heldout_frac, anchor_frac, seed.
    """
    import torch
    import torch.nn.functional as F
    from quillan_eggroll import (PAPER_ALPHA, PAPER_POPULATION, PAPER_SIGMA,
                                 eggroll_step, validate_alpha, validate_sigma)

    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(out / "ledger.jsonl")
    cfg = dict(run_cfg)
    digest = config_hash(cfg)
    label = ("tiny/synthetic -- NOT a quality number"
             if cfg.get("tiny_synthetic") else "real run")
    try:
        # ---- gates, in order, before any step -------------------------
        if cfg.get("lane") not in LANES:
            raise Phase8GateError(f"lane {cfg.get('lane')!r} not in {LANES}")
        if not cfg.get("run_id"):
            raise Phase8GateError("run_id required (approval is per named run)")
        order = validate_model_order(cfg["model"], completed_gates or {})
        arch = validate_full_arch(cfg)
        if int(cfg.get("full_mode_every", 1)) != 1:
            raise Phase8GateError("full_mode_every != 1")
        if approval is None:
            raise Phase8GateError(
                "execution disabled without a JD approval JSON for this "
                "exact run (gradient lane: run/model/lane/scope/epochs/"
                "config-hash; WSP lane: declared run config + hash). "
                "No flag/env substitute.")
        appr = validate_approval(approval, run_id=cfg["run_id"],
                                 model=cfg["model"], lane=cfg["lane"],
                                 run_cfg=cfg)
        if "gradient" in cfg["lane"]:
            if approval.gradient_scope != cfg.get("gradient_scope", ""):
                raise Phase8GateError(
                    f"approval scope {approval.gradient_scope!r} != config "
                    f"scope {cfg.get('gradient_scope')!r}")
            epochs = float(cfg.get("gradient_epochs", 0))
            if not (0 < epochs <= min(2.0, approval.gradient_max_epochs)):
                raise Phase8GateError(
                    f"gradient_epochs={epochs} outside (0, min(2, approved "
                    f"{approval.gradient_max_epochs})]")
        if isinstance(tokenizer, ByteTokenizer) and not cfg.get("tiny_synthetic"):
            raise Phase8GateError("byte tokenizer on a non-tiny run refused")
        # data audit gate + frozen splits
        splits = frozen_split(
            train_records,
            heldout_frac=float(cfg.get("heldout_frac", 0.0))
            if heldout_records is None else 0.0,
            anchor_frac=float(cfg.get("anchor_frac", 0.0))
            if anchor_records is None else 0.0,
            seed=str(cfg.get("seed", "phase8")))
        train = splits["train"]
        heldout = heldout_records if heldout_records is not None \
            else splits["heldout"]
        anchor = anchor_records if anchor_records is not None \
            else splits["anchor"]
        if not train or not heldout:
            raise Phase8GateError(
                "need non-empty train AND held-out (file or declared "
                "heldout_frac split); CE probe baseline is mandatory")
        assert_no_overlap({"train": train, "heldout": heldout,
                          **({"anchor": anchor} if anchor else {})})
        seq = int(cfg["max_seq_len"]); bs = int(cfg.get("batch_size", 2))
        train_blocks, train_tokens = tokenize_records(train, tokenizer, seq)
        held_blocks, held_tokens = tokenize_records(heldout, tokenizer, seq)
        anchor_blocks, anchor_tokens = (tokenize_records(anchor, tokenizer, seq)
                                        if anchor else ([], 0))
        total_steps = int(cfg.get("total_steps", 0))
        if total_steps <= 0:
            raise Phase8GateError("total_steps must be declared > 0")
        if "gradient" in cfg["lane"]:
            planned_tokens = total_steps * bs * seq
            if planned_tokens > MAX_GRADIENT_TOKENS:
                raise Phase8GateError(
                    f"planned gradient tokens {planned_tokens} > JD "
                    f"~200M cap {MAX_GRADIENT_TOKENS}")
            planned_epochs = planned_tokens / max(train_tokens, 1)
            if planned_epochs > float(cfg["gradient_epochs"]) + 1e-9:
                raise Phase8GateError(
                    f"planned {planned_epochs:.3f} epochs (steps*batch*seq "
                    f"/ train_tokens={train_tokens}) exceeds declared "
                    f"gradient_epochs={cfg['gradient_epochs']}")
        # checkpoint strict round-trip gate
        ckpt_gate = None
        if checkpoint_state_dict is not None:
            ckpt_gate = checkpoint_gate(model, checkpoint_state_dict)
            sd = {k: v for k, v in checkpoint_state_dict.items()
                  if k not in MIGRATION_DROPS}
            model.load_state_dict(sd, strict=True)
        ledger.write("gates_passed", run_id=cfg["run_id"], label=label,
                     config_hash=digest, order=order, arch=arch,
                     approval=appr, checkpoint_gate=ckpt_gate,
                     train_records=len(train), heldout_records=len(heldout),
                     anchor_records=len(anchor), train_tokens=train_tokens,
                     heldout_tokens=held_tokens, anchor_tokens=anchor_tokens,
                     tokenizer=getattr(tokenizer, "label", type(tokenizer).__name__))
    except Exception as exc:
        ledger.write("gate_refused", run_id=cfg.get("run_id"), label=label,
                     config_hash=digest, error=f"{type(exc).__name__}: {exc}")
        raise

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    precision = str(cfg.get("precision", "bf16"))
    use_amp = device == "cuda" and precision in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    if device == "cpu" and precision != "fp32":
        ledger.write("precision_fallback", requested=precision,
                     actual="fp32-cpu", label=label)

    # ---- resume --------------------------------------------------------
    start_step, resume_opt = 0, None
    if resume_from:
        blob = torch.load(resume_from, map_location="cpu",
                          weights_only=False)
        if blob.get("config_hash") != digest:
            ledger.write("gate_refused", run_id=cfg["run_id"],
                         error="resume config_hash mismatch")
            raise Phase8GateError(
                "resume checkpoint config_hash "
                f"{str(blob.get('config_hash'))[:12]}... != run config "
                f"{digest[:12]}...; config changed -- JD re-approves")
        checkpoint_gate(model, blob["state_dict"])
        model.load_state_dict(blob["state_dict"], strict=True)
        start_step, resume_opt = int(blob["step"]), blob.get("optimizer")
        ledger.write("resumed", run_id=cfg["run_id"], step=start_step,
                     from_path=str(resume_from), label=label)

    # ---- baseline CE probe (mandatory, step 0) -------------------------
    monitor = ConvergenceMonitor(
        ppl_target=float(cfg.get("ppl_target", PPL_TARGET)),
        loss_floor=float(cfg.get("loss_floor", LOSS_FLOOR)),
        plateau_patience_probes=int(cfg.get("plateau_patience_probes", 5)),
        plateau_min_delta_ce=float(cfg.get("plateau_min_delta_ce", 0.01)))
    prior = [r for r in ledger.read() if r.get("event") == "ce_probe"]
    baseline_anchor_ce = None
    if start_step == 0 or not prior:
        base_ce = _ce(model, held_blocks, batch_size=bs, device=device)
        rec = monitor.record(step=start_step, heldout_ce=base_ce, label=label)
        baseline_anchor_ce = (_ce(model, anchor_blocks, batch_size=bs,
                                  device=device) if anchor_blocks else None)
        ledger.write("ce_probe", run_id=cfg["run_id"], step=start_step,
                     heldout_ce=base_ce, anchor_ce=baseline_anchor_ce,
                     baseline=True, label=label, verdict=rec)
        if rec["action"] == "kill":
            ledger.write("killed", run_id=cfg["run_id"], step=start_step,
                         reason=rec["reason"], label=label)
            return {"status": "killed", "step": start_step,
                    "reason": rec["reason"], "config_hash": digest,
                    "ledger": str(ledger.path), "label": label}
    else:
        for r in prior:      # rebuild monitor history for plateau rule
            monitor.history.append({"step": r["step"],
                                    "heldout_ce": r["heldout_ce"]})
        baseline_anchor_ce = prior[0].get("anchor_ce")

    # ---- lane setup -----------------------------------------------------
    optimizer = None
    scoped: List[Any] = []
    if "gradient" in cfg["lane"]:
        scoped = select_scoped_params(model, cfg["gradient_scope"])
        chosen_ids = {id(p) for _, p in scoped}
        for _, p in model.named_parameters():
            p.requires_grad_(id(p) in chosen_ids)
        optimizer = torch.optim.AdamW(
            [p for _, p in scoped], lr=float(cfg.get("lr", 1e-4)),
            weight_decay=float(cfg.get("weight_decay", 0.0)))
        if resume_opt:
            optimizer.load_state_dict(resume_opt)
        ledger.write("gradient_scope", run_id=cfg["run_id"],
                     scope=cfg["gradient_scope"],
                     params=[n for n, _ in scoped],
                     trainable=sum(p.numel() for _, p in scoped),
                     label=label)
    wsp_mats: List[Any] = []
    if "wsp" in cfg["lane"]:
        pats = [re.compile(p) for p in
                str(cfg.get("wsp_patterns", r"lora_B|adapter")).split(",")]
        wsp_mats = [(n, p) for n, p in model.named_parameters()
                    if p.dim() == 2 and any(r.search(n) for r in pats)]
        if not wsp_mats:
            ledger.write("gate_refused", run_id=cfg["run_id"],
                         error="WSP patterns match no 2D parameters")
            raise Phase8GateError(
                f"wsp_patterns={cfg.get('wsp_patterns')!r} match no 2D "
                "parameters; declare real matrices in approved config")
        validate_sigma(float(cfg.get("wsp_sigma", PAPER_SIGMA)))
        validate_alpha(float(cfg.get("wsp_alpha", PAPER_ALPHA)))
        ledger.write("wsp_scope", run_id=cfg["run_id"],
                     matrices=[n for n, _ in wsp_mats],
                     sigma=float(cfg.get("wsp_sigma", PAPER_SIGMA)),
                     alpha=float(cfg.get("wsp_alpha", PAPER_ALPHA)),
                     population=int(cfg.get("wsp_population",
                                            PAPER_POPULATION)),
                     label=label)

    def lr_at(step: int) -> float:
        base = float(cfg.get("lr", 1e-4))
        warm = int(cfg.get("warmup_steps", 0))
        if warm and step < warm:
            return base * (step + 1) / warm
        frac = min(1.0, step / max(total_steps, 1))
        sched = str(cfg.get("schedule", "cosine"))
        if sched == "cosine":
            return base * 0.5 * (1 + math.cos(math.pi * frac))
        if sched == "linear":
            return base * (1 - frac)
        return base

    seg_cap = int(cfg.get("max_steps_per_segment", total_steps))
    deadline = time.time() + float(cfg.get("max_minutes_per_segment", 1e9)) * 60
    end_step = min(total_steps, start_step + seg_cap)
    rng = torch.Generator().manual_seed(int(cfg.get("seed", 0))
                                        if str(cfg.get("seed", 0)).isdigit()
                                        else 0)
    probe_every = int(cfg.get("probe_every", 0)) or max(end_step, 1)
    status, reason, step = "segment_complete", "", start_step
    model.train()
    try:
        for step in range(start_step, end_step):
            if time.time() > deadline:
                reason = "segment time cap reached (Colab limit guard)"
                break
            assert_step_full_arch(model, cfg)   # dense-pull cfg, train()
            if "gradient" in cfg["lane"]:
                for g in optimizer.param_groups:
                    g["lr"] = lr_at(step)
                idx = torch.randint(0, len(train_blocks), (bs,),
                                    generator=rng).tolist()
                batch = torch.tensor([train_blocks[i] for i in idx],
                                     dtype=torch.long, device=device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device, dtype=amp_dtype,
                                    enabled=use_amp):
                    logits = _logits(model, batch)
                    loss = F.cross_entropy(
                        logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                        batch[:, 1:].reshape(-1))
                if not math.isfinite(float(loss.detach())):
                    raise Phase8Kill(f"non-finite train loss at step {step}")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for _, p in scoped],
                    float(cfg.get("grad_clip", 1.0)))
                optimizer.step()
                ledger.write("step", run_id=cfg["run_id"], lane="gradient",
                             step=step + 1, train_ce=float(loss.detach()),
                             grad_norm=float(grad_norm), lr=lr_at(step),
                             label=label)
            if "wsp" in cfg["lane"]:
                pop = int(cfg.get("wsp_population", PAPER_POPULATION))
                seeds = [int(cfg.get("seed", 0)) * 100003 + step * 1009 + i
                         if str(cfg.get("seed", 0)).isdigit()
                         else step * 1009 + i for i in range(max(pop // 2, 1))]
                for name, param in wsp_mats:
                    anchor0 = param.detach().clone()   # AWD anchor
                    orig = param.detach().clone()

                    def fitness(mat, _p=param):
                        with torch.no_grad():
                            _p.copy_(mat)
                        return -_ce(model, train_blocks[:bs * 2],
                                    batch_size=bs, device=device)
                    res = eggroll_step(
                        orig, anchor0, fitness, seeds,
                        rank=int(cfg.get("wsp_rank", 4)),
                        sigma=float(cfg.get("wsp_sigma", PAPER_SIGMA)),
                        alpha=float(cfg.get("wsp_alpha", PAPER_ALPHA)))
                    with torch.no_grad():
                        param.copy_(res.theta)   # rollback exact on reject
                    model.train()
                    ledger.write("wsp_generation", run_id=cfg["run_id"],
                                 step=step + 1, matrix=name,
                                 accepted=res.accepted,
                                 metrics=res.metrics, label=label)
            done = step + 1
            if done % probe_every == 0 or done == end_step:
                ce = _ce(model, held_blocks, batch_size=bs, device=device)
                anchor_ce = (_ce(model, anchor_blocks, batch_size=bs,
                                 device=device) if anchor_blocks else None)
                rec = monitor.record(step=done, heldout_ce=ce, label=label)
                gc = gen_check(model, held_blocks[0][:16], device=device)
                ledger.write("ce_probe", run_id=cfg["run_id"], step=done,
                             heldout_ce=ce, anchor_ce=anchor_ce,
                             baseline=False, label=label, verdict=rec,
                             gen_check=gc)
                model.train()
                if rec["action"] == "kill":
                    raise Phase8Kill(rec["reason"])
                if (anchor_ce is not None and baseline_anchor_ce is not None
                        and anchor_ce - baseline_anchor_ce
                        > float(cfg.get("anchor_max_degradation_ce", 0.5))):
                    raise Phase8Kill(
                        f"anchor CE degraded {baseline_anchor_ce:.4f} -> "
                        f"{anchor_ce:.4f} beyond declared limit "
                        f"{cfg.get('anchor_max_degradation_ce', 0.5)} "
                        "(forgetting kill)")
                if gc["looping"] and cfg.get("gen_check_kill"):
                    raise Phase8Kill("gen_check looping (coherence kill)")
                if rec["action"] == "target_met":
                    status, reason = "target_met", rec["reason"]
                    step = done - 1
                    break
        else:
            step = end_step - 1
    except Phase8Kill as kill:
        status, reason = "killed", str(kill)
        ledger.write("killed", run_id=cfg["run_id"], step=step + 1,
                     reason=reason, label=label)
    final_step = step + 1 if end_step > start_step else start_step
    if status == "segment_complete" and final_step >= total_steps:
        status = "complete"
    ckpt_path = out / f"checkpoint_step{final_step}.pt"
    sha = save_segment_checkpoint(ckpt_path, model=model,
                                  optimizer=optimizer, step=final_step,
                                  run_cfg=cfg,
                                  extra={"status": status, "label": label})
    (out / "latest.json").write_text(json.dumps(
        {"checkpoint": str(ckpt_path), "sha256": sha, "step": final_step,
         "config_hash": digest, "status": status}, indent=2))
    ledger.write("segment_saved", run_id=cfg["run_id"], step=final_step,
                 status=status, reason=reason, checkpoint=str(ckpt_path),
                 sha256=sha, label=label)
    return {"status": status, "reason": reason, "step": final_step,
            "total_steps": total_steps, "config_hash": digest,
            "checkpoint": str(ckpt_path), "checkpoint_sha256": sha,
            "ledger": str(ledger.path), "label": label,
            "train_tokens": train_tokens, "heldout_tokens": held_tokens}
