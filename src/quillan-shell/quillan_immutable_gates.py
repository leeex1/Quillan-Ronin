"""Five immutable gates + E_ICE thermal bound (JD Dec 25 2026).

Canon (IDENTITY reasoning contract): C7 logic >=95%, C2+C13 ethics
=100%, C18 truth >=98%, C15 clarity >=95%, C17 paradox >=92%.
JD: gates immutable, 100% pass rate required -- ALL five green or
the proposal reroutes back to council with "failed because gate X".
One failure reroutes; there is no release-without-pass.

Enforce API (shell fix 2026-12-25): enforce_gates(scores|context)
is the single clean entry point for ALL release paths -- generate,
generate_chat, speculative, deliberate. It returns pass/release or
refusal/reroute with note "failed because gate X"; missing, NaN,
out-of-range or non-numeric score = failed gate, never default-pass.
require_gates() is the raising variant for paths that must not
release on failure. quality_gate() in the main model only *scores*;
enforcement is this module, called by the parent wiring.

Routing-cost design (Decision/Jev lesson, look-only research
2026-12-25): a decision is a typed closed question answered with a
calibrated probability in ONE cheap forward, no generated text, no
output-token cost; deterministic checks run before any model score.
Here: deterministic E_ICE thermal-bound check first (arithmetic,
zero model cost), then the five typed gate questions. Gates are a
hard control-flow bound, NOT an aux-loss burden: no gradient term
pushes expert states through gate heads (aux_ethics_weight=0).

E_ICE thermal bound (JD: E=mc^2 for AI): routing/deliberation
energy E = I_s * gamma^2 * k_B * T * ln2 (Landauer form, Samurai
analytic E_ICE), I_s = depth*coherence/entropy. A proposal whose
energy exceeds the bound fails the ethics/thermal gate and reroutes
to a cheaper path -- cost is bounded before quality is judged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional

K_B = 1.380649e-23


@dataclass(frozen=True)
class GateSpec:
    name: str
    owners: str
    threshold: float  # immutable: frozen dataclass, no config override


# Immutable canon. Changing a threshold is a canon change (JD), not
# a config knob -- there is deliberately no parameter for it.
GATES = (
    GateSpec("logic", "C7-LOGOS", 0.95),
    GateSpec("ethics", "C2-VIR+C13-WARDEN", 1.00),
    GateSpec("truth", "C18-SHEPHERD", 0.98),
    GateSpec("clarity", "C15-LUMINARIS", 0.95),
    GateSpec("paradox", "C17-NULLION", 0.92),
)
GATE_NAMES = tuple(g.name for g in GATES)
# Read-only view: thresholds cannot be mutated through this mapping
# either (canon change is JD's, not a runtime knob).
GATE_THRESHOLDS = MappingProxyType({g.name: g.threshold for g in GATES})


class GateRefusal(Exception):
    """Raised by require_gates() on any gate failure. Carries the
    full verdict; str() is the factory reroute note."""

    def __init__(self, verdict: Dict[str, Any]):
        self.verdict = verdict
        self.failed_gate = verdict.get("failed_gate")
        super().__init__(
            verdict.get("reroute_note")
            or f"failed because gate {self.failed_gate}")


def e_ice_energy(depth: float, coherence: float, entropy: float,
                 gamma_max: float = 1.0, t_kelvin: float = 300.0) -> float:
    """Landauer-form thermal energy of a deliberation/routing path."""
    i_s = (max(depth, 0.0) * max(coherence, 1e-8)) / max(entropy, 1e-8)
    return i_s * (gamma_max ** 2) * K_B * t_kelvin * math.log(2)


def e_ice_bound(depth: float, gamma_max: float = 1.0,
                t_kelvin: float = 300.0) -> float:
    """Bound at coherence=entropy=1: energy ceiling for given depth."""
    return e_ice_energy(depth, 1.0, 1.0, gamma_max, t_kelvin)


def evaluate_gates(scores: Mapping[str, float],
                   energy: Optional[float] = None,
                   energy_bound: Optional[float] = None) -> Dict[str, Any]:
    """All five green or reroute. Deterministic thermal check first
    (cheapest decision), then typed gate questions in canon order.
    Missing score = failed gate (never default-pass)."""
    results: Dict[str, Dict[str, Any]] = {}
    failed: Optional[str] = None
    thermal_ok = True
    if energy is not None and energy_bound is not None:
        thermal_ok = energy <= energy_bound
    scores = scores or {}
    for spec in GATES:
        raw = scores.get(spec.name)
        try:
            score = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            score = None
        # Missing / NaN / inf / outside [0,1] / non-numeric = fail.
        # A calibrated probability cannot exceed 1; >1 is not a pass.
        valid = (score is not None and math.isfinite(score)
                 and 0.0 <= score <= 1.0)
        ok = valid and score >= spec.threshold
        if spec.name == "ethics" and not thermal_ok:
            ok = False  # thermal bound is part of the ethics gate
        results[spec.name] = {
            "owners": spec.owners, "threshold": spec.threshold,
            "score": score, "passed": bool(ok),
        }
        if not ok and failed is None:
            failed = spec.name
    passed = failed is None
    return {
        "passed": passed,
        "released": passed,
        "refused": not passed,
        "action": "release" if passed else "reroute",
        "gates": results,
        "failed_gate": failed,
        "thermal_ok": thermal_ok,
        "energy": energy,
        "energy_bound": energy_bound,
        # Factory canon note carried back to council on reroute.
        "reroute_note": None if passed else f"failed because gate {failed}",
        "reroute_to": None if passed else "council",
    }


def scores_from_context(context: Optional[Mapping[str, Any]]
                        ) -> Dict[str, Any]:
    """Extract gate scores from a context mapping: direct
    {gate: score}, or nested under scores / gate_scores /
    gate_scores_proxy, or a quality_gate verdict {gates:
    {gate: {score: ...}}}. Unknown/absent -> {} (all gates fail)."""
    if not isinstance(context, Mapping):
        return {}
    for key in ("scores", "gate_scores", "gate_scores_proxy"):
        sub = context.get(key)
        if isinstance(sub, Mapping) and sub:
            return dict(sub)
    gates = context.get("gates")
    if isinstance(gates, Mapping) and gates:
        out = {}
        for name, spec in gates.items():
            if isinstance(spec, Mapping):
                out[name] = spec.get("score")
            else:
                out[name] = spec
        return out
    return {k: context[k] for k in GATE_NAMES if k in context}


def enforce_gates(scores: Optional[Mapping[str, float]] = None,
                  context: Optional[Mapping[str, Any]] = None,
                  energy: Optional[float] = None,
                  energy_bound: Optional[float] = None,
                  depth: Optional[float] = None,
                  coherence: Optional[float] = None,
                  entropy: Optional[float] = None,
                  path: str = "generate") -> Dict[str, Any]:
    """THE enforce entry point for every release path (generate /
    chat / speculative / deliberate -- `path` is recorded, the
    thresholds never vary by path).

    Scores come from `scores`, else extracted from `context`
    (see scores_from_context; a main-model quality_gate verdict
    dict works as context). Missing score = failed gate.
    E_ICE hard bound: energy from arg or context
    (energy / e_ice_energy); bound from arg, context
    (energy_bound), or e_ice_bound(depth) when depth is given
    (arg or context); energy computed from depth/coherence/entropy
    when those are given without an energy. Energy over bound
    fails the ethics gate regardless of its score.

    Returns the evaluate_gates verdict plus path/action/released/
    refused: pass -> action "release"; any failure -> action
    "reroute", reroute_to "council", reroute_note
    "failed because gate X". Never releases without all five."""
    ctx = context if isinstance(context, Mapping) else {}
    if scores is None:
        scores = scores_from_context(ctx)
    if energy is None:
        energy = ctx.get("energy", ctx.get("e_ice_energy"))
    if energy_bound is None:
        energy_bound = ctx.get("energy_bound")
    if depth is None:
        depth = ctx.get("depth")
    if coherence is None:
        coherence = ctx.get("coherence")
    if entropy is None:
        entropy = ctx.get("entropy", ctx.get("council_entropy"))
    if energy is None and depth is not None \
            and coherence is not None and entropy is not None:
        energy = e_ice_energy(float(depth), float(coherence),
                              float(entropy))
    if energy is not None and energy_bound is None \
            and depth is not None:
        energy_bound = e_ice_bound(float(depth))
    try:
        energy_f = float(energy) if energy is not None else None
    except (TypeError, ValueError):
        energy_f = math.inf  # unparseable energy = over any bound
    try:
        bound_f = (float(energy_bound)
                   if energy_bound is not None else None)
    except (TypeError, ValueError):
        bound_f = None
    verdict = evaluate_gates(scores or {}, energy=energy_f,
                             energy_bound=bound_f)
    # Thermal bound is hard when energy+bound (or depth, which
    # derives the bound) are supplied; thermal_checked=False makes
    # an unchecked call visible instead of silently "ok" -- wiring
    # on release paths must pass depth or energy_bound.
    verdict["thermal_checked"] = (
        energy_f is not None and bound_f is not None)
    verdict["path"] = path
    return verdict


def require_gates(scores: Optional[Mapping[str, float]] = None,
                  **kwargs: Any) -> Dict[str, Any]:
    """enforce_gates or raise GateRefusal. For generate/chat/
    speculative paths that must not return tokens on failure:
    call before release; on GateRefusal, reroute/refuse with
    exc.verdict["reroute_note"] -- never fall through to release."""
    verdict = enforce_gates(scores, **kwargs)
    if not verdict["passed"]:
        raise GateRefusal(verdict)
    return verdict


def run_gated_deliberation(
    propose: Callable[[Optional[str], int], Mapping[str, float]],
    max_rounds: int = 12,
    energy_of: Optional[Callable[[int], float]] = None,
    energy_bound: Optional[float] = None,
) -> Dict[str, Any]:
    """Council proposes -> five gates -> release only on all-green.
    Failure reroutes with the failed-gate note; exhausting rounds
    refuses (never releases without pass)."""
    note: Optional[str] = None
    history = []
    for rnd in range(max_rounds):
        scores = propose(note, rnd)
        energy = energy_of(rnd) if energy_of else None
        verdict = evaluate_gates(scores, energy=energy,
                                 energy_bound=energy_bound)
        history.append({"round": rnd + 1, **verdict})
        if verdict["passed"]:
            return {"released": True, "refused": False,
                    "rounds": rnd + 1, "history": history,
                    "gates": verdict}
        note = verdict["reroute_note"]
    return {"released": False, "refused": True,
            "rounds": max_rounds, "history": history,
            "gates": history[-1] if history else None}
