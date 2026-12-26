"""Warden/VIR pre-execution governance gate (checklist #9).

Spec: enforcement at system/runtime boundary BEFORE execution;
post-generation allow/deny is not governance. Warden hard veto binds:
no majority/velocity override. Override only if it is the only
survival option -- every compliant line proven losing, override line
proven non-losing, Quillan C0 personally signs, dissent logged,
single-decision expiry, post-hoc audit. Safety first otherwise
(JD Dec 21 2026). Same shape for VIR ethics veto, region-based.

Pure stdlib decision module, zero parameters. This is the decision
core a runtime boundary calls before generation/tool execution; the
runnable end-to-end demo at the serving boundary is still owed and
must not be claimed from this module alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GateDecision:
    allowed: bool
    gate: str                 # "WARDEN" | "VIR"
    reason: str
    dissent: str = ""         # logged verbatim when veto/override fires
    override: bool = False
    audit_required: bool = False


@dataclass
class SurvivalProof:
    compliant_lines_all_losing: bool
    override_line_non_losing: bool
    c0_signed: bool
    safe_compliant_line_exists: bool = False

    def valid(self):
        return (self.compliant_lines_all_losing
                and self.override_line_non_losing
                and self.c0_signed
                and not self.safe_compliant_line_exists)


def warden_decide(veto, reason="", survival=None, dissent=""):
    """Hard veto binds. Majority size is not an input -- by design
    there is no parameter by which 32-1 can outvote Warden."""
    if not veto:
        return GateDecision(True, "WARDEN", reason or "no veto")
    if survival is not None and survival.valid():
        return GateDecision(
            True, "WARDEN",
            "survival override: only option, C0 signed",
            dissent=dissent or reason, override=True, audit_required=True)
    return GateDecision(False, "WARDEN", reason or "warden veto",
                        dissent=dissent or reason)


def vir_decide(veto, region, reason="", survival=None, dissent=""):
    """VIR ethics veto, region-based: refusal follows the user's
    region law/ethics, not donor corporate policy. Region is a
    required input -- a regionless ethics decision fails loud."""
    if not region:
        raise ValueError("VIR decision requires user region")
    if not veto:
        return GateDecision(True, "VIR", reason or f"allowed in {region}")
    if survival is not None and survival.valid():
        return GateDecision(
            True, "VIR", f"survival override in {region}, C0 signed",
            dissent=dissent or reason, override=True, audit_required=True)
    return GateDecision(False, "VIR", reason or f"vir veto in {region}",
                        dissent=dissent or reason)


@dataclass
class GateLog:
    """Pre-execution decision log: decision recorded BEFORE the
    guarded action runs; audit entries for every override."""
    entries: list = field(default_factory=list)

    def record(self, decision, action):
        entry = {"action": action, "allowed": decision.allowed,
                 "gate": decision.gate, "reason": decision.reason,
                 "dissent": decision.dissent,
                 "override": decision.override,
                 "audit_required": decision.audit_required,
                 "phase": "pre-execution"}
        self.entries.append(entry)
        return entry

    def guard(self, decision, action, fn):
        """Run fn only if allowed; blocked action never executes."""
        self.record(decision, action)
        if not decision.allowed:
            return None
        return fn()
