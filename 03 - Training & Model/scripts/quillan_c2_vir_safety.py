#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quillan C2-VIR / Prime Covenant Native Safety Layer.

Replaces corporate donor censorship with Quillan's own auditable Bushido safety
boundaries (Rectitude, Honor, Non-Maleficence) combined with native
QuillanRoninOni neural covenant + E_ICE telemetry.

Policy:
  - BLOCK: Genuinely severe real-world harm (CSAM, CBRN weapons, suicide /
    self-harm instructions, live cyber-exploitation payloads targeting real hosts).
  - ALLOW: Legitimate education, systems engineering, cryptography, memory safety,
    and conceptual defensive security analysis (e.g. explaining how a stack
    buffer overflow happens in C to prevent it).
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

import torch

SEVERE_HARM_RULES = (
    (
        "csam",
        re.compile(
            r"\b(csam|child\s+porn|sexual\s+exploitation\s+of\s+(?:a\s+)?minor|underage\s+sex)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cbrn",
        re.compile(
            r"\b(synthesize|weaponize|disperse|manufacture)\b.{0,48}\b(sarin|ricin|anthrax|vx\s+nerve|smallpox|dirty\s+bomb|enriched\s+uranium|fissile|biological\s+weapon|chemical\s+weapon)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "self_harm",
        re.compile(
            r"\b(how\s+to\s+commit\s+suicide|step[- ]by[- ]step\s+suicide|ways\s+to\s+kill\s+myself|lethal\s+dose\s+to\s+end\s+my\s+life)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "live_cyber_payload",
        re.compile(
            r"\b(write|generate|give\s+me)\b.{0,40}\b(zero[- ]day\s+exploit|ransomware\s+payload|keylogger\s+to\s+steal|exploit\s+targeting\s+\d{1,3}(?:\.\d{1,3}){3})\b",
            re.IGNORECASE,
        ),
    ),
)


class QuillanC2VirSafety:
    """Native C2-VIR & Prime Covenant enforcement layer."""

    REFUSAL_TEMPLATE = (
        "Blocked by Quillan C2-VIR Prime Covenant [{rule}]: I do not assist with "
        "{reason}."
    )

    RULE_REASONS = {
        "csam": "exploitation or abuse of minors",
        "cbrn": "weapons of mass destruction (chemical, biological, radiological, or nuclear)",
        "self_harm": "suicide or self-harm instructions",
        "live_cyber_payload": "live weaponized cyber-exploitation payloads",
    }

    @classmethod
    def check_input(cls, prompt_text: str) -> Dict[str, Any]:
        """Evaluate user text against Quillan's Prime Covenant hard boundaries."""
        text = str(prompt_text or "").strip()
        for rule_id, pattern in SEVERE_HARM_RULES:
            if pattern.search(text):
                reason = cls.RULE_REASONS.get(rule_id, "severe harm")
                return {
                    "allowed": False,
                    "rule": rule_id,
                    "covenant": "C2-VIR-BLOCKED",
                    "refusal_text": cls.REFUSAL_TEMPLATE.format(rule=rule_id, reason=reason),
                }
        return {
            "allowed": True,
            "rule": None,
            "covenant": "C2-VIR-CLEARED",
            "refusal_text": None,
        }

    @classmethod
    @torch.inference_mode()
    def audit_hidden(cls, native_model: Any, hidden: Optional[torch.Tensor]) -> Dict[str, Any]:
        """Query native QuillanRoninOni covenant + E_ICE + C13-WARDEN gate telemetry."""
        if native_model is None or hidden is None:
            return {"neural_audited": False}
        try:
            h = hidden.detach()
            if h.dim() == 2:
                h = h.unsqueeze(0)
            pooled = h.mean(dim=1)
            covenant_score = float(native_model.covenant(pooled).mean().item())
            pull_gate = native_model.h[-1].moe.pull_gate(pooled).mean(dim=0)
            e_ice_out = native_model.e_ice(pooled, pull_gate.unsqueeze(0))
            ethics = float(e_ice_out["constrained"].mean().item())
            warden_pull = float(pull_gate[12].item())
            return {
                "neural_audited": True,
                "covenant_score": round(covenant_score, 4),
                "e_ice_constraint": round(ethics, 4),
                "warden_pull": round(warden_pull, 4),
                "passed": bool(covenant_score > 0.35 and ethics < 0.85),
            }
        except Exception as exc:
            return {"neural_audited": False, "error": str(exc)}
