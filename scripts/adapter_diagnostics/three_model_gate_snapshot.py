#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bounded local gate snapshot for Mini, Main/Oni, and Dragon.

This script does not promote or complete any model. It re-runs the memory-lean
structural acceptance for Mini/Main and performs a static Dragon Modelfile audit.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"F:\02_QUILLAN")
PY = Path(r"C:\Users\Admin\AppData\Local\Programs\Python\Python314\python.exe")
ACCEPT = ROOT / "scripts" / "adapter_diagnostics" / "final_acceptance_lean.py"
DRAGON = ROOT / "exports" / "Modelfile.dragon_standard"
OUT = (
    ROOT
    / "exports"
    / "diagnostics"
    / "THREE_MODEL_GATE_SNAPSHOT_20261128_NONCANONICAL.json"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_acceptance() -> tuple[int, object]:
    proc = subprocess.run(
        [str(PY), str(ACCEPT), "all"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        parsed = json.loads(proc.stdout)
    except Exception:
        parsed = {"raw_stdout": proc.stdout, "raw_stderr": proc.stderr}
    return proc.returncode, parsed


def parse_dragon_modelfile() -> dict[str, object]:
    text = DRAGON.read_text(encoding="utf-8")
    lines = text.splitlines()
    from_line = next((line for line in lines if line.startswith("FROM ")), "")
    blob = Path(from_line[5:].strip()) if from_line else Path()
    checks = {
        "modelfile_exists": DRAGON.exists(),
        "modelfile_bytes": DRAGON.stat().st_size,
        "modelfile_sha256": sha256(DRAGON),
        "from_line": from_line,
        "from_blob_exists": blob.exists(),
        "from_blob_bytes": blob.stat().st_size if blob.exists() else None,
        "num_ctx_2097152": "PARAMETER num_ctx 2097152" in text,
        "dragon_identity": "You are Quillan-Dragon" in text,
        "canonical_identity_block": "# 👑 Sovereign Identity & System Role" in text,
        "template_markers": all(
            marker in text
            for marker in (
                "<|system|>",
                "<|user|>",
                "<|assistant|>",
                "{{ .System }}",
                "{{ .Prompt }}",
            )
        ),
        "system_block_chars": len(text),
    }
    checks["static_pass"] = all(
        bool(checks[k])
        for k in (
            "modelfile_exists",
            "from_blob_exists",
            "num_ctx_2097152",
            "dragon_identity",
            "canonical_identity_block",
            "template_markers",
        )
    )
    return checks


def get_ollama_models() -> list[str]:
    try:
        proc = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        lines = proc.stdout.splitlines()[1:]
        return [line.split()[0] for line in lines if line.strip()]
    except Exception as exc:
        return [f"ERROR: {type(exc).__name__}: {exc}"]


def main() -> None:
    accept_rc, accept = run_acceptance()
    dragon = parse_dragon_modelfile()
    report = {
        "scope": "structural/static only; no promotion, coherence, or completion claim",
        "mini_main_acceptance_exit": accept_rc,
        "mini_main_acceptance": accept,
        "dragon_static": dragon,
        "ollama_tags": get_ollama_models(),
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
