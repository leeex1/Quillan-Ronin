#!/usr/bin/env python3
"""Memory-lean 3-model structural acceptance: Mini/Main ONI + Dragon Modelfile.

Read-only. Does not claim coherence, benchmark quality, or canonical promotion.
"""

from pathlib import Path
import importlib.util

SCRIPTS = Path(r"F:\02_QUILLAN\scripts\adapter_diagnostics")
spec = importlib.util.spec_from_file_location(
    "final_acceptance_lean", SCRIPTS / "final_acceptance_lean.py"
)
lean = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lean)

results = {}
for name in ("mini", "main"):
    results[name] = lean.check_one(name)

mofile = Path(r"F:\02_QUILLAN\exports\Modelfile.dragon_standard")
source = Path(r"F:\02_QUILLAN\Modelfile.dragon")
if mofile.exists() and source.exists():
    txt = mofile.read_text(encoding="utf-8", errors="replace")
    src = source.read_text(encoding="utf-8", errors="replace")
    si, mi = src.find("SYSTEM "), src.find("MESSAGE user")
    canonical = src[si:mi].rstrip() if si >= 0 and mi > si else ""
    dragon_ok = (
        "sha256-89056211c7c712d163f68242223aaf2fee22bef5c6388d0971c131142f25bc01" in txt
        and "num_ctx 2097152" in txt
        and bool(canonical)
        and canonical in txt
    )
    results["dragon"] = {
        "status": "PASS" if dragon_ok else "FAIL",
        "clean_base": "sha256-89056211...",
        "num_ctx_2097152": "num_ctx 2097152" in txt,
        "canonical_system_block": canonical in txt,
        "system_block_len": len(canonical),
    }
else:
    results["dragon"] = {"status": "FAIL", "reason": "Modelfile missing"}

import json

print(json.dumps(results, indent=2))
