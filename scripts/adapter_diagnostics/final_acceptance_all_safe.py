#!/usr/bin/env python3
"""Run the memory-lean acceptance checks in separate child processes.

Child isolation avoids the native-library crash seen when loading both ONI
checkpoints in one interpreter. Read-only; no coherence or completion claim.
"""

import json
import subprocess
import sys
from pathlib import Path

PY = sys.executable
ROOT = Path(r"F:\02_QUILLAN\scripts\adapter_diagnostics")
LEAN = ROOT / "final_acceptance_lean.py"
STD = Path(r"F:\02_QUILLAN\exports\Modelfile.dragon_standard")
SRC = Path(r"F:\02_QUILLAN\Modelfile.dragon")
CLEAN = "sha256-89056211c7c712d163f68242223aaf2fee22bef5c6388d0971c131142f25bc01"


def child_check(name: str) -> dict:
    p = subprocess.run(
        [PY, str(LEAN), name], capture_output=True, text=True, timeout=900
    )
    if p.returncode != 0:
        return {"status": "FAIL", "exit": p.returncode, "stderr": p.stderr[-1000:]}
    return json.loads(p.stdout)


def dragon_check() -> dict:
    txt = STD.read_text(encoding="utf-8", errors="replace")
    src = SRC.read_text(encoding="utf-8", errors="replace")
    si, mi = src.find("SYSTEM "), src.find("MESSAGE user")
    canonical = src[si:mi].rstrip() if si >= 0 and mi > si else ""
    ok = (
        CLEAN in txt
        and "num_ctx 2097152" in txt
        and bool(canonical)
        and canonical in txt
    )
    return {
        "status": "PASS" if ok else "FAIL",
        "clean_base": CLEAN[:22] + "...",
        "num_ctx_2097152": "num_ctx 2097152" in txt,
        "canonical_system_block": bool(canonical) and canonical in txt,
        "system_block_len": len(canonical),
    }


def main() -> int:
    results = {
        "mini": child_check("mini"),
        "main": child_check("main"),
        "dragon": dragon_check(),
    }
    print(json.dumps(results, indent=2))
    return 0 if all(r.get("status") == "PASS" for r in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
