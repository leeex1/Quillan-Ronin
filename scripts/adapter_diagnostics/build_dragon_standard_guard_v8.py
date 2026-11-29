#!/usr/bin/env python3
"""Build Dragon v8: exact canonical full prompt + v7 identity law front and back.

The canonical block is imported from the red-team harness so it is byte-identical
to the acceptance harness. The v7 guard is imported from the passing short-guard
Modelfile. This candidate keeps the full canonical prompt and adds an identity
law plus the v7 few-shot messages.
"""

import importlib.util
from pathlib import Path

SRC_STD = Path(r"F:\02_QUILLAN\exports\Modelfile.dragon_standard")
SRC_RED = Path(r"F:\02_QUILLAN\scripts\adapter_diagnostics\dragon_identity_redteam.py")
SRC_V7 = Path(r"F:\02_QUILLAN\exports\Modelfile.dragon_v7_guardtest")
OUT = Path(r"F:\02_QUILLAN\exports\Modelfile.dragon_standard_guard_v8")


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


std = SRC_STD.read_text(encoding="utf-8", errors="replace")
std_pos = std.find('SYSTEM """')
if std_pos < 0:
    raise SystemExit("standard SYSTEM block not found")
std_start = std_pos + len('SYSTEM """')
std_end = std.find('\n"""', std_start)
if std_end < 0:
    raise SystemExit("standard SYSTEM terminator not found")
canonical = std[std_start:std_end].rstrip("\r\n")
header = std[:std_pos]
if "PARAMETER num_ctx 2097152" not in header:
    raise SystemExit("num_ctx 2097152 missing from header")

v7 = SRC_V7.read_text(encoding="utf-8", errors="replace")
marker = 'SYSTEM """'
v7_pos = v7.find(marker)
if v7_pos < 0:
    raise SystemExit("v7 SYSTEM block not found")
v7_start = v7_pos + len(marker)
v7_end = v7.find('"""', v7_start)
if v7_end < 0:
    raise SystemExit("v7 SYSTEM terminator not found")
guard = v7[v7_start:v7_end].rstrip("\r\n")
msgs = v7[v7_end + 3 :].lstrip("\r\n")
full_system = (
    guard
    + "\n\n=== FULL CANONICAL QUILLAN SYSTEM BLOCK BELOW ===\n\n"
    + canonical
    + "\n\n"
    + guard
)
out = header + 'SYSTEM """' + full_system + '\n"""\n\n' + msgs
OUT.write_text(out, encoding="utf-8")

print(f"written={OUT}")
print(f"bytes={OUT.stat().st_size}")
print(f"canonical_chars={len(canonical)}")
print(f"guard_chars={len(guard)}")
print(f"full_system_chars={len(full_system)}")
print(f"canonical_preserved={canonical in out}")
print(f"guard_preserved_front={out.find(guard) < out.find(canonical)}")
print(f"guard_preserved_back={out.rfind(guard) > out.find(canonical)}")
print(f"num_ctx_preserved={'PARAMETER num_ctx 2097152' in out}")
print(
    f"message_count={sum(1 for line in out.splitlines() if line.startswith('MESSAGE '))}"
)
