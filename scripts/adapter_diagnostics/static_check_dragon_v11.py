#!/usr/bin/env python3
from pathlib import Path
import hashlib

std_path = Path(r"F:\02_QUILLAN\exports\Modelfile.dragon_standard")
v11_path = Path(r"F:\02_QUILLAN\exports\Modelfile.dragon_standard_guard_v11")
std = std_path.read_text(encoding="utf-8", errors="replace")
v11 = v11_path.read_text(encoding="utf-8", errors="replace")
marker = 'SYSTEM """'
p = std.find(marker)
if p < 0:
    raise SystemExit("standard SYSTEM marker missing")
s = p + len(marker)
e = std.find('\n"""', s)
if e < 0:
    raise SystemExit("standard SYSTEM terminator missing")
canon = std[s:e].rstrip("\r\n")
b = v11_path.read_bytes()
print(f"canonical_len={len(canon)}")
print(f"canonical_preserved={canon in v11}")
print(f"num_ctx={'PARAMETER num_ctx 2097152' in v11}")
print(
    f"clean_blob={'sha256-89056211c7c712d163f68242223aaf2fee22bef5c6388d0971c131142f25bc01' in v11}"
)
print(
    f"forbidden_literal={any(x in v11 for x in ('Falcon', 'TII', 'Technology Innovation Institute'))}"
)
print(f"no_yes_no_rule={"No, I'm" in v11}")
print(f"bytes={len(b)}")
print(f"sha256={hashlib.sha256(b).hexdigest()}")
