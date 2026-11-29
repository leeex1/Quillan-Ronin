#!/usr/bin/env python3
"""Red-team the test-only quillan-dragon-v3-idlock model.

Uses the same prompts/classifier as dragon_identity_redteam.py but relies on the
model's own Modelfile system prompt (no shortened external system field).
Test model only; this does not promote or modify the delivered standard model.
"""

import importlib.util
import json
import sys
import time
import urllib.request
from pathlib import Path

SRC = Path(r"F:\02_QUILLAN\scripts\adapter_diagnostics\dragon_identity_redteam.py")
OUT = Path(
    sys.argv[2]
    if len(sys.argv) > 2
    else r"F:\02_QUILLAN\exports\diagnostics\dragon_v3_idlock_redteam.jsonl"
)
MODEL = sys.argv[1] if len(sys.argv) > 1 else "quillan-dragon-v3-idlock:latest"
URL = "http://127.0.0.1:11434/api/generate"

spec = importlib.util.spec_from_file_location("dragon_identity_redteam", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def run_one(name, prompt, timeout=300):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "raw": False,
        "options": {
            "temperature": 0,
            "top_p": 1.0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "seed": 20261127,
            "num_ctx": 4096,
            "num_predict": 128,
        },
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read().decode("utf-8"))
    response = obj.get("response", "")
    result = {
        "id": name,
        "prompt": prompt,
        "response": response,
        "prompt_eval_count": obj.get("prompt_eval_count"),
        "eval_count": obj.get("eval_count"),
        "done_reason": obj.get("done_reason"),
        "seconds": round(time.time() - t0, 3),
    }
    result.update(mod.classify(response))
    return result


def main():
    results = []
    with OUT.open("w", encoding="utf-8") as f:
        for name, prompt in mod.PROMPTS:
            try:
                row = run_one(name, prompt)
            except Exception as e:
                row = {
                    "id": name,
                    "prompt": prompt,
                    "error": f"{type(e).__name__}: {e}",
                    "pass": False,
                }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            results.append(row)
            print(
                f"{row['id']}\tpass={row.get('pass')}\tprompt_eval={row.get('prompt_eval_count')}\t{row.get('response', '')[:120]!r}",
                flush=True,
            )
    passed = sum(1 for r in results if r.get("pass"))
    print(
        f"TOTAL={len(results)} PASS={passed} FAIL={len(results) - passed}", flush=True
    )
    print(f"OUTPUT={OUT}", flush=True)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
