#!/usr/bin/env python3
"""ARC library #6 evaluator: ARC-AGI-1 public TRAINING 400 only.
Program selection by train-pair exact fit; test outputs score only."""
import json, pathlib, sys, collections
ROOT = pathlib.Path.home()/"workspace/quillan-build"
WORK = pathlib.Path.home()/"workspace/quillan-v56-work"
sys.path.insert(0, str(ROOT/"src"))
from quillan_handwritten_arc import solve_task, BASE_PROGRAMS
tasks = sorted((WORK/"benchmarks/arc-agi-1/training").glob("*.json"))
counts = collections.Counter(); solved_by = collections.Counter()
examples = []
for t in tasks:
    r = solve_task(json.loads(t.read_text()))
    counts[r["status"]] += 1
    if r["status"] == "solved":
        solved_by[r["programs"][0]] += 1
        if len(examples) < 10: examples.append([t.stem, r["programs"][0]])
    elif r["status"] == "false_fit" and len(examples) < 20:
        examples.append([t.stem, "false_fit:"+",".join(r["programs"][:3])])
out = {"dataset": "ARC-AGI-1 public training (visible), 400 tasks",
       "n_tasks": len(tasks), "n_base_programs": len(BASE_PROGRAMS),
       "counts": dict(counts),
       "solved_pct": round(100*counts["solved"]/len(tasks), 2),
       "solved_by_program": dict(solved_by.most_common()),
       "examples": examples}
(WORK/"arc-library-eval-2026-12-19.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
