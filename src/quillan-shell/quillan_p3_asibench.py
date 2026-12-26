"""ID 24 ASI-Bench honest eval: real task runner, sandbox subprocess execution,
external scorer. No score without an executed artifact. No loss->score mapping.
"""
import subprocess, sys, tempfile, os, hashlib, json

B_LEVELS = {  # B1-B4 prompt tiers (declared registry)
    "B1": "Solve the task. Output only the answer.",
    "B2": "Solve the task step by step, then output the final answer on its own line.",
    "B3": "Design and implement a solution; verify it against the given examples before answering.",
    "B4": "Research-grade task: state assumptions, implement, test edge cases, then answer.",
}

def run_task_sandboxed(code, timeout=10):
    """Execute candidate code in a subprocess sandbox; return artifact or failure.
    Score is impossible without this artifact existing."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "candidate.py")
        with open(path, "w") as f: f.write(code)
        try:
            p = subprocess.run([sys.executable, path], capture_output=True, text=True,
                               timeout=timeout, cwd=d)
            artifact = {"stdout": p.stdout, "stderr": p.stderr, "returncode": p.returncode,
                        "sha256": hashlib.sha256(code.encode()).hexdigest()}
        except subprocess.TimeoutExpired:
            artifact = {"stdout": "", "stderr": "timeout", "returncode": None,
                        "sha256": hashlib.sha256(code.encode()).hexdigest()}
    return artifact

def score_artifact(artifact, expected_stdout):
    """External scorer: exact stdout match on executed artifact only."""
    assert artifact is not None and "stdout" in artifact, "no artifact, no score"
    return 1.0 if artifact["stdout"].strip() == expected_stdout.strip() and artifact["returncode"] == 0 else 0.0

def asi_bench(tasks, candidate_fn):
    """tasks: [{id, level(B1-B4), prompt, expected_stdout}].
    candidate_fn(task)->code str. Every score backed by executed artifact."""
    rows = []
    for t in tasks:
        assert t["level"] in B_LEVELS
        code = candidate_fn(t)
        artifact = run_task_sandboxed(code)
        rows.append({"id": t["id"], "level": t["level"],
                     "score": score_artifact(artifact, t["expected_stdout"]),
                     "artifact_sha256": artifact["sha256"]})
    return {"rows": rows, "mean_score": sum(r["score"] for r in rows)/len(rows) if rows else 0.0}
