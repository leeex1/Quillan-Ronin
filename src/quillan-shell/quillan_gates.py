"""Phase 1 verification gates: round-trip, manifest, fake-metric scan.

Gate rule: missing_keys == [] and unexpected_keys == [] or the phase
does not pass. No silent strict=False anywhere in shipped paths.
"""
import ast
import json
import pathlib
import re

FAKE_PATTERNS = [
    (r"85\.0\s*-\s*loss\s*\*\s*5", "fabricated ASI score"),
    (r'"fidelity_score":\s*0\.985', "hard-coded fidelity"),
    (r'"memory_wall_broken":\s*True', "unconditional ZeRO claim"),
    (r'"proved":\s*True', "whitelist-as-proof"),
    (r'"verified_family":\s*True', "unverified family claim"),
    (r"load_state_dict\([^)]*strict=False\)(?!.*checked)", "silent strict=False load"),
]


def roundtrip_gate(model, state_dict=None):
    """Save->load into a fresh copy class instance is caller's job;
    here: strict load of state_dict (default own) must be exact."""
    sd = model.state_dict() if state_dict is None else state_dict
    incompatible = model.load_state_dict(sd, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    return {"missing_keys": missing, "unexpected_keys": unexpected,
            "passed": missing == [] and unexpected == []}


def assert_roundtrip(model, state_dict=None):
    r = roundtrip_gate(model, state_dict)
    if not r["passed"]:
        raise RuntimeError(f"round-trip gate FAILED: {r}")
    return r


def manifest_gate(export_dir):
    """Every `from .x import` target in modeling file must exist in dir;
    config.json must parse, no quantization_config:null, seq cap, dense-pull."""
    d = pathlib.Path(export_dir)
    problems = []
    modeling = d / "modeling_quillan_oni.py"
    if modeling.exists():
        tree = ast.parse(modeling.read_text(encoding="utf-8-sig"))
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module:
                if not (d / f"{n.module}.py").exists():
                    problems.append(f"manifest module missing: {n.module}.py")
    cfg_path = d / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        if cfg.get("quantization_config", "absent") is None:
            problems.append("quantization_config: null")
        if int(cfg.get("max_seq_len", 0)) > 4096:
            problems.append(f"max_seq_len {cfg.get('max_seq_len')} > 4096 cap")
        if cfg.get("router_mode", "dense_pull") != "dense_pull":
            problems.append(f"router_mode {cfg.get('router_mode')} != dense_pull")
        if cfg.get("body_carrier_mode"):
            problems.append("body_carrier_mode true in shipped config")
        tok = cfg.get("tokenizer_class")
        if tok == "TokenizersBackend":
            problems.append("tokenizer_class TokenizersBackend does not exist")
    return {"problems": problems, "passed": not problems}


def fake_metric_scan(src_dir):
    hits = []
    for p in sorted(pathlib.Path(src_dir).glob("*.py")):
        if p.name in ("quillan_gates.py",):
            continue
        text = p.read_text(encoding="utf-8-sig", errors="replace")
        for pat, label in FAKE_PATTERNS:
            for m in re.finditer(pat, text):
                line = text[:m.start()].count("\n") + 1
                # oni_paths checked-loader is the sanctioned strict=False
                if p.name == "oni_paths.py" and "strict=False" in pat:
                    continue
                hits.append({"file": p.name, "line": line, "label": label})
    return {"hits": hits, "passed": not hits}


def gap_gate(config):
    """Declared-gap gate (Task 1c): refuse configs enabling unimplemented
    or deleted items (abductive-jump rebuild, diverse-MoE, shared/segmented,
    MoHGE cluster pull, EvoMoE spawn, MoR/MoD token skipping).

    Accepts a config object or dict. Returns problems/passed like the
    other gates; assert_gap_gate raises."""
    from quillan_gap_declarations import unimplemented_enabled
    bad = unimplemented_enabled(config)
    problems = [
        f"{d.config_flag}=True but {d.name} is {d.status} "
        f"(severity={d.severity}): {d.reason} Handling: {d.handling}"
        for d in bad
    ]
    return {"problems": problems, "passed": not problems,
            "refused": [d.name for d in bad]}


def assert_gap_gate(config):
    r = gap_gate(config)
    if not r["passed"]:
        raise ValueError("declared-gap gate FAILED: " + "; ".join(r["problems"]))
    return r


def checkpoint_gap_gate(missing_keys, unexpected_keys):
    """Classify checkpoint missing/unexpected keys against declared
    handling (drop / train-from-scratch / migrate). Undeclared keys fail;
    declared keys still require the caller to apply + report the handling,
    never a silent load."""
    from quillan_gap_declarations import classify_checkpoint_keys
    return classify_checkpoint_keys(missing_keys, unexpected_keys)
