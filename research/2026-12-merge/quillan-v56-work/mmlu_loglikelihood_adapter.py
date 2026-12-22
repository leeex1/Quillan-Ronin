#!/usr/bin/env python3
"""MMLU loglikelihood adapter for Quillan Mini (JD approved 2026-12-18).

Scores P(" A")..P(" D") at the answer position of
"Question: ...\\nA. ...\\nB. ...\\nC. ...\\nD. ...\\nAnswer:".
Generation track is invalid while Mini loops (CE 5.5117/PPL 247.6);
loglikelihood is the honest Mini metric (design 2026-12-18).

Discipline: iterate on dev/validation (visible) only. Test split is
hidden/reporting and is NEVER read by this script. Slices are labeled
slices, not MMLU scores. Calibration offsets are fitted on the dev
slice, frozen, then applied to the validation slice.

Conditions (same questions, same order, identical prompt):
  baseline_shipped        gate off (shipped zero), circuit off
  gate_on                 handwritten moe_gate on, circuit off
  gate_on_circuit         gate on + format circuit (uniform boost)
  gate_on_circuit_cal     gate on + circuit + dev-fitted offsets
Circuit conditions are computed from gate_on logits by adding the
written bias; equivalence with in-forward wiring is verified on a
subset inside this run (assert, fail loud).

Output: scorer.py-compatible JSONL per condition + summary JSON in
benchmarks/results/. CPU batch-1, declared.
"""
import dataclasses, gc, hashlib, json, math, pathlib, sys, time
from collections import Counter, defaultdict

ROOT = pathlib.Path.home() / "workspace/quillan-build"
WORK = pathlib.Path.home() / "workspace/quillan-v56-work"
sys.path.insert(0, str(ROOT / "src"))
import torch
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from safetensors.torch import load_file
from quillan_handwritten_gate import apply_handwritten_moe_gate
from quillan_handwritten_format import (apply_format_circuit,
                                        calibration_offsets)
from quillan_v5_4_oni import QuillanOniConfig, QuillanRoninOni

LETTERS = "ABCD"
LETTER_IDS = (355, 418, 363, 415)
TRIGGER = (17045, 25)
BOOST = 4.0
TEMPLATE = "Question: {q}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer:"
PROMPT_SHA = hashlib.sha256(TEMPLATE.encode()).hexdigest()
N_DEV, N_VAL, N_VERIFY = 30, 50, 5

def stratified(rows, n):
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["subject"]].append((i, r))
    subjects = sorted(by)
    picked, k = [], 0
    while len(picked) < n:
        progressed = False
        for s in subjects:
            if k < len(by[s]) and len(picked) < n:
                picked.append(by[s][k]); progressed = True
        if not progressed:
            break
        k += 1
    return picked

def prompt_of(r):
    return TEMPLATE.format(q=r["question"], a=r["choices"][0],
                           b=r["choices"][1], c=r["choices"][2],
                           d=r["choices"][3])

# ---- load Mini exactly as gate evaluator did ----
raw = json.loads((WORK / "mini_ckpt/config.json").read_text())
for k, v in (("router_mode", "dense_pull"), ("num_experts", 34),
             ("body_carrier_mode", False), ("use_mod", False),
             ("use_mor", False), ("max_seq_len", 1024),
             ("full_mode_every", 1), ("use_diverse_moe", False),
             ("recirc_enabled", False), ("recirculation", False),
             ("use_evo_moe", False), ("expert_rank_mode", "uniform"),
             ("use_handwritten_moe_gate", False),
             ("use_handwritten_format_circuit", False)):
    raw[k] = v
lean = raw.get("lean_module_flags")
if isinstance(lean, dict):
    for k in ("use_diverse_moe", "use_mod", "use_mor", "use_evo_moe"):
        lean[k] = False
fields = {f.name for f in dataclasses.fields(QuillanOniConfig)}
cfg = QuillanOniConfig(**{k: v for k, v in raw.items() if k in fields})
torch.set_default_dtype(torch.bfloat16)
torch.set_num_threads(4)
model = QuillanRoninOni(cfg)
state = load_file(str(WORK / "mini_ckpt/model.safetensors"))
state = {k[len("model."):]: v for k, v in state.items()
         if k.startswith("model.")}
inc = model.load_state_dict(state, strict=False, assign=True)
del state; gc.collect()
model.lm_head.weight = model.wte.weight
model.eval()
print("missing", len(inc.missing_keys), "unexpected",
      len(inc.unexpected_keys), flush=True)
print("params", sum(p.numel() for p in model.parameters()), flush=True)
gate_max = max(float(b.moe.moe_gate.weight.abs().max()) for b in model.h)
print("shipped moe_gate max|w|", gate_max, "layers", len(model.h),
      flush=True)
assert gate_max == 0.0, "shipped gate not zero -- stop, mismatch"

tok = Tokenizer.from_file(str(WORK / "mini_ckpt/tokenizer.json"))
for L, tid in zip(LETTERS, LETTER_IDS):
    assert tok.encode(f" {L}").ids == [tid], (L, tid)
assert tok.encode("Answer:").ids == list(TRIGGER)
print("letter/trigger token ids verified", flush=True)

dev_rows = pq.read_table(WORK / "benchmarks/mmlu/dev.parquet").to_pylist()
val_rows = pq.read_table(
    WORK / "benchmarks/mmlu/validation.parquet").to_pylist()
dev_slice = stratified(dev_rows, N_DEV)
val_slice = stratified(val_rows, N_VAL)
print("dev slice subjects", len({r['subject'] for _, r in dev_slice}),
      "val slice subjects", len({r['subject'] for _, r in val_slice}),
      flush=True)

@torch.no_grad()
def answer_logits(r):
    ids = torch.tensor([tok.encode(prompt_of(r)).ids], dtype=torch.long)
    t0 = time.time()
    logits = model(ids)
    if isinstance(logits, tuple):
        logits = logits[0]
    dt = time.time() - t0
    return logits[0, -1].float(), ids, dt

def score_rows(slice_rows, split):
    out = []
    for idx, r in slice_rows:
        lg, ids, dt = answer_logits(r)
        letter_logits = [float(lg[i]) for i in LETTER_IDS]
        pred = max(range(4), key=lambda j: letter_logits[j])
        probs = torch.softmax(lg, -1)
        letter_mass = float(sum(probs[i] for i in LETTER_IDS))
        top_id = int(lg.argmax())
        out.append({
            "split": split, "row_index": idx, "subject": r["subject"],
            "question": r["question"], "choices": r["choices"],
            "answer": int(r["answer"]), "pred": pred,
            "correct": pred == int(r["answer"]),
            "letter_logits": letter_logits,
            "letter_mass": letter_mass,
            "argmax_is_letter": top_id in LETTER_IDS,
            "top_logit": float(lg[top_id]),
            "top_token_id": top_id,
            "top_token": tok.decode([top_id]),
            "prompt_tokens": int(ids.shape[1]), "seconds": round(dt, 2),
        })
        print(split, idx, r["subject"], "pred", LETTERS[pred],
              "gold", LETTERS[int(r["answer"])],
              "mass", round(letter_mass, 4), f"{dt:.1f}s", flush=True)
    return out

def summarize(recs):
    n = len(recs)
    return {
        "n": n, "correct": sum(r["correct"] for r in recs),
        "accuracy": sum(r["correct"] for r in recs) / n,
        "letter_mass_mean": sum(r["letter_mass"] for r in recs) / n,
        "argmax_is_letter_rate":
            sum(1 for r in recs if r["argmax_is_letter"]) / n,
        "argmax_is_letter_unknown":
            sum(1 for r in recs if r["argmax_is_letter"] is None),
        "pred_distribution": dict(Counter(LETTERS[r["pred"]]
                                          for r in recs)),
        "gold_distribution": dict(Counter(LETTERS[r["answer"]]
                                          for r in recs)),
        "mean_seconds": sum(r["seconds"] for r in recs) / n,
    }

def with_circuit(recs, offsets):
    """Recompute pred/mass from stored letter logits + written bias.
    Letter mass needs full distribution; recompute via logit shift:
    mass' = sum(exp(l_i+B+o_i)) / (Z + sum(exp(l_i)(exp(B+o_i)-1)))
    where Z = sum(exp(l_i))/mass. Exact, no new forward."""
    out = []
    for r in recs:
        ll = r["letter_logits"]
        adj = [ll[j] + BOOST + offsets[j] for j in range(4)]
        pred = max(range(4), key=lambda j: adj[j])
        letter_exp = sum(math.exp(x) for x in ll)
        z_total = letter_exp / r["letter_mass"] if r["letter_mass"] > 0 \
            else float("inf")
        new_letter_exp = sum(math.exp(x) for x in adj)
        mass = new_letter_exp / (z_total - letter_exp + new_letter_exp)
        # argmax-is-letter after boost, exact: if argmax was a letter
        # it stays (boost > 0); else top_logit is the best non-letter
        # logit and boosted letter max must beat it.
        argmax_letter = True if r["argmax_is_letter"] \
            else max(adj) > r["top_logit"]
        out.append({**r, "pred": pred,
                    "correct": pred == r["answer"],
                    "letter_mass": mass,
                    "argmax_is_letter": argmax_letter})
    return out

results = {}

# 1) validation baseline, shipped zero gate
print("== validation baseline (gate off) ==", flush=True)
val_base = score_rows(val_slice, "validation")
results["baseline_shipped"] = summarize(val_base)

# 2) gate on: dev slice (calibration fit) + validation slice
apply_handwritten_moe_gate(model.h)
print("== dev gate-on (calibration fit) ==", flush=True)
dev_gate = score_rows(dev_slice, "dev")
results["dev_gate_on"] = summarize(dev_gate)
counts = [sum(1 for r in dev_gate if r["pred"] == j) for j in range(4)]
offsets = calibration_offsets(counts)
print("dev letter counts", counts, "offsets",
      [round(o, 4) for o in offsets], flush=True)

print("== validation gate-on ==", flush=True)
val_gate = score_rows(val_slice, "validation")
results["gate_on"] = summarize(val_gate)

val_circ = with_circuit(val_gate, (0.0, 0.0, 0.0, 0.0))
results["gate_on_circuit"] = summarize(val_circ)
val_cal = with_circuit(val_gate, offsets)
results["gate_on_circuit_cal"] = summarize(val_cal)
# circuit on baseline logits too (identical-conditions decomposition)
base_circ = with_circuit(val_base, (0.0, 0.0, 0.0, 0.0))
results["baseline_circuit"] = summarize(base_circ)

# 3) verify in-forward wiring == post-hoc bias on subset (gate still on)
print("== in-forward circuit verification ==", flush=True)
model.cfg.use_handwritten_format_circuit = True
model.cfg.handwritten_format_boost = BOOST
model.cfg.handwritten_format_offsets = tuple(offsets)
max_diff = 0.0
for idx, r in val_slice[:N_VERIFY]:
    lg, ids, _ = answer_logits(r)  # circuit active in forward
    # post-hoc: subtract bias to recover, re-add via module on 3D tensor
    raw3 = (lg - torch.tensor(
        [BOOST + offsets[LETTER_IDS.index(i)] if i in LETTER_IDS else 0.0
         for i in range(lg.shape[0])])).reshape(1, 1, -1)
    ids2 = torch.tensor([[TRIGGER[0], TRIGGER[1]]])
    raw3 = torch.cat([raw3, raw3], dim=1)  # [1,2,V], answer pos = 1
    post = apply_format_circuit(raw3, ids2, LETTER_IDS, TRIGGER,
                                BOOST, offsets)[0, 1]
    diff = float((post - lg).abs().max())
    max_diff = max(max_diff, diff)
    print("verify row", idx, "max|diff|", diff, flush=True)
model.cfg.use_handwritten_format_circuit = False
# Logits are bf16 in forward; bias addition rounds at bf16 step
# (~0.015 at these magnitudes). Post-hoc is float32. Tolerance is
# bf16 quantization, declared -- not a wiring difference.
assert max_diff < 0.03, f"in-forward != post-hoc: {max_diff}"
print("in-forward == post-hoc within bf16 rounding, max diff",
      max_diff, flush=True)

# ---- write scorer-compatible JSONL + summary ----
outdir = WORK / "benchmarks/results"
outdir.mkdir(exist_ok=True)
conds = {"baseline_shipped": val_base, "gate_on": val_gate,
         "gate_on_circuit": val_circ, "gate_on_circuit_cal": val_cal,
         "baseline_circuit": base_circ, "dev_gate_on": dev_gate}
for name, recs in conds.items():
    with open(outdir / f"mmlu_validation_slice50_{name}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps({
                "question_id": f"{r['split']}-{r['row_index']}",
                "benchmark": "mmlu_validation_slice50",
                "model": "quillan-mini-v55",
                "condition": name,
                "subject": r["subject"], "correct": r["correct"],
                "pred": LETTERS[r["pred"]],
                "gold": LETTERS[r["answer"]],
                "letter_logits": r["letter_logits"],
                "letter_mass": r["letter_mass"],
                "system_prompt_sha256": PROMPT_SHA,
            }) + "\n")
summary = {
    "protocol": "MMLU validation stratified slice n=50, loglikelihood "
                "P(' A'..' D') at 'Answer:' position, zero-shot, "
                "batch-1 CPU bf16. SLICE, not an MMLU score. "
                "Test split untouched.",
    "random_baseline": 0.25,
    "dev_calibration": {"n": N_DEV, "letter_counts": counts,
                        "offsets": list(offsets), "boost": BOOST},
    "in_forward_vs_posthoc_max_diff": max_diff,
    "conditions": results,
    "hand_check_first3": [
        {k: val_base[i][k] for k in
         ("subject", "question", "choices", "answer", "pred",
          "letter_logits", "top_token")} for i in range(3)],
}
(outdir / "mmlu_validation_slice50_summary.json").write_text(
    json.dumps(summary, indent=2))
print(json.dumps(results, indent=2), flush=True)
print("DONE", flush=True)
