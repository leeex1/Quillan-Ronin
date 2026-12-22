#!/usr/bin/env python3
"""Meta-device hooks attach + param accounting. No weights loaded."""
import json, pathlib, sys
ROOT = pathlib.Path.home() / "workspace/quillan-build"
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "training"))
import torch
import colab_runner as R
WORK = pathlib.Path.home() / "workspace/quillan-v56-work"
cfg = R.default_config("mini", "gradient", "L4")
raw = json.loads((WORK / "mini_ckpt/config.json").read_text())
for k, v in (("router_mode", "dense_pull"), ("num_experts", 34),
             ("body_carrier_mode", False), ("use_mod", False),
             ("use_mor", False), ("max_seq_len", 1024),
             ("full_mode_every", 1), ("use_diverse_moe", False),
             ("recirc_enabled", False), ("recirculation", False),
             ("use_evo_moe", False), ("expert_rank_mode", "uniform")):
    raw[k] = v
lean = raw.get("lean_module_flags")
if isinstance(lean, dict):
    for k in ("use_diverse_moe", "use_mod", "use_mor", "use_evo_moe"):
        lean[k] = False
from configuration_quillan_oni import QuillanOniConfig
from modeling_quillan_oni import QuillanOniForCausalLM
with torch.device("meta"):
    model = QuillanOniForCausalLM(QuillanOniConfig(
        **{k: v for k, v in raw.items()
           if k not in ("architectures", "auto_map", "torch_dtype")}))
core = model.model
core.lm_head.weight = core.wte.weight
uniq = sum(p.numel() for p in model.parameters())
sd_total = sum(v.numel() for v in model.state_dict().values())
print("unique_params", uniq, "state_dict_total", sd_total,
      "shared_duplicate_keys_params", sd_total - uniq, flush=True)
# duplicate param objects under multiple names
seen = {}
dups = []
for n, p in model.named_parameters(remove_duplicate=False):
    if id(p) in seen:
        dups.append((seen[id(p)], n, p.numel()))
    else:
        seen[id(p)] = n
print("duplicate_param_names", json.dumps(dups), flush=True)
out = dict(unique_params=uniq, state_dict_total=sd_total,
           duplicate_param_names=dups)
try:
    all_on = {k: True for k in cfg["paper_flags"]}
    all_on["gradient_lane"] = True
    enabled = model.attach_paper_hooks(all_on)
    out["all_flags_on_enabled_count"] = len(enabled)
    out["all_flags_on_enabled"] = [str(x) for x in enabled]
    out["paper_hooks_modules"] = len(core.paper_hooks)
    out["params_with_hooks"] = sum(p.numel() for p in model.parameters())
    out["added_params"] = out["params_with_hooks"] - uniq
    print("hooks_all_on", len(enabled), "modules", len(core.paper_hooks),
          "added_params", out["added_params"], flush=True)
    back = model.attach_paper_hooks(dict(cfg["paper_flags"], gradient_lane=True))
    out["reattach_all_off"] = back
    out["params_after_detach"] = sum(p.numel() for p in model.parameters())
    print("reattach_off", back, out["params_after_detach"], flush=True)
except Exception as e:
    out["error"] = f"{type(e).__name__}: {e}"
    print("ERROR", out["error"], flush=True)
(WORK / "ccrl-hooks-meta-test-2026-12-17.json").write_text(
    json.dumps(out, indent=2, default=str))
print("WROTE ccrl-hooks-meta-test-2026-12-17.json")
