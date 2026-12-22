#!/usr/bin/env python3
"""Build paper hooks one flag at a time on meta; print before each factory
so an OOM culprit is identifiable from the log tail."""
import pathlib, sys, gc
ROOT = pathlib.Path.home() / "workspace/quillan-build"
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "training"))
import torch
from quillan_paper_wiring import PAPER_WIRING, EXTRA_WIRING, CK_WIRING, build_paper_hooks
base = dict(hidden_dim=896, vocab_size=200005, n_layer=24, n_head=14,
            num_experts=34, gradient_lane=True)
ok, fail = [], []
entries = [(str(pid), e["flag"]) for pid, e in PAPER_WIRING.items()]
entries += [(f, f) for f in EXTRA_WIRING]
entries += [(str(eid), e["flag"]) for eid, e in CK_WIRING.items()]
print("total_flags", len(entries), flush=True)
for pid, flag in entries:
    print("TRY", pid, flag, flush=True)
    try:
        with torch.device("meta"):
            hooks = build_paper_hooks(dict(base, **{flag: True}))
        n = sum(p.numel() for h in hooks.values()
                if isinstance(h, torch.nn.Module) for p in h.parameters())
        ok.append((pid, flag, n))
        print("OK", pid, flag, "params", n, flush=True)
        del hooks
    except Exception as e:
        fail.append((pid, flag, f"{type(e).__name__}: {e}"))
        print("FAIL", pid, flag, type(e).__name__, e, flush=True)
    gc.collect()
print("SUMMARY ok", len(ok), "fail", len(fail), "total_added_params",
      sum(n for _, _, n in ok), flush=True)
for f in fail:
    print("FAILED", f, flush=True)
