#!/usr/bin/env python3
"""4->2->1 donor build into canonical Mini. DO NOT RUN without JD hash approval
of donor-build-421-config-2026-12-19.json. Uses fixed projection module."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, "/home/hatch/workspace/quillan-build")
from donor_projection_fixed import (fit_alignment, project_layer, merge_embedding,
    assemble, donor_layer_index, unpack_bitnet, PAIRS, GEOMETRY)
from safetensors import safe_open
from safetensors.torch import save_file

W = Path("/home/hatch/workspace/quillan-v56-work")
DONOR_CFG = {  # head_dim from downloaded config.json (llama: known 64, gated)
    "phi4":   {"dir": "phi4",   "head_dim": 128, "layers": 32},
    "llama":  {"dir": "llama",  "head_dim": 64,  "layers": 16},
    "bitnet": {"dir": "bitnet", "head_dim": 128, "layers": 30},
    "falcon": {"dir": "falcon", "head_dim": 256, "layers": 18},
}
ROLE_KEYS = {"q": "self_attn.q_proj.weight", "k": "self_attn.k_proj.weight",
             "v": "self_attn.v_proj.weight", "o": "self_attn.o_proj.weight",
             "gate": "mlp.gate_proj.weight", "up": "mlp.up_proj.weight",
             "down": "mlp.down_proj.weight"}

def vocab(p):
    t = json.load(open(p)); v = dict(t["model"]["vocab"])
    for a in t.get("added_tokens", []): v[a["content"]] = a["id"]
    return v

def donor_files(d):
    return sorted((W / "donors" / d).glob("*.safetensors"))

def get_tensor(files, key):
    for f in files:
        with safe_open(str(f), framework="pt") as fh:
            if key in fh.keys():
                t = fh.get_tensor(key)
                if t.dtype == torch.uint8:  # BitNet packed ternary
                    scale = fh.get_tensor(key + "_scale").float().item()
                    return unpack_bitnet(t, scale)
                return t
    raise KeyError(key)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--allow-missing-llama", action="store_true")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    assert cfg["launched"] is False or cfg.get("approved_hash"), "config not approved"
    t0 = time.time()
    mini_tok = vocab(W / "mini_ckpt/tokenizer.json")
    reach = {s: i for s, i in mini_tok.items() if i < 200000}
    with safe_open(str(W / "mini_ckpt/model.safetensors"), framework="pt") as fh:
        sd = {k: fh.get_tensor(k) for k in fh.keys()}
    owner_emb = sd["model.wte.weight"].float()
    present = {}
    for name, dc in DONOR_CFG.items():
        files = donor_files(dc["dir"])
        if not files:
            if name == "llama" and args.allow_missing_llama:
                print("WARNING llama missing: degraded 3-donor build"); continue
            raise SystemExit(f"donor {name} weights missing")
        present[name] = files
    maps, donor_rows, cos = {}, {}, {}
    for name, files in present.items():
        dv = vocab(W / "donors" / DONOR_CFG[name]["dir"] / "tokenizer.json")
        pairs = sorted((i, dv[s]) for s, i in reach.items() if s in dv)
        ok = torch.tensor([p[0] for p in pairs]); did = torch.tensor([p[1] for p in pairs])
        emb = get_tensor(files, "model.embed_tokens.weight").float()
        X, Y = emb[did], owner_emb[ok]
        n = min(cfg["fit_n"], len(pairs) // 2)
        idx = torch.linspace(0, len(pairs) - 1, 2 * n).long()
        P, Q, md, mo = fit_alignment(X[idx[:n]], Y[idx[:n]], cfg["ridge_rel"])
        ev = idx[n:]
        rec = (X[ev] - md) @ P + mo
        cos[name] = float(torch.nn.functional.cosine_similarity(rec, Y[ev], dim=-1).mean())
        print(name, "coverage", len(pairs), "align cos_eval", round(cos[name], 4), flush=True)
        maps[name] = (P, Q, md, mo); donor_rows[name] = (ok, X)
        del emb, X, Y
    embedding = merge_embedding(owner_emb, donor_rows,
        {n: (m[0], m[2], m[3]) for n, m in maps.items()},
        cfg["embed_alpha"], cfg["embed_cap_ratio"])
    L = GEOMETRY["layers"]
    pair_layers = []
    for pair in PAIRS:
        acc = None; cnt = 0
        for name in pair:
            if name not in present: continue
            P, Q = maps[name][0], maps[name][1]
            dc = DONOR_CFG[name]
            layers = []
            for i in range(L):
                dl = donor_layer_index(i, L, dc["layers"]); pre = f"model.layers.{dl}."
                try:
                    Wd = {r: get_tensor(present[name], pre + k) for r, k in ROLE_KEYS.items()}
                except KeyError:  # Phi-4 fused qkv_proj / gate_up_proj
                    qkv = get_tensor(present[name], pre + "self_attn.qkv_proj.weight")
                    gu = get_tensor(present[name], pre + "mlp.gate_up_proj.weight")
                    D = qkv.shape[1]; kvd = (qkv.shape[0] - D) // 2; Fd = gu.shape[0] // 2
                    Wd = {"q": qkv[:D], "k": qkv[D:D + kvd], "v": qkv[D + kvd:],
                          "o": get_tensor(present[name], pre + ROLE_KEYS["o"]),
                          "gate": gu[:Fd], "up": gu[Fd:],
                          "down": get_tensor(present[name], pre + ROLE_KEYS["down"])}
                for nk, dk in (("ln1", "input_layernorm.weight"), ("ln2", "post_attention_layernorm.weight")):
                    try: Wd[nk] = get_tensor(present[name], pre + dk)
                    except KeyError: pass
                layers.append(project_layer(Wd, P, Q, dc["head_dim"]))
            if acc is None: acc = layers
            else:
                for i in range(L):
                    for k in acc[i]: acc[i][k] = acc[i][k] + layers[i][k]
            cnt += 1
            print("projected", name, f"{time.time()-t0:.0f}s", flush=True)
        for i in range(L):
            for k in acc[i]: acc[i][k] /= cnt
        pair_layers.append(acc)
    layers = [{k: 0.5 * (pair_layers[0][i][k] + pair_layers[1][i][k])
               for k in pair_layers[0][i]} for i in range(L)]
    out = assemble(sd, embedding, layers)
    outp = W / cfg["output"]
    save_file(out, str(outp), metadata={"build": "4to2to1_fixed_projection",
        "donors": ",".join(sorted(present)), "align_cos": json.dumps(cos)})
    print("saved", outp, outp.stat().st_size, "sha256",
          hashlib.sha256(outp.read_bytes()).hexdigest(), f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
