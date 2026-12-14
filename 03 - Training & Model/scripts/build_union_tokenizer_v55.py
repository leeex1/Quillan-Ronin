"""Build the Quillan v5.5 capped union tokenizer + donor id maps (Llama + Phi-4 + Falcon [+ BitNet == Llama-3 vocab]).

- Token identity is the decoded BYTE string (all donors are byte-level BPE).
- Selection: tokens present in more donors first, then best normalized merge rank; capped at --cap (default 200000,
  incl. 256 byte tokens). Merge closure is enforced so the result is a valid BPE.
- Output: exports/quillan_tokenizer_v55_phi4union/{tokenizer.json,BUILD_REPORT.json} and
  exports/quillan_token_maps_v55.pt  (donor -> LongTensor[len(vocab)] of donor token ids, -1 if absent).
No Qwen data is read.
"""
import argparse, glob, json, os, sys
from pathlib import Path
import torch

EXPORTS = Path(r"F:\02_QUILLAN\exports")
OUT_TOK = EXPORTS / "quillan_tokenizer_v55_phi4union"
OUT_MAP = EXPORTS / "quillan_token_maps_v55.pt"
SOVEREIGN_SPECIALS = ["<|quillan_pad|>", "<|quillan_bos|>", "<|quillan_start|>", "<|quillan_user|>", "<|quillan_assistant|>"]

TOK_PATHS = {
    "llama": r"C:\Users\Admin\.cache\huggingface\hub\models--unsloth--Llama-3.2-1B-Instruct\snapshots\5a8abab4a5d6f164389b1079fb721cfab8d7126c\tokenizer.json",
    "phi4": r"F:\02_QUILLAN\exports\donor_cache_v23\phi4_mini_reasoning_hf\tokenizer.json",
    "falcon": r"F:\02_QUILLAN\exports\donor_cache_v23\falcon3_1b_hf\tokenizer.json",
}


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


B2U = bytes_to_unicode()
U2B = {v: k for k, v in B2U.items()}


def to_bytes(s):
    try:
        return bytes(U2B[c] for c in s)
    except KeyError:
        return None


def to_uni(b: bytes) -> str:
    return "".join(B2U[x] for x in b)


def load_donor(path):
    j = json.load(open(path, encoding="utf-8"))
    m = j["model"]
    vocab = {}
    for s, i in m["vocab"].items():
        b = to_bytes(s)
        if b is not None:
            vocab[b] = int(i)
    merges = []
    for r, mg in enumerate(m["merges"]):
        a, bb = (mg.split(" ", 1) if isinstance(mg, str) else mg)
        ba, bb_ = to_bytes(a), to_bytes(bb)
        if ba is None or bb_ is None:
            continue
        merges.append((ba, bb_, r))
    return j, vocab, merges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=200000)
    args = ap.parse_args()

    donors = {}
    for n, p in TOK_PATHS.items():
        j, v, mg = load_donor(p)
        donors[n] = {"json": j, "vocab": v, "merges": mg, "nmerge": max(1, len(mg))}
        print(f"[load] {n}: vocab={len(v)} merges={len(mg)}", flush=True)

    # candidate score: Phi-4's merge order is authoritative for every token it can derive (reproduces its
    # segmentation exactly); Llama/Falcon-only tokens are appended after it (rank offset +1.0).
    info = {}
    for n in ["phi4"] + [k for k in donors if k != "phi4"]:
        d = donors[n]
        off = 0.0 if n == "phi4" else 1.0
        deriv = {}
        for a, b, r in d["merges"]:
            deriv.setdefault(a + b, (a, b, off + r / d["nmerge"]))
        for tok in d["vocab"]:
            e = info.setdefault(tok, {"donors": set(), "best": 9.0, "pair": None})
            e["donors"].add(n)
            if tok in deriv and e["pair"] is None:
                a, b, nr = deriv[tok]
                e["best"], e["pair"] = nr, (a, b)
            elif len(tok) == 1:
                e["best"] = min(e["best"], -1.0)

    base = [bytes([i]) for i in range(256)]
    selected = {b: 0 for b in base}
    order = sorted((t for t in info if len(t) > 1 and info[t]["pair"] is not None),
                   key=lambda t: (info[t]["best"] >= 1.0, -len(info[t]["donors"]), info[t]["best"], len(t)))
    cap = args.cap
    added = 0

    def add_with_closure(tok, stack_guard=0):
        if tok in selected:
            return True
        e = info.get(tok)
        if e is None or e["pair"] is None or stack_guard > 64:
            return False
        a, b = e["pair"]
        if not (add_with_closure(a, stack_guard + 1) and add_with_closure(b, stack_guard + 1)):
            return False
        selected[tok] = len(selected)
        return True

    for t in order:
        if len(selected) >= cap:
            break
        add_with_closure(t)

    # build ordered merge list by rank (normalized, then donor_count) among selected tokens
    toks = [t for t in selected if len(t) > 1]
    # Topological effective rank: a merge may never outrank the merges that build its two parts.
    eff = {}

    def eff_rank(t, depth=0):
        if len(t) == 1:
            return -2.0
        if t in eff:
            return eff[t]
        a, b = info[t]["pair"]
        v = max(info[t]["best"], eff_rank(a, depth + 1), eff_rank(b, depth + 1)) + 1e-9
        eff[t] = v
        return v

    import sys as _sys
    _sys.setrecursionlimit(10000)
    for t in toks:
        eff_rank(t)
    merge_rows = sorted(((eff[t], -len(info[t]["donors"]), t) for t in toks))
    # ensure ids are assigned in merge order (bytes first)
    vocab_list = list(base) + [t for _, _, t in merge_rows]
    tok2id = {t: i for i, t in enumerate(vocab_list)}
    merges_out = []
    for _, _, t in merge_rows:
        a, b = info[t]["pair"]
        assert a in tok2id and b in tok2id, "closure violated"
        merges_out.append(f"{to_uni(a)} {to_uni(b)}")

    # template tokenizer.json from Phi-4 (pre_tokenizer / decoder / normalizer), replace model + added tokens
    tpl = json.loads(json.dumps(donors["phi4"]["json"]))
    vocab_json = {to_uni(t): i for t, i in tok2id.items()}
    tpl["model"]["vocab"] = vocab_json
    tpl["model"]["merges"] = merges_out
    n = len(vocab_list)
    tpl["added_tokens"] = [
        {"id": n + k, "content": s, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        for k, s in enumerate(SOVEREIGN_SPECIALS)
    ]
    tpl["post_processor"] = None
    OUT_TOK.mkdir(parents=True, exist_ok=True)
    json.dump(tpl, open(OUT_TOK / "tokenizer.json", "w", encoding="utf-8"), ensure_ascii=False)

    # donor id maps over full vocab (incl. specials -> -1); BitNet-2B-4T uses Llama-3 vocab => identical to llama map
    total = n + len(SOVEREIGN_SPECIALS)
    maps = {}
    for dn, d in donors.items():
        m = torch.full((total,), -1, dtype=torch.long)
        for t, i in tok2id.items():
            di = d["vocab"].get(t)
            if di is not None:
                m[i] = di
        maps[dn] = m
    maps["bitnet"] = maps["llama"].clone()
    torch.save(maps, OUT_MAP)

    rep = {
        "vocab_size": total, "base_vocab": n, "sovereign_specials": {s: n + k for k, s in enumerate(SOVEREIGN_SPECIALS)},
        "merges": len(merges_out), "cap": cap,
        "coverage": {k: int((v >= 0).sum()) for k, v in maps.items()},
        "donor_vocab_sizes": {k: len(d["vocab"]) for k, d in donors.items()},
        "union_candidates": len(info),
        "status": "capped union (Llama+Phi4+Falcon); bitnet map == llama map (assumed Llama-3 vocab); no Qwen data",
    }
    json.dump(rep, open(OUT_TOK / "BUILD_REPORT.json", "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
