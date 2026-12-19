#!/usr/bin/env python3
"""Fixed 4->2->1 donor projection into canonical Mini geometry.

Fixes vs oni_four_donor_transfer_185_ta2a.py (original untouched):
- Geometry: canonical Mini H=896 F=4864 L=24 heads=14 kv_heads=2 head_dim=64
  vocab=200005 params=599,064,677 (script: 6L/FFN1792/MHA/650M).
- lowrank_resize corner-crop REMOVED. It truncated every matrix to its
  first 128 rows/cols before SVD and zero-padded, so e.g. gate (4864x896)
  was nonzero only in a 128x128 corner. Replaced by exact linear maps
  where spaces align and neuron/head selection where they do not:
    q,o : W_oni = P^T W Q^T            (exact, out/in = donor hidden)
    k,v : donor kv-head selection (top heads by projected row norm,
          head_dim pairs preserved) -> (128,896); SVD fallback if
          donor head_dim does not divide 128.
    gate,up,down: shared SwiGLU neuron selection (top F_oni donor
          neurons by gate+up row norm and down col norm), preserving
          per-neuron nonlinearity pairing.
- Norms and biases mapped (script dropped them): ln via P^T, o/down
  bias via P^T, q bias via P^T, k/v bias head-selected, gate/up bias
  neuron-selected.
- Alignment target = canonical Mini wte (script: first-896 slice of a
  wider compiled embedding, a different coordinate space). Centered
  least squares with dimensionally-scaled ridge (script ridge
  1e-2*mean|X| was ~1e-4 against XTX entries ~1e2: effectively none,
  and no intercept/centering).
- Embedding specials 200000-200004 preserved from Mini (script zeroed
  then kept fresh-init rows). Pair merge kept 4->2->1; note pair-mean
  then pair-mean equals flat donor mean when all donors present.
Alphas frozen from script: EMBED_ALPHA=0.50, EMBED_CAP_RATIO=0.35.
No backprop, no added parameters, specials excluded from donor writes.
"""
from __future__ import annotations
import hashlib, json, math
from typing import Dict, List, Tuple
import torch

GEOMETRY = {"hidden": 896, "ffn": 4864, "layers": 24, "heads": 14,
            "kv_heads": 2, "head_dim": 64, "vocab": 200005}
EXPECTED_PARAMS = 599_064_677
OWNER_VOCAB, N_REACHABLE = 200005, 200000
SPECIAL_IDS = tuple(range(N_REACHABLE, OWNER_VOCAB))
EMBED_ALPHA, EMBED_CAP_RATIO = 0.50, 0.35
PAIRS = (("phi4", "bitnet"), ("llama", "falcon"))
ROLES = ("q", "k", "v", "o", "gate", "up", "down")


def target_shape(role: str, H: int = 896, F: int = 4864, kv: int = 128) -> Tuple[int, int]:
    return {"q": (H, H), "k": (kv, H), "v": (kv, H), "o": (H, H),
            "gate": (F, H), "up": (F, H), "down": (H, F)}[role]


def fit_alignment(X: torch.Tensor, Y: torch.Tensor, ridge_rel: float = 1e-3):
    """Centered ridge least squares both ways. X:(n,D) donor, Y:(n,H) oni.
    Returns P:(D,H) donor->oni, Q:(H,D) oni->donor, means for embedding use."""
    X, Y = X.float(), Y.float()
    mx, my = X.mean(0, keepdim=True), Y.mean(0, keepdim=True)
    Xc, Yc = X - mx, Y - my
    def solve(A, B):
        G = A.t() @ A
        lam = ridge_rel * torch.trace(G) / G.shape[0]
        return torch.linalg.solve(G + lam * torch.eye(G.shape[0]), A.t() @ B)
    P, Q = solve(Xc, Yc), solve(Yc, Xc)
    return P, Q, mx.squeeze(0), my.squeeze(0)


def _top_idx(score: torch.Tensor, n: int) -> torch.Tensor:
    return torch.topk(score, min(n, score.numel())).indices.sort().values


def project_layer(W: Dict[str, torch.Tensor], P: torch.Tensor, Q: torch.Tensor,
                  donor_head_dim: int, H: int = 896, F: int = 4864, kv: int = 128
                  ) -> Dict[str, torch.Tensor]:
    """Project one donor layer's role weights (+optional biases/norms)."""
    f = lambda t: t.float()
    out: Dict[str, torch.Tensor] = {}
    out["q"] = P.t() @ f(W["q"]) @ Q.t()
    out["o"] = P.t() @ f(W["o"]) @ Q.t()
    # k/v: head selection preserving head_dim groups
    for role in ("k", "v"):
        M = f(W[role]) @ Q.t()                      # (kv_d, H)
        if M.shape[0] == kv:
            out[role] = M
        elif donor_head_dim and kv % donor_head_dim == 0 and M.shape[0] % donor_head_dim == 0:
            heads = M.view(-1, donor_head_dim, H)
            sel = _top_idx(heads.norm(dim=(1, 2)), kv // donor_head_dim)
            out[role] = heads[sel].reshape(kv, H)
            if f"{role}_bias" in W:
                out[f"{role}_bias"] = f(W[f"{role}_bias"]).view(-1, donor_head_dim)[sel].reshape(kv)
        else:  # SVD component fallback, full rank up to kv
            U, S, Vt = torch.linalg.svd(M, full_matrices=False)
            r = min(kv, S.numel())
            comp = torch.zeros(kv, H); comp[:r] = S[:r, None] * Vt[:r]
            out[role] = comp
    # gate/up/down: shared neuron selection
    G, Uu = f(W["gate"]) @ Q.t(), f(W["up"]) @ Q.t()   # (F_d,H)
    Dn = P.t() @ f(W["down"])                          # (H,F_d)
    if G.shape[0] <= F:
        sel = torch.arange(G.shape[0])
        pad = F - G.shape[0]
        out["gate"] = torch.nn.functional.pad(G, (0, 0, 0, pad))
        out["up"] = torch.nn.functional.pad(Uu, (0, 0, 0, pad))
        out["down"] = torch.nn.functional.pad(Dn, (0, pad))
    else:
        score = G.norm(dim=1) + Uu.norm(dim=1) + Dn.norm(dim=0)
        sel = _top_idx(score, F)
        out["gate"], out["up"], out["down"] = G[sel], Uu[sel], Dn[:, sel]
    # biases / norms
    if "q_bias" in W: out["q_bias"] = P.t() @ f(W["q_bias"])
    if "o_bias" in W: out["o_bias"] = P.t() @ f(W["o_bias"])
    if "down_bias" in W: out["down_bias"] = P.t() @ f(W["down_bias"])
    for role in ("gate", "up"):
        if f"{role}_bias" in W:
            b = f(W[f"{role}_bias"])
            out[f"{role}_bias"] = b[sel] if b.numel() > F else torch.nn.functional.pad(b, (0, F - b.numel()))
    for nk in ("ln1", "ln2"):
        if nk in W: out[nk] = P.t() @ f(W[nk])
    for role in ROLES:
        assert tuple(out[role].shape) == target_shape(role, H, F, kv), (role, out[role].shape)
    return out


def donor_layer_index(oni_i: int, n_oni: int, n_donor: int) -> int:
    return 0 if n_oni <= 1 else int(round(oni_i * (n_donor - 1) / (n_oni - 1)))


def merge_embedding(owner: torch.Tensor, donor_rows: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
                    maps: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
                    alpha: float = EMBED_ALPHA, cap_ratio: float = EMBED_CAP_RATIO) -> torch.Tensor:
    """owner:(200005,H) canonical Mini wte. donor_rows[name]=(ids_ok, X rows).
    maps[name]=(P, mean_donor, mean_oni). Specials preserved exactly."""
    pair_tensors, pair_counts = [], []
    for pair in PAIRS:
        acc, cnt = torch.zeros_like(owner), torch.zeros(OWNER_VOCAB)
        for name in pair:
            if name not in donor_rows: continue
            ok, X = donor_rows[name]
            P, md, mo = maps[name]
            acc[ok] += (X.float() - md) @ P + mo
            cnt[ok] += 1
        nz = cnt > 0
        acc[nz] /= cnt[nz].unsqueeze(-1)
        pair_tensors.append(acc); pair_counts.append(cnt)
    total = pair_counts[0] + pair_counts[1]
    merged = torch.zeros_like(owner); know = total > 0
    merged[know] = (pair_tensors[0][know] * pair_counts[0][know, None]
                    + pair_tensors[1][know] * pair_counts[1][know, None]) / total[know, None]
    delta = merged - owner
    cap = cap_ratio * owner[:N_REACHABLE].norm(dim=-1)
    dn = delta[:N_REACHABLE].norm(dim=-1)
    scale = torch.where(dn > cap, cap / (dn + 1e-8), torch.ones_like(dn))
    out = owner.clone()
    out[:N_REACHABLE] += alpha * delta[:N_REACHABLE] * scale.unsqueeze(-1)
    out[N_REACHABLE:] = owner[N_REACHABLE:]  # specials untouched, exact
    return out


def writable_shapes(H: int = 896, F: int = 4864, L: int = 24, kv: int = 128) -> Dict[str, Tuple[int, ...]]:
    s = {"model.wte.weight": (OWNER_VOCAB, H), "model.ln_f.weight": (H,)}
    for i in range(L):
        s[f"model.h.{i}.attn.c_attn.weight"] = (H + 2 * kv, H)
        s[f"model.h.{i}.attn.c_attn.bias"] = (H + 2 * kv,)
        s[f"model.h.{i}.attn.c_proj.weight"] = (H, H)
        s[f"model.h.{i}.attn.c_proj.bias"] = (H,)
        s[f"model.h.{i}.moe.c_fc.weight"] = (2 * F, H)
        s[f"model.h.{i}.moe.c_fc.bias"] = (2 * F,)
        s[f"model.h.{i}.moe.c_proj.weight"] = (H, F)
        s[f"model.h.{i}.moe.c_proj.bias"] = (F and H,)
        s[f"model.h.{i}.ln_1.weight"] = (H,)
        s[f"model.h.{i}.ln_2.weight"] = (H,)
    return s


def assemble(sd: Dict[str, torch.Tensor], embedding: torch.Tensor,
             layers: List[Dict[str, torch.Tensor]], final_norm=None) -> Dict[str, torch.Tensor]:
    """Overwrite writable tensors in a copy of canonical Mini sd; assert shapes,
    specials exact, sovereign tensors unchanged, total params exact."""
    H, F, kv = GEOMETRY["hidden"], GEOMETRY["ffn"], 128
    out = {k: v.clone() for k, v in sd.items()}
    before = {k: hashlib.sha256(v.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
              for k, v in sd.items() if k not in writable_shapes()}
    assert tuple(embedding.shape) == (OWNER_VOCAB, H)
    assert torch.equal(embedding[N_REACHABLE:], sd["model.wte.weight"][N_REACHABLE:].float()) \
        or torch.allclose(embedding[N_REACHABLE:], sd["model.wte.weight"][N_REACHABLE:].float())
    out["model.wte.weight"] = embedding.to(sd["model.wte.weight"].dtype)
    if final_norm is not None:
        out["model.ln_f.weight"] = final_norm.to(sd["model.ln_f.weight"].dtype)
    for i, src in enumerate(layers):
        p = f"model.h.{i}."
        c_attn = torch.cat([src["q"], src["k"], src["v"]], 0)
        assert tuple(c_attn.shape) == (H + 2 * kv, H)
        out[p + "attn.c_attn.weight"] = c_attn.to(sd[p + "attn.c_attn.weight"].dtype)
        out[p + "attn.c_proj.weight"] = src["o"].to(sd[p + "attn.c_proj.weight"].dtype)
        out[p + "moe.c_fc.weight"] = torch.cat([src["gate"], src["up"]], 0).to(sd[p + "moe.c_fc.weight"].dtype)
        out[p + "moe.c_proj.weight"] = src["down"].to(sd[p + "moe.c_proj.weight"].dtype)
        if "q_bias" in src and "k_bias" in src and "v_bias" in src:
            out[p + "attn.c_attn.bias"] = torch.cat([src["q_bias"], src["k_bias"], src["v_bias"]]).to(sd[p + "attn.c_attn.bias"].dtype)
        if "o_bias" in src:
            out[p + "attn.c_proj.bias"] = src["o_bias"].to(sd[p + "attn.c_proj.bias"].dtype)
        if "gate_bias" in src and "up_bias" in src:
            out[p + "moe.c_fc.bias"] = torch.cat([src["gate_bias"], src["up_bias"]]).to(sd[p + "moe.c_fc.bias"].dtype)
        if "down_bias" in src:
            out[p + "moe.c_proj.bias"] = src["down_bias"].to(sd[p + "moe.c_proj.bias"].dtype)
        if "ln1" in src: out[p + "ln_1.weight"] = src["ln1"].to(sd[p + "ln_1.weight"].dtype)
        if "ln2" in src: out[p + "ln_2.weight"] = src["ln2"].to(sd[p + "ln_2.weight"].dtype)
    for k, shape in writable_shapes().items():
        assert tuple(out[k].shape) == shape, (k, out[k].shape, shape)
    changed = [k for k, h in before.items()
               if hashlib.sha256(out[k].contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest() != h]
    assert not changed, f"sovereign tensors changed: {changed[:5]}"
    total = sum(v.numel() for v in out.values())
    assert total == EXPECTED_PARAMS, total
    return out


def unpack_bitnet(packed: torch.Tensor, weight_scale: float) -> torch.Tensor:
    """microsoft/bitnet-b1.58-2B-4T packed ternary: uint8 (out/4, in), 2 bits
    per value {0,1,2}={-1,0,1}, byte row r holds rows r, r+row_dim,
    r+2*row_dim, r+3*row_dim at shifts 0,2,4,6 (transformers pack_weights).
    Effective weight = ternary / weight_scale (BitLinear post_quant_process)."""
    assert packed.dtype == torch.uint8
    rows = packed.shape[0]
    out = torch.zeros(rows * 4, *packed.shape[1:], dtype=torch.float32)
    for i in range(4):
        out[i * rows:(i + 1) * rows] = ((packed >> (2 * i)) & 3).float() - 1.0
    return out / float(weight_scale)
