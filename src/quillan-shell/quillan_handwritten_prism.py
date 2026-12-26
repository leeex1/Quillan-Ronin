"""Hand-written 9-vector prism program (JD direction 2026-12-18).

Weight-space program #4, following quillan_handwritten_council
pattern: written constants in code, deterministic, not learned,
not merged. Donors supply pretrained substrate; this shapes how
the prism shards input across its nine semantic vectors.
Evaluator: handwritten-prism report 2026-12-18.

SPEC (iWSP rebuild test, <=200 words):
NineVectorPrismDecomposition averages nine BitLinear projections
(Language, Sentiment, Context, Intent, Meta, Creativity, Ethics,
Strategy, Constraint), RMS-normalizes, applies w_gate. Shipped
weights decide shard balance implicitly; one vector can dominate
the mean. This program writes explicit sharding priors: each
vector has a written confidence and a depth center (Language 0,
Context .125, Sentiment .25, Intent .375, Creativity .5, Meta
.625, Strategy .75, Ethics .875, Constraint 1). At normalized
depth d, share_k proportional to conf_k*(1+A*exp(-((d-c_k)/.35)^2)),
A=0.5, renormalized; max/min share ratio stays under 2, so no
shard is silenced. Early layers lean Language/Context (parse),
middle Intent/Creativity/Meta (deliberate), deep Strategy/
Ethics/Constraint (verify). Shares are written into existing
weights by rescaling each vector matrix to RMS = mean_RMS*9*share_k
(mean over the nine, computed before writing; shares sum to 1 so
mean RMS is invariant and re-applying is idempotent). Direction
of every trained matrix is preserved; only shard gains change.
No parameters added. Flag-off exact legacy parity.

Checkpoint-loaded models: load_state_dict overwrites prism
weights, so re-apply via apply_handwritten_prism(model.h) after
load (evaluator does). Low-rank prism (rank>0): the up matrix of
each vector is rescaled instead; same shares, same invariant.
"""
import math

import torch

SPEC_WORDS = __doc__.split("SPEC (iWSP rebuild test, <=200 words):")[1] \
    .split("Checkpoint-loaded")[0].split()

# (name, written confidence, depth center) in PRISM_VECTORS order.
VECTORS = (
    ("Language", 1.00, 0.000),
    ("Sentiment", 0.90, 0.250),
    ("Context", 0.97, 0.125),
    ("Intent", 0.95, 0.375),
    ("Meta", 0.96, 0.625),
    ("Creativity", 0.92, 0.500),
    ("Ethics", 0.94, 0.875),
    ("Strategy", 0.95, 0.750),
    ("Constraint", 0.93, 1.000),
)
WIDTH = 0.35


def _check(layer_idx, n_layer, amplitude):
    L, N = int(layer_idx), int(n_layer)
    if N <= 0 or not (0 <= L < N):
        raise ValueError(f"bad layer L={L} N={N}")
    if not (0.0 <= float(amplitude) <= 2.0):
        raise ValueError("amplitude outside [0,2]")
    return L, N


def handwritten_prism_shares(layer_idx, n_layer, amplitude=0.5):
    """Return [9] float32 shard shares (sum 1), written in code."""
    L, N = _check(layer_idx, n_layer, amplitude)
    d = 0.5 if N == 1 else L / (N - 1)
    vals = torch.tensor(
        [conf * (1.0 + float(amplitude)
                 * math.exp(-(((d - c) / WIDTH) ** 2)))
         for _, conf, c in VECTORS], dtype=torch.float32)
    return vals / vals.sum()


def _vector_modules(prism):
    """The nine rescalable modules, PRISM_VECTORS order."""
    if getattr(prism, "vectors", None) is not None:
        return [prism.vectors[name] for name, _, _ in VECTORS]
    if getattr(prism, "up", None) is not None:
        return [prism.up[name] for name, _, _ in VECTORS]
    raise ValueError("prism module exposes neither vectors nor up")


@torch.no_grad()
def apply_handwritten_prism_to(prism, layer_idx, n_layer, amplitude=0.5):
    """Rescale one prism's nine matrices to written shard gains.

    Returns stats dict. Idempotent: mean RMS invariant under the
    write because shares sum to 1.
    """
    shares = handwritten_prism_shares(layer_idx, n_layer, amplitude)
    mods = _vector_modules(prism)
    rms = [float(m.weight.float().pow(2).mean().sqrt()) for m in mods]
    if any(r <= 0.0 or not math.isfinite(r) for r in rms):
        raise ValueError(f"degenerate prism RMS at layer {layer_idx}: {rms}")
    mean_rms = sum(rms) / len(rms)
    gains = []
    for mod, share, r in zip(mods, shares, rms):
        target = mean_rms * 9.0 * float(share)
        gain = target / r
        mod.weight.data.mul_(gain)
        gains.append(gain)
    # stacked-weight cache must not serve pre-write weights
    if hasattr(prism, "_cache"):
        prism._cache, prism._cache_key = None, None
    return {"layer": int(layer_idx),
            "shares": [round(float(s), 4) for s in shares],
            "share_ratio": float(shares.max() / shares.min()),
            "rms_before": [round(r, 6) for r in rms],
            "mean_rms": mean_rms,
            "gains": [round(g, 4) for g in gains]}


@torch.no_grad()
def apply_handwritten_prism(blocks, amplitude=0.5):
    """Write shard priors into each block's attn.prism. Idempotent.

    `blocks` sequence exposing .attn.prism. Returns per-layer stats.
    """
    blocks = list(blocks)
    return [apply_handwritten_prism_to(blk.attn.prism, L, len(blocks),
                                       amplitude)
            for L, blk in enumerate(blocks)]
