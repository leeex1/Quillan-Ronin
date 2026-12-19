"""Hand-written council deliberation circuit (JD direction 2026-12-18).

Weight-space program #3, following quillan_handwritten_gate pattern:
written constants in code, deterministic, not learned, not merged.
Donors supply pretrained substrate; this shapes how the council
deliberates on top of it. Evaluator: council-circuit report 2026-12-18.

SPEC (iWSP rebuild test, <=200 words):
PersonaPullGate computes pull = softmax(gate(x)/tau + log(prior)),
all 34 experts every token. This circuit writes two things. First,
depth-scheduled cluster priors: the roster clusters cognitive
(C1-C8), communication (C9-C16), meta (C17-C24), systems (C25-C34)
get Gaussian wave factors over normalized depth d=L/(N-1), centers
0, 1/3, 2/3, 1, width 0.35, amplitude A=0.5, factor 1+A*exp(-((d-c)/
0.35)^2). Early layers lean cognitive (parse), middle communication
and meta (deliberate), deep systems (verify/decide). Each persona's
written confidence from the roster table below is multiplied by its
cluster factor and renormalized; max/min prior ratio stays under 2,
so no persona is silenced by the prior. Second, an anti-collapse
floor: pull' = (1-eps)*pull + eps/34 with eps=0.10, guaranteeing
every expert at least eps/34 = 0.0029 pull on every token and
raising pull entropy (concavity). No parameters added: prior is an
existing buffer, eps a config constant. Flag-off is exact legacy
parity. Dense-pull preserved; no top-k, no token skipping.

Roster confidences/clusters mirror CANONICAL_ROSTER in
quillan_v5_4_oni.py (written here so apply is idempotent and does
not compound on re-apply; a test asserts the tables match).
Checkpoint-loaded models: load_state_dict overwrites prior, so
re-apply via apply_handwritten_council_circuit(model.h) and set
cfg.use_handwritten_council_circuit=True for the floor.
"""
import math

import torch

SPEC_WORDS = __doc__.split("SPEC (iWSP rebuild test, <=200 words):")[1] \
    .split("Roster confidences")[0].split()

# (cluster index, written confidence) per persona C1..C34.
# Clusters: 0 cognitive, 1 communication, 2 meta, 3 systems.
ROSTER = (
    (0, 0.90), (0, 0.95), (0, 0.94), (0, 0.93),
    (0, 0.96), (0, 0.92), (0, 0.95), (0, 0.92),
    (1, 0.91), (1, 0.91), (1, 0.90), (1, 0.93),
    (1, 0.97), (1, 0.89), (1, 0.88), (1, 0.92),
    (2, 0.91), (2, 0.96), (2, 0.94), (2, 0.90),
    (2, 0.92), (2, 0.87), (2, 0.86), (2, 0.90),
    (3, 0.91), (3, 0.89), (3, 0.93), (3, 0.94),
    (3, 0.88), (3, 0.87), (3, 0.93), (3, 0.90),
    (3, 0.92), (3, 0.85),
)
CLUSTER_CENTERS = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)
CLUSTER_WIDTH = 0.35


def _check(layer_idx, n_layer, amplitude, floor):
    L, N = int(layer_idx), int(n_layer)
    if N <= 0 or not (0 <= L < N):
        raise ValueError(f"bad layer L={L} N={N}")
    if not (0.0 <= float(amplitude) <= 2.0):
        raise ValueError("amplitude outside [0,2]")
    if not (0.0 <= float(floor) < 1.0):
        raise ValueError("floor outside [0,1)")
    return L, N


def cluster_factors(layer_idx, n_layer, amplitude=0.5):
    """Written Gaussian deliberation-wave factors, one per cluster."""
    L, N = _check(layer_idx, n_layer, amplitude, 0.0)
    d = 0.5 if N == 1 else L / (N - 1)
    return tuple(
        1.0 + float(amplitude) * math.exp(-(((d - c) / CLUSTER_WIDTH) ** 2))
        for c in CLUSTER_CENTERS)


def handwritten_council_prior(layer_idx, n_layer, amplitude=0.5,
                              num_experts=34):
    """Return [E] float32 prior (sums to 1), written in code.

    Deterministic and idempotent: built from the roster table, not
    from whatever prior buffer currently holds.
    """
    L, N = _check(layer_idx, n_layer, amplitude, 0.0)
    E = int(num_experts)
    if E <= 0 or E > len(ROSTER):
        raise ValueError(f"num_experts {E} outside [1,{len(ROSTER)}]")
    factors = cluster_factors(L, N, amplitude)
    vals = torch.tensor(
        [conf * factors[cluster] for cluster, conf in ROSTER[:E]],
        dtype=torch.float32)
    return vals / vals.sum()


def apply_pull_floor(pull, floor=0.10):
    """pull' = (1-eps)*pull + eps/E. Guarantees min >= eps/E."""
    _check(0, 1, 0.0, floor)
    eps = float(floor)
    if eps == 0.0:
        return pull
    return (1.0 - eps) * pull + eps / pull.shape[-1]


@torch.no_grad()
def apply_handwritten_council_circuit(blocks, amplitude=0.5):
    """Write scheduled priors into each block's pull_gate.prior buffer.

    `blocks` sequence exposing .moe.pull_gate.prior. Returns stats.
    The floor half of the circuit is forward-time (config flag);
    this writes only the prior half. Idempotent.
    """
    blocks = list(blocks)
    stats = []
    for L, blk in enumerate(blocks):
        prior = blk.moe.pull_gate.prior
        vals = handwritten_council_prior(
            L, len(blocks), amplitude=amplitude,
            num_experts=prior.shape[0])
        prior.data.copy_(vals.to(prior.dtype))
        shares = [float(vals[[i for i, (c, _) in enumerate(ROSTER)
                               if c == k]].sum()) for k in range(4)]
        stats.append({"layer": L,
                      "cluster_factors": [round(f, 4) for f in
                                          cluster_factors(L, len(blocks),
                                                          amplitude)],
                      "cluster_shares": [round(s, 4) for s in shares],
                      "prior_min": float(vals.min()),
                      "prior_max": float(vals.max()),
                      "prior_ratio": float(vals.max() / vals.min())})
    return stats
