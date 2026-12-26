"""Hand-written deliberation system (JD direction 2026-12-19).

Programs #8-12, closing mermaid-vs-model gaps 1,2,3,4,7: charts
describe a deliberation system; model executed transformer +
dense-pull + prism averaging. Written constants, deterministic,
no added parameters, flag-off exact legacy parity, dense-pull
preserved (all 34 experts every token, no top-k, no skipping).

SPEC (iWSP rebuild test, <=200 words):
1. Prism 9-bucket routing: buckets Language..Constraint (prism
order). Each expert has written multi-bucket membership: primary
bucket floor(e*9/34) weight 1, neighbours +-1 weight 0.5, +-2
weight 0.25 (cyclic). Prism decides bucket demand from pull:
share = normalize(pull @ M). Quillan assignment is M itself:
member e sits in every bucket with M[e,b]>0. In-bucket consensus:
expert factor f_e = sum_b M[e,b]*share_b / sum_b M[e,b], pull
reweighted pull*(1+s*(f/mean(f)-1)), renormalized, R rounds.
2. Five waves: layers partitioned W1..W5, QT thresholds
.85/.90/.95/.97/.99. QT = 1 - H(pull)/log(34) blended with
top-share. Recursion: damped consensus rounds until QT reaches
wave threshold or round cap; never exits experts, only refines.
3. WoT: B deterministic pull branches (temperature scalings +
bucket boosts), evaluator scores QT + entropy bonus - divergence
from parent, prune to top-K branches, convex-combine survivors.
Branches are pull variants; all experts still compute.
4. Multi-gate checkpoint Logic/Ethics/Truth/Clarity/Paradox:
written scores from pull statistics; failing gate damps pull
deviation from uniform by written factor (blocking, bounded).
5. Peer cross-validation: expert outputs scored by cosine to
pull-weighted consensus; agreement reweights pull, bounded.

All transforms convex/bounded, fail-loud on bad shapes/params.
"""
import math

import torch
import torch.nn.functional as F

SPEC_WORDS = __doc__.split("SPEC (iWSP rebuild test, <=200 words):")[1] \
    .split("All transforms")[0].split()

BUCKETS = ("Language", "Sentiment", "Context", "Intent", "Meta",
           "Creativity", "Ethics", "Strategy", "Constraint")
N_BUCKETS = 9
WAVE_QT_THRESHOLDS = (0.85, 0.90, 0.95, 0.97, 0.99)
GATES = ("Logic", "Ethics", "Truth", "Clarity", "Paradox")


def _check_pull(pull):
    if not torch.is_tensor(pull) or pull.ndim < 1 or pull.shape[-1] < 2:
        raise ValueError("pull must be tensor [...,E>=2]")
    if not torch.isfinite(pull).all():
        raise ValueError("pull non-finite")
    return pull.float()


def _renorm(p):
    p = p.clamp_min(0.0)
    s = p.sum(-1, keepdim=True)
    if bool((s <= 0).any()):
        raise ValueError("pull mass collapsed")
    return p / s


def membership_matrix(num_experts=34, dtype=torch.float32, device=None):
    """Written multi-bucket membership M[E,9], rows sum to 1.

    Primary bucket floor(e*9/E) w=1, cyclic neighbours +-1 w=.5,
    +-2 w=.25: every expert sits in 5 buckets (multi-cluster).
    """
    E = int(num_experts)
    if E < N_BUCKETS:
        raise ValueError("need at least 9 experts for 9 buckets")
    M = torch.zeros(E, N_BUCKETS, dtype=torch.float64)
    for e in range(E):
        p = (e * N_BUCKETS) // E
        for off, w in ((0, 1.0), (1, 0.5), (-1, 0.5), (2, 0.25), (-2, 0.25)):
            M[e, (p + off) % N_BUCKETS] += w
    M = M / M.sum(-1, keepdim=True)
    return M.to(dtype=dtype, device=device)


def bucket_shares(pull, M=None):
    """Prism decides bucket demand: share = normalize(pull @ M)."""
    p = _check_pull(pull)
    if M is None:
        M = membership_matrix(p.shape[-1], device=p.device)
    return _renorm(p @ M.float())


def bucket_consensus_pull(pull, strength=0.5, rounds=2, M=None):
    """Piece 1: assignment + in-bucket consensus reweighting."""
    if not (0.0 <= float(strength) <= 1.0):
        raise ValueError("strength outside [0,1]")
    if int(rounds) < 1:
        raise ValueError("rounds >= 1")
    p = _renorm(_check_pull(pull))
    if float(strength) == 0.0:
        return p
    if M is None:
        M = membership_matrix(p.shape[-1], device=p.device)
    M = M.float()
    for _ in range(int(rounds)):
        share = _renorm(p @ M)                 # [...,9] bucket demand
        f = share @ M.t()                      # [...,E] member factor
        f = f / f.mean(-1, keepdim=True).clamp_min(1e-9)
        p = _renorm(p * (1.0 + float(strength) * (f - 1.0)).clamp_min(0.05))
    return p


def wave_of_layer(layer_idx, n_layer):
    """Piece 2a: partition layers into 5 waves W1..W5 (0-based)."""
    L, N = int(layer_idx), int(n_layer)
    if N <= 0 or not (0 <= L < N):
        raise ValueError(f"bad layer L={L} N={N}")
    return min(4, (L * 5) // N)


def qt_score(pull):
    """Quality-threshold score in [0,1]: decisiveness of pull.

    QT = 0.5*(1 - H/log E) + 0.5*top_share_scaled, per token.
    """
    p = _renorm(_check_pull(pull))
    E = p.shape[-1]
    H = -(p.clamp_min(1e-9).log() * p).sum(-1)
    decisiveness = 1.0 - H / math.log(E)
    top = p.max(-1).values
    top_scaled = ((top - 1.0 / E) / (1.0 - 1.0 / E)).clamp(0.0, 1.0)
    return (0.5 * decisiveness + 0.5 * top_scaled).clamp(0.0, 1.0)


def wave_recursion_pull(pull, layer_idx=0, n_layer=1, strength=0.5,
                        max_rounds=4, M=None):
    """Piece 2b: consensus recursion until wave QT threshold.

    Damped bucket-consensus rounds; stops when mean QT reaches
    the wave threshold or cap hits. Returns (pull, info).
    """
    if int(max_rounds) < 1:
        raise ValueError("max_rounds >= 1")
    wave = wave_of_layer(layer_idx, n_layer)
    thresh = WAVE_QT_THRESHOLDS[wave]
    p = _renorm(_check_pull(pull))
    qt0 = float(qt_score(p).mean())
    rounds_used = 0
    # QT thresholds are aspirational quality bars; recursion refines
    # toward them but is hard-capped (bounded compute, no loop).
    while float(qt_score(p).mean()) < thresh and rounds_used < int(max_rounds):
        p_new = bucket_consensus_pull(p, strength=strength, rounds=1, M=M)
        p = _renorm(0.5 * p + 0.5 * p_new)     # damping, convex
        rounds_used += 1
    info = {"wave": wave + 1, "qt_threshold": thresh, "qt_before": qt0,
            "qt_after": float(qt_score(p).mean()),
            "rounds_used": rounds_used,
            "threshold_met": bool(float(qt_score(p).mean()) >= thresh)}
    return p, info


def wot_branches(pull, n_branches=8, M=None):
    """Piece 3a: deterministic WoT pull branches.

    Branch 0 = parent. Others: temperature scalings of log-pull
    and single-bucket boosts cycling the 9 buckets. Chart says
    30 branches; default 8 is compute-bounded config, 30 allowed.
    """
    B = int(n_branches)
    if B < 1 or B > 64:
        raise ValueError("n_branches outside [1,64]")
    p = _renorm(_check_pull(pull))
    if M is None:
        M = membership_matrix(p.shape[-1], device=p.device)
    M = M.float()
    branches = [p]
    temps = (0.7, 0.85, 1.15, 1.3)
    for i in range(1, B):
        if i % 2 == 1:
            t = temps[(i // 2) % len(temps)]
            branches.append(_renorm(p.clamp_min(1e-9).pow(1.0 / t)))
        else:
            b = (i // 2 - 1) % N_BUCKETS
            boost = 1.0 + 0.5 * M[:, b]
            branches.append(_renorm(p * boost))
    return torch.stack(branches, dim=0)        # [B,...,E]


def wot_evaluate(branches, parent):
    """Piece 3b: evaluator score per branch (mean over tokens)."""
    parent = _renorm(_check_pull(parent))
    scores = []
    for br in branches:
        br = _renorm(br.float())
        qt = float(qt_score(br).mean())
        H = float((-(br.clamp_min(1e-9).log() * br).sum(-1)).mean())
        ent_bonus = 0.1 * H / math.log(br.shape[-1])
        div = float((br - parent).abs().sum(-1).mean()) / 2.0
        scores.append(qt + ent_bonus - 0.25 * div)
    return scores


def wot_prune_combine(pull, n_branches=8, keep=3, M=None):
    """Piece 3c: generate, evaluate, prune top-K, convex combine."""
    K = int(keep)
    if K < 1 or K > int(n_branches):
        raise ValueError("keep outside [1,n_branches]")
    p = _renorm(_check_pull(pull))
    branches = wot_branches(p, n_branches=n_branches, M=M)
    scores = wot_evaluate(branches, p)
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    kept = order[:K]
    w = torch.tensor([max(scores[i], 0.0) + 1e-6 for i in kept],
                     dtype=torch.float32, device=p.device)
    w = w / w.sum()
    out = sum(float(w[j]) * branches[i] for j, i in enumerate(kept))
    info = {"scores": [round(s, 4) for s in scores], "kept": kept,
            "weights": [round(float(x), 4) for x in w]}
    return _renorm(out), info


def gate_scores(pull):
    """Piece 4a: written checkpoint scores from pull statistics.

    Logic = decisiveness; Ethics = bucket-share balance (no bucket
    starved/dominant); Truth = top-share margin over runner-up;
    Clarity = 1 - normalized entropy; Paradox = 1 - bucket
    conflict (share mass in opposing Ethics/Constraint vs
    Creativity/Intent tension, bounded). All in [0,1], per token
    averaged by caller as needed. Returns dict of tensors [...].
    """
    p = _renorm(_check_pull(pull))
    E = p.shape[-1]
    H = -(p.clamp_min(1e-9).log() * p).sum(-1)
    clarity = (1.0 - H / math.log(E)).clamp(0.0, 1.0)
    top2 = p.topk(2, dim=-1).values
    truth = ((top2[..., 0] - top2[..., 1]) /
             top2[..., 0].clamp_min(1e-9)).clamp(0.0, 1.0)
    share = bucket_shares(p)
    ethics = (1.0 - (share.max(-1).values - share.min(-1).values)).clamp(0, 1)
    # Ethics(6)/Constraint(8) vs Creativity(5)/Intent(3) tension
    tension = (share[..., 6] + share[..., 8] -
               share[..., 5] - share[..., 3]).abs()
    paradox = (1.0 - tension).clamp(0.0, 1.0)
    logic = qt_score(p)
    return {"Logic": logic, "Ethics": ethics, "Truth": truth,
            "Clarity": clarity, "Paradox": paradox}


def gate_checkpoint_pull(pull, threshold=0.35, damp=0.5):
    """Piece 4b: blocking checkpoint.

    If mean gate score < threshold, pull deviation from uniform
    is damped by `damp` (output cannot pass at full decisiveness
    through a failing checkpoint). Bounded, convex. Returns
    (pull, info with per-gate means + blocked flag).
    """
    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError("threshold outside [0,1]")
    if not (0.0 <= float(damp) <= 1.0):
        raise ValueError("damp outside [0,1]")
    p = _renorm(_check_pull(pull))
    scores = gate_scores(p)
    means = {k: float(v.mean()) for k, v in scores.items()}
    overall = sum(means.values()) / len(means)
    blocked = overall < float(threshold)
    if blocked:
        uniform = torch.full_like(p, 1.0 / p.shape[-1])
        p = _renorm(uniform + float(damp) * (p - uniform))
    return p, {"gate_means": {k: round(v, 4) for k, v in means.items()},
               "overall": round(overall, 4), "blocked": bool(blocked),
               "threshold": float(threshold)}


def peer_cross_validation_pull(pull, expert_out, strength=0.5):
    """Piece 5: peer cross-validation reweighting.

    expert_out [E,BT,H] (batched council layout). Consensus =
    pull-weighted expert mean per token; agreement_e = cosine
    (expert_e, consensus). Pull reweighted by bounded agreement
    factor, renormalized. Outlier experts damped, never removed.
    """
    if not (0.0 <= float(strength) <= 1.0):
        raise ValueError("strength outside [0,1]")
    p = _renorm(_check_pull(pull))             # [BT,E]
    if p.ndim != 2:
        raise ValueError("peer xval pull must be [BT,E]")
    e = expert_out.float()
    if e.ndim != 3 or e.shape[0] != p.shape[-1] or e.shape[1] != p.shape[0]:
        raise ValueError(f"expert_out {tuple(e.shape)} vs pull {tuple(p.shape)}")
    if float(strength) == 0.0:
        return p, {"agreement_mean": None}
    consensus = torch.einsum("pe,eph->ph", p, e)          # [BT,H]
    agree = F.cosine_similarity(
        e, consensus.unsqueeze(0).expand_as(e), dim=-1)   # [E,BT]
    factor = 1.0 + float(strength) * agree.t()            # [BT,E]
    out = _renorm(p * factor.clamp_min(0.05))
    info = {"agreement_mean": float(agree.mean()),
            "agreement_min": float(agree.min()),
            "agreement_max": float(agree.max())}
    return out, info


def apply_deliberation_pull(pull, cfg, layer_idx=0, n_layer=1):
    """Forward-time composition, each piece flag-gated.

    Order: bucket consensus -> wave recursion -> WoT prune ->
    gate checkpoint. Peer xval applied separately in MoE block
    (needs expert outputs). All flags off = identity (caller
    only calls when any flag on; still exact if strengths 0).
    """
    p = _renorm(_check_pull(pull))
    M = membership_matrix(p.shape[-1], device=p.device)
    if bool(getattr(cfg, "use_deliberation_buckets", False)):
        p = bucket_consensus_pull(
            p, strength=float(getattr(cfg, "deliberation_bucket_strength", 0.5)),
            rounds=int(getattr(cfg, "deliberation_bucket_rounds", 2)), M=M)
    if bool(getattr(cfg, "use_deliberation_waves", False)):
        p, _ = wave_recursion_pull(
            p, layer_idx=layer_idx, n_layer=n_layer,
            strength=float(getattr(cfg, "deliberation_bucket_strength", 0.5)),
            max_rounds=int(getattr(cfg, "deliberation_wave_max_rounds", 4)), M=M)
    if bool(getattr(cfg, "use_deliberation_wot", False)):
        p, _ = wot_prune_combine(
            p, n_branches=int(getattr(cfg, "deliberation_wot_branches", 8)),
            keep=int(getattr(cfg, "deliberation_wot_keep", 3)), M=M)
    if bool(getattr(cfg, "use_deliberation_gates", False)):
        p, _ = gate_checkpoint_pull(
            p, threshold=float(getattr(cfg, "deliberation_gate_threshold", 0.35)),
            damp=float(getattr(cfg, "deliberation_gate_damp", 0.5)))
    return p
