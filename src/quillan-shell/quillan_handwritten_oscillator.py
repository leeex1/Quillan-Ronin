"""Hand-written five-band oscillator (JD direction 2026-12-19).

Weight-space program #7. Brain-inspired design made executable:
delta/theta/alpha/beta/gamma cross-frequency coupling on council
pull, bounded by Lee-Mach-6 / E_ICE gain budget. Quantum/brain
inspired, classical execution; no claim of biological oscillation.

SPEC (iWSP rebuild test, <=200 words):
Pull rows are tokens, columns 34 experts. Written band frequencies
(cycles/token, band centers/100): delta .02, theta .06, alpha .10,
beta .20, gamma .50; layer adds depth phase. Theta: factor
1+a_t*cos(theta_phase + golden-angle expert offset) binds sequence.
Gamma: expert bursts 1+a_g*t_e*cos(gamma_phase), t_e a written
ternary table {-1,0,1}, amplitude gated by theta phase
(0.5+0.5cos theta): theta phase modulates gamma bursts, cross-
frequency coupling. Alpha inhibition: pull^(1+a_a) renormalized
suppresses low-pull experts. Beta maintenance: blend pull with
previous token pull, gain a_b, dense-pull status quo. Delta
consolidation: ephemeral EMA of mean pull tilts later tokens,
rate r_d, amplitude a_d; first call identity. Renormalize after
each stage; all experts stay >0, dense-pull preserved, no top-k,
no token skipping, no added parameters (state is a plain tensor
attribute, not a parameter or buffer). Lee-Mach-6/E_ICE bound:
sum of gains must not exceed budget (default 0.50), fail-loud.
Flag-off is exact legacy parity. Deterministic, no RNG.
"""
import math

import torch

SPEC_WORDS = __doc__.split(
    "SPEC (iWSP rebuild test, <=200 words):")[1].split()

# Band centers (Hz analog) / 100 -> cycles per token. Written constants.
BAND_FREQ = {"delta": 0.02, "theta": 0.06, "alpha": 0.10,
             "beta": 0.20, "gamma": 0.50}
GOLDEN_ANGLE = 2.39996322972865332
DEFAULT_GAINS = {"theta": 0.10, "gamma": 0.05, "alpha": 0.10,
                 "beta": 0.10, "delta_amp": 0.05, "delta_rate": 0.01}
E_ICE_GAIN_BUDGET = 0.50  # Lee-Mach-6 wastegate: sum of gains cap


def ternary_phase_table(num_experts=34):
    """Written ternary expert signs t_e in {-1,0,1}, deterministic."""
    return tuple(((e * 7) % 3) - 1 for e in range(int(num_experts)))


def _check_gains(gains, budget):
    g = dict(DEFAULT_GAINS)
    if gains:
        unknown = set(gains) - set(g)
        if unknown:
            raise ValueError(f"unknown oscillator gains {sorted(unknown)}")
        g.update({k: float(v) for k, v in gains.items()})
    for k, v in g.items():
        if not (0.0 <= v < 1.0):
            raise ValueError(f"oscillator gain {k}={v} outside [0,1)")
    total = sum(g[k] for k in ("theta", "gamma", "alpha", "beta",
                               "delta_amp"))
    if total > float(budget) + 1e-12:
        raise ValueError(
            f"E_ICE/Lee-Mach-6 gain budget exceeded: sum={total:.4f} "
            f"> budget={float(budget):.4f} (wastegate, fail-loud)")
    return g, total


def _renorm(p):
    return p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def apply_oscillator_pull(pull, layer_idx=0, n_layer=1, gains=None,
                          budget=E_ICE_GAIN_BUDGET, seq_len=None,
                          delta_state=None):
    """Apply five-band coupling to pull [..., E]; returns (pull, state).

    Rows flattened in token order. seq_len (tokens per sequence) lets
    beta maintenance respect batch boundaries; None = one sequence.
    delta_state: ephemeral EMA tensor [E] or None (first call).
    Differentiable w.r.t. pull except delta EMA update (detached).
    Zero gains = exact identity.
    """
    if pull.dim() < 2:
        raise ValueError("pull must be [..., experts]")
    L, N = int(layer_idx), int(n_layer)
    if N <= 0 or not (0 <= L < N):
        raise ValueError(f"bad layer L={L} N={N}")
    g, _total = _check_gains(gains, budget)
    if all(g[k] == 0.0 for k in ("theta", "gamma", "alpha", "beta",
                                 "delta_amp")):
        return pull, delta_state
    shape = pull.shape
    E = shape[-1]
    p = pull.reshape(-1, E).float()
    rows = p.shape[0]
    dev = p.device
    pos = torch.arange(rows, device=dev, dtype=torch.float32)
    if seq_len:
        pos = pos % int(seq_len)
    experts = torch.arange(E, device=dev, dtype=torch.float32)
    depth = L / max(1, N - 1) if N > 1 else 0.0

    def phase(band):
        return 2.0 * math.pi * (BAND_FREQ[band] * pos
                                + BAND_FREQ[band] * 4.0 * depth)

    # Theta binding + theta-gated gamma bursts (cross-frequency).
    theta_ph = phase("theta")[:, None] \
        + GOLDEN_ANGLE * experts[None, :]
    theta_factor = 1.0 + g["theta"] * torch.cos(theta_ph)
    gamma_gate = 0.5 + 0.5 * torch.cos(phase("theta"))  # [rows]
    ternary = torch.tensor(ternary_phase_table(E), device=dev,
                           dtype=torch.float32)[None, :]
    gamma_factor = 1.0 + g["gamma"] * gamma_gate[:, None] * ternary \
        * torch.cos(phase("gamma"))[:, None]
    p = _renorm(p * theta_factor * gamma_factor)

    # Alpha inhibition: sharpen, suppress low-pull experts.
    if g["alpha"] > 0.0:
        p = _renorm(p.clamp_min(1e-12) ** (1.0 + g["alpha"]))

    # Beta maintenance: blend with previous token (dense status quo).
    if g["beta"] > 0.0 and rows > 1:
        prev = torch.cat([p[:1], p[:-1]], dim=0)
        if seq_len and int(seq_len) > 1:
            boundary = (torch.arange(rows, device=dev)
                        % int(seq_len)) == 0
            prev = torch.where(boundary[:, None], p, prev)
        p = _renorm((1.0 - g["beta"]) * p + g["beta"] * prev)

    # Delta consolidation: slow EMA prior tilt (ephemeral state).
    new_state = delta_state
    if g["delta_amp"] > 0.0 and delta_state is not None:
        tilt = 1.0 + g["delta_amp"] * (
            delta_state.to(dev).float() * E - 1.0).clamp(-1.0, 1.0)
        p = _renorm(p * tilt[None, :])
    if g["delta_rate"] > 0.0:
        mean_pull = p.detach().mean(dim=0)
        if delta_state is None:
            new_state = mean_pull
        else:
            r = g["delta_rate"]
            new_state = (1.0 - r) * delta_state.to(dev).float() \
                + r * mean_pull
    return p.reshape(shape).to(pull.dtype), new_state


def oscillator_stats(pull):
    """Pull entropy / max share / min for evaluator + kill criteria."""
    p = pull.reshape(-1, pull.shape[-1]).float()
    H = -(p.clamp_min(1e-12).log() * p).sum(-1)
    return {"pull_entropy_mean": float(H.mean()),
            "effective_experts": float(H.mean().exp()),
            "max_pull_share_mean": float(p.max(-1).values.mean()),
            "max_mean_pull": float(p.mean(0).max()),
            "pull_min": float(p.min())}


# ------------------------------------------------------------------
# PRE-MERGE oscillator (JD correction 2026-12-19): phases/bands shape
# donor projection/merge itself, not bolted on after. Integration
# points in donor_projection_fixed.py:
#   1. merge_embedding(..., osc_layer_weights=donor_band_weights(L,N))
#      theta rotates donor dominance across depth; alpha sharpens
#      (suppresses weakest donor); beta smooths adjacent layers;
#      delta adds slow depth trend. Weights sum to 1 per layer.
#   2. project_layer(..., osc_gains=...) gamma ternary burst modulates
#      FFN neuron-selection and KV head-selection scores before top-k
#      selection, so which donor neurons/heads survive projection is
#      oscillator-shaped. Default None = exact legacy selection.
#   3. shape_projected_layer() band-scales projected role tensors,
#      Frobenius-renormalized per role (energy/E_ICE preserving, so
#      merge alpha semantics unchanged).
#   4. merge_alpha_schedule() depth-varying backbone alpha, mean
#      preserved, clipped [0,1], for the corrected-merge runner.
# Post-merge pull coupling above remains the A/B comparator arm.
# ------------------------------------------------------------------

DONOR_OFFSETS = {"phi4": 0.0, "bitnet": math.pi / 2,
                 "llama": math.pi, "falcon": 3 * math.pi / 2}


def donor_band_weights(layer_idx, n_layer, donors=("phi4", "bitnet",
                                                   "llama", "falcon"),
                       gains=None, budget=E_ICE_GAIN_BUDGET):
    """Per-donor merge weights at a layer; dict summing to 1.

    Theta phase rotates dominance with depth, delta slow trend,
    alpha sharpening suppresses weakest, beta is applied by caller
    smoothing across layers (see smooth_band_weights).
    """
    g, _ = _check_gains(gains, budget)
    L, N = int(layer_idx), int(n_layer)
    depth = L / max(1, N - 1) if N > 1 else 0.0
    raw = {}
    for d in donors:
        off = DONOR_OFFSETS.get(d, 0.0)
        theta = 1.0 + g["theta"] * math.cos(
            2 * math.pi * BAND_FREQ["theta"] * 4.0 * depth + off)
        delta = 1.0 + g["delta_amp"] * math.cos(
            2 * math.pi * BAND_FREQ["delta"] * 4.0 * depth + off)
        raw[d] = max(1e-6, theta * delta)
    if g["alpha"] > 0:
        raw = {d: v ** (1.0 + g["alpha"]) for d, v in raw.items()}
    total = sum(raw.values())
    return {d: v / total for d, v in raw.items()}


def smooth_band_weights(per_layer, beta=0.10):
    """Beta maintenance across depth: blend each layer with previous."""
    if not (0.0 <= float(beta) < 1.0):
        raise ValueError("beta outside [0,1)")
    out, prev = [], None
    for w in per_layer:
        if prev is None or beta == 0.0:
            cur = dict(w)
        else:
            cur = {d: (1 - beta) * w[d] + beta * prev[d] for d in w}
            t = sum(cur.values())
            cur = {d: v / t for d, v in cur.items()}
        out.append(cur); prev = cur
    return out


def gamma_selection_modulation(score, layer_idx, n_layer, gains=None,
                               budget=E_ICE_GAIN_BUDGET):
    """Gamma ternary burst on selection scores (neurons/heads).

    Theta phase gates gamma amplitude (cross-frequency), same law
    as post-merge pull coupling. Zero gamma = exact identity.
    """
    g, _ = _check_gains(gains, budget)
    if g["gamma"] == 0.0:
        return score
    L, N = int(layer_idx), int(n_layer)
    depth = L / max(1, N - 1) if N > 1 else 0.0
    theta_gate = 0.5 + 0.5 * math.cos(
        2 * math.pi * BAND_FREQ["theta"] * 4.0 * depth)
    gamma_cos = math.cos(2 * math.pi * BAND_FREQ["gamma"] * 4.0 * depth)
    ternary = torch.tensor(
        [((i * 7) % 3) - 1 for i in range(score.numel())],
        dtype=torch.float32, device=score.device)
    factor = 1.0 + g["gamma"] * theta_gate * gamma_cos * ternary
    return score.float() * factor


_ROLE_BAND = {"q": "theta", "k": "theta", "v": "alpha", "o": "beta",
              "gate": "gamma", "up": "gamma", "down": "beta",
              "ln1": "delta", "ln2": "delta"}


def shape_projected_layer(layer, layer_idx, n_layer, gains=None,
                          budget=E_ICE_GAIN_BUDGET):
    """Band-scale projected role tensors, Frobenius norm preserved.

    Energy preservation = E_ICE bound at merge time: oscillator
    redistributes, never amplifies total donor energy per role.
    """
    g, _ = _check_gains(gains, budget)
    L, N = int(layer_idx), int(n_layer)
    depth = L / max(1, N - 1) if N > 1 else 0.0
    out = {}
    for role, t in layer.items():
        band = _ROLE_BAND.get(role)
        if band is None or not torch.is_tensor(t) or t.dim() == 0:
            out[role] = t; continue
        gain_key = "delta_amp" if band == "delta" else band
        amp = g[gain_key]
        if amp == 0.0:
            out[role] = t; continue
        phase = 2 * math.pi * BAND_FREQ[band] * 4.0 * depth
        if t.dim() >= 2:  # per-row ternary burst for matrices
            rows = t.shape[0]
            ternary = torch.tensor(
                [((i * 7) % 3) - 1 for i in range(rows)],
                dtype=torch.float32, device=t.device)
            factor = 1.0 + amp * math.cos(phase) * ternary
            shaped = t.float() * factor[:, None]
        else:
            shaped = t.float() * (1.0 + amp * math.cos(phase))
        orig_norm = t.float().norm()
        if float(orig_norm) > 0:
            shaped = shaped * (orig_norm / shaped.norm().clamp_min(1e-12))
        out[role] = shaped.to(t.dtype)
    return out


def merge_alpha_schedule(base_alpha, n_layer, gains=None,
                         budget=E_ICE_GAIN_BUDGET):
    """Depth-varying merge alpha; mean ~= base, clipped [0,1].

    Theta wave over depth: early layers take less donor (parse in
    owner space), deep layers more (donor knowledge), amplitude
    bounded by theta gain under E_ICE budget.
    """
    g, _ = _check_gains(gains, budget)
    base = float(base_alpha)
    if not (0.0 <= base <= 1.0):
        raise ValueError("base_alpha outside [0,1]")
    alphas = []
    for L in range(int(n_layer)):
        depth = L / max(1, n_layer - 1) if n_layer > 1 else 0.0
        wave = math.cos(2 * math.pi * BAND_FREQ["theta"] * 4.0 * depth
                        - math.pi)  # -1 early -> +1 deep-ish
        alphas.append(min(1.0, max(0.0, base * (1.0 + g["theta"] * wave))))
    return alphas
