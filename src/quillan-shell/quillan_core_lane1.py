#!/usr/bin/env python3
"""Lane 1 (01 - Core Architecture): DIRECT implementations of the concrete
techniques/formulas in that folder that are NOT already in the build tree.

Already direct elsewhere (not re-implemented; see map-fragments/core-lane1.md):
  8-Formulas ids 1-12,14,15 (AQCS/EEMF/QHIS/DQRO/QCRDM/AQML/QCIE/QICS/QSSR/
  JQLD/DQSO/ROUTING_SOFTMAX/LRPP-ODE/DVVE) -> quillan_v5_4_oni.QuantumFormulas,
  quillan_paper133_formulas, quillan_remaining_lane2 (affinity/capacity dense
  pull, dvve_free_energy); council/persona/brain/9-vector/BitNet-STE/EGGROLL
  -> quillan_v5_4_oni + evo_moe + quillan_eggroll + quillan_ternary.

New here (exact source math):
  id13 TOKEN_LATENCY, id16 DNNL (Erlang-C M/M/c), id17 JHFR information
  bottleneck, id18 LMCB Hopfield binding energy, id19 JSSC Wasserstein-2
  (exact discrete OT under metric tensor g_LM6), id20 QPS Riccati/LQR;
  NextVerse scalar formulas (JQLD-Q, LVVM, DESS, JRRN, LRPP-boost, DVVE-Rp,
  JSSC-social, LSSS, DNNL-network, JHFR-Osys, LMCB-Et) incl. reduced variants
  via zero-valued optional terms; HEARTBEAT fidelity/coherence/order gates;
  INTENT confidence gate (0.85); COVENANT capacity 34x7000=238000;
  swarm eta_m=0.035*exp(-entropy/T); population accounting (canonical
  35x272M and the walkthrough dual-brain variant, kept distinct);
  4-daemon registry (DAEMON.md).

Bindings: dense-pull all-34 wherever council experts appear (no top-k /
sparse / token skipping; source top-k=19 and sum-to-33 strings are
superseded by JD directive and NOT implemented); model-facing hook
flag-gated (default OFF) and identity-at-init (zero amplitude); no
packs/sidecars. Numpy core so exact math + analytic gradients are
verifiable without torch; optional torch wrapper if torch is present.

RECONCILED 2026-12-16: id13/id16/id17/id18/id19/id20 and the LRPP-boost
variant were duplicated in quillan_knowledge_lane3.  The ONE canonical
implementation now lives in quillan_canon_formulas (see its docstring for
the semantic differences found and what was kept); this module re-exports
or wraps it under the historical names/signatures below.  No second copy
of that math remains here.
"""
from __future__ import annotations
import math
import numpy as np

try:
    import quillan_canon_formulas as _canon
except ImportError:  # package-relative import
    from . import quillan_canon_formulas as _canon

N_COUNCIL = 34
FLAG = "use_core_lane1"
COHERENCE_FLOOR = 0.85      # HEARTBEAT.md frontmatter
ORDER_THRESHOLD = 0.6       # HEARTBEAT.md Paper 22 ordered phase
INTENT_CONFIDENCE = 0.85    # INTENT.md step 4  # TODO-gate: threshold only — must read measured confidence signal, no placeholder confidence (JD Dec 24 2026)
PER_SWARM = 272_000_000
N_SWARMS = 35               # C0 + C1..C34

def _a(x): return np.asarray(x, dtype=float)

# ------------------------------------------- id13/id16/id17/id18/id19/id20
# Canonical implementations: quillan_canon_formulas.  Re-exported/wrapped
# here under the historical core_lane1 names and signatures.
token_latency = _canon.token_latency          # id13 (t_seq,t_par,n_nodes,...)
erlang_c = _canon.erlang_c                    # id16 Erlang-C
dnnl_queue_wait = _canon.dnnl_queue_wait      # id16 W_q + warden term
mutual_information = _canon.mutual_information  # id17 exact I(X;Y)

def jhfr_ib_loss(i_xz, i_zy, z, z_council, beta=1.0, xi=1.0):
    """L_IB = I(X;Z) - beta*I(Z;Y_user) + xi*||Z-Z_council||^2. (id17)
    Returns (loss, grad wrt Z). MI terms are caller-supplied exact values
    (e.g. mutual_information) so no estimator is invented.
    Canonical: quillan_canon_formulas.jhfr_ib_loss (tether_reduction="sum")."""
    loss = _canon.jhfr_ib_loss(i_xz, i_zy, z, z_council, beta=beta, xi=xi)
    return float(loss), 2.0 * xi * (_a(z) - _a(z_council))

def lmcb_binding_energy(states, coupling, theta):
    """E=-1/2 sum_{a!=b} s_a^T M_ab s_b - sum_a theta_a^T s_a. (id18)
    states [A,D], coupling [A,A] (scalar cross-modal blocks; M_aa=0 and
    symmetry enforced by construction), theta [A,D].
    Returns (energy, grad wrt states).
    Canonical: quillan_canon_formulas.lmcb_binding_energy_and_grad."""
    return _canon.lmcb_binding_energy_and_grad(states, coupling, theta)

lmcb_binding_step = _canon.lmcb_binding_step  # id18 gradient-descent step
jssc_wasserstein2 = _canon.jssc_wasserstein2  # id19 exact discrete W2
qps_riccati_step = _canon.qps_riccati_step    # id20 Riccati step
qps_solve = _canon.qps_solve                  # id20 (P0, gain); E_Omega
# scaling is 1+abs(E) per knowledge_lane3 (was 1+E here; identical E>=0)

# ---------------------------------------------------------- NextVerse scalars
def jqld_q(c, n_q, eta, lam=None, delta_q=0.0):
    """Q=C*2^(sum_j N_j*eta_j*lam_j/(1+delta_q)); lam=1,delta=0 -> reduced."""
    lam = np.ones_like(_a(n_q)) if lam is None else _a(lam)
    return c * 2.0 ** (float((_a(n_q) * _a(eta) * lam).sum()) / (1 + delta_q))

def lvvm_vm_eff(q, r_vm, psi=0.0, mu=0.0, tau=0.0):
    return q * (r_vm + psi * (1 - mu)) / (1 + tau)

def dess_rt(w, e, phi=None, r_min=0.8):
    """R_t=sum w_i E_i phi_i; returns (R_t, R_t>=R_min). phi=1 -> reduced."""
    phi = np.ones_like(_a(w)) if phi is None else _a(phi)
    rt = float((_a(w) * _a(e) * phi).sum()); return rt, rt >= r_min

def jrrn_response_time(d_c, p_t, f_c, gamma_c=0.0, sigma_c=0.0):
    return d_c / (p_t * f_c * (1 + gamma_c)) + sigma_c

def lrpp_core_boost(c_prev, a_agent, alpha, rho=None, kappa=0.0):
    """C_t=C_{t-1}+sum_a(A_a*alpha*rho_a)/(1+kappa_a); rho=1,kappa=0 reduced.
    kappa scalar per source notation (applied to the sum).
    Canonical: quillan_canon_formulas.lrpp_boost (knowledge_lane3 name)."""
    return _canon.lrpp_boost(c_prev, a_agent, alpha, rho=rho, kappa=kappa)

def dvve_render(p_core, f_v, omega=0.0, nu=0.0):
    return p_core * f_v * (1 + omega) / (1 + nu)

def jssc_social(n_npc, n_players=0.0, beta=0.5, chi=0.0, q_ai=1.0, zeta=0.0):
    return math.sqrt(n_npc + beta * n_players + chi) * q_ai * (1 + zeta)

def lsss_amix(p_core, delta_audio, theta=0.0, iota=0.0):
    return p_core * delta_audio * (1 + theta) / (1 + iota)

def dnnl_network_load(d_n, b_w, p_modules, v_n=0.0, xi_n=0.0, pi_n=0.0):
    return d_n / (b_w * (1 - v_n) * (1 + xi_n) + float(_a(p_modules).sum())) + pi_n

def jhfr_overall(p_modules, eta=None, h_int=0.15, h_eth=0.10, h_net=0.10,
                 phi_sys=0.0):
    """O_sys=prod(P_i eta_i)/(H_int+H_eth+H_net(1-phi_sys))."""
    eta = np.ones_like(_a(p_modules)) if eta is None else _a(eta)
    return float(np.prod(_a(p_modules) * eta)) / (
        h_int + h_eth + h_net * (1 - phi_sys))

def lmcb_ethical(m, w, psi=None, e_min=0.85):
    psi = np.ones_like(_a(m)) if psi is None else _a(psi)
    et = float((_a(m) * _a(w) * psi).sum()); return et, et >= e_min

# ---------------------------------------------------------- heartbeat / intent
def heartbeat_fidelity(rho_papers, rho_system):
    """fidelity = Tr[rho_papers . rho_system]. (HEARTBEAT.md)"""
    return float(np.trace(_a(rho_papers) @ _a(rho_system)))

def heartbeat_check(rho_papers, rho_system, order_parameter, dv_dt,
                    headroom_mb=1.0, recursion_depth=0):
    """Gates: coherence>=0.85, order>=0.6 (ordered), headroom>0,
    depth<=3 (Metan), halt iff dV/dt>0. Returns dict; alive=all gates."""
    fid = heartbeat_fidelity(rho_papers, rho_system)
    gates = {"coherence": fid >= COHERENCE_FLOOR,
             "ordered": order_parameter >= ORDER_THRESHOLD,
             "headroom": headroom_mb > 0,
             "depth": recursion_depth <= 3,
             "stable": dv_dt <= 0}
    return {"fidelity": fid, "gates": gates, "alive": all(gates.values()),
            "halt": dv_dt > 0}

def intent_gate(confidence):
    """INTENT.md: conf<0.85 clarify, >=0.85 state plan and execute."""
    return "execute" if confidence >= INTENT_CONFIDENCE else "clarify"

# ---------------------------------------------------------- registry / counts
DAEMONS = {  # DAEMON.md: name -> (council owner, domain, paper bond)
    "Harvester": ("C5-ECHO", "knowledge", "Paper 2 Abductive + Paper 19 Embedder"),
    "Evaluator": ("C2-VIR", "evaluation", "Paper 22 Physics of Agents + Paper 71 Forgetting"),
    "Sentinel": ("C13-WARDEN", "safety", "Paper 1 Profiler + Paper 12 xMem"),
    "Creator": ("C8-METASYNTH", "creation", "Paper 26-30 Diffusion + Paper 36 BIT"),
}

def covenant_capacity(core_count=34, per_member=7000):
    """COVENANT amendment: 34 x 7,000 = 238,000 (was 33 x 7,000 = 231,000)."""
    return core_count * per_member

def swarm_eta_m(entropy, temperature=1.0):
    """Swarm files: eta_m = 0.035 * exp(-entropy/T)."""
    if temperature <= 0: raise ValueError("T>0")
    return 0.035 * math.exp(-entropy / temperature)

def population_canonical():
    """35 swarms x 272M = 9.52B (AGENTS/persona/swarm files)."""
    return N_SWARMS * PER_SWARM

def population_walkthrough_variant():
    """walkthrough.md ONLY: (2 + 34x34) x 272M dual-brain variant.
    Conflicts with canonical 35x272M; kept distinct, never blended."""
    return (2 + 34 * 34) * PER_SWARM

def dense_pull_all34(scores, affinity=None, capacity=None, tau=1.0):
    """Formula id12 under JD binding: softmax((s*A-C)/tau) over ALL 34
    (source sum-to-33 / sparse strings superseded). Every pull > 0.
    A=1,C=0 identity case = plain softmax(scores/tau)."""
    s = _a(scores)
    if s.shape[-1] != N_COUNCIL: raise ValueError("dense-pull is all-34")
    a = np.ones(N_COUNCIL) if affinity is None else _a(affinity)
    c = np.zeros(N_COUNCIL) if capacity is None else _a(capacity)
    z = (s * a - c) / tau; z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z); return e / e.sum(axis=-1, keepdims=True)

# ---------------------------------------------------------- flag-gated hook
class CoreLane1Hook:
    """Model-facing binding: flag OFF by default; amplitude 0 at init so
    enabled-but-untrained is exact identity; non-zero amplitude applies
    LMCB binding-energy gradient step to council states [34,D] (dense,
    all experts, no skipping). Tests fail if inert when amplitude!=0."""
    def __init__(self, enabled=False, amplitude=0.0):
        self.enabled, self.amplitude = enabled, float(amplitude)
    def __call__(self, states, coupling=None, theta=None):
        s = _a(states)
        if not self.enabled or self.amplitude == 0.0: return s.copy()
        if s.shape[0] != N_COUNCIL: raise ValueError("all-34 council states")
        coupling = (np.ones((N_COUNCIL, N_COUNCIL)) / N_COUNCIL
                    if coupling is None else coupling)
        theta = np.zeros_like(s) if theta is None else theta
        return lmcb_binding_step(s, coupling, theta, step=self.amplitude)

try:  # optional torch binding, same identity-at-init contract
    import torch, torch.nn as _nn
    class CoreLane1Torch(_nn.Module):
        def __init__(self, enabled=False):
            super().__init__(); self.enabled = enabled
            self.amplitude = _nn.Parameter(torch.zeros(()))
        def forward(self, states):  # states [34,D], dense all-34
            if not self.enabled: return states
            m = torch.ones(34, 34, device=states.device,
                           dtype=states.dtype) / 34
            theta = torch.zeros_like(states)
            grad = _canon.lmcb_binding_grad(states, m, theta)  # dE_bind/ds
            return states - self.amplitude * grad
except ImportError:
    CoreLane1Torch = None
