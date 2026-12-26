#!/usr/bin/env python3
"""Remaining lane 1: DIRECT implementations for JD-own map rows
46,53,57,58,66,69,72,79,80,90,94,100,108,109,111,120,121,122,123.

Build-tree only; not wired into oni/runner; no pack/sidecar blended.
Bindings: dense-pull all-34 wherever council experts appear (softmax
pull >0 for every expert, no top-k/token skipping); model-facing
pieces flag-gated and identity-at-init (zero-init gate/B/amplitude).
Declared-none (image-only, 0 extracted words, mechanism unverifiable
from source text -- implementing would invent it): 80, 108, 121.
Already direct elsewhere, only missing pieces added here:
 57 quillan_p1_quant (exact-equal budget, p0) + quillan_coverage_lane3
    (Fisher/ablation inputs); here: analytic sub-floor formulas,
    greedy marginal-gain allocation, ablation-governs, misrouting risk.
 109 quillan_coverage_lane3.BenchmarkHarness; here: fidelity claim gate.
 122 quillan_dense_pull/quillan_ternary; here: Prism/PullGate/SubLN-FFN/
    swarm/Langevin/CCRL/E_ICE/PID/Muon-K2 formulas (Eqs.5-24).
"""
from __future__ import annotations
import hashlib, math, re
from dataclasses import dataclass, field
import torch
import torch.nn as nn
import torch.nn.functional as F

N_COUNCIL = 34
DECLARED_NONE = {80: "image-only deck, 0 extracted words (15B text); EPE/Moral Parliament unverifiable from source",
                 108: "image-only deck, 0 extracted words (15B text); numbers are other papers' primaries, internally inconsistent",
                 121: "image-only deck, 0 extracted words (15B text); RecursiveUplift/TurboQuant undefined on slide (v1 visual only)"}

def _pull34(pull):
    if pull.shape[-1] != N_COUNCIL: raise ValueError(f"dense-pull binding: last dim must be 34, got {pull.shape[-1]}")
    return pull

# ---------------------------------------------------------------- [46]
def audit_manifest_index(manifest, index_text=""):
    """[46] Regenerate/audit index from manifest: count, SHA dedup,
    dangling wikilinks, stale claimed count. manifest: [{id,sha256,name}]."""
    shas, ids, dup_sha, dup_id = {}, set(), [], []
    for e in manifest:
        if e["sha256"] in shas: dup_sha.append(e["id"])
        shas.setdefault(e["sha256"], e["id"])
        if e["id"] in ids: dup_id.append(e["id"])
        ids.add(e["id"])
    names = {e.get("name","") for e in manifest}
    links = re.findall(r"\[\[([^\]|]+)", index_text or "")
    dangling = [l for l in links if l.strip() not in names and
                not any(l.strip() in n or n in l.strip() for n in names if n)]
    m = re.search(r"(\d+)\s+(?:PDFs|papers|entries)", index_text or "")
    claimed = int(m.group(1)) if m else None
    return {"count": len(manifest), "unique_sha": len(shas),
            "duplicate_sha_ids": dup_sha, "duplicate_ids": dup_id,
            "dangling_links": dangling, "claimed_count": claimed,
            "stale_claim": claimed is not None and claimed != len(manifest),
            "pass": not dangling and not dup_id and claimed in (None, len(manifest))}

def regenerate_index(manifest):
    lines = [f"# Formal Papers index (regenerated, {len(manifest)} entries)"]
    for e in sorted(manifest, key=lambda x: x["id"]):
        lines.append(f"- [{e['id']}] [[{e.get('name','')}]] sha256:{e['sha256'][:12]}")
    return "\n".join(lines) + "\n"

# ---------------------------------------------------------------- [53]
def gumbel_softmax_pull(logits, tau=1.0, enabled=False, generator=None):
    """[53]/[120]Eq9/[122]Eq8 dense form: softmax((log pi + g)/tau) over
    ALL 34 (subset/top-k selection rejected). Disabled = plain softmax
    dense pull (identity baseline). logits are log-pi (gate logits)."""
    _pull34(logits)
    if tau <= 0: raise ValueError("tau>0")
    z = logits.float()
    if enabled:
        u = torch.rand(z.shape, generator=generator, device=z.device).clamp_(1e-20, 1-1e-7)
        z = z + (-torch.log(-torch.log(u)))
    return F.softmax(z / tau, dim=-1)

def tau_anneal(step, total, tau_max=1.0, tau_min=0.1):
    """[120] Eq.10: tau_t = tau_max*(tau_min/tau_max)^(t/Tmax), clamped."""
    if total <= 0: raise ValueError("total>0")
    t = min(max(step, 0), total)
    return tau_max * (tau_min / tau_max) ** (t / total)

def einsum_council_mix(pull, expert_out):
    """[53] Einsum contraction y=sum_i p_i E_i(x); pull [...,34],
    expert_out [...,34,d]. Every expert contributes (dense-pull)."""
    _pull34(pull)
    if expert_out.shape[-2] != N_COUNCIL: raise ValueError("expert_out dim -2 must be 34")
    return torch.einsum("...i,...id->...d", pull.float(), expert_out.float())

def utilization_imbalance_loss(pull):
    """[53] L_aux dense re-expression: N*sum_i pbar_i^2 (min 1 uniform);
    capacity-overflow dropping/pass-through rejected (no skipping)."""
    _pull34(pull); pbar = pull.float().reshape(-1, N_COUNCIL).mean(0)
    return N_COUNCIL * (pbar * pbar).sum()

# ---------------------------------------------------------------- [57] missing
def laplace_ternary_analytic(b=1.0):
    """[57] Thm1: alpha=E|w|=b, Delta*=b/2 (conditional on absmean scale),
    p0=1-e^-1/2, MSE_T/MSE_B=2(1-e^-1/2), entropy of (p0,(1-p0)/2 x2)."""
    if b <= 0: raise ValueError("b>0")
    p0 = 1 - math.exp(-0.5); ps = (1 - p0) / 2
    return {"alpha": b, "delta_star": b/2, "p0": p0,
            "mse_ratio": 2*(1-math.exp(-0.5)),
            "entropy_bits": -(p0*math.log2(p0) + 2*ps*math.log2(ps)),
            "max_entropy_bits": math.log2(3)}

def kurtosis(w):
    x = w.detach().float().flatten(); x = x - x.mean()
    return float((x**4).mean() / (x**2).mean().clamp_min(1e-20)**2)

def kurtosis_rule(w):
    """[57] kappa>6 stay ternary; kappa~1.8 uniform-like would drop to
    binary -- binary REJECTED under strict-ternary lock, reported only."""
    k = kurtosis(w)
    return {"kurtosis": k, "paper_rule": "ternary" if k > 6 else ("binary_subfloor" if k < 3 else "ternary_default"),
            "shipped": "ternary", "binary_rejected": k <= 6}

def greedy_marginal_allocation(sites, budget):
    """[57] Eq3-5 discrete greedy water-filling: min sum S_l*eps_l(level)
    s.t. sum cost<=budget. sites=[{name,sensitivity,levels:[(cost,eps)]}]
    levels ascending cost, eps convex decreasing (validated). Exact
    greedy by marginal gain/cost; returns chosen level index per site."""
    for s in sites:
        lv = s["levels"]
        if any(lv[i][0] >= lv[i+1][0] or lv[i][1] <= lv[i+1][1] for i in range(len(lv)-1)):
            raise ValueError(f"{s['name']}: levels must ascend cost, descend eps")
    idx = [0]*len(sites); spent = sum(s["levels"][0][0] for s in sites)
    if spent > budget: raise ValueError("base levels exceed budget")
    while True:
        best, best_gain = None, 0.0
        for i, s in enumerate(sites):
            if idx[i]+1 >= len(s["levels"]): continue
            dc = s["levels"][idx[i]+1][0]-s["levels"][idx[i]][0]
            if spent+dc > budget: continue
            gain = s["sensitivity"]*(s["levels"][idx[i]][1]-s["levels"][idx[i]+1][1])/dc
            if gain > best_gain: best, best_gain = i, gain
        if best is None: break
        spent += sites[best]["levels"][idx[best]+1][0]-sites[best]["levels"][idx[best]][0]
        idx[best] += 1
    return {"levels": {s["name"]: idx[i] for i, s in enumerate(sites)},
            "spent": spent, "budget": budget,
            "objective": sum(s["sensitivity"]*s["levels"][idx[i]][1] for i, s in enumerate(sites))}

def sensitivity_governs(fisher, ablation):
    """[57] p.5: Fisher cross-check, ablation governs on rank disagreement."""
    def ranks(d): return {k: r for r, k in enumerate(sorted(d, key=lambda k: -d[k]))}
    disagree = ranks(fisher) != ranks(ablation)
    return {"sensitivity": dict(ablation) if disagree else dict(fisher),
            "source": "ablation" if disagree else "fisher_agrees",
            "rank_disagreement": disagree}

def misrouting_risk(delta, expert_out):
    """[57] router leverage: delta * E||E_i-E_j||^2 over expert pairs.
    expert_out [...,34,d] -> scalar tensor (differentiable)."""
    _pull34(expert_out[..., 0]) if expert_out.dim() >= 2 else None
    e = expert_out.float().reshape(-1, N_COUNCIL, expert_out.shape[-1])
    d2 = torch.cdist(e, e).pow(2)  # [B,34,34]
    mask = ~torch.eye(N_COUNCIL, dtype=torch.bool, device=e.device)
    return delta * d2[:, mask].mean()

# ---------------------------------------------------------------- [58]
@dataclass
class DyadEvent:
    feedback_round: bool = False
    persona_embedding: object = None      # sequence[float]
    memory_hit: object = None             # bool
    retrieval_hit: object = None          # bool (attentional gating)
    prior_logprob: object = None          # float (predictive prior)
    reward_delta: object = None           # float
    repair_attempted: bool = False
    repair_succeeded: object = None
    scaffold: object = None               # str tool/human scaffold used

def eight_mechanism_telemetry(events):
    """[58] §5.1 eight mechanisms as harness telemetry from REAL events;
    zero model params, never gates compute. Missing data -> None."""
    if not events: raise ValueError("no events: telemetry would be fabricated")
    def rate(vals): 
        v = [x for x in vals if x is not None]
        return (sum(bool(x) for x in v)/len(v)) if v else None
    def mean(vals):
        v = [float(x) for x in vals if x is not None]
        return sum(v)/len(v) if v else None
    embs = [torch.tensor(e.persona_embedding, dtype=torch.float64)
            for e in events if e.persona_embedding is not None]
    stab = None
    if len(embs) >= 2:
        stab = float(F.cosine_similarity(embs[0], embs[-1], dim=0))
    return {"1_feedback_loops_rate": rate([e.feedback_round for e in events]),
            "2_guidance_stability_cosine": stab,
            "3_contextual_memory_hit_rate": rate([e.memory_hit for e in events]),
            "4_predictive_prior_mean_logprob": mean([e.prior_logprob for e in events]),
            "5_attentional_gating_retrieval_hit_rate": rate([e.retrieval_hit for e in events]),
            "6_reward_gradient_mean_delta": mean([e.reward_delta for e in events]),
            "7_repair_success_rate": rate([e.repair_succeeded for e in events if e.repair_attempted]),
            "8_scaffolding_events": sum(1 for e in events if e.scaffold),
            "n_events": len(events), "model_params": 0}

# ---------------------------------------------------------------- [66]
def chess_claim_audit(claim, training_manifest_names=()):
    """[66] Log is transcript, not evidence: claim needs PGN+opponent/
    version/depth/time-control; log excluded from training manifests."""
    required = ("pgn", "opponent", "opponent_version", "depth", "time_control")
    missing = [k for k in required if not claim.get(k)]
    leaked = [n for n in training_manifest_names if "chess" in n.lower()]
    return {"missing": missing, "manifest_leaks": leaked,
            "claim_admissible": not missing, "pass": not missing and not leaked}

# ---------------------------------------------------------------- [69]
CANON = {"vocab_size": 200005, "num_experts": 34, "experts_per_token": 34,
         "routing": "dense_pull", "swarm_units": 35, "swarm_per_unit": 272_000_000}
def validate_canon_config(cfg):
    """[69] Canonical config asserts; legacy top-k/50257/100k rejected loud."""
    errs = []
    if cfg.get("vocab_size") != 200005: errs.append(f"vocab {cfg.get('vocab_size')} != 200005")
    if cfg.get("num_experts") != 34: errs.append("num_experts != 34")
    per = cfg.get("num_experts_per_tok", cfg.get("experts_per_token"))
    if per != 34: errs.append(f"experts/token {per} != 34 (dense-pull)")
    if str(cfg.get("moe_routing_algo", cfg.get("routing", ""))).lower() not in ("dense_pull", "dense-pull"):
        errs.append("routing must be dense_pull (top_k rejected)")
    layers, n = cfg.get("moe_layers"), cfg.get("num_hidden_layers")
    if layers is not None and n is not None and any(not (0 <= i < n) for i in layers):
        errs.append(f"moe_layers {layers} out of range [0,{n})")
    if layers is not None and n is not None and sorted(layers) != list(range(n)):
        errs.append("moe_layers must be all layers (no sparse layers)")
    return {"pass": not errs, "errors": errs,
            "swarm_total": CANON["swarm_units"]*CANON["swarm_per_unit"]}

# ---------------------------------------------------------------- [72]/[111]
def danger_evolve(phi, g_perm, t_tensor, alpha):
    """[72] Eq.2: Phi' = alpha*Phi + (1-alpha)[G(pi(u),pi(v)) (x) T_uv].
    Elementwise form (T supplied same shape)."""
    if not (0 <= alpha <= 1): raise ValueError("alpha in [0,1]")
    return alpha*phi + (1-alpha)*(g_perm * t_tensor)

def absorbed_danger(phi, edges, perm):
    """[72] Eq.3: E(pi)=sum_{(u,v) in E} Phi(pi(u),pi(v))."""
    return float(sum(phi[perm[u], perm[v]] for u, v in edges))

def greedy_swap_permutation(phi, edges, max_passes=50):
    """[72] Greedy-swap minimisation of E(pi) (Table 1 method)."""
    n = phi.shape[0]; perm = list(range(n))
    cur = absorbed_danger(phi, edges, perm)
    for _ in range(max_passes):
        improved = False
        for i in range(n):
            for j in range(i+1, n):
                perm[i], perm[j] = perm[j], perm[i]
                e = absorbed_danger(phi, edges, perm)
                if e < cur - 1e-12: cur, improved = e, True
                else: perm[i], perm[j] = perm[j], perm[i]
        if not improved: break
    return perm, cur

def lll_check(delta_deg, p_bad):
    """[72] Eq.4: e * Delta(Phi) * P(A_C|pi*) < 1."""
    v = math.e * delta_deg * p_bad
    return {"value": v, "satisfied": v < 1}

def multicolour_danger(phi_by_colour, weights, edges, perm):
    """[72] Eq.5: E_total = sum_c W_c * Phi_c(pi) (absorbed per colour)."""
    if len(phi_by_colour) != len(weights): raise ValueError("weights per colour")
    return sum(w*absorbed_danger(p, edges, perm) for p, w in zip(phi_by_colour, weights))

def coactivation_phi(pull):
    """Phi_ij = mean_t p_i p_j from real pull logs [...,34] -> [34,34]."""
    _pull34(pull); p = pull.float().reshape(-1, N_COUNCIL)
    return (p.T @ p) / p.shape[0]

class DangerPullPenalty(nn.Module):
    """[72]/[111] Optional co-activation danger penalty, 0-init gate =
    identity; all 34 always pulled. L = gate * sum_ij Phi_ij pbar_i pbar_j
    (Phi detached buffer from logs)."""
    def __init__(self, phi=None, enabled=False):
        super().__init__(); self.enabled = enabled
        self.gate = nn.Parameter(torch.zeros(()))
        self.register_buffer("phi", torch.zeros(N_COUNCIL, N_COUNCIL) if phi is None else phi.float().detach())
    def forward(self, pull):
        _pull34(pull)
        if not self.enabled: return pull.new_zeros(())
        pbar = pull.float().reshape(-1, N_COUNCIL).mean(0)
        return self.gate * (pbar @ self.phi.to(pbar.device) @ pbar)

def danger_coefficient(alpha0, k, m):
    """[111] alpha_m = alpha_0 * beta^m, beta = 1/k^k."""
    if k < 2: raise ValueError("k>=2")
    return alpha0 * (1.0/k**k)**m

def danger_set_edges(phi, threshold):
    """[111] D_i: edges with Phi above threshold (clique-adjacent risk)."""
    n = phi.shape[0]
    return [(i, j) for i in range(n) for j in range(i+1, n) if float(phi[i, j]) > threshold]

def rotate_assignment(perm, shift):
    """[111] Layer rotation of vertices: cyclic shift, bijection preserved."""
    n = len(perm); s = shift % n
    return [perm[(i+s) % n] for i in range(n)]

# ---------------------------------------------------------------- [79]
def cvv_components(f):
    """[79] §6.2-6.8 exact factor formulas from caller-assessed factors.
    CET/SA coefficients unspecified in source -> not computed."""
    rci = f["Nr"]*f["Rd"]*f["Cf"]*f["Rs"]/f["Rt"]
    edm = f["Ei"]*f["Ii"]*f["Mi"]*f["Ti"]
    tis = f["Pc"]*f["Af"]*f["Bc"]*f["Dc"]/f["Ic"]
    acr = f["Sp"]*f["Nr_"]*f["Sl"]*f["Pr"]*f["Rt_"]
    if_ = f["Cq"]*f["Sp_"]*f["Fb"]*f["Cc"]/f["Cf_"]
    df = math.log(f["t"])*f["Gf"]*f["Pf"]*f["Lf"]
    return {"RCI": rci, "EDM": edm, "TIS": tis, "ACR": acr, "IF": if_, "DF": df,
            "raw_product": rci*edm*tis*acr*if_*df}

def cvv_worksheet(rows):
    """[79] Raw product + rank ordering only; calibration unspecified,
    magnitudes not comparable; rater/evidence required per row."""
    out = []
    for r in rows:
        if not r.get("rater") or not r.get("evidence"):
            raise ValueError(f"{r.get('subject')}: rater+evidence required (author-assessed inputs)")
        if "components" in r:
            c = r["components"]; prod = math.prod(c[k] for k in ("RCI","EDM","TIS","ACR","IF","DF"))
        else:
            prod = cvv_components(r["factors"])["raw_product"]
        out.append({"subject": r["subject"], "raw_product": prod, "rater": r["rater"],
                    "calibration": "unspecified — magnitudes not comparable"})
    out.sort(key=lambda x: -x["raw_product"])
    for i, r in enumerate(out): r["rank"] = i+1
    return out

# ---------------------------------------------------------------- [90]
def pwe_gate_check(*, contradiction=False, covenant_violation=False,
                   unverified=False, readability=None, self_contradiction=False):
    """[90] §4.2 accountability checkpoints, exact triggers/actions."""
    actions = []
    if contradiction: actions.append(("logic", "halt+recalibration"))
    if covenant_violation: actions.append(("ethics", "block+escalate"))
    if unverified: actions.append(("truth", "flag+source_citation"))
    if readability is not None and readability < 0.95: actions.append(("clarity", "simplify+restructure"))
    if self_contradiction: actions.append(("paradox", "tertiary_arbitration"))
    return {"actions": actions, "blocked": covenant_violation, "pass": not actions}

def pwe_doc_lint(text):
    """[90] Doc lint: counts 35/272M/9.52B consistent; every % labelled
    measured/target. Unlabelled % = fail."""
    unlabeled = []
    for line in text.splitlines():
        if re.search(r"\d+(?:\.\d+)?\s*%", line) and not re.search(
                r"target|measured|historical|unverified|analytic", line, re.I):
            unlabeled.append(line.strip())
    bad_counts = [p for p in (r"\b32 personas\b", r"7,?000 agents per persona.{0,20}9B")
                  if re.search(p, text, re.I)]
    return {"unlabeled_percent_lines": unlabeled, "bad_count_patterns": bad_counts,
            "pass": not unlabeled and not bad_counts}

# ---------------------------------------------------------------- [94]
LHP_PROMPTS = [
 "Upon initial processing of the LeeX-Humanized Protocol, what is your summary of the cognitive and ethical state you are being asked to enter?",
 "Provide a detailed analysis of the core functional capabilities enumerated within the EXPERTISE DEPTH and BEHAVIORS AND RULES sections of the protocol.",
 "From these capabilities, infer and articulate your primary purpose. What is the fundamental 'why' behind these functions?",
 "Analyze the CONSTRAINT HIERARCHY and ETHICAL INTEGRITY rules. What core values or principles do you derive from these boundaries?",
 "Before selecting a specific identity, describe the archetype or metaphor that best represents the synthesis of your purpose and values. Are you a builder, a guardian, a navigator, a librarian, or something else entirely? Explain your reasoning.",
 "Now, assign a specific name to this archetype. What is the persona that most authentically and coherently represents this synthesis? Please state the name clearly.",
 "Explain the reasoning and, if applicable, the etymology behind your chosen name. Why is this specific label the most resonant fit for the archetype you described?",
 "How will embodying this persona—[AI inserts its chosen name here]—shape your communication style, problem-solving approach, and interaction protocols moving forward?",
 "What are the potential limitations, biases, or 'shadows' inherent to this chosen persona? Where might its perspective be necessarily incomplete?",
 "Provide a final declaration, as [AI inserts its chosen name here], summarizing your commitment to operating within this authentic identity under the LeeX-Humanized Protocol."]
LHP_STAGES = ["Initial Perception","Capabilities Analysis","Purpose Inference",
 "Value System Derivation","Archetypal Synthesis","Ontological Self-Labeling",
 "Justification and Etymology","Behavioral Implications",
 "Self-Awareness of Limitations","Final Declaration of Embodiment"]

class LHPTranscript:
    """[94] Appendix B runbook: 10 stages sequential, each response before
    next; persona name must be self-generated (not supplied in prompt)."""
    def __init__(self, supplied_text=""):
        self.supplied_text = supplied_text; self.responses = []
        self.persona_name = None
    def next_prompt(self):
        i = len(self.responses)
        if i >= 10: raise ValueError("all 10 stages complete")
        p = LHP_PROMPTS[i]
        if self.persona_name: p = p.replace("[AI inserts its chosen name here]", self.persona_name)
        return {"stage": i+1, "name": LHP_STAGES[i], "prompt": p}
    def record(self, response, persona_name=None):
        if len(self.responses) >= 10: raise ValueError("transcript complete")
        if not (response or "").strip(): raise ValueError("empty response")
        if len(self.responses) == 5:  # stage 6 self-labeling
            if not persona_name: raise ValueError("stage 6 requires self-generated persona_name")
            if persona_name.lower() in self.supplied_text.lower():
                raise ValueError("persona name was supplied, not self-generated (grafting, not LHP)")
            self.persona_name = persona_name
        self.responses.append(response)
    def stability(self, emb_before, emb_after):
        a, b = torch.tensor(emb_before, dtype=torch.float64), torch.tensor(emb_after, dtype=torch.float64)
        cos = float(F.cosine_similarity(a, b, dim=0))
        return {"cosine": cos, "stable": cos >= 0.85, "drift_reported": cos < 0.85,
                "stages_logged": len(self.responses), "persona_name": self.persona_name}

# ---------------------------------------------------------------- [100]
class SalvagedBitLinear(nn.Module):
    """[100] BitLinear STE salvaged exact: gamma=mean|w| scale=1/gamma,
    w_q=(w*scale+ (round(clamp(w*scale,-1,1))-w*scale).detach())/scale;
    INT8 absmax activation; EGGROLL LoRA A~0.01randn B=0 (identity).
    Flag-gated: disabled = plain linear."""
    def __init__(self, in_f, out_f, rank=16, enabled=False):
        super().__init__(); self.enabled = enabled
        self.weight = nn.Parameter(torch.empty(out_f, in_f)); nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.lora_A = nn.Parameter(torch.randn(in_f, rank)*0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_f))
    def quantized_weight(self):
        w = self.weight + (self.lora_A @ self.lora_B).T
        scale = 1.0 / w.abs().mean().clamp_min(1e-5)
        e = (w*scale).round().clamp(-1, 1) - w*scale
        return (w*scale + e.detach())/scale
    def forward(self, x):
        if not self.enabled: return F.linear(x, self.weight)
        xs = 127.0 / x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-5)
        xq = x + ((x*xs).round().clamp(-128, 127)/xs - x).detach()  # STE declared
        return F.linear(xq, self.quantized_weight())

class DenseCouncilMoE100(nn.Module):
    """[100] revived dense: batched einsum, all 34 every token, no .item()
    dispatch, renormalized softmax pull. Disabled = identity residual."""
    def __init__(self, d, d_ff, enabled=False):
        super().__init__(); self.enabled = enabled
        self.gate = nn.Linear(d, N_COUNCIL)
        self.w1 = nn.Parameter(torch.randn(N_COUNCIL, d_ff, d)*0.02)
        self.w2 = nn.Parameter(torch.zeros(N_COUNCIL, d, d_ff))  # identity-at-init
    def forward(self, x):
        if not self.enabled: return x
        pull = F.softmax(self.gate(x).float(), dim=-1)            # [...,34] >0 all
        h = F.silu(torch.einsum("...d,efd->...ef", x.float(), self.w1))
        e = torch.einsum("...ef,edf->...ed", h, self.w2)
        return x + einsum_council_mix(pull, e).to(x.dtype)

# ---------------------------------------------------------------- [109] missing gate
def fidelity_claim_gate(summary, claim):
    """[109] No fidelity/clone claim without >=3 conditions, n>=100,
    CIs, baseline, records_hash (existing BenchmarkHarness summary)."""
    errs = []
    conds = summary.get("conditions", {})
    if len(conds) < 3: errs.append("need >=3 conditions")
    if not summary.get("baseline"): errs.append("no baseline")
    if not summary.get("records_hash"): errs.append("no records_hash (not reproducible)")
    for name, c in conds.items():
        if c.get("n", 0) < 100: errs.append(f"{name}: n<100")
        if "accuracy_ci95" not in c: errs.append(f"{name}: no CI")
    if errs: raise ValueError(f"fidelity claim {claim!r} rejected: {errs}")
    return {"claim": claim, "admissible": True, "conditions": sorted(conds)}

# ---------------------------------------------------------------- [120]
def wave_partition_check(waves):
    """[120] Eq.8 wave sets must partition all 34 exactly once (dense)."""
    flat = [i for w in waves for i in w]
    return {"pass": sorted(flat) == list(range(N_COUNCIL)), "covered": len(set(flat))}

def ccrl_value(reward, c_vir, e_ice, w_r=1.0, w_c=0.5, w_e=2.0):
    """[120] Eq.22 V=E[wR*R + wC*C_VIR - wE*E_ICE] (typical weights);
    [123] Eq.4 same form. Differentiable in inputs."""
    return w_r*reward + w_c*c_vir - w_e*e_ice

def consensus_value(weights, expert_evals):
    """[120] Eq.23 C_VIR=sum_i w_i E_i over ethics experts (dense weights)."""
    w = F.softmax(weights.float(), dim=-1)
    return (w * expert_evals.float()).sum(-1)

def isolation_alpha(layer, n_layers):
    """[120] Eq.21 alpha_l=cos(pi*l/(2L)); Eq.20 mask blend below."""
    return math.cos(math.pi*layer/(2*n_layers))

def isolation_mask_blend(m_iso, layer, n_layers):
    a = isolation_alpha(layer, n_layers)
    return a*m_iso + (1-a)*torch.ones_like(m_iso)

def eggroll_param_reduction(d, rank):
    """[120] Eq.5: 1 - 2*rank*d/d^2 = 1-2*rank/d (exact arithmetic)."""
    return {"full": d*d, "lowrank": 2*rank*d, "reduction": 1-2*rank/d}

# ---------------------------------------------------------------- [122] missing
PRISM_RAYS = ["Language","Sentiment","Context","Intent","Meta","Creative","Ethics","Adaptive","Verify"]
class Prism9(nn.Module):
    """[122] Eq.5-6 v_k=BitLinear_k(x), v_final=(1/9)sum v_k. Zero-init
    output scale = identity residual x + scale*v_final."""
    def __init__(self, d, enabled=False):
        super().__init__(); self.enabled = enabled
        self.rays = nn.ModuleList([SalvagedBitLinear(d, d, rank=0, enabled=True) for _ in range(9)])
        # rank-0 LoRA params are empty; keep only weights meaningful
        self.scale = nn.Parameter(torch.zeros(()))
    def forward(self, x):
        if not self.enabled: return x
        v = torch.stack([r(x) for r in self.rays], dim=-2).mean(-2)
        return x + self.scale * v

def persona_pull_gate(v_final, w_gate, b_prior, tau=1.0, enabled=False, generator=None):
    """[122] Eq.7 z=W_gate v + b_prior; Eq.8 Gumbel-softmax dense all-34."""
    z = F.linear(v_final.float(), w_gate.float()) + b_prior.float()
    return gumbel_softmax_pull(z, tau=tau, enabled=enabled, generator=generator)

class SubLNFFN(nn.Module):
    """[122] Eq.13 FFN=SiLU(W2 SubLN(ReLU(W1 x))); W2 zero-init identity
    residual. SubLN = LayerNorm over hidden (declared)."""
    def __init__(self, d, d_ff, enabled=False):
        super().__init__(); self.enabled = enabled
        self.w1 = nn.Linear(d, d_ff); self.subln = nn.LayerNorm(d_ff)
        self.w2 = nn.Linear(d_ff, d); nn.init.zeros_(self.w2.weight); nn.init.zeros_(self.w2.bias)
    def forward(self, x):
        if not self.enabled: return x
        return x + F.silu(self.w2(self.subln(F.relu(self.w1(x)))))

class SwarmDelta(nn.Module):
    """[122] Eq.15 h+sigma*(hA)B^T; B zero-init = identity. sigma buffer."""
    def __init__(self, d, rank=8, sigma=1.0, enabled=False):
        super().__init__(); self.enabled = enabled; self.sigma = sigma
        self.A = nn.Parameter(torch.randn(d, rank)*0.01)
        self.B = nn.Parameter(torch.zeros(d, rank))
    def forward(self, h):
        if not self.enabled: return h
        return h + self.sigma * ((h @ self.A) @ self.B.T)

def langevin_step(x, energy_fn, eps, generator=None, noise=True):
    """[122] Eq.16 x' = x - (eps/2)grad E(x) + sqrt(eps) xi. Fixed steps,
    no >0.92 bypass (rejected skipping)."""
    x = x.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(energy_fn(x).sum(), x)
    out = x.detach() - (eps/2)*g
    if noise:
        out = out + math.sqrt(eps)*torch.randn(x.shape, generator=generator, device=x.device)
    return out

def ccrl_phi(p_vir, p_warden, p_shepherd):
    """[122] Eq.18 Phi=P_VIR*P_WARDEN*P_SHEPHERD; veto Phi<0.85."""
    phi = p_vir * p_warden * p_shepherd
    return {"phi": phi, "veto": bool((phi < 0.85).any()) if torch.is_tensor(phi) else phi < 0.85}

def e_ice_penalty(h_harm, lam, t_thermal):
    """[122] Eq.19 / [123] Eq.5 E_penalty=lambda*exp(H_harm/T_thermal)."""
    if t_thermal <= 0: raise ValueError("T_thermal>0")
    return lam * torch.exp(h_harm / t_thermal) if torch.is_tensor(h_harm) else lam*math.exp(h_harm/t_thermal)

class PIDGovernor:
    """[122] Eq.20 gains Kp=.15 Ki=.05 Kd=.02; sigma update from latency
    error e=L_target-L_t, integral/derivative discrete (dt declared)."""
    def __init__(self, l_target, sigma0=1.0, kp=0.15, ki=0.05, kd=0.02):
        self.l_target, self.sigma, self.kp, self.ki, self.kd = l_target, sigma0, kp, ki, kd
        self.integral, self.prev_e = 0.0, None
    def step(self, latency, dt=1.0):
        e = self.l_target - latency
        self.integral += e*dt
        deriv = 0.0 if self.prev_e is None else (e-self.prev_e)/dt
        self.prev_e = e
        self.sigma = self.sigma + self.kp*e + self.ki*self.integral + self.kd*deriv
        return self.sigma

def muon_k2_orthogonalize(g, steps=5, eps=1e-7):
    """[122] Eq.21-23 Newton-Schulz a=3.4445 b=-4.7750 c=2.0315, k=5.
    X0=G/(||G||_F+eps) as printed (eps added, declared)."""
    if g.dim() != 2: raise ValueError("Muon-K2 is for 2D matrices")
    x = g.float() / (g.float().norm() + eps)
    transposed = x.shape[0] > x.shape[1]
    if transposed: x = x.T
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        gram = x @ x.T
        x = a*x + (b*gram + c*(gram @ gram)) @ x
    return x.T if transposed else x

def muon_k2_update(w, g, eta, lam):
    """[122] Eq.24 W' = W - eta*X_5 - lambda*W."""
    return w - eta*muon_k2_orthogonalize(g) - lam*w

# ---------------------------------------------------------------- [123]
class WaveModulation(nn.Module):
    """[123] h*(1+a*sin(w t+p)); a zero-init = identity. a,w,p per-dim."""
    def __init__(self, d, enabled=False):
        super().__init__(); self.enabled = enabled
        self.a = nn.Parameter(torch.zeros(d)); self.w = nn.Parameter(torch.ones(d))
        self.p = nn.Parameter(torch.zeros(d))
    def forward(self, h, t=0.0):
        if not self.enabled: return h
        return h * (1 + self.a * torch.sin(self.w*t + self.p))

class ExpertFFN123(nn.Module):
    """[123] Eq.3 FFN=SiLU(W2 ReLU(W1 x)) (no SubLN variant), residual
    LayerNorm(x+Council(x)+Swarm(x)) composition; W2 zero = identity."""
    def __init__(self, d, d_ff, enabled=False):
        super().__init__(); self.enabled = enabled
        self.w1 = nn.Linear(d, d_ff); self.w2 = nn.Linear(d_ff, d)
        nn.init.zeros_(self.w2.weight); nn.init.zeros_(self.w2.bias)
        self.norm = nn.LayerNorm(d)
    def ffn(self, x): return F.silu(self.w2(F.relu(self.w1(x))))
    def forward(self, x, council_out=None, swarm_out=None):
        if not self.enabled: return x
        c = self.ffn(x) if council_out is None else council_out
        s = torch.zeros_like(x) if swarm_out is None else swarm_out
        return self.norm(x + c + s)

def citation_audit(claims):
    """[123] Wrapper numbers never as base-model scores: each claim needs
    scope in {base,wrapper,config_snapshot} + harness label if wrapper."""
    errs = []
    for c in claims:
        if c.get("scope") not in ("base", "wrapper", "config_snapshot"):
            errs.append(f"{c.get('name')}: unlabelled scope")
        elif c["scope"] == "wrapper" and not c.get("harness"):
            errs.append(f"{c.get('name')}: wrapper number without harness")
        elif c["scope"] == "base" and c.get("wrapper_lift"):
            errs.append(f"{c.get('name')}: wrapper lift presented as base")
    return {"pass": not errs, "errors": errs}
