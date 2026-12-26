"""Coverage lane 2: direct implementations for map IDs
43,44,56,73,78,85,92,93,97,99,101,103 (ALL-PAPERS-INTEGRATION-MAP.md).

Binding constraints honoured throughout: dense-pull over all 34 experts
(no top-k, no token skipping), strict ternary shipped weights where a
weight ships, flag-gated / zero-gate identity-at-init for model-facing
pieces. New module only; oni.py / runner wiring is NOT done here and is
reported as remaining work. Nothing here trains or publishes.
"""
import math, time, itertools
from dataclasses import dataclass, field
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_EXPERTS = 34

def _ternarize(w, scale=None):
    s = (w.abs().mean() if scale is None else torch.as_tensor(float(scale)))
    q = torch.clamp(torch.round(w / s.clamp_min(1e-12)), -1, 1)
    return q, s

# ---------------------------------------------------------------- 43
class CircularPredictiveCodingAdapter(nn.Module):
    """43: fixed-sweep equilibrium adapter; ternary core frozen;
    centered nudging (equilibrium-propagation) gradient estimate.
    h = tanh(A h + U x), A symmetric ternary (frozen buffer), output
    x + tanh(gate) * V h  => identity at init (gate=0)."""
    def __init__(self, d_model, sweeps=30, enabled=True):
        super().__init__()
        self.enabled, self.sweeps = enabled, sweeps
        raw = torch.randn(d_model, d_model) / math.sqrt(d_model)
        q, s = _ternarize((raw + raw.T) / 2)
        A = q * s
        # scale to spectral radius < 0.9 for a contractive equilibrium
        rho = torch.linalg.matrix_norm(A, 2).clamp_min(1e-6)
        self.register_buffer("A_ternary", q)          # frozen, in {-1,0,1}
        self.register_buffer("A_scale", (s * 0.9 / rho).reshape(()))
        self.U = nn.Linear(d_model, d_model, bias=False)
        self.V = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.U.weight, std=0.5 / math.sqrt(d_model))
        nn.init.normal_(self.V.weight, std=0.5 / math.sqrt(d_model))
        self.gate = nn.Parameter(torch.zeros(1))
    @property
    def A(self):
        return self.A_ternary * self.A_scale
    def equilibrium(self, x, nudge=None, beta=0.0):
        """Fixed sweeps. nudge: target y; force -beta*V^T(Vh-y)."""
        h = torch.zeros_like(x)
        for _ in range(self.sweeps):
            drive = h @ self.A.T + self.U(x)
            if nudge is not None and beta != 0.0:
                drive = drive - beta * ((self.V(h) - nudge) @ self.V.weight)
            h = torch.tanh(drive)
        return h
    def forward(self, x):
        if not self.enabled:
            return x
        return x + torch.tanh(self.gate) * self.V(self.equilibrium(x))
    def ep_gradient_U(self, x, target, beta=0.01):
        """Centered nudging: grad_U ~= -((h(+b)-h(-b))/(2b))^T x / N.
        Exact for symmetric A in the linear limit; adapter-only, the
        ternary core receives no gradient (frozen buffer)."""
        with torch.no_grad():
            hp = self.equilibrium(x, target, +beta)
            hm = self.equilibrium(x, target, -beta)
            dh = (hp - hm) / (2 * beta)               # (...,D)
            xf, dhf = x.reshape(-1, x.shape[-1]), dh.reshape(-1, x.shape[-1])
            return -(dhf.T @ xf) / xf.shape[0] * torch.tanh(self.gate).detach()

# ---------------------------------------------------------------- 44
class ActGRAAccumulator:
    """44 PocketRL/ActGRA: activation-QR gradient basis (rank<=128) +
    ternary residual accumulator. Shipped weight is int8 ternary only;
    the float residual is training-side state, never a shipped weight."""
    def __init__(self, weight, rank=128, threshold=0.5, lr=1.0):
        if rank > 128:
            raise ValueError("ActGRA rank cap is 128")
        self.rank, self.threshold, self.lr = rank, threshold, lr
        q, s = _ternarize(weight.detach().float())
        self.ternary = q.to(torch.int8)               # shipped form
        self.scale = float(s)
        self.residual = torch.zeros_like(weight, dtype=torch.float32)
    def shipped_weight(self):
        return self.ternary.float() * self.scale
    @staticmethod
    def qr_basis(activations, rank):
        """Orthonormal basis of the activation row space (input side)."""
        # activations (N, d_in); QR of X^T -> Q (d_in, r)
        Q, _ = torch.linalg.qr(activations.T.float(), mode="reduced")
        return Q[:, :rank]
    def projected_gradient(self, activations, grad_output):
        """grad_W = G^T X projected onto activation basis: G^T X Q Q^T."""
        Q = self.qr_basis(activations, self.rank)
        full = grad_output.T.float() @ activations.float()
        return (full @ Q) @ Q.T, full
    def step(self, activations, grad_output):
        proj, _ = self.projected_gradient(activations, grad_output)
        self.residual -= self.lr * proj
        # flip ternary cells whose accumulated residual crosses threshold
        step = torch.zeros_like(self.ternary)
        up = (self.residual > self.threshold) & (self.ternary < 1)
        dn = (self.residual < -self.threshold) & (self.ternary > -1)
        step[up], step[dn] = 1, -1
        self.ternary = (self.ternary + step).to(torch.int8)
        self.residual = self.residual - step.float() * self.threshold
        return int(step.abs().sum())

# ---------------------------------------------------------------- 56
# Propositional kernel: formulas are tuples ('atom',n) ('imp',a,b)
# ('and',a,b) ('or',a,b) ('false',). Proof terms are tuples headed by
# var/lam/app/pair/fst/snd/inl/inr/case/absurd. Certification happens
# ONLY when the kernel type-checks the term; the proposer is untrusted.
class KernelReject(Exception):
    pass

def _check(term, ctx, goal):
    """Bidirectional kernel check; raises KernelReject on any mismatch."""
    if not isinstance(term, tuple) or not term:
        raise KernelReject("malformed term")
    head = term[0]
    if head == "lam":
        _, name, body = term
        if goal[0] != "imp":
            raise KernelReject("lam against non-implication")
        _check(body, {**ctx, name: goal[1]}, goal[2]); return
    if head == "pair":
        if goal[0] != "and":
            raise KernelReject("pair against non-conjunction")
        _check(term[1], ctx, goal[1]); _check(term[2], ctx, goal[2]); return
    if head == "inl":
        if goal[0] != "or":
            raise KernelReject("inl against non-disjunction")
        _check(term[1], ctx, goal[1]); return
    if head == "inr":
        if goal[0] != "or":
            raise KernelReject("inr against non-disjunction")
        _check(term[1], ctx, goal[2]); return
    if head == "absurd":
        _check(term[1], ctx, ("false",)); return
    inferred = _infer(term, ctx)
    if inferred != goal:
        raise KernelReject(f"type mismatch: {inferred} != {goal}")

def _infer(term, ctx):
    head = term[0]
    if head == "var":
        if term[1] not in ctx:
            raise KernelReject(f"unbound var {term[1]}")
        return ctx[term[1]]
    if head == "app":
        f = _infer(term[1], ctx)
        if f[0] != "imp":
            raise KernelReject("applying non-function")
        _check(term[2], ctx, f[1]); return f[2]
    if head == "fst":
        p = _infer(term[1], ctx)
        if p[0] != "and":
            raise KernelReject("fst of non-pair")
        return p[1]
    if head == "snd":
        p = _infer(term[1], ctx)
        if p[0] != "and":
            raise KernelReject("snd of non-pair")
        return p[2]
    if head == "case":
        s = _infer(term[1], ctx)
        if s[0] != "or":
            raise KernelReject("case on non-disjunction")
        # branches are lams; result type from left branch body inference
        lt = _infer_branch(term[2], ctx, s[1]); rt = _infer_branch(term[3], ctx, s[2])
        if lt != rt:
            raise KernelReject("case branches disagree")
        return lt
    raise KernelReject(f"cannot infer {head}")

def _infer_branch(branch, ctx, arg_type):
    if branch[0] != "lam":
        raise KernelReject("case branch must be lam")
    return _infer(branch[2], {**ctx, branch[1]: arg_type})

class AxProverLoop:
    """56: prover proposes, critic (kernel) disposes. No certificate is
    issued on proposer say-so; `certify` returns True only via kernel.
    A Lean backend can be injected as `kernel(claim, term)->bool`; the
    default is the in-module propositional kernel above. If a Lean
    backend is requested but unavailable it must raise, never certify."""
    def __init__(self, kernel=None, max_rounds=8):
        self.kernel, self.max_rounds = kernel, max_rounds
        self.log = []
    def certify(self, claim, term):
        try:
            if self.kernel is not None:
                ok = bool(self.kernel(claim, term))
                if not ok:
                    raise KernelReject("external kernel rejected")
            else:
                _check(term, {}, claim)
        except KernelReject as e:
            self.log.append(("reject", str(e))); return False
        self.log.append(("certified", claim)); return True
    def prove(self, claim, proposer):
        """proposer(claim, feedback)->term; loop with critic feedback."""
        feedback = None
        for _ in range(self.max_rounds):
            term = proposer(claim, feedback)
            if term is None:
                return None
            if self.certify(claim, term):
                return term
            feedback = self.log[-1][1]
        return None
    @staticmethod
    def search_proposer(claim, feedback=None, depth=4):
        """Bounded proof search (implication/conjunction/disjunction
        introduction + hypothesis use) -- a real, if small, prover."""
        counter = itertools.count()
        def go(goal, ctx, d):
            for name, ty in ctx.items():
                if ty == goal:
                    return ("var", name)
            if d == 0:
                return None
            if goal[0] == "imp":
                name = f"x{next(counter)}"
                body = go(goal[2], {**ctx, name: goal[1]}, d - 1)
                return ("lam", name, body) if body else None
            if goal[0] == "and":
                a, b = go(goal[1], ctx, d - 1), go(goal[2], ctx, d - 1)
                return ("pair", a, b) if a and b else None
            if goal[0] == "or":
                a = go(goal[1], ctx, d - 1)
                if a: return ("inl", a)
                b = go(goal[2], ctx, d - 1)
                return ("inr", b) if b else None
            # elimination: apply a hypothesis implication (direct or
            # projected out of a pair) / project a pair
            cands = []
            for name, ty in ctx.items():
                cands.append((("var", name), ty))
                if ty[0] == "and":
                    cands.append((("fst", ("var", name)), ty[1]))
                    cands.append((("snd", ("var", name)), ty[2]))
            for term_c, ty in cands:
                if ty == goal:
                    return term_c
                if ty[0] == "imp" and ty[2] == goal:
                    arg = go(ty[1], ctx, d - 1)
                    if arg: return ("app", term_c, arg)
            return None
        return go(claim, {}, depth)

# ---------------------------------------------------------------- 73
def measure_cpu_adam_baseline(params, steps=20, lr=1e-3):
    """73 step 1 (map): measure the CPU-Adam baseline before adopting
    interleaved subgroups/pinned buffers."""
    ps = [p.detach().clone().requires_grad_(True) for p in params]
    opt = torch.optim.Adam(ps, lr=lr)
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        loss = sum((p ** 2).sum() for p in ps); loss.backward(); opt.step()
    dt = (time.perf_counter() - t0) / steps
    state_bytes = sum(p.numel() * 4 * 2 for p in ps)  # exp_avg + exp_avg_sq fp32
    return {"step_seconds": dt, "state_bytes": state_bytes, "steps": steps}

def dos_worth_it(baseline, step_budget_s, memory_budget_bytes):
    return (baseline["step_seconds"] > step_budget_s
            or baseline["state_bytes"] > memory_budget_bytes)

class DeepOptimizerStatesAdam:
    """73: Adam with interleaved subgroups (stride partition of each
    flat param) and pinned buffers when CUDA is present. Math is plain
    FP32 Adam per element, so parity vs torch Adam is exact up to
    floating-point association. Adopt only if baseline says bottleneck
    (see dos_worth_it); otherwise this is machinery, not a claim."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 subgroups=4, weight_decay=0.0):
        self.params = list(params); self.lr, self.betas = lr, betas
        self.eps, self.subgroups, self.wd = eps, subgroups, weight_decay
        self.t = 0
        self.state = []
        for p in self.params:
            def buf():
                b = torch.zeros(p.numel(), dtype=torch.float32)
                return b.pin_memory() if torch.cuda.is_available() else b
            self.state.append({"m": buf(), "v": buf()})
    def state_bytes(self):
        return sum(s["m"].numel() * 4 * 2 for s in self.state)
    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        bc1, bc2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for p, s in zip(self.params, self.state):
            g = p.grad.detach().float().reshape(-1)
            if self.wd:
                g = g + self.wd * p.detach().float().reshape(-1)
            flat = p.detach().reshape(-1)
            for grp in range(self.subgroups):        # interleaved subgroup
                idx = slice(grp, None, self.subgroups)
                s["m"][idx] = b1 * s["m"][idx] + (1 - b1) * g[idx]
                s["v"][idx] = b2 * s["v"][idx] + (1 - b2) * g[idx] ** 2
                mhat = s["m"][idx] / bc1; vhat = s["v"][idx] / bc2
                flat[idx] -= (self.lr * mhat / (vhat.sqrt() + self.eps)).to(p.dtype)

# ---------------------------------------------------------------- 78
def cart_weights(mask, tau=4.0):
    """78 Dream/CART: context-adaptive weights -- unmasked positions
    near masked ones carry more weight. mask (B,N) bool (True=masked).
    w_i ∝ sum_{j masked} exp(-|i-j|/tau), normalised to mean 1."""
    B, N = mask.shape
    pos = torch.arange(N, device=mask.device, dtype=torch.float32)
    dist = (pos[:, None] - pos[None, :]).abs()       # (N,N)
    kernel = torch.exp(-dist / tau)
    w = mask.float() @ kernel.T                      # (B,N)
    return w / w.mean(dim=-1, keepdim=True).clamp_min(1e-9)

class DreamMaskedDiffusionAux(nn.Module):
    """78: masked-diffusion aux loss through the SHARED lm_head weight
    (passed in, never copied), CART-weighted, ramped from 0. Aux only;
    no parallel-generation claim. Ramp 0 => exactly zero loss."""
    def __init__(self, lm_head_weight, mask_rate=0.15, tau=4.0,
                 max_weight=0.1, warmup_steps=1000, enabled=True):
        super().__init__()
        self.lm_head_weight = lm_head_weight         # shared reference
        self.mask_rate, self.tau = mask_rate, tau
        self.max_weight, self.warmup = max_weight, warmup_steps
        self.enabled = enabled
    def ramp(self, step):
        return self.max_weight * min(1.0, step / max(1, self.warmup))
    def forward(self, hidden, targets, step, generator=None):
        """hidden (B,N,D) already computed with masked inputs upstream;
        targets (B,N) token ids. Returns scalar aux loss."""
        if not self.enabled or self.ramp(step) == 0.0:
            return hidden.new_zeros(())
        B, N = targets.shape
        mask = torch.rand(B, N, generator=generator,
                          device=hidden.device) < self.mask_rate
        if not mask.any():
            mask[0, 0] = True
        logits = hidden @ self.lm_head_weight.T      # shared head
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                             targets.reshape(-1), reduction="none").reshape(B, N)
        w = cart_weights(mask, self.tau) * mask.float()
        return self.ramp(step) * (w * ce).sum() / w.sum().clamp_min(1e-9)

# ---------------------------------------------------------------- 85
class EvoMoESpawn(nn.Module):
    """85 EvoMoE, param-neutral: parent LoRA delta of rank 34*r is
    repartitioned into 34 child rank-r deltas (identical param count),
    beta-mixed with rolled-sibling mutations; Prism-conditioned dense
    pull over all 34 (zero-init prism head => uniform pull => output
    exactly parent delta at init). Parent keep/kill by measured loss."""
    def __init__(self, d_in, d_out, child_rank=2, n_experts=NUM_EXPERTS,
                 enabled=True):
        super().__init__()
        self.n, self.r, self.enabled = n_experts, child_rank, enabled
        R = n_experts * child_rank
        self.parent_A = nn.Parameter(torch.randn(R, d_in) * 0.02)
        self.parent_B = nn.Parameter(torch.randn(d_out, R) * 0.02)
        self.beta = nn.Parameter(torch.zeros(n_experts))  # tanh(beta)=0 => pure parent
        self.prism = nn.Linear(d_in, n_experts, bias=False)
        nn.init.zeros_(self.prism.weight)                 # uniform pull
        self._snapshot = None
    def param_count(self):
        return self.parent_A.numel() + self.parent_B.numel()
    def children(self):
        A = self.parent_A.reshape(self.n, self.r, -1)
        B = self.parent_B.reshape(-1, self.n, self.r).permute(1, 0, 2)
        beta = torch.tanh(self.beta).reshape(self.n, 1, 1)  # 0 at init
        A_mut = torch.roll(A, shifts=1, dims=0)           # sibling mutation
        return A + beta * (A_mut - A), B                  # beta-mixing
    def pull(self, x):
        return torch.softmax(self.prism(x), dim=-1)       # dense, all 34
    def forward(self, x):
        if not self.enabled:
            return x
        A, B = self.children()                            # (n,r,din),(n,dout,r)
        child_out = torch.einsum("...i,nri,nor->...no", x, A, B)
        pull = self.pull(x)                               # (...,n)
        delta = self.n * (pull.unsqueeze(-1) * child_out).sum(-2)
        return x + delta if x.shape[-1] == delta.shape[-1] else delta
    def parent_delta(self, x):
        return (x @ self.parent_A.T) @ self.parent_B.T
    def keep_or_kill(self, loss_fn):
        """Snapshot, let caller mutate/train, then decide by loss_fn().
        Returns True if kept. Kill restores the exact parent state."""
        before = loss_fn()
        snap = {k: v.detach().clone() for k, v in self.state_dict().items()}
        return before, snap
    def decide(self, before, snap, loss_fn):
        if loss_fn() <= before:
            return True                                   # keep spawn
        self.load_state_dict(snap); return False          # kill, revert

# ---------------------------------------------------------------- 92
class GumbelPullGate(nn.Module):
    """92 Gumbel-Softmax on PersonaPullGate logits: training-only
    annealed noise, dense softmax over all 34. Any top-k mode fails
    loud (binding). Eval / disabled => plain softmax, deterministic."""
    def __init__(self, tau_start=1.0, tau_end=0.1, anneal_steps=10000,
                 enabled=True, mode="dense", gumbel_topk=False):
        super().__init__()
        if mode != "dense" or gumbel_topk:
            raise ValueError("gumbel_topk / sparse routing is banned: "
                             "dense-pull over all 34 only")
        self.tau_start, self.tau_end = tau_start, tau_end
        self.anneal_steps, self.enabled = anneal_steps, enabled
    def tau(self, step):
        f = min(1.0, step / max(1, self.anneal_steps))
        return self.tau_start * (self.tau_end / self.tau_start) ** f
    def forward(self, logits, step=0, generator=None):
        if not self.enabled or not self.training:
            return torch.softmax(logits, dim=-1)
        u = torch.rand(logits.shape, generator=generator,
                       device=logits.device).clamp_(1e-9, 1 - 1e-9)
        g = -torch.log(-torch.log(u))
        return torch.softmax((logits + g) / self.tau(step), dim=-1)

# ---------------------------------------------------------------- 93
class SharedStore:
    """93: shared-store handles -- shards exchange state by handle,
    never by copying whole contexts into every sub-task."""
    def __init__(self):
        self._data, self._ver = {}, {}
    def put(self, handle, value):
        self._data[handle] = value
        self._ver[handle] = self._ver.get(handle, 0) + 1
        return handle
    def get(self, handle):
        return self._data[handle]
    def version(self, handle):
        return self._ver.get(handle, 0)

class CouncilHarness:
    """93 LM-harness-as-compositional-generalizer: a long task is
    sharded into locally-in-distribution (LID) sub-tasks of bounded
    length; the solver only ever sees one shard + store handles, so
    length generalisation comes from composition, not context size."""
    def __init__(self, shard_size, store=None):
        self.shard_size = shard_size
        self.store = store or SharedStore()
    def run(self, sequence, solver, compose):
        """solver(shard, store, shard_index)->partial; compose(partials,
        store)->result. Every shard length <= shard_size (LID)."""
        shards = [sequence[i:i + self.shard_size]
                  for i in range(0, len(sequence), self.shard_size)]
        partials = []
        for i, shard in enumerate(shards):
            assert len(shard) <= self.shard_size
            partials.append(solver(shard, self.store, i))
        return compose(partials, self.store)

class SurrogateEggrollPolicy:
    """93: surrogate-task EGGROLL training of the C0 routing policy.
    Antithetic rank-1 perturbations; fitness measured on cheap
    surrogate tasks, policy is a (n_experts, d) pull-logit matrix."""
    def __init__(self, d, n_experts=NUM_EXPERTS, sigma=0.1, lr=0.1):
        self.theta = torch.zeros(n_experts, d)
        self.sigma, self.lr = sigma, lr
    def pull(self, x):
        return torch.softmax(x @ self.theta.T, dim=-1)    # dense 34
    def step(self, fitness_fn, pop=16, generator=None):
        """fitness_fn(theta)->scalar (higher better). Antithetic ES."""
        grad = torch.zeros_like(self.theta); fits = []
        for _ in range(pop // 2):
            u = torch.randn(self.theta.shape[0], 1, generator=generator)
            v = torch.randn(1, self.theta.shape[1], generator=generator)
            eps = u @ v                                    # rank-1
            eps = eps / eps.norm().clamp_min(1e-9)         # unit Frobenius
            fp = fitness_fn(self.theta + self.sigma * eps)
            fm = fitness_fn(self.theta - self.sigma * eps)
            fits += [fp, fm]
            grad += (fp - fm) * eps
        self.theta += self.lr / (pop * self.sigma) * grad
        return sum(fits) / len(fits)

# ---------------------------------------------------------------- 97
@dataclass
class SWAHybridConfig:
    """97 Mistral GQA/SWA declaration: per-layer 'swa'|'global'."""
    n_q_heads: int = 32
    n_kv_heads: int = 8
    head_dim: int = 128
    window: int = 4096
    layer_types: list = field(default_factory=lambda: ["swa", "swa", "swa", "global"])
    def kv_bytes_per_token(self, dtype_bytes=2):
        return 2 * self.n_kv_heads * self.head_dim * dtype_bytes  # K and V
    def mha_kv_bytes_per_token(self, dtype_bytes=2):
        return 2 * self.n_q_heads * self.head_dim * dtype_bytes

class RollingKVCache:
    """97: rolling-buffer KV for SWA layers (capacity = window, ring
    overwrite, constant size as seq grows); global layers retain all.
    Chunked prefill appends in chunks; contents equal single-shot."""
    def __init__(self, cfg: SWAHybridConfig, layer_idx=0):
        self.cfg = cfg
        self.kind = cfg.layer_types[layer_idx % len(cfg.layer_types)]
        self.capacity = cfg.window if self.kind == "swa" else None
        self.k = self.v = None; self.positions = None; self.total = 0
    def append(self, k, v, chunk=None):
        """k,v: (B, n_kv, N, D). Returns cached (k, v, positions)."""
        n = k.shape[2]
        if chunk and n > chunk:                           # chunked prefill
            for s in range(0, n, chunk):
                self.append(k[:, :, s:s + chunk], v[:, :, s:s + chunk])
            return self.k, self.v, self.positions
        pos = torch.arange(self.total, self.total + n, device=k.device)
        self.total += n
        if self.k is None:
            self.k, self.v, self.positions = k, v, pos
        else:
            self.k = torch.cat([self.k, k], dim=2)
            self.v = torch.cat([self.v, v], dim=2)
            self.positions = torch.cat([self.positions, pos])
        if self.capacity is not None and self.k.shape[2] > self.capacity:
            self.k = self.k[:, :, -self.capacity:]
            self.v = self.v[:, :, -self.capacity:]
            self.positions = self.positions[-self.capacity:]
        return self.k, self.v, self.positions
    def cached_len(self):
        return 0 if self.k is None else self.k.shape[2]
    def cache_bytes(self, dtype_bytes=2):
        return self.cached_len() * self.cfg.kv_bytes_per_token(dtype_bytes)

def gqa_attention(q, k, v):
    """GQA: q (B,Hq,N,D), k/v (B,Hkv,M,D); kv heads repeated, dense."""
    rep = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(rep, dim=1); v = v.repeat_interleave(rep, dim=1)
    return F.scaled_dot_product_attention(q, k, v)

# ---------------------------------------------------------------- 99
class DepthDemand(nn.Module):
    """99 Mixture-of-Depths WITHOUT skipping: router score becomes a
    depth-demand signal modulating pull within bounds; zero-init head
    => demand 0.5 => modulation exactly 1 (identity). Every token is
    processed in train and inference identically (no mask, no drop)."""
    def __init__(self, d_model, bound=0.25, enabled=True):
        super().__init__()
        self.head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.bound, self.enabled = bound, enabled
        # per-expert depth profile in [-1,1]: demand shifts pull toward
        # deep experts on hard tokens, shallow experts on easy ones.
        # (A per-token scalar would cancel under renormalisation.)
        self.register_buffer("depth_profile",
                             torch.linspace(-1, 1, NUM_EXPERTS))
    def demand(self, x):
        return torch.sigmoid(self.head(x).squeeze(-1))    # (...,)
    def modulate(self, x, pull):
        """pull (...,34) dense; returns renormalised modulated pull,
        same shape, every position present."""
        if not self.enabled:
            return pull
        d = (2 * self.demand(x) - 1).unsqueeze(-1)              # (...,1)
        factor = 1.0 + self.bound * d * self.depth_profile      # in [1-b,1+b]
        out = pull * factor
        return out / out.sum(-1, keepdim=True).clamp_min(1e-12)
    def demand_bce(self, x, token_ce, threshold=None):
        """Demand should predict difficult tokens (CE above median)."""
        thr = token_ce.median() if threshold is None else threshold
        label = (token_ce > thr).float()
        return F.binary_cross_entropy(self.demand(x).clamp(1e-6, 1 - 1e-6), label)

# ---------------------------------------------------------------- 101
def pair_rank_schedule(n_experts=NUM_EXPERTS, mean_rank=4):
    """101 MoDSE diverse sizes, pair-neutral: r_i + r_{i+17} = 2*mean,
    so sum of ranks (hence LoRA params) is identical to uniform."""
    half = n_experts // 2
    ranks = []
    for i in range(half):
        delta = (i % (mean_rank)) - mean_rank // 2 + (1 if i % 2 else 0)
        delta = max(-(mean_rank - 1), min(mean_rank - 1, delta))
        ranks.append(mean_rank + delta)
    ranks += [2 * mean_rank - r for r in ranks]
    return ranks

def noisy_gating(logits, x, w_noise, anneal=1.0, training=True, generator=None):
    """101/103 noisy gating form: H = logits + eps*Softplus(x W_noise)
    * anneal; anneal->0 or eval => identity. W_noise zero-init in the
    modules below => identity at init even in training."""
    if not training or anneal == 0.0:
        return logits
    # Softplus(z)-ln2: exactly 0 at zero-init W_noise (Softplus(0)=ln2
    # would break step-0 identity); sign is immaterial, eps symmetric.
    noise_scale = F.softplus(x @ w_noise) - math.log(2.0)
    eps = torch.randn(logits.shape, generator=generator, device=logits.device)
    return logits + anneal * eps * noise_scale

def balance_loss_once(pull, coeff=0.01):
    """101: balance counted ONCE -- a single term, single coefficient.
    Dense-pull form: coeff * N * sum(Pbar^2)."""
    pbar = pull.float().reshape(-1, pull.shape[-1]).mean(0)
    return coeff * pull.shape[-1] * (pbar * pbar).sum()

def difficult_token_rank_probe(token_ce, pull, ranks, quantile=0.75):
    """101 probe: do difficult (high-CE) tokens pull larger-rank
    experts more? Returns mean pulled rank, hard vs easy, and gap."""
    ranks_t = torch.as_tensor(ranks, dtype=pull.dtype, device=pull.device)
    pulled_rank = pull @ ranks_t
    thr = torch.quantile(token_ce.float(), quantile)
    hard = token_ce >= thr
    return {"hard_mean_rank": float(pulled_rank[hard].mean()),
            "easy_mean_rank": float(pulled_rank[~hard].mean()),
            "gap": float(pulled_rank[hard].mean() - pulled_rank[~hard].mean())}

# ---------------------------------------------------------------- 103
def cv2_importance_loss(pull, coeff=0.1):
    """103 Shazeer CV^2 importance loss, counted once:
    coeff * Var(importance)/mean(importance)^2, importance = sum over
    tokens of pull. Zero at perfectly uniform importance."""
    importance = pull.float().reshape(-1, pull.shape[-1]).sum(0)
    return coeff * importance.var(unbiased=False) / importance.mean().pow(2).clamp_min(1e-12)

class NoisyPullGate(nn.Module):
    """103: W_noise head (zero-init) on pull logits, annealed to 0;
    0.1*CV^2 importance loss counted once. Dense over all 34; eval
    parity exact; identity at init in both modes."""
    def __init__(self, d_model, n_experts=NUM_EXPERTS, anneal_steps=10000,
                 enabled=True):
        super().__init__()
        self.w_noise = nn.Linear(d_model, n_experts, bias=False)
        nn.init.zeros_(self.w_noise.weight)
        self.anneal_steps, self.enabled = anneal_steps, enabled
    def anneal(self, step):
        return max(0.0, 1.0 - step / max(1, self.anneal_steps))
    def forward(self, x, logits, step=0, generator=None):
        if not self.enabled:
            pull = torch.softmax(logits, dim=-1)
            return pull, pull.new_zeros(())
        noisy = noisy_gating(logits, x, self.w_noise.weight.T,
                             anneal=self.anneal(step),
                             training=self.training, generator=generator)
        pull = torch.softmax(noisy, dim=-1)
        return pull, cv2_importance_loss(pull)
