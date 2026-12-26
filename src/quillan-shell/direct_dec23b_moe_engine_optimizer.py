"""Wave 2 batch B direct modules (Dec 23 2026): papers 70, 73, 76,
103, 107, 110, 118, 160.

Direct in Quillan geometry, no hooks/registry/sidecars. Dense-pull
binding: all 34 council experts compute every token, pull > 0 for all;
engine papers (DALI/OD-MoE/ZeRO/ProTrain) change residency/scheduling/
partitioning only and must reproduce the dense output exactly -- their
activation evidence is bytes/loads/state changing under ablation while
output stays invariant (declared, honest engine semantics).
Ternary latent projections via TernaryLinear. param_arithmetic() dicts
asserted against numel in tests; optimizer/scheduler state bytes are
reported separately from model params (0 added model params there).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from direct_dec23_attention_recurrence import TernaryLinear

NUM_EXPERTS = 34

__all__ = [
    "DALIMoEOffload", "DeepOptimizerStates", "DFlashSpeculative",
    "SparselyGatedMoEDensePull", "ODMoECache", "PocketNNDFA",
    "ProTrainPlanner", "ZeROInfinityPartition",
]


def _dense_combine(expert_outs, pull):
    """expert_outs list of E [B,S,d], pull [B,S,E] -> [B,S,d]."""
    stacked = torch.stack(expert_outs, dim=2)             # [B,S,E,d]
    return (stacked * pull.unsqueeze(-1)).sum(dim=2)


# ------------------------------------------------------------------ 70 DALI
class DALIMoEOffload(nn.Module):
    """Paper 70: DALI -- MoE expert offloading with prefetch.

    Experts live in a slow tier (CPU/NVMe); a fast-tier cache holds
    `capacity` experts. A ternary predictor forecasts next-layer pull
    from h; experts are prefetched in predicted-pull order so transfer
    overlaps compute. Dense-pull: ALL experts still compute every
    token -- offloading changes residency/order, never the math:
    output == dense combine exactly (tested). Mechanism evidence:
    bytes transferred and cache misses change when the predictor is
    ablated (uniform forecast) or capacity changes.

    Params: predictor W_p d*E ternary. Example d=1024,E=34: 34,816.
    Expert weights themselves: existing, 0 added.
    """

    def __init__(self, d: int = 1024, num_experts: int = NUM_EXPERTS,
                 capacity: int = 8):
        super().__init__()
        self.d, self.E, self.capacity = d, num_experts, capacity
        self.w_p = TernaryLinear(d, num_experts)

    def param_arithmetic(self) -> dict:
        return {"w_p": self.d * self.E, "total": self.d * self.E}

    def forecast_pull(self, h):
        """h [B,S,d] -> forecast pull [E] (mean over tokens)."""
        return F.softmax(self.w_p(h).float(), dim=-1).mean(dim=(0, 1))

    def schedule(self, forecast, resident, expert_bytes):
        """Prefetch order = descending forecast; load missing experts
        until cache full, evicting lowest-forecast residents.
        Returns (load_order, bytes_to_transfer, new_resident set)."""
        order = torch.argsort(forecast, descending=True).tolist()
        resident = set(resident)
        loads, nbytes = [], 0
        for e in order:
            if e in resident:
                continue
            if len(resident) >= self.capacity:
                victim = min(resident, key=lambda r: float(forecast[r]))
                if float(forecast[e]) <= float(forecast[victim]):
                    continue          # not worth evicting; stream later
                resident.discard(victim)
            resident.add(e)
            loads.append(e)
            nbytes += expert_bytes[e]
        # experts not resident still compute (streamed on demand)
        streamed = [e for e in range(self.E) if e not in resident]
        nbytes += sum(expert_bytes[e] for e in streamed)
        already = [e for e in order if e in resident and e not in loads]
        return loads + already + streamed, nbytes, resident

    def forward(self, h, experts, pull, resident=(), expert_bytes=None,
                use_predictor: bool = True):
        """experts: list of E callables h->[B,S,d]. Returns
        (y, info) with y exactly the dense-pull combine."""
        if expert_bytes is None:
            expert_bytes = [1] * self.E
        forecast = self.forecast_pull(h) if use_predictor else \
            torch.full((self.E,), 1.0 / self.E)
        order, nbytes, new_res = self.schedule(forecast, resident,
                                               expert_bytes)
        outs = [None] * self.E
        for e in order:                       # execution in load order
            outs[e] = experts[e](h)
        y = _dense_combine(outs, pull)
        info = {"bytes_transferred": nbytes, "load_order": order,
                "resident": new_res, "forecast": forecast}
        return y, info


# ------------------------------------------------------- 73 Deep Optimizer States
class DeepOptimizerStates(torch.optim.Optimizer):
    """Paper 73: Deep Optimizer States -- optimizer state with depth.

    Adam keeps one EMA of the gradient; here the first moment is a
    cascade of K EMAs (deep state):
        m^(1) = b1 m^(1) + (1-b1) g
        m^(k) = b1 m^(k) + (1-b1) m^(k-1)      k=2..K
        v     = b2 v + (1-b2) g^2
        p    -= lr * mhat^(K) / (sqrt(vhat) + eps)
    Deeper cascade = smoother, longer-memory update direction (each
    stage adds lag ~1/(1-b1) steps). K=1 is exactly Adam (ablation,
    tested against torch.optim.Adam step-for-step).

    Model params added: 0. State: (K+1) tensors/param vs Adam 2.
    Example K=3: 4 state tensors/param = 2x Adam state bytes.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 depth: int = 3, weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                      depth=depth,
                                      weight_decay=weight_decay))

    def param_arithmetic(self) -> dict:
        return {"model_params_added": 0, "total": 0}

    def state_tensors_per_param(self) -> int:
        return self.param_groups[0]["depth"] + 1

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (b1, b2), eps = group["lr"], group["betas"], group["eps"]
            depth, wd = group["depth"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd:
                    g = g.add(p, alpha=wd)
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"] = [torch.zeros_like(p) for _ in range(depth)]
                    st["v"] = torch.zeros_like(p)
                st["step"] += 1
                prev = g
                for k in range(depth):
                    st["m"][k].mul_(b1).add_(prev, alpha=1 - b1)
                    prev = st["m"][k]
                st["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
                t = st["step"]
                # cascade bias correction: each stage's mass after t
                # steps with constant input; exact for K=1 (Adam).
                mhat = st["m"][-1] / (1 - b1 ** t) ** depth
                vhat = st["v"] / (1 - b2 ** t)
                p.addcdiv_(mhat, vhat.sqrt().add_(eps), value=-lr)
        return loss


# ------------------------------------------------------------------ 76 DFlash
class DFlashSpeculative(nn.Module):
    """Paper 76: DFlash -- block-diffusion speculative decoding.

    A draft head proposes a block of K tokens in parallel (diffusion
    style, conditioned on per-position draft embeddings added to the
    last hidden state, scored by the EXISTING LM head: 0 head params).
    Target model verifies with exact speculative sampling:
        accept token x~q with prob min(1, p(x)/q(x));
        on first reject, resample from norm(max(0, p-q)) and stop.
    This preserves the target distribution exactly (tested by Monte
    Carlo against p). Expected accepted length has closed form from
    per-position acceptance rates.

    Params: draft position table K*d ternary latent.
    Example K=8,d=1024: 8,192. LM head shared, 0 added.
    """

    def __init__(self, d: int = 1024, block: int = 8):
        super().__init__()
        self.d, self.K = d, block
        self.pos = nn.Parameter(torch.randn(block, d) * (d ** -0.5))

    def param_arithmetic(self) -> dict:
        return {"pos_table": self.K * self.d, "total": self.K * self.d}

    def draft_hidden(self, h_last):
        """h_last [B,d] -> draft block hidden [B,K,d]."""
        from quillan_ternary import quantize_weight
        pos = quantize_weight(self.pos)
        return h_last.unsqueeze(1) + pos.unsqueeze(0)

    @staticmethod
    def acceptance_prob(p, q):
        """p,q [...,V] distributions -> per-position accept rate
        sum_x min(p,q) = 1 - TV(p,q)."""
        return torch.minimum(p, q).sum(-1)

    @staticmethod
    def expected_tokens(alpha):
        """alpha [K] per-position accept rates -> E[tokens per round]
        including the bonus/resampled token: sum_{i=0..K} prod_{j<i} a_j
        with empty product 1 (always >=1 token emitted)."""
        surv = torch.cat([torch.ones(1, dtype=alpha.dtype),
                          torch.cumprod(alpha, dim=0)])
        return surv.sum()

    @staticmethod
    def verify(draft_tokens, p, q, generator=None):
        """draft_tokens [K], p/q [K,V] target/draft dists.
        Returns (emitted tokens list, n_accepted). Exact speculative
        sampling; emitted length in [1, K] (+bonus handled by caller
        when all K accept: here returns all K and n_accepted=K)."""
        K = draft_tokens.shape[0]
        emitted = []
        for i in range(K):
            x = int(draft_tokens[i])
            ratio = float(p[i, x]) / max(float(q[i, x]), 1e-30)
            u = float(torch.rand((), generator=generator))
            if u < min(1.0, ratio):
                emitted.append(x)
            else:
                resid = (p[i] - q[i]).clamp_min(0)
                resid = resid / resid.sum().clamp_min(1e-30)
                emitted.append(int(torch.multinomial(
                    resid, 1, generator=generator)))
                return emitted, i
        return emitted, K


# ------------------------------------------------- 103 Sparsely-Gated MoE (dense)
class SparselyGatedMoEDensePull(nn.Module):
    """Paper 103: Outrageously Large / Sparsely-Gated MoE, dense-pull
    form (declared deviation: paper keeps top-k experts per token;
    JD binding keeps all 34 with pull > 0).

    Noisy gating (Shazeer et al.):
        H(x) = x W_g + eps * Softplus(x W_noise),  eps ~ N(0,1) train
        pull = softmax(H)            (dense; paper: softmax over top-k)
        y = sum_e pull_e * Expert_e(x)
    Importance loss: L_imp = w * CV^2(sum_tokens pull) -- load balance.
    (Algebra note: dense CV^2 == Switch balance - 1; coefficient
    choice, not a stacking opportunity -- see quillan_dense_pull.)
    noise_scale=0 ablates exploration noise exactly; uniform pull is
    the no-routing ablation (output differs, tested).

    Params: W_g d*E + W_noise d*E ternary.
    Example d=1024,E=34: 34816*2 = 69,632.
    """

    def __init__(self, d: int = 1024, num_experts: int = NUM_EXPERTS,
                 noise_scale: float = 1.0, w_importance: float = 0.01):
        super().__init__()
        self.d, self.E = d, num_experts
        self.noise_scale, self.w_importance = noise_scale, w_importance
        self.w_g = TernaryLinear(d, num_experts)
        self.w_noise = TernaryLinear(d, num_experts)

    def param_arithmetic(self) -> dict:
        parts = {"w_g": self.d * self.E, "w_noise": self.d * self.E}
        parts["total"] = sum(parts.values())
        return parts

    def pull(self, x, generator=None):
        logits = self.w_g(x).float()
        if self.training and self.noise_scale > 0:
            eps = torch.randn(logits.shape, generator=generator,
                              device=x.device)
            noise = F.softplus(self.w_noise(x).float())
            logits = logits + self.noise_scale * eps * noise
        return F.softmax(logits, dim=-1), logits

    def importance_loss(self, pull):
        importance = pull.reshape(-1, self.E).sum(dim=0)
        cv2 = importance.var(unbiased=False) / \
            importance.mean().pow(2).clamp_min(1e-12)
        return self.w_importance * cv2

    def forward(self, x, experts, generator=None):
        pull, _ = self.pull(x, generator=generator)
        outs = [experts[e](x) for e in range(self.E)]
        return _dense_combine(outs, pull), pull, self.importance_loss(pull)


# ------------------------------------------------------------------ 107 OD-MoE
class ODMoECache:
    """Paper 107: OD-MoE -- on-demand expert loading.

    Experts load on demand into a bounded cache; admission/eviction by
    demand score = decayed accumulated pull (LFU with recency decay):
        score_e <- decay * score_e + pull_e   each step
    Dense-pull: every expert computes every token; non-resident
    experts stream in (counted as loads), resident ones are free.
    Output is the exact dense combine regardless of cache size
    (tested); mechanism evidence = load count/bytes vs capacity and
    vs no-cache ablation. Distinct from DALI (70): DALI prefetches by
    forecast before demand; OD-MoE admits/evicts reactively on demand.

    Model params added: 0 (scores are runtime state, E floats).
    """

    def __init__(self, num_experts: int = NUM_EXPERTS, capacity: int = 8,
                 decay: float = 0.9):
        self.E, self.capacity, self.decay = num_experts, capacity, decay
        self.resident: set[int] = set()
        self.scores = torch.zeros(num_experts)
        self.loads = 0
        self.bytes_loaded = 0

    def param_arithmetic(self) -> dict:
        return {"model_params_added": 0, "total": 0}

    def step(self, pull_mean, expert_bytes=None):
        """pull_mean [E] this step's mean pull. Loads experts in
        descending pull order; evicts lowest-score resident when a
        higher-demand expert needs the slot. Returns loads this step."""
        if expert_bytes is None:
            expert_bytes = [1] * self.E
        self.scores = self.decay * self.scores + pull_mean.float().cpu()
        order = torch.argsort(pull_mean, descending=True).tolist()
        loads = 0
        for e in order:
            if e in self.resident:
                continue
            loads += 1
            self.loads += 1
            self.bytes_loaded += expert_bytes[e]
            if len(self.resident) < self.capacity:
                self.resident.add(e)
            else:
                victim = min(self.resident,
                             key=lambda r: float(self.scores[r]))
                if float(self.scores[e]) > float(self.scores[victim]):
                    self.resident.discard(victim)
                    self.resident.add(e)
                # else: streamed without admission (still computed)
        return loads

    def forward(self, h, experts, pull, expert_bytes=None):
        pull_mean = pull.float().mean(dim=tuple(range(pull.dim() - 1)))
        loads = self.step(pull_mean, expert_bytes)
        outs = [experts[e](h) for e in range(self.E)]
        return _dense_combine(outs, pull), {"loads": loads,
                                            "resident": set(self.resident)}


# ------------------------------------------------------------------ 110 PocketNN DFA
class _DFAFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight_q, feedback, delta_scale):
        ctx.save_for_backward(x, weight_q, feedback)
        ctx.delta_scale = delta_scale
        return x @ weight_q.T

    @staticmethod
    def backward(ctx, grad_out):
        x, weight_q, feedback = ctx.saved_tensors
        # Direct Feedback Alignment: error signal projected through a
        # FIXED random feedback matrix instead of W^T.
        delta = grad_out @ feedback * ctx.delta_scale   # [..., in]
        grad_x = delta
        grad_w = grad_out.reshape(-1, grad_out.shape[-1]).T @ \
            x.reshape(-1, x.shape[-1])
        return grad_x, grad_w, None, None


class PocketNNDFA(nn.Module):
    """Paper 110: PocketNN / Direct Feedback Alignment (DFA).

    Forward is the ternary linear; backward replaces W^T with a fixed
    random feedback matrix B (never trained, buffer not parameter):
        delta_in = (grad_out @ B)     [vs BP: grad_out @ W]
        grad_W   = grad_out^T x         (same outer product as BP)
    Learning works because W aligns to B over training (feedback
    alignment). Ablation: B := W_q recovers exact backprop grad_x
    (tested); random B gives a different grad_x (mechanism) while
    grad_W is unchanged in form.

    Params: W out*in ternary latent. Feedback buffer out*in floats
    (state, not params -- counted separately, never optimized).
    Example in=out=1024: params 1,048,576; buffer 1,048,576.
    """

    def __init__(self, in_features: int = 1024, out_features: int = 1024,
                 delta_scale: float = 1.0):
        super().__init__()
        self.in_f, self.out_f = in_features, out_features
        self.delta_scale = delta_scale
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features) * in_features ** -0.5)
        self.register_buffer(
            "feedback",
            torch.randn(out_features, in_features) * in_features ** -0.5)

    def param_arithmetic(self) -> dict:
        return {"weight": self.out_f * self.in_f,
                "feedback_buffer_not_param": self.out_f * self.in_f,
                "total": self.out_f * self.in_f}

    def forward(self, x):
        """Forward value = [40] CompoundingKernel exact int32 ternary
        GEMM: int8 activations (per-token absmax) x strict ternary
        sign matrix, rescaled by gamma_row / act_scale. Gradient =
        DFA (_DFAFn: grad_x via fixed feedback B, grad_W outer
        product) via value substitution
        out = float_path + (int_value - float_path.detach()),
        so the shipped forward value is the integer kernel's, exact
        vs the float reference up to fp rounding (tested)."""
        from quillan_ternary import (quantize_activation, quantize_weight,
                                     weight_gamma)
        from direct_dec23c_engine_moe import CompoundingKernel
        wq = quantize_weight(self.weight)
        float_path = _DFAFn.apply(quantize_activation(x), wq,
                                  self.feedback, self.delta_scale)
        with torch.no_grad():
            gamma = weight_gamma(self.weight.detach())       # [out,1]
            sign = torch.clamp(torch.round(
                self.weight.detach() / gamma), -1, 1)        # strict ternary
            xf = x.detach().float().reshape(-1, self.in_f)
            scale = 127.0 / xf.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5)
            x_int8 = torch.clamp(torch.round(xf * scale),
                                 -127, 127).to(torch.int8)
            acc = CompoundingKernel.ternary_gemm(x_int8, sign)  # int32 exact
            int_value = (acc.float() / scale) * gamma.t()
            int_value = int_value.view(*x.shape[:-1], self.out_f).to(x.dtype)
        self.kernel_calls = getattr(self, "kernel_calls", 0) + 1
        return float_path + (int_value - float_path.detach())


# ------------------------------------------------------------------ 118 ProTrain
class ProTrainPlanner:
    """Paper 118: ProTrain -- training memory management.

    Bytes model per parameter (mixed precision Adam):
        weights 2 (bf16) + grads 2 + fp32 master 4 + Adam m,v 8 = 16 B
    Given GPU budget, solve the offload fraction f of optimizer/master
    state to CPU so resident bytes fit; activation memory cut by
    gradient checkpointing into sqrt(L) segments:
        act_bytes ~ L * act_per_layer  ->  sqrt(L) * act_per_layer
    plan() returns exact arithmetic; apply_offload() actually moves
    optimizer state tensors between tiers and step math is unchanged
    (tested: same update with/without offload). Ablation: budget=inf
    -> f=0, no checkpointing.

    Model params added: 0.
    """

    BYTES = {"weights": 2, "grads": 2, "master": 4, "adam": 8}

    def param_arithmetic(self) -> dict:
        return {"model_params_added": 0, "total": 0}

    def plan(self, num_params: int, gpu_budget_bytes: int,
             n_layers: int, act_bytes_per_layer: int) -> dict:
        fixed = num_params * (self.BYTES["weights"] + self.BYTES["grads"])
        offloadable = num_params * (self.BYTES["master"] + self.BYTES["adam"])
        act_full = n_layers * act_bytes_per_layer
        segments = max(1, round(math.sqrt(n_layers)))
        act_ckpt = segments * act_bytes_per_layer + \
            (n_layers // segments) * act_bytes_per_layer // segments
        # choose checkpointing only if needed
        total_no_ckpt = fixed + offloadable + act_full
        use_ckpt = total_no_ckpt > gpu_budget_bytes
        act = act_ckpt if use_ckpt else act_full
        room = gpu_budget_bytes - fixed - act
        if room < 0:
            raise ValueError("budget below fixed weights+grads+activations")
        f = 0.0 if offloadable == 0 else \
            min(1.0, max(0.0, 1.0 - room / offloadable))
        resident = fixed + act + round((1 - f) * offloadable)
        return {"offload_fraction": f, "checkpointing": use_ckpt,
                "segments": segments if use_ckpt else n_layers,
                "resident_bytes": resident,
                "offloaded_bytes": round(f * offloadable),
                "act_bytes": act, "fixed_bytes": fixed}

    @staticmethod
    def apply_offload(optimizer, fraction: float):
        """Move the first `fraction` of optimizer state tensors to CPU
        (the offloaded tier). Returns count moved. Step math must move
        them back / compute on CPU -- caller's tier policy; here we
        prove residency change is real, not a flag."""
        states = [s for s in optimizer.state.values()
                  for s in (s.values() if isinstance(s, dict) else [])]
        tensors = [t for t in states if torch.is_tensor(t)]
        n_move = round(fraction * len(tensors))
        for t in tensors[:n_move]:
            t.data = t.data.cpu()
        return n_move


# --------------------------------------------------------------- 160 ZeRO-Infinity
class ZeROInfinityPartition:
    """Paper 160: ZeRO-Infinity -- partition everything, offload tiers.

    ZeRO-3 + Infinity: parameters, gradients, and optimizer states are
    partitioned across N ranks (each rank owns 1/N), with optimizer
    state further offloadable to CPU/NVMe. Per-rank bytes:
        unsharded: P*(2 w + 2 g + 4 master + 8 adam) = 16P
        ZeRO-3:    16P/N   (+ transient all-gather of one layer)
    shard()/all_gather() implement the real partition/reconstruction
    on tensors: shards concatenate back to the exact original (tested,
    incl. grads); N=1 is the no-partition ablation (bytes unchanged).

    Model params added: 0. Partitioning is residency, not new weights.
    """

    BYTES_PER_PARAM = 16

    def __init__(self, world_size: int = 8, offload_optimizer: bool = True):
        self.N = world_size
        self.offload_optimizer = offload_optimizer

    def param_arithmetic(self) -> dict:
        return {"model_params_added": 0, "total": 0}

    def per_rank_bytes(self, num_params: int) -> dict:
        total = num_params * self.BYTES_PER_PARAM
        sharded = math.ceil(total / self.N)
        # optimizer+master = 12/16 of bytes; offloaded tier leaves GPU
        gpu = sharded
        if self.offload_optimizer:
            gpu = sharded - math.ceil(num_params * 12 / self.N)
        return {"unsharded_bytes": total, "per_rank_bytes": sharded,
                "per_rank_gpu_bytes": gpu}

    def shard(self, tensor: torch.Tensor):
        """Split flat tensor into N contiguous shards (last padded)."""
        flat = tensor.reshape(-1)
        chunk = math.ceil(flat.numel() / self.N)
        padded = F.pad(flat, (0, chunk * self.N - flat.numel()))
        return [padded[i * chunk:(i + 1) * chunk] for i in range(self.N)]

    def all_gather(self, shards, shape):
        flat = torch.cat(shards)[:math.prod(shape)]
        return flat.view(shape)

    def shard_grads(self, params):
        """Partition grads; returns list per rank of flat grad shards."""
        flat = torch.cat([p.grad.reshape(-1) for p in params])
        return self.shard(flat)
