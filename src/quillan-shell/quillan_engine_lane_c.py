"""Lane C engine/quantization direct implementations (2026-12-16).
Dense-pull binding: all 34 experts every token; no top-k/sparse/skipping.
Strict ternary: weights in {-1,0,1} x gamma only; no FP4/binary paths.
Each class is the functional core its paper specifies, parity-testable
without training. Training-dependent gains (drafter, bridge) are NOT
claimed here -- only exactness/parity of the mechanism.
"""
import hashlib, math, time
from collections import OrderedDict
import torch

# [4] Memo: skeletal-set activation recompute. Store every alpha-th layer
# activation; recompute intermediates in backward-equivalent pass.
class MemoRecompute:
    def __init__(self, alpha: int):
        assert alpha >= 1; self.alpha = alpha; self.stored = {}
    def forward(self, layers, x):
        self.stored = {0: x}
        for i, f in enumerate(layers):
            x = f(x)
            if (i + 1) % self.alpha == 0: self.stored[i + 1] = x
        return x
    def recompute_to(self, layers, target: int):
        start = max(k for k in self.stored if k <= target)
        x = self.stored[start]
        for i in range(start, target): x = layers[i](x)
        return x
    @property
    def stored_count(self): return len(self.stored)

# [9] Mind the Memory Gap: measured decode batch scheduler + bytes/token.
def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * bytes_per  # K and V
class BatchScheduler:
    def __init__(self, slo_ms): self.slo_ms = slo_ms; self.measured = {}
    def record(self, batch, latency_ms): self.measured[batch] = latency_ms
    def choose(self):
        ok = {b: l for b, l in self.measured.items() if l <= self.slo_ms}
        if not ok: return min(self.measured, key=self.measured.get)
        return max(ok, key=lambda b: b / ok[b])  # max throughput under SLO

# [11] APEX: measured per-layer CPU/GPU placement, Eq.6 sign: place on GPU
# iff t_gpu + transfer < t_cpu.
def apex_place(t_cpu_ms, t_gpu_ms, transfer_ms):
    return "gpu" if (t_gpu_ms + transfer_ms) < t_cpu_ms else "cpu"

# [35] Swarm Telepathy KV bridge: low-rank projection Mini->Flagship KV,
# budget-counted; text fallback retained by caller.
class KVBridge(torch.nn.Module):
    def __init__(self, src_dim, dst_dim, rank):
        super().__init__()
        self.down = torch.nn.Linear(src_dim, rank, bias=False)
        self.up = torch.nn.Linear(rank, dst_dim, bias=False)
        self.rank = rank
    def forward(self, kv): return self.up(self.down(kv))
    def budget_params(self): return sum(p.numel() for p in self.parameters())

# [40]+[63] Exact ternary GEMM (I2_S semantics): int32 accumulation,
# bit-exact vs float reference on {-1,0,1} weights; kernel registry with
# lineage hash (CompoundingKernel archive/check core).
def ternary_gemm_exact(x_int8: torch.Tensor, w_ternary: torch.Tensor):
    assert set(torch.unique(w_ternary).tolist()) <= {-1, 0, 1}, "strict ternary"
    return x_int8.to(torch.int32) @ w_ternary.to(torch.int32).t()
class KernelRegistry:
    def __init__(self): self.entries = {}
    def register(self, name, fn, parent=None):
        h = hashlib.sha256(name.encode()).hexdigest()[:16]
        self.entries[name] = {"fn": fn, "hash": h, "parent": parent}
        return h
    def verify(self, name, cases):
        fn = self.entries[name]["fn"]
        return all(torch.equal(fn(x, w), ternary_gemm_exact(x, w)) for x, w in cases)

# [70]+[102]+[107] DALI/CPU-GPU/OD-MoE: all-34 residency-or-streaming.
# LRU delta cache; miss = CPU ternary compute (parity), never skipping.
class ExpertResidency:
    def __init__(self, capacity, n_experts=34):
        self.capacity, self.n = capacity, n_experts
        self.cache = OrderedDict(); self.misses = 0; self.hits = 0
    def access(self, expert_id, loader):
        if expert_id in self.cache:
            self.hits += 1; self.cache.move_to_end(expert_id)
            return self.cache[expert_id], False
        self.misses += 1
        w = loader(expert_id); self.cache[expert_id] = w
        if len(self.cache) > self.capacity: self.cache.popitem(last=False)
        return w, True
    def dense_pull_all(self, loader):
        """All 34 experts, every call -- residency never skips an expert."""
        return [self.access(i, loader)[0] for i in range(self.n)]
class HotSetPredictor:
    """[107] SEP-style: exponential-decay usage counts predict hot set."""
    def __init__(self, n=34, decay=0.9):
        self.counts = [0.0] * n; self.decay = decay
    def observe(self, ids):
        self.counts = [c * self.decay for c in self.counts]
        for i in ids: self.counts[i] += 1.0
    def predict(self, k):
        return sorted(range(len(self.counts)), key=lambda i: -self.counts[i])[:k]

# [76] DFlash: exact speculative verify -- accept longest matching prefix
# of drafter tokens vs target greedy; output token-identical to target.
def speculative_verify(draft_tokens, target_tokens):
    accepted = 0
    for d, t in zip(draft_tokens, target_tokens):
        if d != t: break
        accepted += 1
    # emit accepted draft + target's next token (correction/bonus)
    out = list(draft_tokens[:accepted])
    if accepted < len(target_tokens): out.append(target_tokens[accepted])
    return out, accepted

# [117] Prophet: margin telemetry only; never commits early tokens.
def prophet_margin(logits):
    top2 = torch.topk(logits, 2, dim=-1).values
    return (top2[..., 0] - top2[..., 1])  # telemetry, no token change

# [150] 6.4M anomaly: hard commit budget, refused pre-allocation;
# generated vs simulated counters separate.
class CommitBudget:
    def __init__(self, max_bytes):
        self.max_bytes = max_bytes; self.committed = 0
        self.generated_tokens = 0; self.simulated_tokens = 0
    def allocate(self, nbytes):
        if self.committed + nbytes > self.max_bytes:
            raise MemoryError(f"commit budget: {self.committed}+{nbytes} > {self.max_bytes}")
        self.committed += nbytes; return True
    def release(self, nbytes): self.committed = max(0, self.committed - nbytes)

# [157] clipped STE: scale (beta/gamma) treated as constant -- detached --
# else scale-coupling leaks gradient outside clip (measured: grad ~0.994
# outside clip in quillan_ternary int4 path). Direct form below is exact.
def clipped_ste_quantize(x, qmin, qmax, scale, leak=0.0):
    xs = x / scale.detach()
    xq = torch.round(torch.clamp(xs, qmin, qmax))
    proxy = torch.clamp(xs, qmin, qmax)
    if leak: proxy = proxy + leak * (xs - proxy)
    return (proxy + (xq - proxy).detach()) * scale.detach()
def ste_grad_audit(leak=0.0):
    w = torch.tensor([[0.1, 50.0, -50.0, 0.5]], requires_grad=True)
    clipped_ste_quantize(w, -8, 7, torch.tensor(1.0), leak).sum().backward()
    return w.grad.clone()
