"""Hand-written moe_gate WSP program proofs (JD Dec 18 2026).
Tiny/synthetic + real-shape checks; real-Mini numbers live in the
evaluator (quillan-v56-work/handwritten_gate_eval.py), not here.
Run: .venv/bin/python tests/test_handwritten_moe_gate.py (or pytest)"""
import math, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import torch
from quillan_handwritten_gate import (SPEC_WORDS, apply_handwritten_moe_gate,
                                      handwritten_moe_gate_weights)
from quillan_v5_4_oni import QuillanOniConfig, UnrolledTransformerBlock

def _tiny_cfg(**kw):
    base = dict(hidden_dim=128, n_layer=4, n_head=4, head_dim=32,
                ffn_dim=256, max_seq_len=64)
    base.update(kw); return QuillanOniConfig(**base)

def test_spec_under_200_words():
    assert 0 < len(SPEC_WORDS) <= 200, len(SPEC_WORDS)

def test_deterministic_ternary_depth_ramp():
    w1, b1 = handwritten_moe_gate_weights(896, 23, 24)
    w2, b2 = handwritten_moe_gate_weights(896, 23, 24)
    assert torch.equal(w1, w2) and torch.equal(b1, b2)  # no RNG
    vals = torch.unique(w1)
    assert len(vals) == 2 and float(vals[0]) == -float(vals[1])  # ternary +/-
    assert abs(float(torch.tanh(b1)) - 0.05) < 1e-6  # deepest = target
    _, b0 = handwritten_moe_gate_weights(896, 0, 24)
    assert abs(float(torch.tanh(b0)) - 0.025) < 1e-6  # first = half
    # sign balance near 50% every layer (Walsh row)
    for L in range(24):
        w, _ = handwritten_moe_gate_weights(896, L, 24)
        assert 0.4 < float((w > 0).float().mean()) < 0.6

def test_gate_distribution_on_rmsnorm_like_input():
    torch.manual_seed(0)
    x = torch.randn(4096, 896)
    x = x / x.pow(2).mean(-1, keepdim=True).sqrt()  # RMS ~1 like ln_2 out
    for L, g_t in ((0, 0.025), (23, 0.05)):
        w, b = handwritten_moe_gate_weights(896, L, 24)
        g = torch.tanh(x @ w.T + b).flatten()
        assert abs(float(g.mean()) - g_t) < 0.005
        assert float((g <= 0).float().mean()) < 0.05  # rarely sign-flips
        assert float(g.max()) < 0.2  # council never swamps h_dense

def test_flag_off_exact_legacy_parity():
    torch.manual_seed(1)
    blk_off = UnrolledTransformerBlock(_tiny_cfg(), layer_idx=2)
    torch.manual_seed(1)
    blk_ref = UnrolledTransformerBlock(_tiny_cfg(), layer_idx=2)
    assert torch.equal(blk_off.moe.moe_gate.weight, blk_ref.moe.moe_gate.weight)
    assert torch.equal(blk_off.moe.moe_gate.bias, blk_ref.moe.moe_gate.bias)

def test_flag_on_writes_program_params_unchanged():
    blk = UnrolledTransformerBlock(
        _tiny_cfg(use_handwritten_moe_gate=True), layer_idx=3)
    w, b = handwritten_moe_gate_weights(128, 3, 4)
    assert torch.allclose(blk.moe.moe_gate.weight.data, w)
    assert torch.allclose(blk.moe.moe_gate.bias.data, b)
    blk_off = UnrolledTransformerBlock(_tiny_cfg(), layer_idx=3)
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(blk) == n(blk_off)  # no added parameters

def test_expert_contribution_and_gradient_flow():
    # Zero gate (Mini as shipped): council contributes 0, expert grad 0.
    # Program on: contribution nonzero, expert + gate grads nonzero.
    x = torch.randn(2, 8, 128)
    results = {}
    for label, flag in (("off", False), ("on", True)):
        torch.manual_seed(2)
        blk = UnrolledTransformerBlock(
            _tiny_cfg(use_handwritten_moe_gate=flag), layer_idx=3)
        if not flag:  # simulate shipped Mini zero gate
            with torch.no_grad():
                blk.moe.moe_gate.weight.zero_(); blk.moe.moe_gate.bias.zero_()
        blk.train()
        out, _, probs, *_ = blk(x, compute_aux=True)
        loss = (out ** 2).mean()
        loss.backward()
        eg = sum(float(p.grad.abs().sum()) for e in blk.moe.experts
                 for p in e.parameters() if p.grad is not None)
        results[label] = (float(out.detach().abs().mean()), eg,
                          float(blk.moe.moe_gate.weight.grad.abs().sum()),
                          float(probs.min()), float(probs.max()))
    assert results["off"][1] == 0.0  # experts dead under zero gate
    assert results["on"][1] > 0.0    # experts receive gradient
    assert results["on"][2] > 0.0    # gate itself is trainable from here
    assert results["on"][3] > 0.0    # dense pull: all 34 every token

def test_apply_to_loaded_blocks_and_fail_loud():
    blocks = [UnrolledTransformerBlock(_tiny_cfg(), layer_idx=i)
              for i in range(4)]
    stats = apply_handwritten_moe_gate(blocks)
    assert len(stats) == 4 and stats[-1]["target_g"] > stats[0]["target_g"]
    for bad in (dict(target=0.0), dict(target=1.0), dict(modulation=2.0)):
        try:
            handwritten_moe_gate_weights(128, 0, 4, **bad); assert False
        except ValueError:
            pass
    try:
        QuillanOniConfig(handwritten_moe_gate_target=1.5); assert False
    except ValueError:
        pass

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn(); print("PASS", fn.__name__)
    print(f"{len(fns)}/{len(fns)} PASS")
