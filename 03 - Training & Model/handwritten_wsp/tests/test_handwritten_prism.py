"""Hand-written prism program proofs (JD Dec 18 2026).
Tiny/synthetic checks; real-Mini numbers in evaluator
(quillan-v56-work/handwritten_prism_eval.py), not here.
Run: .venv/bin/python tests/test_handwritten_prism.py"""
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import torch
from quillan_handwritten_prism import (SPEC_WORDS, VECTORS,
    apply_handwritten_prism, apply_handwritten_prism_to,
    handwritten_prism_shares)
from quillan_v5_4_oni import (PRISM_VECTORS, NineVectorPrismDecomposition,
    QuillanOniConfig, UnrolledTransformerBlock)

def _tiny_cfg(**kw):
    base = dict(hidden_dim=128, n_layer=4, n_head=4, head_dim=32,
                ffn_dim=256, max_seq_len=64)
    base.update(kw); return QuillanOniConfig(**base)

def test_spec_under_200_words():
    assert 0 < len(SPEC_WORDS) <= 200, len(SPEC_WORDS)

def test_vector_table_matches_canon():
    assert [v[0] for v in VECTORS] == PRISM_VECTORS

def test_shares_deterministic_bounded():
    s1, s2 = handwritten_prism_shares(0, 24), handwritten_prism_shares(0, 24)
    assert torch.equal(s1, s2)
    for L in range(24):
        s = handwritten_prism_shares(L, 24)
        assert abs(float(s.sum()) - 1.0) < 1e-6
        assert float(s.min()) > 0.0
        assert float(s.max() / s.min()) < 2.0

def test_depth_wave_ordering():
    early, deep = handwritten_prism_shares(0, 24), handwritten_prism_shares(23, 24)
    idx = {n: i for i, (n, _, _) in enumerate(VECTORS)}
    assert float(early[idx["Language"]]) > float(deep[idx["Language"]])
    assert float(deep[idx["Constraint"]]) > float(early[idx["Constraint"]])
    assert float(deep[idx["Ethics"]]) > float(early[idx["Ethics"]])
    mid = handwritten_prism_shares(12, 24)
    assert float(mid[idx["Creativity"]]) > float(early[idx["Creativity"]])

def test_apply_rms_targets_idempotent_direction_preserved():
    torch.manual_seed(0)
    prism = NineVectorPrismDecomposition(64)
    before = {k: v.weight.detach().clone() for k, v in prism.vectors.items()}
    mean_rms = sum(float(w.pow(2).mean().sqrt())
                   for w in before.values()) / 9
    stats = apply_handwritten_prism_to(prism, 0, 24)
    shares = handwritten_prism_shares(0, 24)
    for (name, _, _), share in zip(VECTORS, shares):
        w = prism.vectors[name].weight.detach().float()
        assert abs(float(w.pow(2).mean().sqrt())
                   - mean_rms * 9 * float(share)) < 1e-5
        cos = torch.nn.functional.cosine_similarity(
            w.flatten(), before[name].float().flatten(), dim=0)
        assert float(cos) > 0.9999  # direction preserved, gain only
    snap = {k: v.weight.detach().clone() for k, v in prism.vectors.items()}
    apply_handwritten_prism_to(prism, 0, 24)  # idempotent
    for k in snap:
        assert torch.allclose(snap[k], prism.vectors[k].weight.detach(),
                              atol=1e-6), k
    assert stats["share_ratio"] < 2.0

def test_lowrank_prism_apply():
    torch.manual_seed(0)
    prism = NineVectorPrismDecomposition(64, rank=8)
    apply_handwritten_prism_to(prism, 23, 24)
    shares = handwritten_prism_shares(23, 24)
    rms = [float(prism.up[n].weight.float().pow(2).mean().sqrt())
           for n, _, _ in VECTORS]
    mean_rms = sum(rms) / 9
    for r, share in zip(rms, shares):
        assert abs(r - mean_rms * 9 * float(share)) < 1e-5

def test_flag_off_exact_legacy_parity_and_flag_on_differs():
    torch.manual_seed(0)
    off = UnrolledTransformerBlock(_tiny_cfg(), layer_idx=0)
    torch.manual_seed(0)
    off2 = UnrolledTransformerBlock(
        _tiny_cfg(use_handwritten_prism=False), layer_idx=0)
    for (k1, v1), (k2, v2) in zip(off.state_dict().items(),
                                  off2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2), k1
    torch.manual_seed(0)
    on = UnrolledTransformerBlock(
        _tiny_cfg(use_handwritten_prism=True), layer_idx=0)
    # only prism vector weights differ; no params added/removed
    sd_off, sd_on = off.state_dict(), on.state_dict()
    assert set(sd_off) == set(sd_on)
    assert sum(v.numel() for v in sd_off.values()) == \
        sum(v.numel() for v in sd_on.values())
    for k in sd_off:
        if ".prism.vectors." in k:
            assert not torch.equal(sd_off[k], sd_on[k]), k
        else:
            assert torch.equal(sd_off[k], sd_on[k]), k

def test_fail_loud_knobs():
    for bad in (dict(handwritten_prism_amplitude=-0.1),
                dict(handwritten_prism_amplitude=2.1)):
        try:
            _tiny_cfg(**bad); assert False, bad
        except ValueError:
            pass
    for args in ((-1, 24), (24, 24), (0, 0)):
        try:
            handwritten_prism_shares(*args); assert False, args
        except ValueError:
            pass
    prism = NineVectorPrismDecomposition(32)
    with torch.no_grad():
        prism.vectors["Language"].weight.zero_()
    try:
        apply_handwritten_prism_to(prism, 0, 24); assert False
    except ValueError:
        pass

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn(); print("PASS", fn.__name__)
    print(f"{len(fns)}/{len(fns)} PASS")
