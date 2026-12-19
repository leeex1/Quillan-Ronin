"""Hand-written council deliberation circuit proofs (JD Dec 18 2026).
Tiny/synthetic checks; real-Mini numbers in evaluator
(quillan-v56-work/handwritten_council_eval.py), not here.
Run: .venv/bin/python tests/test_handwritten_council_circuit.py"""
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import torch
from quillan_handwritten_council import (ROSTER, SPEC_WORDS, apply_pull_floor,
    apply_handwritten_council_circuit, cluster_factors,
    handwritten_council_prior)
from quillan_v5_4_oni import (CANONICAL_ROSTER, PERSONA_PRIOR,
    QuillanOniConfig, UnrolledTransformerBlock)

def _tiny_cfg(**kw):
    base = dict(hidden_dim=128, n_layer=4, n_head=4, head_dim=32,
                ffn_dim=256, max_seq_len=64)
    base.update(kw); return QuillanOniConfig(**base)

def test_spec_under_200_words():
    assert 0 < len(SPEC_WORDS) <= 200, len(SPEC_WORDS)

def test_roster_table_matches_canon():
    assert len(ROSTER) == len(CANONICAL_ROSTER) == 34
    clusters = ["cognitive", "communication", "meta", "systems"]
    for (ci, conf), (_, cname, _, prior) in zip(ROSTER, CANONICAL_ROSTER):
        assert clusters[ci] == cname and conf == prior

def test_deterministic_idempotent_prior_bounds():
    p1 = handwritten_council_prior(0, 24)
    p2 = handwritten_council_prior(0, 24)
    assert torch.equal(p1, p2)  # no RNG
    assert abs(float(p1.sum()) - 1.0) < 1e-6
    for L in range(24):
        p = handwritten_council_prior(L, 24)
        assert float(p.min()) > 0.0  # nobody silenced by prior
        assert float(p.max() / p.min()) < 2.0  # bounded ratio
    # amplitude 0 = roster prior normalized (legacy prior semantics)
    p0 = handwritten_council_prior(7, 24, amplitude=0.0)
    assert torch.allclose(p0, PERSONA_PRIOR / PERSONA_PRIOR.sum(), atol=1e-6)

def test_deliberation_wave_ordering():
    share = lambda p, k: float(p[[i for i, (c, _) in enumerate(ROSTER)
                                  if c == k]].sum())
    early, deep = handwritten_council_prior(0, 24), handwritten_council_prior(23, 24)
    assert share(early, 0) > share(deep, 0)   # cognitive leans early
    assert share(deep, 3) > share(early, 3)   # systems leans deep
    f0, f23 = cluster_factors(0, 24), cluster_factors(23, 24)
    assert f0[0] == max(f0) and f23[3] == max(f23)

def test_pull_floor_guarantee_and_entropy():
    torch.manual_seed(0)
    logits = torch.randn(512, 34) * 4.0  # sharp pulls, collapse-prone
    pull = torch.softmax(logits, dim=-1)
    floored = apply_pull_floor(pull, 0.10)
    assert float(floored.min()) >= 0.10 / 34 - 1e-9  # hard floor
    assert torch.allclose(floored.sum(-1), torch.ones(512), atol=1e-6)
    H = lambda p: float((-(p.clamp_min(1e-9).log() * p).sum(-1)).mean())
    assert H(floored) > H(pull)  # entropy raised, anti-collapse
    assert float(floored.max()) < float(pull.max())  # max share capped down
    assert torch.equal(apply_pull_floor(pull, 0.0), pull)  # eps=0 identity

def test_flag_off_exact_legacy_parity():
    torch.manual_seed(1)
    blk_off = UnrolledTransformerBlock(_tiny_cfg(), layer_idx=2)
    torch.manual_seed(1)
    blk_ref = UnrolledTransformerBlock(_tiny_cfg(), layer_idx=2)
    assert torch.equal(blk_off.moe.pull_gate.prior,
                       blk_ref.moe.pull_gate.prior)
    x = torch.randn(2, 8, 128)
    blk_off.eval(); blk_ref.eval()
    with torch.no_grad():
        o1 = blk_off(x); o2 = blk_ref(x)
    assert torch.equal(o1[0], o2[0]) and torch.equal(o1[2], o2[2])

def test_flag_on_writes_program_params_unchanged_floor_live():
    blk = UnrolledTransformerBlock(
        _tiny_cfg(use_handwritten_council_circuit=True), layer_idx=3)
    want = handwritten_council_prior(3, 4)
    assert torch.allclose(blk.moe.pull_gate.prior.data, want)
    blk_off = UnrolledTransformerBlock(_tiny_cfg(), layer_idx=3)
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(blk) == n(blk_off)  # no added parameters
    blk.eval()
    with torch.no_grad():
        _, _, probs, *_ = blk(torch.randn(2, 8, 128))
    assert float(probs.min()) >= 0.10 / 34 - 1e-6  # floor in forward
    assert probs.shape[-1] == 34  # dense: all experts every token

def test_apply_to_loaded_idempotent_and_fail_loud():
    blocks = [UnrolledTransformerBlock(_tiny_cfg(), layer_idx=i)
              for i in range(4)]
    s1 = apply_handwritten_council_circuit(blocks)
    priors1 = [b.moe.pull_gate.prior.clone() for b in blocks]
    apply_handwritten_council_circuit(blocks)  # re-apply: no compounding
    for b, p in zip(blocks, priors1):
        assert torch.equal(b.moe.pull_gate.prior, p)
    assert len(s1) == 4 and all(s["prior_ratio"] < 2.0 for s in s1)
    for bad in (dict(amplitude=3.0), dict(num_experts=99)):
        try:
            handwritten_council_prior(0, 4, **bad); assert False
        except ValueError:
            pass
    try:
        apply_pull_floor(torch.ones(2, 34) / 34, 1.0); assert False
    except ValueError:
        pass
    for kw in (dict(handwritten_council_floor=1.0),
               dict(handwritten_council_amplitude=-0.1)):
        try:
            QuillanOniConfig(**kw); assert False
        except ValueError:
            pass

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn(); print("PASS", fn.__name__)
    print(f"{len(fns)}/{len(fns)} PASS")
