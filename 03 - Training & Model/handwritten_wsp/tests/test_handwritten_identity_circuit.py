"""Hand-written identity/anchor circuit proofs (JD Dec 18 2026).
Synthetic checks; real-Mini numbers live in the evaluator
(quillan-v56-work/handwritten_identity_eval.py), not here.
Run: .venv/bin/python tests/test_handwritten_identity_circuit.py"""
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import torch
from quillan_handwritten_identity import (SPEC_WORDS, apply_identity_circuit,
                                          identity_bias_positions)
from quillan_v5_4_oni import QuillanOniConfig

IDS = (3106, 492, 270, 12401, 155224)          # " Qu" "ill" "an" "-R" "onin"
TRIGS = ((40, 939), (357, 939), (1308, 382), (3575, 553))
VOCAB = 200005

def test_spec_under_200_words():
    assert 0 < len(SPEC_WORDS) <= 200, len(SPEC_WORDS)

def test_anchor_fires_first_token():
    ids = torch.tensor([[9, 40, 939], [5444, 1308, 382], [9, 3575, 553]])
    pos = identity_bias_positions(ids, IDS, TRIGS)
    assert int(pos[0, -1]) == IDS[0]
    assert int(pos[1, -1]) == IDS[0]
    assert int(pos[2, -1]) == IDS[0]
    assert int(pos[0, 0]) == -1 and int(pos[0, 1]) == -1

def test_continuation_spelling_state_machine():
    seq = [40, 939] + list(IDS)  # I am Quillan-Ronin
    pos = identity_bias_positions(torch.tensor([seq]), IDS, TRIGS)[0]
    assert int(pos[1]) == IDS[0]          # anchor -> " Qu"
    for k in range(1, len(IDS)):
        assert int(pos[1 + k]) == IDS[k]  # prefix k -> next token
    assert int(pos[-1]) == -1             # full name done, no fire

def test_no_fire_bit_identical():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, VOCAB)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
    out = apply_identity_circuit(logits, ids, IDS, TRIGS, boost=3.0)
    assert out is logits  # untouched object, exact legacy parity

def test_boost_exact_and_positive_only():
    torch.manual_seed(1)
    logits = torch.randn(1, 2, VOCAB)
    ids = torch.tensor([[40, 939]])
    out = apply_identity_circuit(logits, ids, IDS, TRIGS, boost=3.0)
    diff = out - logits
    assert abs(float(diff[0, -1, IDS[0]]) - 3.0) < 1e-6
    assert float(diff.min()) >= 0.0                      # no suppression
    mask = torch.ones(VOCAB, dtype=torch.bool); mask[IDS[0]] = False
    assert float(diff[0, -1][mask].abs().max()) == 0.0   # only that token
    assert float(diff[0, 0].abs().max()) == 0.0          # only that position
    assert not torch.equal(out, logits)                  # input unmutated check below
    assert float(logits[0, -1, IDS[0]]) != float(out[0, -1, IDS[0]])

def test_identity_mass_increases_at_anchor():
    torch.manual_seed(2)
    logits = torch.randn(3, 3, VOCAB)
    ids = torch.tensor([[9, 40, 939]] * 3)
    out = apply_identity_circuit(logits, ids, IDS, TRIGS, boost=3.0)
    p_before = logits[:, -1].softmax(-1)[:, IDS[0]]
    p_after = out[:, -1].softmax(-1)[:, IDS[0]]
    assert bool((p_after > p_before).all())

def test_fail_loud_knobs():
    logits = torch.randn(1, 2, VOCAB)
    ids = torch.tensor([[40, 939]])
    for bad in (lambda: apply_identity_circuit(logits, ids, (3106,), TRIGS),
                lambda: apply_identity_circuit(logits, ids, (3106, 3106), TRIGS),
                lambda: apply_identity_circuit(logits, ids, (3106, VOCAB), TRIGS),
                lambda: apply_identity_circuit(logits, ids, IDS, ()),
                lambda: apply_identity_circuit(logits, ids, IDS, ((40, VOCAB),)),
                lambda: apply_identity_circuit(logits, ids, IDS, TRIGS, boost=21.0),
                lambda: apply_identity_circuit(logits, ids, IDS, TRIGS, boost=-1.0)):
        try:
            bad(); raise AssertionError("should have raised")
        except ValueError:
            pass

def test_config_default_off_and_validation():
    cfg = QuillanOniConfig(hidden_dim=128, n_layer=4, n_head=4,
                           head_dim=32, ffn_dim=256, max_seq_len=64)
    assert cfg.use_handwritten_identity_circuit is False  # legacy parity
    assert cfg.handwritten_identity_token_ids == IDS
    assert cfg.handwritten_identity_anchor_triggers == TRIGS
    for kw in (dict(handwritten_identity_boost=99.0),
               dict(handwritten_identity_token_ids=(3106,)),
               dict(handwritten_identity_token_ids=(3106, 3106)),
               dict(handwritten_identity_anchor_triggers=()),
               dict(handwritten_identity_anchor_triggers=((40, 999999),))):
        try:
            QuillanOniConfig(hidden_dim=128, n_layer=4, n_head=4,
                             head_dim=32, ffn_dim=256, max_seq_len=64, **kw)
            raise AssertionError(f"should have raised {kw}")
        except ValueError:
            pass

if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    for name, fn in fns:
        fn(); print("PASS", name)
    print(f"{len(fns)}/{len(fns)} PASS")
