"""Hand-written answer-format circuit proofs (JD Dec 18 2026).
Synthetic checks; real-Mini slice numbers live in the evaluator
(quillan-v56-work/mmlu_loglikelihood_adapter.py), not here.
Run: .venv/bin/python tests/test_handwritten_format_circuit.py (or pytest)"""
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import torch
from quillan_handwritten_format import (SPEC_WORDS, apply_format_circuit,
                                        calibration_offsets,
                                        format_bias_vector)
from quillan_v5_4_oni import QuillanOniConfig

LETTERS = (355, 418, 363, 415)
TRIGGER = (17045, 25)
VOCAB = 200005

def test_spec_under_200_words():
    assert 0 < len(SPEC_WORDS) <= 200, len(SPEC_WORDS)

def test_bias_vector_exact():
    bias = format_bias_vector(VOCAB, LETTERS, boost=4.0,
                              offsets=(0.1, -0.2, 0.0, 0.3))
    assert bias.shape == (VOCAB,)
    for i, o in zip(LETTERS, (0.1, -0.2, 0.0, 0.3)):
        assert abs(float(bias[i]) - (4.0 + o)) < 1e-6
    mask = torch.ones(VOCAB, dtype=torch.bool); mask[list(LETTERS)] = False
    assert float(bias[mask].abs().max()) == 0.0

def test_uniform_boost_cannot_change_letter_ranking():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, VOCAB)
    ids = torch.tensor([[1, 2, 3, TRIGGER[0], TRIGGER[1]]] * 2)
    out = apply_format_circuit(logits, ids, LETTERS, TRIGGER, boost=4.0)
    before = logits[:, -1][:, list(LETTERS)].argmax(-1)
    after = out[:, -1][:, list(LETTERS)].argmax(-1)
    assert torch.equal(before, after)  # ranking invariant by construction
    # letter mass strictly increases at answer position
    p_before = logits[:, -1].softmax(-1)[:, list(LETTERS)].sum(-1)
    p_after = out[:, -1].softmax(-1)[:, list(LETTERS)].sum(-1)
    assert bool((p_after > p_before).all())

def test_only_answer_position_touched():
    torch.manual_seed(1)
    logits = torch.randn(3, 6, VOCAB)
    ids = torch.tensor([
        [1, 2, 3, 4, TRIGGER[0], TRIGGER[1]],   # answer at last pos
        [1, 2, 3, 4, 5, 6],                    # no trigger
        [TRIGGER[0], TRIGGER[1], 7, 8, 9, 10],  # trigger early only
    ])
    out = apply_format_circuit(logits, ids, LETTERS, TRIGGER, boost=4.0)
    assert torch.equal(out[1], logits[1])          # untouched sequence
    assert torch.equal(out[0, :-1], logits[0, :-1])
    assert not torch.equal(out[0, -1], logits[0, -1])
    assert torch.equal(out[2, 2:], logits[2, 2:])  # after trigger pos
    assert not torch.equal(out[2, 1], logits[2, 1])
    # input tensor never mutated
    assert not torch.equal(out, logits)

def test_calibration_offsets_rule():
    offs = calibration_offsets([40, 10, 10, 10])  # model over-picks A
    assert offs[0] < 0 and all(o > 0 for o in offs[1:])
    assert abs(sum(offs)) < 1e-9
    assert calibration_offsets([25, 25, 25, 25]) == (0.0, 0.0, 0.0, 0.0)
    assert calibration_offsets([0, 0, 0, 0]) == (0.0, 0.0, 0.0, 0.0)

def test_fail_loud_knobs():
    for bad in (lambda: format_bias_vector(VOCAB, (1, 2, 3)),
                lambda: format_bias_vector(VOCAB, (1, 1, 2, 3)),
                lambda: format_bias_vector(VOCAB, (1, 2, 3, VOCAB)),
                lambda: format_bias_vector(VOCAB, LETTERS, boost=21.0),
                lambda: calibration_offsets([1, 2, 3]),
                lambda: calibration_offsets([1, 2, 3, -1])):
        try:
            bad(); raise AssertionError("should have raised")
        except ValueError:
            pass

def test_config_default_off_and_validation():
    cfg = QuillanOniConfig(hidden_dim=128, n_layer=4, n_head=4,
                           head_dim=32, ffn_dim=256, max_seq_len=64)
    assert cfg.use_handwritten_format_circuit is False  # legacy parity
    assert cfg.handwritten_format_letter_token_ids == LETTERS
    for kw in (dict(handwritten_format_boost=99.0),
               dict(handwritten_format_letter_token_ids=(1, 2, 3)),
               dict(handwritten_format_offsets=(0.0, 0.0))):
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
