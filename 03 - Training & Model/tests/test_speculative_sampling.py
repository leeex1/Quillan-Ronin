"""Unit tests proving speculative_accept preserves the target distribution exactly."""
import sys
sys.path.insert(0, r"F:\02_QUILLAN\03 - Training & Model\scripts")
import torch
from speculative_sampling import filtered_probs, speculative_accept


def test_first_token_marginal_equals_target():
    torch.manual_seed(0)
    V, gamma, N = 6, 3, 60000
    p = torch.softmax(torch.randn(gamma + 1, V) * 1.5, dim=-1)
    q = torch.softmax(torch.randn(gamma, V) * 1.5, dim=-1)
    g = torch.Generator().manual_seed(123)
    counts = torch.zeros(V)
    accepted_total = 0
    for _ in range(N):
        draft = [int(torch.multinomial(q[i], 1, generator=g)) for i in range(gamma)]
        out, n_acc = speculative_accept(draft, q, p, generator=g)
        counts[out[0]] += 1
        accepted_total += n_acc
    emp = counts / counts.sum()
    max_err = float((emp - p[0]).abs().max())
    print(f"first-token marginal max|emp-p| = {max_err:.4f}  mean accepted/block = {accepted_total / N:.3f}")
    assert max_err < 0.012, max_err


def test_identical_draft_and_target_accepts_everything():
    torch.manual_seed(1)
    V, gamma = 8, 4
    p = torch.softmax(torch.randn(gamma + 1, V), dim=-1)
    q = p[:gamma].clone()
    g = torch.Generator().manual_seed(7)
    for _ in range(200):
        draft = [int(torch.multinomial(q[i], 1, generator=g)) for i in range(gamma)]
        out, n_acc = speculative_accept(draft, q, p, generator=g)
        assert n_acc == gamma and len(out) == gamma + 1 and out[:gamma] == draft


def test_disjoint_support_always_rejects_to_target_support():
    V = 4
    q = torch.tensor([[1.0, 0, 0, 0]])
    p = torch.tensor([[0, 0, 0.5, 0.5], [0.25, 0.25, 0.25, 0.25]])
    g = torch.Generator().manual_seed(3)
    for _ in range(100):
        out, n_acc = speculative_accept([0], q, p, generator=g)
        assert n_acc == 0 and len(out) == 1 and out[0] in (2, 3)


def test_filtered_probs_topk_topp_normalized():
    logits = torch.tensor([[2.0, 1.0, 0.5, -1.0, -3.0]])
    pk = filtered_probs(logits, temp=1.0, top_k=2)
    assert int((pk > 0).sum()) == 2 and abs(float(pk.sum()) - 1) < 1e-6
    pp = filtered_probs(logits, temp=1.0, top_p=0.5)
    assert abs(float(pp.sum()) - 1) < 1e-6 and float(pp[0, 0]) > 0.99 * float(pp.max())


if __name__ == "__main__":
    test_first_token_marginal_equals_target()
    test_identical_draft_and_target_accepts_everything()
    test_disjoint_support_always_rejects_to_target_support()
    test_filtered_probs_topk_topp_normalized()
    print("ALL_SPECULATIVE_TESTS_PASSED")
