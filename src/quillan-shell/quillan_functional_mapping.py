"""Functional neuron-mapping module (JD Dec 22 2026).

Donors trained on overlapping industry data learn similar features in
different locations/order/basis. Backbone neurons are unlabeled in the
files; unlabeled != uncorrelated. This module is the body-code home for
finding the correspondence: per-unit activation profiles on the SAME
natural text (aligned by character span across tokenizers upstream),
profile correlation, mutual nearest neighbours, permutation-null
controls, split-half reliability ceiling, matched/unique ledger, and
seat assignment (matched clusters share a seat, unique units keep
their own seat -- copy unique exact, map matching).

Pure stdlib, zero parameters added. Profiles are plain sequences of
floats (one per anchor position). Heavy capture/correlation at audit
scale lives in the approved audit runner (d4c9f9b3); this module owns
the math and the ledger so the merge consumes a tested map, not an
ad-hoc script. Wiring into oni/merge is gated on audit existence +
usability results -- until then this is module-built+tested, NOT wired,
and must not be claimed as merge coverage.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


def _standardize(profile):
    n = len(profile)
    if n < 3:
        raise ValueError("profile needs >=3 anchors")
    mean = sum(profile) / n
    var = sum((x - mean) ** 2 for x in profile) / n
    sd = math.sqrt(var)
    if sd == 0.0:
        return None  # constant unit: no functional signature, declared
    return [(x - mean) / sd for x in profile]


def profile_correlation(a, b):
    """Pearson correlation of two activation profiles (same anchors)."""
    if len(a) != len(b):
        raise ValueError("profiles must share anchor count")
    za, zb = _standardize(a), _standardize(b)
    if za is None or zb is None:
        return 0.0
    return sum(x * y for x, y in zip(za, zb)) / len(za)


def topk_matches(profiles_a, profiles_b, k=1):
    """For each unit in A, top-k correlated units in B: [(idx, corr)]."""
    out = []
    for pa in profiles_a:
        scored = sorted(
            ((profile_correlation(pa, pb), j) for j, pb in enumerate(profiles_b)),
            reverse=True,
        )
        out.append([(j, c) for c, j in scored[:k]])
    return out


@dataclass
class MatchLedger:
    matched: list = field(default_factory=list)      # (a_idx, b_idx, corr)
    unique_a: list = field(default_factory=list)     # a idx, no mutual match
    unique_b: list = field(default_factory=list)
    constant_a: list = field(default_factory=list)   # zero-variance, declared
    constant_b: list = field(default_factory=list)

    def counts(self):
        return {
            "matched": len(self.matched),
            "unique_a": len(self.unique_a),
            "unique_b": len(self.unique_b),
            "constant_a": len(self.constant_a),
            "constant_b": len(self.constant_b),
        }

    def reconcile(self, n_a, n_b):
        c = self.counts()
        assert c["matched"] + c["unique_a"] + c["constant_a"] == n_a, c
        assert c["matched"] + c["unique_b"] + c["constant_b"] == n_b, c
        return c


def mutual_nearest(profiles_a, profiles_b, min_corr=0.0):
    """Mutual nearest-neighbour matching with full ledger.

    A pair matches only if each is the other's top-1 and corr >=
    min_corr. Everything else is ledgered unique/constant -- the
    differences are recorded, never silently dropped.
    """
    const_a = [i for i, p in enumerate(profiles_a) if _standardize(p) is None]
    const_b = [j for j, p in enumerate(profiles_b) if _standardize(p) is None]
    best_a = topk_matches(profiles_a, profiles_b, k=1)
    best_b = topk_matches(profiles_b, profiles_a, k=1)
    ledger = MatchLedger(constant_a=const_a, constant_b=const_b)
    matched_b = set()
    for i, hits in enumerate(best_a):
        if i in const_a or not hits:
            continue
        j, corr = hits[0]
        if j in const_b or corr < min_corr:
            continue
        if best_b[j] and best_b[j][0][0] == i:
            ledger.matched.append((i, j, corr))
            matched_b.add(j)
    matched_a = {i for i, _, _ in ledger.matched}
    ledger.unique_a = [i for i in range(len(profiles_a))
                       if i not in matched_a and i not in const_a]
    ledger.unique_b = [j for j in range(len(profiles_b))
                       if j not in matched_b and j not in const_b]
    ledger.reconcile(len(profiles_a), len(profiles_b))
    return ledger


def permutation_null(profiles_a, profiles_b, shuffles=20, seed=0):
    """Null distribution: shuffle anchor order per B profile, rematch.

    Returns sorted list of top-decile mutual-match correlations per
    shuffle (0.0 when a shuffle yields no matches). Real similarity
    must beat this, not merely exist.
    """
    rng = random.Random(seed)
    nulls = []
    for _ in range(shuffles):
        shuffled = []
        for p in profiles_b:
            q = list(p)
            rng.shuffle(q)
            shuffled.append(q)
        led = mutual_nearest(profiles_a, shuffled)
        corrs = sorted(c for _, _, c in led.matched)
        if not corrs:
            nulls.append(0.0)
        else:
            idx = min(len(corrs) - 1, int(0.9 * len(corrs)))
            nulls.append(corrs[idx])
    return sorted(nulls)


def split_half_ceiling(profiles_a, profiles_b):
    """Held-out reliability ceiling.

    Match on even anchors, evaluate matched-pair correlation on odd
    anchors (never seen by the matcher); median returned. NOTE: the
    naive form -- correlating a unit's even anchors against its odd
    anchors -- is meaningless (unpaired positions, ~0 even for a
    perfect correspondence); caught by unit test Dec 22. The audit
    runner must use this held-out form.
    """
    a_even = [p[0::2] for p in profiles_a]
    b_even = [p[0::2] for p in profiles_b]
    a_odd = [p[1::2] for p in profiles_a]
    b_odd = [p[1::2] for p in profiles_b]
    led = mutual_nearest(a_even, b_even)
    corrs = sorted(profile_correlation(a_odd[i], b_odd[j])
                   for i, j, _ in led.matched)
    if not corrs:
        return 0.0
    return corrs[len(corrs) // 2]


def assert_rope_pairs_complete(dims, rotary_dims, pair_offset):
    """RoPE pairs (i, i+pair_offset) must never be split by a seat/map.

    Phi-4 partial-rotary: rotary_dims=96, pair_offset=48, dims 96..127
    non-rotary. Raises ValueError naming the split pair (fail loud).
    """
    s = set(dims)
    for d in s:
        if d < rotary_dims:
            partner = d + pair_offset if d < pair_offset else d - pair_offset
            if partner not in s:
                raise ValueError(f"RoPE pair split: dim {d} without {partner}")
    return True


def seat_assignment(ledger, n_a, n_b):
    """Seats from a match ledger: matched pair shares one seat, every
    unique/constant unit keeps its own seat (copy exact). Returns
    (seat_of_a, seat_of_b, n_seats). No unit is dropped: seats cover
    n_a + n_b units in n_seats = matched + unique + constant slots.
    """
    seat_of_a, seat_of_b = {}, {}
    nxt = 0
    for i, j, _ in ledger.matched:
        seat_of_a[i] = seat_of_b[j] = nxt
        nxt += 1
    for i in ledger.unique_a + ledger.constant_a:
        seat_of_a[i] = nxt
        nxt += 1
    for j in ledger.unique_b + ledger.constant_b:
        seat_of_b[j] = nxt
        nxt += 1
    assert len(seat_of_a) == n_a and len(seat_of_b) == n_b
    return seat_of_a, seat_of_b, nxt
