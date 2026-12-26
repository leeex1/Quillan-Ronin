"""Prism 9-bucket assignment + consensus (spec-vs-code checklist #6).

Spec: prism decides 9 buckets, multi-membership allowed, Quillan
assigns council members into buckets, members communicate in-bucket,
consensus forms, Quillan arbitrates. 2x34x34 hypergraph, no module
solo, dense-pull preserved (every member computes every token;
buckets route communication, never skip experts).

Existing handwritten prism only writes shard shares into projections;
bucket assignment/consensus was MISSING. This module is that missing
piece, pure stdlib, zero parameters added (membership is a computed
routing table, not learned weights). Flag-off wrapper is exact
identity. Wiring into oni forward is a separate gated step: until
wired + activation-proven on a checkpoint, claim is module-built+
tested only.
"""
from __future__ import annotations

N_BUCKETS = 9
N_COUNCIL = 34

# Council clusters (handwritten council circuit): C1-C8 cognitive,
# C9-C16 communication, C17-C24 meta, C25-C34 systems. Bucket seeds
# spread each cluster across buckets so no bucket is single-cluster.
_CLUSTER = [0] * 8 + [1] * 8 + [2] * 8 + [3] * 10


def bucket_membership(shares, threshold=0.5):
    """Multi-membership from prism shares.

    shares: 9 non-negative bucket scores for one token/member.
    Returns sorted bucket ids with share >= threshold * max share;
    always non-empty (argmax included). Multi-membership occurs
    whenever two buckets are within threshold of the top.
    """
    if len(shares) != N_BUCKETS:
        raise ValueError(f"need {N_BUCKETS} bucket shares")
    top = max(shares)
    if top <= 0:
        raise ValueError("bucket shares must have a positive max")
    return [b for b, s in enumerate(shares) if s >= threshold * top]


def assign_council(buckets_per_member):
    """Quillan assignment: member -> buckets, validated complete.

    Every one of 34 members assigned to >=1 bucket, every bucket
    populated, no member solo-routed out of the hypergraph.
    Returns bucket -> [members].
    """
    if len(buckets_per_member) != N_COUNCIL:
        raise ValueError(f"need {N_COUNCIL} members")
    by_bucket = {b: [] for b in range(N_BUCKETS)}
    for member, buckets in enumerate(buckets_per_member):
        if not buckets:
            raise ValueError(f"member C{member + 1} unassigned (solo)")
        for b in buckets:
            if not 0 <= b < N_BUCKETS:
                raise ValueError(f"bucket {b} out of range")
            by_bucket[b].append(member)
    empty = [b for b, ms in by_bucket.items() if not ms]
    if empty:
        raise ValueError(f"buckets {empty} unpopulated")
    return by_bucket


def default_assignment():
    """Deterministic seed assignment: member m -> primary bucket
    (m*9//34 spread) + secondary bucket from its cluster offset,
    guaranteeing multi-membership and full bucket population."""
    out = []
    for m in range(N_COUNCIL):
        primary = (m * N_BUCKETS) // N_COUNCIL
        secondary = (primary + 1 + _CLUSTER[m]) % N_BUCKETS
        out.append(sorted({primary, secondary}))
    assign_council(out)  # validate or fail loud
    return out


def consensus_round(member_vectors, buckets_per_member):
    """One in-bucket consensus round.

    member_vectors: 34 vectors (lists of floats). Each bucket forms
    the mean of its members; each member's update is the mean of its
    buckets' consensuses. Returns (updated_vectors, rounds=1).
    Dense: every member updated, none skipped.
    """
    by_bucket = assign_council(buckets_per_member)
    dim = len(member_vectors[0])
    bucket_mean = {}
    for b, members in by_bucket.items():
        bucket_mean[b] = [
            sum(member_vectors[m][d] for m in members) / len(members)
            for d in range(dim)
        ]
    updated = []
    for m, buckets in enumerate(buckets_per_member):
        updated.append([
            sum(bucket_mean[b][d] for b in buckets) / len(buckets)
            for d in range(dim)
        ])
    return updated, 1


def apply_prism_buckets(member_vectors, buckets_per_member=None,
                        enabled=False, blend=0.5):
    """Flag-off exact identity; flag-on blends toward consensus.

    blend=0 is also exact identity (identity at init). blend>0 must
    change output or the module is inert -- tests assert both.
    """
    if not enabled or blend == 0.0:
        return [list(v) for v in member_vectors], 0
    if not 0.0 < blend <= 1.0:
        raise ValueError("blend outside (0,1]")
    if buckets_per_member is None:
        buckets_per_member = default_assignment()
    consensus, rounds = consensus_round(member_vectors, buckets_per_member)
    out = [[(1 - blend) * x + blend * c for x, c in zip(v, cv)]
           for v, cv in zip(member_vectors, consensus)]
    return out, rounds
