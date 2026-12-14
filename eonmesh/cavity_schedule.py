"""Deterministic conflict-free rounds for mesh cavity operation proposals."""
import numpy as np


def schedule(footprints, *, priority=None, owners=None, max_rounds=1024):
    """Color cavity conflicts using original global vertex IDs.

    Each footprint must contain every vertex read or changed by its
    proposed operation. Rounds contain vertex-disjoint proposals, even
    across different owner ranks. The caller must revalidate geometry
    and adjacency at execution time. No MPI exchange or live mutation
    is performed here. Proposal IDs are zero-based input positions.
    """
    if type(max_rounds) is not int or not 1 <= max_rounds <= 100000:
        raise ValueError("invalid cavity round budget")
    if not isinstance(footprints, (list, tuple)) or len(footprints) > 500000:
        raise ValueError("invalid or oversized cavity proposal list")
    rows = []
    for f in footprints:
        a = np.asarray(f)
        if (a.ndim != 1 or not len(a) or a.dtype.kind not in "iu"
                or a.min() < 0 or len(np.unique(a)) != len(a)):
            raise ValueError("invalid cavity vertex footprint")
        rows.append(tuple(sorted(map(int, a))))
    n = len(rows)
    if priority is None:
        scores = np.zeros(n)
    else:
        scores = np.asarray(priority)
        if (scores.shape != (n,) or scores.dtype.kind not in "iuf"
                or not np.isfinite(scores).all()):
            raise ValueError("invalid cavity priority")
        scores = scores.astype(float)
    if owners is None:
        rank = np.zeros(n, dtype=int)
    else:
        rank = np.asarray(owners)
        if rank.shape != (n,) or rank.dtype.kind not in "iu" or np.any(rank < 0):
            raise ValueError("invalid cavity rank owners")
    # Prefer high priority, then canonical footprint, rank and proposal ID.
    order = sorted(range(n), key=lambda i: (-scores[i], rows[i], int(rank[i]), i))
    rounds, used_at = [], {}
    color = np.empty(n, dtype=np.intp)
    for i in order:
        blocked = set()
        for v in rows[i]:
            blocked.update(used_at.get(v, ()))
        k = 0
        while k in blocked:
            k += 1
        if k >= max_rounds:
            raise ValueError("cavity scheduling round budget exceeded")
        if k == len(rounds):
            rounds.append([])
        rounds[k].append(i)
        color[i] = k
        for v in rows[i]:
            used_at.setdefault(v, set()).add(k)
    # Reconstruct the round footprints, independently checking coverage.
    if sorted(i for ids in rounds for i in ids) != list(range(n)):
        raise ValueError("cavity scheduling coverage failed")
    for ids in rounds:
        seen = set()
        for i in ids:
            if seen.intersection(rows[i]):
                raise ValueError("cavity scheduling vertex conflict")
            seen.update(rows[i])
    return dict(rounds=rounds, proposal_round=color.tolist(),
                proposals=n, round_count=len(rounds),
                largest_round=max(map(len, rounds), default=0),
                owners_per_round=[sorted({int(rank[i]) for i in ids}) for ids in rounds],
                conflict_free=True, global_ids_required=True,
                mpi_execution_verified=False)
