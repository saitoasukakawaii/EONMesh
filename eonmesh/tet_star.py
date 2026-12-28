"""Shared P1 tetrahedron edge-star primitives."""

from itertools import combinations

import numpy as np


def _children(cells, edge, mid):
    u, v = edge
    a = cells.copy()
    b = cells.copy()
    a[a == v] = mid
    b[b == u] = mid
    return np.stack((a, b), axis=1).reshape(-1, 4)


def edge_sets(analysis):
    """Physical exterior and material-interface edge identities."""
    exterior = {
        tuple(sorted(e))
        for f in analysis.faces[analysis.neighbors < 0].tolist()
        for e in combinations(f, 2)
    }
    interface = {
        tuple(sorted(e))
        for f in analysis.faces[analysis.neighbors >= 0].tolist()
        for e in combinations(f, 2)
    }
    return exterior, interface
