"""Shared oriented-side incidence and face/edge connected component labels."""

import numpy as np

TRI_EDGES = np.array([[0, 1], [1, 2], [2, 0]])


def tet_components(cells, regions=None):
    """Face-connected Tet4 components, with material interfaces as separators."""
    from .quality import _tet_face_order

    order, paired = _tet_face_order(cells)
    owners = order // 4
    i, j = owners[:-1][paired], owners[1:][paired]
    if regions is not None:
        same = regions[i] == regions[j]
        i, j = i[same], j[same]
    return components(len(cells), i, j)


def incidence(elements, sides):
    """Sort unoriented entities while retaining element and orientation identity."""
    raw = elements[:, sides].reshape(-1, sides.shape[1])
    canonical = np.sort(raw, axis=1)
    order = np.lexsort(canonical.T[::-1])
    ordered = canonical[order]
    paired = np.all(ordered[:-1] == ordered[1:], axis=1)
    starts = np.flatnonzero(np.r_[True, ~paired])
    counts = np.diff(np.r_[starts, len(order)])
    return raw, order, paired, starts, counts


def components(n, left, right):
    """Return contiguous component IDs with a dependency-free small graph path."""
    if n >= 10000:
        try:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
        except ImportError:
            pass
        else:
            graph = coo_matrix(
                (np.ones(len(left), dtype=np.uint8), (left, right)), shape=(n, n)
            ).tocsr()
            return connected_components(graph, directed=False)[1]
    parent = list(range(n))
    size = [1] * n

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(left.tolist(), right.tolist()):
        a, b = root(a), root(b)
        if a != b:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
    roots = np.array([root(i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1].ravel()
