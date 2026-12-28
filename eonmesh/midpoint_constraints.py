"""Linear master/slave constraints for edge midpoints."""

import numpy as np


def prolongation(n, records):
    """Scalar full-space P with u_full=P u_independent and f_independent=P.T f_full."""
    from scipy.sparse import coo_matrix

    s, m, w = (np.asarray(records[k]) for k in ("slaves", "masters", "weights"))
    if (
        type(n) is not int
        or n < 1
        or s.ndim != 1
        or s.dtype.kind not in "iu"
        or m.shape != (len(s), 2)
        or m.dtype.kind not in "iu"
        or w.shape != m.shape
        or w.dtype.kind != "f"
        or not np.all(w == 0.5)
        or len(np.unique(s)) != len(s)
        or np.any(m[:, 0] == m[:, 1])
        or np.any(s < 0)
        or np.any(s >= n)
        or np.any(m < 0)
        or np.any(m >= n)
        or np.intersect1d(s, m).size
    ):
        raise ValueError("invalid midpoint constraints")
    free = np.setdiff1d(np.arange(n), s)
    row = np.r_[free, np.repeat(s, 2)]
    col = np.r_[np.arange(len(free)), np.searchsorted(free, m.ravel())]
    return free, coo_matrix(
        (np.r_[np.ones(len(free)), w.ravel()], (row, col)), shape=(n, len(free))
    ).tocsr()
