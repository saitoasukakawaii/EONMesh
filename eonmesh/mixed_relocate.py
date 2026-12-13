"""MOPT-29: fixed-topology mixed Tet4/Wedge6 quality relocation.

An opt-in geometric smoother. No layer insertion, mesh conversion or
mixed-element PDE solve is implied.
"""
import numpy as np

from .config import number
from .hybrid import _TRI, _QUAD, _separate, _wedge_metrics
from .quality import _OUTWARD, _metrics
from .repair import _dominates


def _arrays(points, tets, wedges, tr, wr):
    x = np.asarray(points, dtype=float)
    t, w, tr, wr = map(np.asarray, (tets, wedges, tr, wr))
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError("invalid mixed points")
    for c, r, n in ((t, tr, 4), (w, wr, 6)):
        if (c.ndim != 2 or c.shape[1] != n or not len(c) or c.dtype.kind not in "iu"
                or c.min() < 0 or c.max() >= len(x)
                or np.any(np.diff(np.sort(c, axis=1), axis=1) == 0)
                or len(np.unique(np.sort(c, axis=1), axis=0)) != len(c)
                or r.shape != (len(c),) or r.dtype.kind not in "iu" or np.any(r <= 0)):
            raise ValueError("invalid mixed cell connectivity or labels")
    if len(np.unique(np.r_[t.ravel(), w.ravel()])) != len(x):
        raise ValueError("orphan mixed nodes")
    return x, t, w, tr, wr


def _wedge_quality(x, w):
    jac, vol = _wedge_metrics(x, w)
    low, high = x[w[:, :3]], x[w[:, 3:]]
    edge = np.concatenate((np.roll(low, 1, axis=1)-low,
                           np.roll(high, 1, axis=1)-high), axis=1)
    span = np.linalg.norm(edge, axis=2).max(axis=1)
    height = np.linalg.norm(high-low, axis=2)
    q = jac/(span**2*height.max(axis=1))
    if not np.isfinite(q).all() or np.any(q <= 0):
        raise ValueError("invalid dimensionless wedge quality")
    return vol, q, height


def _locked(t, w, tr, wr):
    tri = np.vstack((t[:, _OUTWARD].reshape(-1, 3), w[:, _TRI].reshape(-1, 3)))
    exterior, _, shared = _separate(tri, np.r_[np.repeat(tr, 4), np.repeat(wr, 2)])
    quad, _, qshared = _separate(w[:, _QUAD].reshape(-1, 4), np.repeat(wr, 3))
    # Also catch region junctions whose common entities are only vertices.
    locked = set(np.r_[exterior.ravel(), shared.ravel(), quad.ravel(), qshared.ravel()])
    regions = {}
    for c, r in ((t, tr), (w, wr)):
        for row, tag in zip(c, r):
            for a in row:
                previous = regions.setdefault(int(a), int(tag))
                if previous != tag:
                    locked.add(int(a))
    return locked


def relocate(points, tets, wedges, tet_regions, wedge_regions, *,
             passes=2, max_moves=1000, relative_volume=.05, layer_change=.2):
    """Relocate interior same-material nodes with exact wedge Jacobian guards.

    Layer-change bounds apply to every original vertical edge length.
    Exterior and material-junction nodes remain bitwise fixed. Returns a
    coordinate candidate and diagnostic receipt, not a modified bundle.
    """
    base, t, w, tr, wr = _arrays(points, tets, wedges, tet_regions, wedge_regions)
    relative_volume = number(relative_volume, "relative_volume")
    layer_change = number(layer_change, "layer_change")
    if (relative_volume > 1 or layer_change > .5 or type(passes) is not int
            or not 1 <= passes <= 20 or type(max_moves) is not int
            or not 1 <= max_moves <= 100000):
        raise ValueError("invalid mixed relocation controls")
    vt0, qt0 = _metrics(base, t)
    vw0, qw0, h0 = _wedge_quality(base, w)
    vt, qt, vw, qw = (a.copy() for a in (vt0, qt0, vw0, qw0))
    locked = _locked(t, w, tr, wr)
    x = base.copy()
    stars = [[[], []] for _ in range(len(x))]
    for kind, c in enumerate((t, w)):
        for e, row in enumerate(c):
            for a in row:
                stars[a][kind].append(e)
    attempted = accepted = 0
    for _ in range(passes):
        progress = 0
        for a, (ts, ws) in enumerate(stars):
            if attempted >= max_moves:
                break
            if a in locked:
                continue
            attempted += 1
            ti, wi = np.asarray(ts, dtype=int), np.asarray(ws, dtype=int)
            ids = np.unique(np.r_[t[ti].ravel(), w[wi].ravel()])
            local_t, local_w = np.searchsorted(ids, t[ti]), np.searchsorted(ids, w[wi])
            local_x = x[ids].copy()
            i = np.searchsorted(ids, a)
            old = local_x[i].copy()
            target = local_x[ids != a].mean(axis=0)
            for step in (1., .5, .25, .125, .0625):
                local_x[i] = old+step*(target-old)
                try:
                    a_v, a_q = _metrics(local_x, local_t) if len(ti) else (np.empty(0), np.empty(0))
                    b_v, b_q, b_h = (_wedge_quality(local_x, local_w) if len(wi)
                                    else (np.empty(0), np.empty(0), np.empty((0, 3))))
                except (ValueError, FloatingPointError):
                    continue
                if (np.any(a_v < relative_volume*vt0[ti])
                        or np.any(b_v < relative_volume*vw0[wi])
                        or np.any(np.abs(b_h/h0[wi]-1) > layer_change)):
                    continue
                good_t = not len(ti) or _dominates(a_q, qt[ti])
                good_w = not len(wi) or _dominates(b_q, qw[wi])
                improved = ((len(ti) and a_q.min() > qt[ti].min()+1e-12)
                            or (len(wi) and b_q.min() > qw[wi].min()+1e-12))
                if not (good_t and good_w and improved):
                    continue
                # Preserve the volume of each material in the mixed mesh.
                valid = True
                for r in np.unique(np.r_[tr[ti], wr[wi]]):
                    delta = ((a_v-vt[ti])[tr[ti] == r].sum()
                             + (b_v-vw[wi])[wr[wi] == r].sum())
                    initial = vt0[tr == r].sum()+vw0[wr == r].sum()
                    if abs(delta) > 1e-11*initial:
                        valid = False
                if not valid:
                    continue
                x[a] = local_x[i]
                vt[ti], qt[ti], vw[wi], qw[wi] = a_v, a_q, b_v, b_q
                accepted += 1
                progress += 1
                break
        if not progress or attempted >= max_moves:
            break
    # Independent full validation rather than trusting cached local metrics.
    geometry = verify_geometry(base, x, t, w, tr, wr,
                               relative_volume=relative_volume, layer_change=layer_change)
    return x, {"format": 1, "attempted": attempted, "accepted": accepted, **geometry}


def verify_geometry(points, candidate, tets, wedges, tet_regions, wedge_regions, *,
                    relative_volume=.05, layer_change=.2):
    """Recheck a completed candidate without repeating the relocation algorithm."""
    base,t,w,tr,wr = _arrays(points,tets,wedges,tet_regions,wedge_regions)
    x,_,_,_,_ = _arrays(candidate,t,w,tr,wr)
    if x.shape != base.shape:
        raise ValueError("mixed coordinate count changed")
    relative_volume = number(relative_volume,"relative_volume")
    layer_change = number(layer_change,"layer_change")
    if relative_volume>1 or layer_change>.5:
        raise ValueError("invalid mixed geometry guards")
    vt0,qt0 = _metrics(base,t)
    vw0,qw0,h0 = _wedge_quality(base,w)
    av,aq = _metrics(x,t)
    bv,bq,bh = _wedge_quality(x,w)
    ids = sorted(_locked(t,w,tr,wr))
    if (not np.array_equal(base[ids],x[ids])
            or np.any(av<relative_volume*vt0) or np.any(bv<relative_volume*vw0)
            or np.any(np.abs(bh/h0-1)>layer_change)):
        raise ValueError("mixed final geometry violates fixed-node or layer guard")
    for r in np.unique(np.r_[tr,wr]):
        tm,wm=tr==r,wr==r
        before=vt0[tm].sum()+vw0[wm].sum()
        after=av[tm].sum()+bv[wm].sum()
        if (abs(after-before)>1e-10*before
                or not _dominates(aq[tm],qt0[tm])
                or not _dominates(bq[wm],qw0[wm])):
            raise ValueError("mixed final material volume or quality degraded")
    return {"moved_nodes":int(np.count_nonzero(np.any(x!=base,axis=1))),
            "locked_nodes":len(ids),"tet_min_before":float(qt0.min()),
            "tet_min_after":float(aq.min()),"wedge_min_before":float(qw0.min()),
            "wedge_min_after":float(bq.min()),
            "max_relative_layer_change":float(np.max(np.abs(bh/h0-1)))}
