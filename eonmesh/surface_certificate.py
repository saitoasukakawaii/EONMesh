"""Portable subdivision evidence for a directed triangulated surface bound.

Version 1 stores batches in depth-first traversal order. An integer for each
patch encodes five times its chosen target index plus 0 for a leaf, 1 for a
midpoint split or 2..4 for a cut across the two sides at corner 0..2.
The latter uses two additional numbers in [0,1]. No child connectivity,
nearest-face tree, or claimed distance is trusted when replaying.
"""

import numpy as np

from .surface_distance import _BATCH, _EPS, _frame, _partition, _to_triangle
from .surface_match import Match

FIELDS = ("nodes", "cuts", "faces", "pair")


class Recorder:
    def __init__(self):
        self.nodes = []
        self.cuts = []
        self.faces = self.pair = None

    def witness(self, i, j, a, b):
        self.faces = np.array([i, j], dtype=np.int64)
        self.pair = np.array([a, b], dtype=float)

    def add(self, chosen, kind, ratio):
        self.nodes.append(chosen.astype(np.int64) * 5 + kind)
        self.cuts.append(ratio)

    def arrays(self):
        return dict(
            nodes=np.concatenate(self.nodes),
            cuts=np.concatenate(self.cuts),
            faces=self.faces,
            pair=self.pair,
        )


def _distance(point, xyz):
    """Distance to the union using plane half-spaces and all closed segments."""
    minimum = np.inf
    for k in range(0, len(xyz), _BATCH):
        x = xyz[k : k + _BATCH]
        a, b, c = x.transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n, axis=1)
        if np.any(length <= 0):
            raise ValueError("degenerate surface certificate face")
        n /= length[:, None]
        inside = np.ones(len(x), dtype=bool)
        for u, v in ((a, b), (b, c), (c, a)):
            e = v - u
            r = point - u
            inside &= (np.cross(n, e) * r).sum(axis=1) >= 0
            t = np.clip((r * e).sum(axis=1) / (e * e).sum(axis=1), 0, 1)
            minimum = min(minimum, np.linalg.norm(r - t[:, None] * e, axis=1).min())
        if inside.any():
            minimum = min(minimum, np.abs(((point - a) * n).sum(axis=1)[inside]).min())
    return float(minimum)


def _witness(a, b, faces, pair, origin, span, match):
    if (
        faces.shape != (2,)
        or faces.dtype.kind != "i"
        or faces.min() < 0
        or faces[0] >= len(a)
        or faces[1] >= len(b)
        or pair.shape != (2, 3)
        or pair.dtype != np.float64
        or not np.isfinite(pair).all()
        or np.max(np.abs(pair)) > 2
    ):
        raise ValueError("invalid surface witness arrays")
    i, j = faces
    p, q = pair
    if _distance(p, a[i : i + 1]) > 1e-12 or _distance(q, b[j : j + 1]) > 1e-12:
        raise ValueError("surface witness lies outside its triangle")
    if match is not None:
        allowed = match.angles(i, slice(None)) <= match.threshold
        if not allowed[j]:
            raise ValueError("surface witness violates normal match")
        b = b[allowed]
    d = _distance(p, b)
    if abs(d - np.linalg.norm(p - q)) > 1e-12:
        raise ValueError("surface witness misses the nearest point")
    return dict(
        distance_m=float(d * span),
        source_triangle=int(i),
        target_triangle=int(j),
        source_point_m=(p * span + origin).tolist(),
        target_point_m=(q * span + origin).tolist(),
    )


def replay(source, target, arrays, limit, controls, *, angles=None):
    """Reconstruct ancestry and return an independently checked bound per root."""
    p, f = source
    q, g = target
    origin, span = _frame(p, f, q, g)
    a = (p[f] - origin) / span
    b = (q[g] - origin) / span
    nodes = arrays["nodes"]
    cuts = arrays["cuts"]
    if (
        nodes.ndim != 1
        or nodes.dtype.kind != "i"
        or not len(a) <= len(nodes) <= controls["max_patches"]
        or nodes.min() < 0
        or nodes.max() >= len(b) * 5
        or cuts.ndim != 2
        or cuts.shape[1] != 2
        or cuts.dtype != np.float64
        or len(cuts) > len(nodes)
        or not np.isfinite(cuts).all()
        or np.any(cuts < 0)
        or np.any(cuts > 1)
    ):
        raise ValueError("invalid surface certificate cut or target index")
    match = Match(a, b, controls) if "max_match_angle_deg" in controls else None
    if match is not None:
        if angles is None:
            angles = np.zeros(len(a))
        else:
            angles.fill(0.0)
    witness = _witness(a, b, arrays["faces"], arrays["pair"], origin, span, match)
    upper = np.full(len(a), -np.inf)
    pos = cut = deepest = leaves = 0

    def visit(x, owners, depth, prior, prior_angle):
        nonlocal pos, cut, deepest, leaves
        if depth > controls["max_depth"] or pos + len(x) > len(nodes):
            raise ValueError("surface certificate truncated or too deep")
        deepest = max(deepest, depth)
        chosen, kind = np.divmod(nodes[pos : pos + len(x)], 5)
        pos += len(x)
        n = int((kind >= 2).sum())
        if cut + n > len(cuts):
            raise ValueError("missing surface certificate cut")
        ratio = cuts[cut : cut + n]
        cut += n
        val, _ = _to_triangle(x, b[chosen])
        candidate = (val + _EPS) * span
        bound = np.minimum(prior, candidate)
        if not np.isfinite(bound).all():
            raise ValueError("nonfinite surface certificate bound")
        leaf = kind == 0
        angle = None
        if match is not None:
            current = match.angles(owners, chosen)
            if np.any(current > match.threshold):
                raise ValueError("surface cover violates normal match")
            # The face used by an ancestor can supply the better bound.
            # Associate the normal of that same triangle with this leaf.
            angle = np.where(prior < candidate, prior_angle, current)
            np.maximum.at(angles, owners[leaf], angle[leaf])
        leaves += int(leaf.sum())
        np.maximum.at(upper, owners[leaf], bound[leaf])
        for idx, children in _partition(x, kind, ratio):
            parent = np.repeat(idx, children.shape[1])
            sub = children.reshape(-1, 3, 3)
            for k in range(0, len(parent), _BATCH):
                rows = parent[k : k + _BATCH]
                visit(
                    sub[k : k + _BATCH],
                    owners[rows],
                    depth + 1,
                    bound[rows],
                    angle[rows] if match is not None else None,
                )

    for k in range(0, len(a), _BATCH):
        x = a[k : k + _BATCH]
        visit(x, np.arange(k, k + len(x)), 0, np.inf, 0.0)
    if pos != len(nodes) or cut != len(cuts) or not np.isfinite(upper).all():
        raise ValueError("surface certificate has unused data or uncovered faces")
    margin = 1e-12 * span
    face = witness["source_triangle"]
    peak = witness["distance_m"]
    if peak > upper[face] + margin:
        raise ValueError("surface witness contradicts its face bound")
    upper[face] = max(upper[face], peak)
    maximum = float(upper.max())
    if maximum > limit + margin:
        raise ValueError("surface certificate exceeds deviation limit")
    if "max_uncertainty" in controls and maximum - peak > controls["max_uncertainty"] + margin:
        raise ValueError("surface certificate exceeds distance uncertainty")
    report = dict(
        witness=witness,
        upper_bound_m=maximum,
        uncertainty_m=maximum - peak,
        upper_triangle=int(upper.argmax()),
        roundoff_allowance_m=margin,
        root_faces=len(a),
        patches=pos,
        leaves=leaves,
        deepest_subdivision=deepest,
    )
    if match is not None:
        report.update(
            max_match_angle_deg=match.angle,
            maximum_assigned_angle_deg=float(angles.max()),
            angle_triangle=int(angles.argmax()),
        )
    return upper, report
