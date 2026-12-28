"""Planar section meshing by visible diagonals, front offsets and strip interpolation."""

from functools import lru_cache

import numpy as np

from .layers import fractions
from .schema import keys, number


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _norm(a):
    return np.linalg.norm(a, axis=-1)


def _points(raw, minimum, maximum):
    x = np.asarray(raw)
    if (
        x.ndim != 2
        or x.shape[1] != 2
        or not minimum <= len(x) <= maximum
        or x.dtype.kind not in "fiu"
        or not np.isfinite(x).all()
        or len(np.unique(x, axis=0)) != len(x)
    ):
        raise ValueError("invalid planar section vertices")
    return x.astype(float)


def _area(poly):
    x = poly - poly[:1]
    return float(_cross(x, np.roll(x, -1, axis=0)).sum() / 2)


def _test_segment(a, b, c, d, tol):
    def side(x, y, z):
        delta = (y[0] - x[0]) * (z[1] - x[1]) - (y[1] - x[1]) * (z[0] - x[0])
        return 1 if delta > tol else -1 if delta < -tol else 0

    if any(max(a[k], b[k]) < min(c[k], d[k]) or max(c[k], d[k]) < min(a[k], b[k]) for k in (0, 1)):
        return False
    return side(a, b, c) * side(a, b, d) <= 0 and side(c, d, a) * side(c, d, b) <= 0


def _inside(p, xy):
    a, b = xy, np.roll(xy, -1, axis=0)
    cut = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
    x = a[cut, 0] + (b[cut, 0] - a[cut, 0]) * (p[1] - a[cut, 1]) / (b[cut, 1] - a[cut, 1])
    return bool(np.count_nonzero(x > p[0]) % 2)


def validate_loop(xy):
    scale = np.ptp(xy, axis=0).max()
    tol = 1e-13 * scale**2
    d = np.roll(xy, -1, axis=0) - xy
    prev = np.roll(d, 1, axis=0)
    if (
        not np.isfinite(scale)
        or _area(xy) <= tol
        or np.min(_norm(d)) <= scale * 1e-12
        or ((np.abs(_cross(prev, d)) <= tol) & ((prev * d).sum(axis=1) < 0)).any()
    ):
        raise ValueError("section loop must be simple and counterclockwise")
    ring = xy.tolist()
    n = len(ring)
    from .lumen_path import _boxes, _candidates

    ends = np.roll(xy, -1, axis=0)
    low, high = np.minimum(xy, ends), np.maximum(xy, ends)
    tree = _boxes(low, high, np.arange(n))
    for i in range(n):
        for j in _candidates(tree, low[i], high[i], low, high):
            if (
                j > i + 1
                and (j + 1) % n != i
                and _test_segment(ring[i], ring[(i + 1) % n], ring[j], ring[(j + 1) % n], tol)
            ):
                raise ValueError("self-intersecting section loop")
    return tol


def _visible(xy):
    tol = validate_loop(xy)
    poly = xy.tolist()
    n = len(poly)
    ok = np.eye(n, dtype=bool)
    for a in range(n):
        for b in range(a + 1, n):
            legal = b == a + 1 or (a == 0 and b == n - 1)
            if not legal:
                if any(
                    _test_segment(poly[a], poly[b], poly[j], poly[(j + 1) % n], tol)
                    for j in range(n)
                    if j not in (a, b) and (j + 1) % n not in (a, b)
                ):
                    continue
                legal = _inside((xy[a] + xy[b]) / 2, xy)
            ok[a, b] = ok[b, a] = legal
    return ok


def quality(x):
    """Signed corner sine and local two-edge ratio. Reject reflex quadrilaterals."""
    d = np.roll(x, -1, axis=1) - x
    prev = np.roll(d, 1, axis=1)
    det = _cross(prev, d)
    den = (d * d + prev * prev).sum(axis=2)
    if not np.isfinite(den).all() or (den <= 0).any():
        raise ValueError("degenerate planar element")
    return (2 * det / den).min(axis=1), det.min(axis=1)


def _decompose(xy, arity):
    """Dynamic program for the maximum worst-corner partition of a simple loop."""
    ok = _visible(xy)
    n = len(xy)
    if arity == 4 and n % 2:
        raise ValueError("a quadrangulation without new vertices needs an even loop")
    if n > 96:
        raise ValueError("recursive section limited to 96 input vertices")
    scores = np.full((n, n), -np.inf)
    parts = {}
    for a in range(n - 1):
        scores[a, a + 1] = 1.0
    for size in range(arity - 1, n, arity - 2):
        for a in range(0, n - size):
            b = a + size
            if not ok[a, b]:
                continue
            candidates = []
            for i in range(a + 1, b, arity - 2):
                if scores[a, i] <= 0:
                    continue
                if arity == 3:
                    if scores[i, b] > 0:
                        candidates.append((a, i, b))
                else:
                    for j in range(i + 1, b, 2):
                        if scores[i, j] > 0 and scores[j, b] > 0:
                            candidates.append((a, i, j, b))
            if not candidates:
                continue
            trial = np.asarray(candidates)
            q, _ = quality(xy[trial])
            worst = np.minimum(q, scores[trial[:, :-1], trial[:, 1:]].min(axis=1))
            k = int(np.argmax(worst))
            if worst[k] > 1.0e-10:
                scores[a, b] = worst[k]
                parts[a, b] = candidates[k]
    if (0, n - 1) not in parts:
        raise ValueError("loop cannot be partitioned into positive elements with this method")
    result = []

    def visit(i, j):
        if i + 1 == j:
            return
        f = parts[i, j]
        result.append(f)
        for a, b in zip(f, f[1:]):
            visit(a, b)

    visit(0, n - 1)
    return result


def _paired(xy, threshold):
    """Maximum-cardinality matching on the dual tree, then maximize paired quality."""
    triangles = _decompose(xy, 3)
    connected = [[] for _ in triangles]
    edges = {}
    pair = {}
    for i, f in enumerate(triangles):
        for k, b in enumerate(f):
            a = f[k - 1]
            if (b, a) in edges:
                j, c = edges[b, a]
                connected[j].append(i)
                connected[i].append(j)
                q = (a, c, b, f[(k + 1) % 3])
                score = float(quality(xy[np.array([q])])[0][0])
                if score >= threshold:
                    pair[min(i, j), max(i, j)] = (score, q)
            edges[a, b] = (i, f[(k + 1) % 3])

    @lru_cache(None)
    def match(i, parent, busy):
        children = [j for j in connected[i] if j != parent]
        best = None
        for k in [None] + ([] if busy else children):
            key = None if k is None else (min(i, k), max(i, k))
            if key is not None and key not in pair:
                continue
            links = [] if key is None else [key]
            value = 0.0 if key is None else pair[key][0]
            for j in children:
                _, score, which = match(j, i, j == k)
                value += score
                links.extend(which)
            trial = (len(links), value, links)
            if best is None or trial[:2] > best[:2]:
                best = trial
        return best

    _, _, links = match(0, -1, False)
    used = {k for edge in links for k in edge}
    return [pair[key][1] for key in links] + [f for i, f in enumerate(triangles) if i not in used]


def _offset(p, h):
    d = np.roll(p, -1, axis=0) - p
    n = d[:, [1, 0]] * [-1.0, 1.0] / _norm(d)[:, None]
    a = np.roll(n, 1, axis=0)
    den = 1.0 + (n * a).sum(axis=1)
    if den.min() <= 1e-8:
        raise ValueError("unresolved paving corner")
    q = p + (n + a) * (h / den)[:, None]
    validate_loop(q)
    if not all(_inside(x, p) for x in q):
        raise ValueError("paving front exceeds the original loop")
    return q


def _quadrangulate(p, faces, layer):
    points = p.tolist()
    mids = {}
    quads = []
    levels = []
    for f, k in zip(faces, layer, strict=True):
        center = len(points)
        points.append(p[list(f)].mean(axis=0).tolist())
        half = []
        for a, b in zip(f, f[1:] + f[:1]):
            edge = (min(a, b), max(a, b))
            if edge not in mids:
                mids[edge] = len(points)
                points.append(((p[a] + p[b]) / 2).tolist())
            half.append(mids[edge])
        for i, v in enumerate(f):
            quads.append((v, half[i], center, half[i - 1]))
            levels.append(k)
    return np.asarray(points), quads, levels


def _path(x, divisions):
    raw = _points(x, 2, 4000)
    s = np.r_[0.0, np.cumsum(_norm(np.diff(raw, axis=0)))]
    at = np.linspace(0, s[-1], divisions + 1)
    return np.column_stack([np.interp(at, s, col) for col in raw.T])


def _strip(cfg):
    keys(cfg, ("lower_mm", "upper_mm", "along", "across"), ("growth", "orthogonal"))
    n, m = cfg["along"], cfg["across"]
    orth = cfg.get("orthogonal", False)
    if (
        type(n) is not int
        or type(m) is not int
        or type(orth) is not bool
        or not 1 <= n <= 5000
        or not 1 <= m <= 1000
        or (n + 1) * (m + 1) > 200000
        or (orth and m < 3)
    ):
        raise ValueError("invalid strip dimensions or orthogonal control")
    a, b = _path(cfg["lower_mm"], n), _path(cfg["upper_mm"], n)
    f = fractions(m, cfg.get("growth", 1.0))
    grid = a + f[:, None, None] * (b - a)
    grid[-1] = b
    if orth:

        def normal(q):
            d = np.gradient(q, axis=0)
            return d[:, [1, 0]] * [-1.0, 1.0] / _norm(d)[:, None]

        length = _norm(b - a)[:, None]
        start = a + length * f[1] * normal(a)
        end = b - length * (1.0 - f[-2]) * normal(b)
        eta = (f[1:-1] - f[1]) / (f[-2] - f[1])
        grid[1:-1] = start + eta[:, None, None] * (end - start)
    ids = np.arange(grid.size // 2).reshape(m + 1, n + 1)
    boundary = np.r_[ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]]
    start = ids[:-1, :-1].ravel()
    faces = (start[:, None] + [0, 1, n + 2, n + 1]).tolist()
    return (
        grid.reshape(-1, 2),
        [tuple(f) for f in faces],
        boundary,
        np.repeat(np.arange(1, m + 1), n),
    )


def generate(cfg):
    keys(cfg, (), ("boundary_mm", "method", "pave_mm", "pair_min_quality", "strip", "min_quality"))
    threshold = number(cfg.get("min_quality", 0.01), "min_quality")
    if "strip" in cfg:
        keys(cfg, ("strip",), ("min_quality",))
        p, faces, loop, layer = _strip(cfg["strip"])
    else:
        keys(cfg, ("boundary_mm",), ("method", "pave_mm", "pair_min_quality", "min_quality"))
        p = _points(cfg["boundary_mm"], 3, 96)
        loop = np.arange(len(p))
        validate_loop(p)
        method = cfg.get("method", "pair")
        steps = cfg.get("pave_mm", [])
        if (
            method not in ("pair", "recursive", "subdivide", "triangles")
            or not isinstance(steps, list)
            or len(steps) > 100
        ):
            raise ValueError("invalid section meshing controls")
        base = 0
        faces, layer = [], []
        for k, h in enumerate(steps, 1):
            n = len(loop)
            front = _offset(p[base:], number(h, "paving width"))
            p = np.vstack((p, front))
            for j in range(n):
                a, b = base + j, base + (j + 1) % n
                faces.append((a, b, b + n, a + n))
                layer.append(k)
            base += n
        target = number(cfg.get("pair_min_quality", 0.2), "pair_min_quality")
        if method == "pair":
            inner = _paired(p[base:], target)
        else:
            inner = _decompose(p[base:], 4 if method == "recursive" else 3)
        faces.extend(tuple(i + base for i in f) for f in inner)
        layer.extend([0] * len(inner))
        if method == "subdivide":
            p, faces, layer = _quadrangulate(p, faces, layer)
            skin = _skin(faces)
            loop = np.array(_loop(skin))
    if threshold > 1:
        raise ValueError("invalid profile quality limit")
    skin = _skin(faces)
    if set(skin) != set(zip(loop, np.roll(loop, -1))):
        raise ValueError("unexpected profile boundary")
    validate_loop(p[loop])
    q = np.empty(len(faces))
    area = np.zeros(len(faces))
    for width in (3, 4):
        mask = [i for i, f in enumerate(faces) if len(f) == width]
        if mask:
            x = p[np.asarray([faces[i] for i in mask])]
            q[mask] = quality(x)[0]
            z = x - x[:, :1]
            area[mask] = _cross(z, np.roll(z, -1, axis=1)).sum(axis=1) / 2
    if (
        not np.isfinite(p).all()
        or q.min() < threshold
        or (area <= 0).any()
        or not np.isclose(area.sum(), _area(p[loop]), rtol=1e-11, atol=0)
    ):
        raise ValueError("invalid profile quality, orientation or area")
    return p, faces, loop, np.asarray(layer, dtype=np.int32), q, area


def _skin(faces):
    edges = set()
    used = set()
    for f in faces:
        for i, j in zip(f, f[1:] + f[:1]):
            if (i, j) in used:
                raise ValueError("duplicate oriented profile edge")
            used.add((i, j))
            if (j, i) in edges:
                edges.remove((j, i))
            else:
                edges.add((i, j))
    return sorted(edges)


def _loop(edges):
    successor = dict(edges)
    out = [min(successor)]
    while len(out) < len(edges):
        out.append(successor[out[-1]])
    if len(set(out)) != len(out) or successor[out[-1]] != out[0]:
        raise ValueError("open or disconnected planar profile")
    return out
