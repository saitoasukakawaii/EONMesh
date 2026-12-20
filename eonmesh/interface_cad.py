"""Generate bounded, trimmed OCC candidates for shared FSI column roots."""

import numpy as np

from . import cad_patches
from .schema import WALL


def features(wall, entities, work):
    faces = {int(root): set() for root in work}
    for tri, tag in zip(wall.tolist(), entities.tolist()):
        for root in tri:
            if root in faces:
                faces[root].add(tag)
    return {k: sorted(v) for k, v in faces.items() if 1 <= len(v) <= 2}


def _curve(model, faces, point, tol):
    def edges(f):
        return {
            abs(tag)
            for dim, tag in model.getBoundary([(2, f)], combined=False, oriented=False)
            if dim == 1
        }

    shared = edges(faces[0]) & edges(faces[1])
    if len(shared) != 1:
        return
    curve = next(iter(shared))
    uv = model.getParametrization(1, curve, point)
    lo, hi = model.getParametrizationBounds(1, curve)
    if np.linalg.norm(model.getValue(1, curve, uv) - point) > tol or not lo[0] < uv[0] < hi[0]:
        return
    return curve, float(uv[0]), float(lo[0]), float(hi[0])


def _candidates(model, faces, point, limit, tol):
    if len(faces) == 2:
        curve = _curve(model, faces, point, tol)
        if curve is None:
            return
        edge, u, lo, hi = curve
        length = np.linalg.norm(model.getDerivative(1, edge, [u]))
        if length < tol:
            return
        for factor in (0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.98):
            for v in (u - limit * factor / length, u + limit * factor / length):
                if lo < v < hi:
                    yield model.getValue(1, edge, [v])
    else:
        face = faces[0]
        uv = np.asarray(model.getParametrization(2, face, point))
        if np.linalg.norm(model.getValue(2, face, uv) - point) > tol:
            return
        jac = np.asarray(model.getDerivative(2, face, uv)).reshape(2, 3)
        if np.linalg.matrix_rank(jac) != 2:
            return
        q, _ = np.linalg.qr(jac.T)
        mapping = np.linalg.pinv(jac.T) @ q
        theta = np.arange(16) * np.pi / 8
        step = np.stack([np.cos(theta), np.sin(theta)], axis=1) @ mapping.T
        params = np.vstack(
            [uv + factor * limit * step for factor in (0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.98)]
        )
        values = model.getValue(2, face, params.ravel()).reshape(-1, 3)
        for value, param in zip(values, params):
            if model.isInside(2, face, param, parametric=True) == 1:
                yield value


def candidates(model, points, scale, assigned, limit, tol):
    ids = []
    candidates = []
    for root, faces in assigned.items():
        p = points[root] / scale
        for q in _candidates(model, faces, p, limit, tol):
            if tol < np.linalg.norm(q - p) <= limit:
                ids.append(root)
                candidates.append(q * scale)
    return np.array(ids, dtype=np.int64), np.asarray(candidates, dtype=float).reshape(-1, 3)


def pinned(points, wall, entities, profiles, limit):
    """Keep the geodesic seed stable when nearby centroids exchange order."""
    locked = np.zeros(len(points), bool)
    for profile, _ in profiles:
        if "geodesic" not in profile:
            continue
        allowed = (
            wall if "surfaces" not in profile else wall[np.isin(entities, profile["surfaces"])]
        )
        centers = points[allowed].mean(axis=1)
        d = np.linalg.norm(centers - profile["geodesic"]["center"], axis=1)
        locked[allowed[d <= d.min() + 2 * limit]] = True
    return locked


class Samples:
    """Sample the already loaded OCC model. Never retain a live CAD handle."""

    def __init__(self, settings):
        self.limit = settings["interface"]["max_slide"]
        self.patches = settings["patches"]

    def prepare(self, model, surfaces, profiles, scale):
        points, tri, tags, entities = surfaces
        ids, wall = np.unique(tri[tags == WALL], return_inverse=True)
        wall = wall.reshape(-1, 3)
        xyz = points[ids]
        entities = entities[tags == WALL]
        layout = cad_patches.plan(xyz, wall, entities, profiles)
        requested = np.isin(layout.zone, self.patches)
        requested &= ~pinned(xyz, wall, entities, profiles, self.limit)
        assigned = features(wall, entities, np.flatnonzero(requested))
        self.points = xyz * scale
        self.ids, self.targets = candidates(
            model, self.points, scale, assigned, self.limit, 1.0e-8 / scale
        )

    def select(self, points, work):
        if not np.array_equal(self.points, points[: len(self.points)]):
            raise ValueError("CAD samples no longer match the shared wall")
        use = np.isin(self.ids, work)
        return self.ids[use], self.targets[use]


def check_projection(model, original, samples, scale, *, tolerance_m=1.0e-8):
    """Independently project recorded endpoints on the original trimmed CAD model."""
    surface_error = curve_error = 0.0
    seams = 0
    for sample in samples:
        point = np.asarray(sample["point_m"]) / scale
        faces = sample["faces"]
        for face in faces:
            closest, _ = model.getClosestPoint(2, face, point)
            uv = model.getParametrization(2, face, point)
            error = np.linalg.norm(closest - point) * scale
            if not error <= tolerance_m or model.isInside(2, face, uv, parametric=True) != 1:
                raise ValueError("interface sample outside trimmed CAD face")
            surface_error = max(surface_error, float(error))
        if len(faces) == 2:
            seams += 1
            curve = _curve(model, faces, original[sample["root"]] / scale, tolerance_m / scale)
            if curve is None:
                raise ValueError("missing CAD seam")
            closest, _ = model.getClosestPoint(1, curve[0], point)
            error = np.linalg.norm(closest - point) * scale
            if not error <= tolerance_m:
                raise ValueError("interface sample outside CAD seam")
            curve_error = max(curve_error, float(error))
    return dict(
        moved=len(samples),
        on_curve=seams,
        max_surface_error_m=surface_error,
        max_curve_error_m=curve_error,
    )
