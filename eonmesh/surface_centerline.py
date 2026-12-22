"""Local edge lengths on the lumen wall from centerline segments in recipe units."""

from types import SimpleNamespace

import numpy as np

from .schema import WALL, keys, number, vector


def settings(spec):
    keys(spec, ("samples_per_diameter",), ("mode", "spacing", "paths"))
    samples = number(spec["samples_per_diameter"], "centerline.samples_per_diameter")
    mode = spec.get("mode", "radius")
    if samples < 1 or mode not in ("radius", "distance"):
        raise ValueError(
            "expected samples_per_diameter >= 1 and centerline mode radius or distance"
        )
    if ("paths" in spec) == ("spacing" in spec):
        raise ValueError("surface centerline requires either paths or spacing")
    if "spacing" in spec:
        number(spec["spacing"], "centerline.spacing")
        return samples, mode, None

    paths = spec["paths"]
    if not isinstance(paths, list) or not paths:
        raise ValueError("expected at least one centerline path")
    segments = []
    for path in paths:
        keys(path, ("points",), ("radii",))
        xyz = path["points"]
        if not isinstance(xyz, list) or len(xyz) < 2:
            raise ValueError("each centerline path requires at least two points")
        p = np.array([vector(v, "centerline point") for v in xyz])
        if (p[1:] == p[:-1]).all(axis=1).any():
            raise ValueError("repeated consecutive centerline points")
        if mode == "radius" or "radii" in path:
            raw = path.get("radii")
            if not isinstance(raw, list) or len(raw) != len(p):
                raise ValueError("expected one centerline radius for each point")
            r = np.array([number(v, "centerline radius") for v in raw])
        else:
            r = np.zeros(len(p))
        # No implied segment between different branches.
        segments.append((p[:-1], p[1:], r[:-1], r[1:]))
    return samples, mode, tuple(np.concatenate(values) for values in zip(*segments))


class WallSizing:
    def __init__(self, points, faces, tags, cfg):
        self.low, self.high = cfg["min_size"], cfg["max_size"]
        self.samples, self.mode, segments = settings(cfg["centerline"])
        if not np.any(tags == WALL):
            raise ValueError("centerline sizing requires a wall tagged 3")
        if segments is None:
            from .centerline import extract

            # The existing extractor needs only the labelled closed surface.
            # Use scale 1 because both queries and recipes use the input units.
            domain = SimpleNamespace(points=points, faces=faces, tags=tags)
            options = dict(
                spacing=cfg["centerline"]["spacing"],
                min_size=self.low,
                max_size=self.high,
                samples_per_diameter=self.samples,
            )
            lines = extract(domain, options, 1.0)
            a, b = lines.edges.T
            segments = lines.points[a], lines.points[b], lines.radius[a], lines.radius[b]
        self.start, end, self.r0, self.r1 = segments
        self.delta = end - self.start
        self.square = np.einsum("ij,ij->i", self.delta, self.delta)
        if not np.isfinite(self.square).all() or np.any(self.square <= 0):
            raise ValueError("invalid centerline segment length")

    def sample(self, xyz):
        """Project onto each finite segment. Tied branches use the smaller radius."""
        # Bound temporary storage even for long centerlines or large surface patches.
        result = np.empty(len(xyz))
        block = max(1, 65536 // len(self.start))
        for i in range(0, len(xyz), block):
            diff = xyz[i : i + block, None] - self.start
            t = np.einsum("bsi,si->bs", diff, self.delta) / self.square
            np.clip(t, 0, 1, out=t)
            diff -= t[:, :, None] * self.delta
            d2 = np.einsum("bsi,bsi->bs", diff, diff)
            nearest = d2.min(axis=1)
            if self.mode == "distance":
                r = np.sqrt(nearest)
            else:
                radii = (1 - t) * self.r0 + t * self.r1
                r = np.min(np.where(d2 == nearest[:, None], radii, np.inf), axis=1)
            if not np.isfinite(nearest).all() or not np.isfinite(r).all():
                raise ValueError("nonfinite centerline projection")
            result[i : i + block] = np.clip(r * (2 / self.samples), self.low, self.high)
        return result
