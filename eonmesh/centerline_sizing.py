"""Graded isotropic sizes for the protected junction refinement pass."""
import numpy as np

from .config import keys, number


class CenterlineSizing:
    """Piecewise linear targets along paths with a bounded spatial growth rate."""

    def __init__(self, paths, radii, locations, options):
        keys(options, ("min_size", "max_size", "samples_per_diameter"),
             ("growth", "max_turn", "junction_factor"))
        self.minimum = number(options["min_size"], "min_size")
        self.maximum = number(options["max_size"], "max_size")
        samples = number(options["samples_per_diameter"], "samples_per_diameter")
        self.growth = number(options.get("growth", .3), "growth")
        turn = number(options.get("max_turn", .3), "max_turn")
        factor = number(options.get("junction_factor", .65), "junction_factor")
        if self.minimum > self.maximum or factor > 1 or turn > np.pi or self.growth > 1:
            raise ValueError("invalid centerline sizing bounds")

        starts, ends, first, last = [], [], [], []
        for tag in sorted(paths):
            path = paths[tag]
            delta = np.diff(path, axis=0)
            length = np.linalg.norm(delta, axis=1)
            if not np.isfinite(length).all() or np.any(length <= 0):
                raise ValueError("invalid centerline sizing segment")
            direction = delta / length[:, None]
            # Turning angle divided by the dual arc length estimates curvature.
            angle = np.arctan2(np.linalg.norm(np.cross(direction[:-1], direction[1:]), axis=1),
                               np.sum(direction[:-1]*direction[1:], axis=1))
            limit = np.full_like(angle, np.inf)
            np.divide(turn*.5*(length[:-1]+length[1:]), angle, out=limit, where=angle > 0)
            target = 2.*radii[tag]/samples
            target[1:-1] = np.minimum(target[1:-1], limit)
            target = np.clip(target, self.minimum, self.maximum)
            starts.append(path[:-1])
            ends.append(path[1:])
            first.append(target[:-1])
            last.append(target[1:])

        self.start = np.concatenate(starts)
        diff = np.concatenate(ends)-self.start
        self.length = np.linalg.norm(diff, axis=1)
        self.unit = diff/self.length[:, None]
        self.h = np.concatenate(first)
        self.slope = (np.concatenate(last)-self.h)/self.length
        self.junctions = np.asarray([locations[k] for k in sorted(locations)]).reshape(-1,3)
        self.remaining = 20000000
        self.junction_sizes = np.maximum(self.minimum, factor*self._base(self.junctions))
        self.report = dict(min_size_m=self.minimum, max_size_m=self.maximum,
                           samples_per_diameter=samples, growth=self.growth,
                           max_turn_rad=turn, junction_factor=factor,
                           junction_sizes_m=self.junction_sizes.tolist())

    def _base(self, points):
        # Minimize h0 + slope*s + growth*distance(x, start+s*unit)
        # on each segment. Steep slopes select the smaller endpoint.
        self.remaining -= len(points)*len(self.start)
        if self.remaining < 0:
            raise ValueError("centerline size field work budget exceeded")
        g, m = self.growth, self.slope
        interior = np.abs(m) < g
        shift = np.zeros_like(m)
        ratio = m[interior]/g
        shift[interior] = ratio/np.sqrt((1-ratio)*(1+ratio))
        result = np.empty(len(points))
        batch = max(1, 100000//len(self.start))
        for i in range(0, len(points), batch):
            delta = points[i:i+batch, None, :] - self.start
            along = np.sum(delta*self.unit, axis=2)
            normal = np.linalg.norm(delta-along[:,:,None]*self.unit, axis=2)
            s = np.where(interior, along-normal*shift, np.where(m < 0, self.length, 0.))
            s = np.clip(s, 0., self.length)
            values = self.h + m*s + g*np.hypot(normal, along-s)
            result[i:i+batch] = np.min(values, axis=1)
        return result

    def sample(self, points):
        result = self._base(points)
        for center, size in zip(self.junctions, self.junction_sizes):
            result = np.minimum(result, size+self.growth*np.linalg.norm(points-center, axis=1))
        if not np.isfinite(result).all():
            raise ValueError("nonfinite centerline size field")
        return np.clip(result, self.minimum, self.maximum)
