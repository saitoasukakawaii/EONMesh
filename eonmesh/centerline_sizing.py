"""Graded isotropic sizes for the protected junction refinement pass."""
from collections import deque

import numpy as np

from .config import keys, number


def _upstream_max(distance, radii, window):
    """Rolling maximum over a physical arc-length window, including this knot."""
    result = np.empty_like(radii)
    active = deque()
    for i, r in enumerate(radii):
        while active and distance[i]-distance[active[0]] > window:
            active.popleft()
        while active and radii[active[-1]] <= r:
            active.pop()
        active.append(i)
        result[i] = radii[active[0]]
    return result


def _narrowings(tag, lengths, radii, options):
    distance = np.r_[0., np.cumsum(lengths)]
    window, threshold, factor = options
    left = _upstream_max(distance, radii, window)
    right = _upstream_max(-distance[::-1], radii[::-1], window)[::-1]
    reference = np.minimum(left, right)
    drop = (reference-radii)/reference
    selected = drop >= threshold
    changes = np.flatnonzero(np.diff(np.r_[False, selected, False]))
    events = []
    for first, end in changes.reshape(-1, 2):
        i = int(first + np.argmax(drop[first:end]))
        events.append(dict(outlet=int(tag), first=int(first), last=int(end-1), peak=i,
                           arc_m=float(distance[i]), radius_m=float(radii[i]),
                           reference_m=float(reference[i]), relative_drop=float(drop[i])))
    return np.where(selected, factor, 1.), events


class CenterlineSizing:
    """Piecewise linear targets along paths with a bounded spatial growth rate."""

    def __init__(self, paths, radii, locations, options):
        keys(options, ("min_size", "max_size", "samples_per_diameter"),
             ("growth", "max_turn", "junction_factor", "narrowing"))
        narrowing = options.get("narrowing")
        events = []
        if narrowing is not None:
            keys(narrowing, ("window", "min_drop", "factor"))
            narrowing = tuple(number(narrowing[key], key) for key in ("window", "min_drop", "factor"))
            if narrowing[1] >= 1 or narrowing[2] > 1:
                raise ValueError("invalid narrowing controls")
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
            if narrowing is not None:
                weights, found = _narrowings(tag, length, radii[tag], narrowing)
                events.extend(found)
                target *= weights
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

        if narrowing is not None:
            self.report.update(narrowings=events, narrowing_window_m=narrowing[0],
                               narrowing_min_drop=narrowing[1], narrowing_factor=narrowing[2])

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
