"""Deterministic seeds and volume-integrated Lloyd iterations in a clipped Tet4 domain."""

import numpy as np

from .poly_clip import Cutter, measures
from .schema import keys, number


def settings(raw, n):
    cfg = dict(
        require_convergence=False,
        iterations=4,
        relaxation=1.0,
        relative_tolerance=1e-4,
        locked=[],
        region_weights={},
    )
    keys(raw, (), cfg)
    cfg.update(raw)
    ids = cfg["locked"]
    weights = cfg["region_weights"]
    if (
        type(cfg["iterations"]) is not int
        or not 0 <= cfg["iterations"] <= 100
        or type(cfg["require_convergence"]) is not bool
        or not 0 < number(cfg["relaxation"], "Lloyd relaxation") <= 1
        or not 0 <= number(cfg["relative_tolerance"], "Lloyd tolerance", positive=False) < 1
        or not isinstance(ids, list)
        or any(type(i) is not int or not 0 <= i < n for i in ids)
        or len(ids) != len(set(ids))
        or not isinstance(weights, dict)
        or any(
            not isinstance(k, str)
            or not k.isascii()
            or not k.isdecimal()
            or str(int(k)) != k
            or not 1 <= int(k) <= 2147483647
            or not 1e-12 <= number(v, "region weight") <= 1e12
            for k, v in weights.items()
        )
    ):
        raise ValueError("invalid Lloyd relaxation controls")
    return cfg


def seed(tet, mass, n):
    """Weighted farthest-point traversals of the actual tetrahedron centroids."""
    if not 1 <= n <= len(tet) or n * len(tet) > 30000000:
        raise ValueError("Voronoi site count exceeds tetrahedra or seeding budget")
    x = tet.mean(axis=1)
    score = mass.copy()
    nearest = np.full(len(x), np.inf)
    chosen = []
    for _ in range(n):
        i = int(score.argmax())
        if score[i] <= 0:
            raise ValueError("coincident tetrahedron centers in site generation")
        chosen.append(i)
        delta = x - x[i]
        nearest = np.minimum(nearest, np.einsum("ij,ij->i", delta, delta))
        score = mass * nearest
    return x[chosen]


def _weights(r, controls, source):
    if source is None:
        w = np.ones(len(r))
    else:
        raw = np.asarray(source)
        if (
            raw.dtype.kind not in "iuf"
            or raw.shape != r.shape
            or not np.isfinite(raw).all()
            or raw.min() < 1e-12
            or raw.max() > 1e12
        ):
            raise ValueError("expected a positive Voronoi weight per source tetrahedron")
        w = raw.astype(float)
    for label, v in controls["region_weights"].items():
        select = r == int(label)
        if not np.any(select):
            raise ValueError("absent material in Voronoi density")
        w[select] *= v
    return w / w.max()


def partition(p, t, r, a, tags, cfg, clip, weight):
    count = cfg.get("site_count", len(cfg.get("sites_m", [])))
    control = settings(cfg.get("lloyd", {}), count)
    w = _weights(r, control, weight)
    mass = a.volumes * w
    tet = p[t]
    sites = (
        seed(tet, mass, count) if "site_count" in cfg else np.asarray(cfg["sites_m"], dtype=float)
    )
    initial = sites.copy()
    movable = np.ones(len(sites), bool)
    movable[control["locked"]] = False
    origin = tet.mean(axis=(0, 1))
    size = np.ptp(p, axis=0).max()
    u = (tet - origin) / size
    # Exact integral of |x|^2 over each source tetrahedron in normalized coordinates.
    second = mass @ (((u**2).sum(axis=(1, 2)) + (u.sum(axis=1) ** 2).sum(axis=1)) / 20)
    steps = []
    total = 0
    for k in range(control["iterations"] + 1):
        cutter = Cutter(p, t, a, tags)
        policy = dict(cfg, sites_m=sites, max_plane_tests=cfg["max_plane_tests"] - total)
        parts, parent, bins, tests = clip(cutter, policy)
        total += tests
        vol, centers = measures(np.asarray(cutter.points), parts)
        error = np.max(np.abs(np.bincount(parent, weights=vol, minlength=len(t)) / a.volumes - 1))
        if not np.isfinite(error) or error > 1e-9:
            raise ValueError("Lloyd iteration does not cover the source")
        density = vol * w[parent]
        masses = np.bincount(bins, weights=density, minlength=count)
        used = masses > 0
        if np.any(movable & ~used):
            raise ValueError("empty movable Voronoi site")
        moment = np.zeros_like(sites)
        np.add.at(moment, bins, density[:, None] * (centers - origin) / size)
        loc = (sites - origin) / size
        avg = sites.copy()
        avg[used] = origin + size * moment[used] / masses[used, None]
        energy = second + (masses[:, None] * loc**2 - 2 * loc * moment).sum()
        mean_square = float(energy / mass.sum() * size**2)
        if (
            not np.isfinite(mean_square)
            or mean_square <= 0
            or (steps and mean_square > steps[-1]["mean_square_m2"] * (1 + 1e-9))
        ):
            raise ValueError("Lloyd mean squared distance did not decrease")
        displacement = (avg - sites) * movable[:, None]
        shift = float(np.linalg.norm(displacement, axis=1).max())
        steps.append(
            dict(
                step=k,
                mean_square_m2=mean_square,
                max_correction_m=shift,
                plane_tests=tests,
                source_error=float(error),
            )
        )
        converged = shift <= control["relative_tolerance"] * size
        if converged or k == control["iterations"]:
            break
        sites = sites + control["relaxation"] * displacement
    if control["require_convergence"] and not converged:
        raise ValueError("Lloyd iterations did not meet the requested centroid tolerance")
    info = dict(
        settings=control,
        steps=steps,
        converged=bool(converged),
        site_count=count,
        generated="site_count" in cfg,
        weighted_cells=weight is not None,
        relative_energy_reduction=1 - steps[-1]["mean_square_m2"] / steps[0]["mean_square_m2"],
    )
    record = dict(
        initial_sites_m=initial,
        sites_m=sites,
        weighted_centroid_m=avg,
        site_weight=masses,
        site_volume_m3=np.bincount(bins, weights=vol, minlength=count),
    )
    return cutter, parts, parent, bins, total, info, record
