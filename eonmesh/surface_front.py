"""Front-driven interior point placement before constrained TetGen connectivity."""

import numpy as np

from .schema import keys, number


def settings(raw):
    cfg = dict(
        layers=1,
        growth=1.15,
        height_fraction=0.7,
        spacing_fraction=0.65,
        clearance_fraction=0.4,
        tags=[],
        min_points=1,
        max_points=40000,
    )
    keys(raw, (), (*cfg, "min_size", "max_size"))
    cfg.update(raw)
    if (
        any(type(cfg[k]) is not int for k in ("min_points", "max_points", "layers"))
        or not 1 <= cfg["min_points"] <= cfg["max_points"] <= 200000
        or not 1 <= cfg["layers"] <= 20
        or not 1 <= number(cfg["growth"], "growth") <= 2
        or not 0.05 <= number(cfg["height_fraction"], "height_fraction") <= 2
        or not 0.1 <= number(cfg["spacing_fraction"], "spacing_fraction") <= 3
        or not 0.05 <= number(cfg["clearance_fraction"], "clearance_fraction") <= 1
        or not isinstance(cfg["tags"], list)
        or len(cfg["tags"]) != len(set(map(str, cfg["tags"])))
        or any(type(v) is not int or v <= 0 for v in cfg["tags"])
    ):
        raise ValueError("invalid advancing point controls")
    for k in ("min_size", "max_size"):
        if k in cfg:
            number(cfg[k], k)
    if cfg.get("min_size", 0) > cfg.get("max_size", np.inf):
        raise ValueError("inverted advancing point size range")
    return cfg


def generate(p, f, tags, options):
    import igl
    from scipy.spatial import cKDTree

    from .collision import check_intersections

    cfg = settings(options)
    if set(cfg["tags"]) - set(tags.tolist()):
        raise ValueError("unknown advancing point boundary tag")
    check_intersections(p, f, context="advancing point source")
    select = np.flatnonzero(np.isin(tags, cfg["tags"])) if cfg["tags"] else np.arange(len(f))
    if len(select) * cfg["layers"] > 2000000:
        raise ValueError("advancing front candidate budget exceeded")
    x = p[f[select]]
    center = x.mean(axis=1)
    edges = np.roll(x, -1, axis=1) - x
    normal = np.cross(edges[:, 0], edges[:, 1])
    length = np.linalg.norm(normal, axis=1)
    normal /= length[:, None]
    h = np.clip(
        np.linalg.norm(edges, axis=2).mean(axis=1),
        cfg.get("min_size", 0.0),
        cfg.get("max_size", np.inf),
    )
    quality = length / (edges * edges).sum(axis=(1, 2))
    points = []
    parents = []
    rows = []
    live = np.arange(len(select))
    start = center.copy()
    remain = cfg["max_points"]
    scale = np.ptp(p, axis=0).max()
    for layer in range(cfg["layers"]):
        if not len(live) or not remain:
            break
        size = h[live] * cfg["growth"] ** layer
        delta = cfg["height_fraction"] * size
        q = start[live] - delta[:, None] * normal[live]
        if not np.isfinite(q).all() or delta.min() < scale * 1.0e-10:
            raise ValueError("unresolved advancing point displacement")
        # The open ball having this advance as its diameter must be empty of
        # the source shell. A valid initial direction is the inward normal.
        sample = np.vstack(((start[live] + q) * 0.5, q))
        mid, clear = np.split(np.sqrt(igl.point_mesh_squared_distance(sample, p, f)[0]), 2)
        visible = (mid >= 0.5 * delta * (1.0 - 1.0e-9)) & (
            clear >= cfg["clearance_fraction"] * size
        )
        cloud = cKDTree(np.vstack([p, *points]))
        nearby = cloud.query(q)[0]
        available = visible & (nearby >= cfg["spacing_fraction"] * size)
        ids = np.flatnonzero(available)
        chosen = []
        if len(ids):
            # Small sizes have priority. Exclude close candidates by the
            # smaller of the two local sizes, preserving gradual transitions.
            tree = cKDTree(q[ids])
            unused = np.ones(len(ids), dtype=bool)
            for k in np.lexsort((live[ids], -quality[live[ids]], size[ids])):
                if not unused[k]:
                    continue
                i = ids[k]
                chosen.append(i)
                unused[tree.query_ball_point(q[i], cfg["spacing_fraction"] * size[i])] = False
                if len(chosen) == remain:
                    break
        rows.append(
            dict(
                layer=layer + 1,
                proposed=len(q),
                clear=int(visible.sum()),
                spaced=len(ids),
                accepted=len(chosen),
            )
        )
        if not chosen:
            break
        points.append(q[chosen])
        parents.append(select[live[chosen]])
        remain -= len(chosen)
        start[live[chosen]] = q[chosen]
        live = live[chosen]
    if cfg["max_points"] - remain < cfg["min_points"]:
        raise ValueError("insufficient advancing points after clearance and spacing checks")
    xyz = np.vstack(points)
    info = dict(
        settings=cfg,
        layers=rows,
        points=len(xyz),
        budget_reached=not remain,
        min_clearance=float(np.sqrt(igl.point_mesh_squared_distance(xyz, p, f)[0].min())),
    )
    return xyz, np.concatenate(parents), info
