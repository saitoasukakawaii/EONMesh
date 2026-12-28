"""Recover the axial arrangement of translationally swept CAD volumes.

Normal faces may occur at interior steps, cut-outs or material contacts.
Their projected OCC arrangement partitions the profile into columns.
"""

from collections import defaultdict

import numpy as np

from .schema import is_outlet, vector


def _normal(model, tag):
    lo, hi = map(np.asarray, model.getParametrizationBounds(2, tag))
    sample = np.linspace(0.1, 0.9, 5)
    uv = lo + np.array(np.meshgrid(sample, sample)).reshape(2, -1).T * (hi - lo)
    n = np.asarray(model.getNormal(tag, uv.ravel())).reshape(-1, 3)
    size = np.linalg.norm(n, axis=1)
    if not np.isfinite(n).all() or size.min() < 1e-10:
        raise ValueError(f"degenerate CAD normals on surface {tag}")
    return n / size[:, None]


def choose(model, adjacent, exterior, requested):
    norm = {k: _normal(model, k) for k in adjacent}
    planes = {k for k in adjacent if model.getType(2, k) == "Plane"}
    center = {k: np.asarray(model.occ.getCenterOfMass(2, k)) for k in planes}
    candidates = []
    if requested is not None:
        v = vector(requested, "CAD sweep axis")
        if np.linalg.norm(v) < 1e-12 or not np.isfinite(np.linalg.norm(v)):
            raise ValueError("invalid CAD sweep axis")
        candidates.append(v / np.linalg.norm(v))
    else:
        for k in sorted(planes):
            v = norm[k][0]
            if all(abs(v @ w) < 1.0 - 1e-10 for w in candidates):
                candidates.append(v if v[abs(v).argmax()] > 0 else -v)
    feasible = []
    for v in candidates:
        cap = {}
        for key, surface in norm.items():
            align = abs(surface @ v)
            if key in planes and align.min() > 1.0 - 1e-11:
                cap[key] = float(center[key] @ v)
            elif align.max() > 1e-8:
                break
        else:
            if len(cap) < 2:
                continue
            height = max(cap.values()) - min(cap.values())
            if height <= 1.0e-10:
                continue
            inlet = [z for k, z in cap.items() if exterior.get(k) == 1]
            outlet = [z for k, z in cap.items() if is_outlet(exterior.get(k, 0))]
            if requested is None and inlet and outlet and np.mean(inlet) > np.mean(outlet):
                v = -v
                cap = {k: -z for k, z in cap.items()}
            feasible.append(((bool(inlet and outlet), height), v, cap))
    if not feasible:
        raise ValueError(
            "no common straight sweep axis with planar caps and transverse side normals"
        )
    _, axis, caps = max(feasible, key=lambda row: row[0])
    return axis, caps


def partition(model, volumes, adjacent, axis, caps):
    occ = model.occ
    z0 = min(caps.values())
    extent = max(caps.values()) - z0
    tolerance = max(extent * 1e-9, 1e-7)
    levels = []
    values = list(caps.values())
    # Include vertices of other CAD seams so a lateral boundary can change tag.
    for _, k in model.getEntities(0):
        values.append(float(np.asarray(model.getValue(0, k, [])) @ axis))
    for z in sorted(values):
        if not levels or z - levels[-1] > tolerance:
            levels.append(z)
    planes = np.array(levels)
    if (
        len(planes) < 2
        or len(planes) > 512
        or abs(planes[0] - z0) > tolerance
        or abs(planes[-1] - z0 - extent) > tolerance
    ):
        raise ValueError("incompatible axial CAD levels")
    where = {k: int(np.argmin(abs(planes - v))) for k, v in caps.items()}
    offset = z0 - max(extent, 1.0)
    copies = []
    for key in caps:
        face = occ.copy([(2, key)])
        if len(face) != 1 or face[0][0] != 2:
            raise ValueError("cannot copy a CAD cross section")
        occ.translate(face, *((offset - caps[key]) * axis))
        copies.extend(face)
    entities, lineage = occ.fragment(copies[:1], copies[1:])
    occ.synchronize()
    patches = sorted(k for d, k in entities if d == 2)
    if not patches or len(patches) > 10000:
        raise ValueError("invalid number of projected CAD patches")
    incidence = defaultdict(list)
    for key, children in zip(caps, lineage, strict=True):
        projected = 0.0
        for dim, patch in children:
            if dim == 2:
                incidence[patch].append(key)
                projected += occ.getMass(2, patch)
        if not np.isclose(occ.getMass(2, key), projected, rtol=1e-8, atol=0):
            raise ValueError(f"CAD cap {key} projection lost area")
    spans = {}
    ends = {}
    mass = {tag: 0.0 for tag in volumes}
    for patch in patches:
        events = defaultdict(list)
        occupied = np.zeros(len(planes) - 1, dtype=np.int64)
        for key in incidence[patch]:
            index = where[key]
            if (patch, index) in ends:
                raise ValueError("overlapping CAD surfaces on a projected patch")
            ends[patch, index] = key
            for parent in adjacent[key]:
                events[parent].append(index)
        for volume, ids in events.items():
            ids.sort()
            if len(ids) % 2 or len(set(ids)) != len(ids):
                raise ValueError("unpaired CAD source and target profiles")
            for i, j in zip(ids[::2], ids[1::2], strict=True):
                if occupied[i:j].any():
                    raise ValueError("overlapping material sweep intervals")
                occupied[i:j] = volume
                mass[volume] += occ.getMass(2, patch) * (planes[j] - planes[i])
        if not occupied.any():
            raise ValueError("empty projected CAD patch")
        spans[patch] = occupied
    exact = {}
    for volume, value in mass.items():
        exact[volume] = occ.getMass(3, volume)
        if not np.isclose(value, exact[volume], rtol=3e-8, atol=0):
            raise ValueError(f"incompatible prismatic regions in volume {volume}")
    return planes, offset, spans, ends, exact


def _mapped(model, patches, h):
    """Synchronize opposite side counts across all adjacent four-line patches."""
    links = {}
    corners = {}

    def root(x):
        links.setdefault(x, x)
        while x != links[x]:
            links[x] = links[links[x]]
            x = links[x]
        return x

    for patch in patches:
        ids = [k for _, k in model.getBoundary([(2, patch)], combined=False, oriented=False)]
        if len(set(ids)) != 4 or len(ids) != 4 or any(model.getType(1, k) != "Line" for k in ids):
            continue
        nodes = {k: {j for _, j in model.getBoundary([(1, k)], oriented=False)} for k in ids}
        if len(set.union(*nodes.values())) != 4:
            continue
        pair = {k: [v for v in ids if not nodes[v] & nodes[k]] for k in ids}
        if any(len(v) != 1 for v in pair.values()):
            continue
        # Only convex, non-degenerate patches can use a bilinear map.
        vertices = np.array([model.getValue(0, j, []) for j in sorted(set.union(*nodes.values()))])

        c = vertices - vertices.mean(axis=0)
        _, s, b = np.linalg.svd(c, full_matrices=False)
        xy = c @ b[:2].T
        xy = xy[np.argsort(np.arctan2(xy[:, 1], xy[:, 0]))]
        edge = np.roll(xy, -1, axis=0) - xy
        e = np.roll(edge, -1, axis=0)
        turn = edge[:, 0] * e[:, 1] - edge[:, 1] * e[:, 0]
        if s[1] < 1e-10 * s[0] or turn.min() <= 1e-12 * s[0] ** 2:
            continue
        for k, v in pair.items():
            a, d = root(k), root(v[0])
            links[max(a, d)] = min(a, d)
        corners[patch] = ids
    counts = defaultdict(int)
    for k in links:
        counts[root(k)] = max(
            counts[root(k)], max(1, int(np.ceil(model.occ.getMass(1, k) / h - 1e-10)))
        )
    for k in links:
        model.mesh.setTransfiniteCurve(k, counts[root(k)] + 1)
    for k in corners:
        model.mesh.setTransfiniteSurface(k)
    return sorted(corners)


def profiles(model, spans, axis, offset, size, style, limit):
    patches = sorted(spans)
    bound = sum(model.occ.getMass(2, k) for k in patches)
    if bound / size**2 > limit:
        raise ValueError("projected CAD profile exceeds budget")
    model.setVisibility(model.getEntities(), 0, recursive=True)
    model.setVisibility([(2, k) for k in patches], 1, recursive=True)
    mapped = []
    if style != "triangles":
        mapped = _mapped(model, patches, size)
        for k in patches:
            model.mesh.setRecombine(2, k)
    model.mesh.generate(2)
    ids, xyz, _ = model.mesh.getNodes()
    order = np.argsort(ids)
    xyz = xyz.reshape(-1, 3)[order]
    ids = ids[order]
    groups = {}
    for patch in patches:
        kinds, _, blocks = model.mesh.getElements(2, patch)
        if not len(kinds):
            raise ValueError("unmeshed CAD sweep patch")
        for kind, raw in zip(kinds, blocks, strict=True):
            if kind not in (2, 3):
                raise ValueError("unexpected surface element in projected CAD mesh")
            n = 3 if kind == 2 else 4
            if n == 3 and style == "quads":
                raise ValueError("all-quad profile requested but triangles remain")
            c = np.searchsorted(ids, raw).reshape(-1, n)
            x = xyz[c]
            cross = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]) @ axis
            c[cross < 0] = c[cross < 0, ::-1]
            d = np.roll(xyz[c], -1, axis=1) - xyz[c]
            if (np.cross(np.roll(d, 1, axis=1), d) @ axis <= 0).any():
                raise ValueError("folded CAD profile element")
            groups[patch, n] = c
    keep = np.unique(np.concatenate([v.ravel() for v in groups.values()]))
    p = xyz[keep]
    if abs(p @ axis - offset).max() > max(size * 1e-7, 1e-7):
        raise ValueError("nonplanar projected CAD profile")
    return (
        p - (p @ axis)[:, None] * axis,
        {k: np.searchsorted(keep, c) for k, c in groups.items()},
        mapped,
    )
