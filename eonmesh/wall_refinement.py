"""Conforming CFD and FSI Tet4 wall refinement with optional projection."""
from collections import defaultdict
from itertools import combinations

import numpy as np

from .config import FLUID, SOLID, WALL, number
from .domains import interface_pairs, label_faces, split
from .quality import analyze, _metrics


def cylinder_projector(origin, axis, radius):
    """Return the nearest-point map onto an infinite circular cylinder in SI."""
    radius = number(radius, "radius")
    origin, axis = map(np.asarray, (origin, axis))
    if any(x.shape != (3,) or x.dtype.kind not in "iuf" or not np.isfinite(x).all()
           for x in (origin, axis)):
        raise ValueError("invalid cylinder frame")
    origin, axis = origin.astype(float), axis.astype(float)
    norm = np.linalg.norm(axis)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("invalid cylinder axis")
    axis /= norm

    def project(x):
        center = origin + np.dot(x-origin, axis)*axis
        radial = x-center
        length = np.linalg.norm(radial)
        if length <= 1e-14*radius:
            raise ValueError("ambiguous cylinder projection")
        return center + radius*radial/length
    return project


def _projected_patch(q, mid, edge, ids, heights, volumes, height, delta, fluid):
    # Match _bisect child order. Even an unsplit wall facet can acquire a
    # different opposite vertex, so test its actual new height as well.
    swept = 0.
    for k, cell in enumerate(ids):
        for face, _ in heights.get(cell, ()):
            a,b,c = q[face]
            normal = np.cross(b-a,c-a)
            on_edge = all(v in face for v in edge)
            if on_edge and fluid[k]:
                swept += float(normal @ delta)/6
            for j, replaced in enumerate(reversed(edge)):
                if not on_edge and replaced in face:
                    continue
                child = [mid if v == replaced else v for v in face]
                x,y,z = q[child]
                cross = np.cross(y-x,z-x)
                if cross @ normal <= 0 or 6*volumes[2*k+j] < height*np.linalg.norm(cross):
                    return None
    return swept


def _surface(p, t, r, boundary):
    a = analyze(p, t, r)
    tags = label_faces(a, boundary)
    domains = split(p, t, r, a, tags)
    pairs = len(interface_pairs(*domains)) if len(domains) == 2 else 0
    wall = np.flatnonzero(tags == WALL)
    faces = np.sort(a.faces[wall], axis=1)
    x, y, z = p[faces.T]
    area = .5*np.linalg.norm(np.cross(y-x, z-x), axis=1)
    heights = defaultdict(list)
    edges = defaultdict(list)
    for i, face in enumerate(faces.tolist()):
        for edge in combinations(face, 2):
            edges[edge].append(i)
        for cell in (a.owners[wall[i]], a.neighbors[wall[i]]):
            if cell >= 0:
                heights[cell].append((a.faces[wall[i]].tolist(), float(3*a.volumes[cell]/area[i])))
    protected = {edge for face in a.faces[tags != WALL].tolist()
                 for edge in combinations(sorted(face), 2)}
    if any(len(ids) > 2 or (len(ids) == 1 and e not in protected)
           for e, ids in edges.items()):
        raise ValueError("nonmanifold wall edge or open wall seam")
    candidates = [e for e in edges if e not in protected]
    stats = dict(wall_faces=len(faces), area_m2=float(area.sum()), interface_nodes=pairs,
                 min_height_m=min(h for rows in heights.values() for _, h in rows),
                 min_mean_ratio=float(a.mean_ratio.min()),
                 volumes_m3={str(k):float(a.volumes[r == k].sum()) for k in np.unique(r)})
    return faces, heights, candidates, stats


def _bisect(rows, edge, midpoint):
    left, right = rows.copy(), rows.copy()
    left[left == edge[1]] = midpoint
    right[right == edge[0]] = midpoint
    return np.stack((left, right), axis=1).reshape(-1, rows.shape[1])


def _subdivide(faces, mids):
    for face in faces.tolist():
        edge = next((e for e in combinations(face, 2) if e in mids), None)
        if edge is None:
            yield tuple(face)
        else:
            for child in _bisect(np.array([face]), edge, mids[edge]):
                yield tuple(sorted(child.tolist()))


def refine_wall(points, tets, regions, exterior, *, target_size, max_edges=32,
                max_cells=50000, min_quality=.01, min_height=0.,
                project=None, max_displacement=None, max_surface_error=None):
    """Run one bounded wall pass in metres, returning a mesh and output audit.

    Supply exterior tags keyed by sorted vertex triples. In FSI the wall is
    inferred from region 10/20 contacts. All other patches remain fixed.
    """
    if project is not None:
        if not callable(project):
            raise ValueError("expected a wall projection callable")
        max_displacement = number(max_displacement, "max_displacement")
    elif max_displacement is not None:
        raise ValueError("max_displacement requires a projector")
    if max_surface_error is not None:
        max_surface_error = number(max_surface_error, "max_surface_error")
        if project is None:
            raise ValueError("surface error checking requires a projector")
    target = number(target_size, "target_size")
    floor = number(min_quality, "min_quality")
    height = number(min_height, "min_height", positive=False)
    p, t, r = map(np.asarray, (points, tets, regions))
    if (t.ndim != 2 or type(max_cells) is not int or not len(t) <= max_cells <= 50000
            or type(max_edges) is not int or not 1 <= max_edges <= 50000
            or floor > 1 or height < 0):
        raise ValueError("invalid wall refinement controls")
    boundary = {}
    for face, tag in (exterior.items() if hasattr(exterior, "items") else exterior):
        key = tuple(sorted(face))
        if (len(key) != 3 or key in boundary or isinstance(tag, bool)
                or not isinstance(tag, (int, np.integer)) or not 1 <= tag <= 2147483647):
            raise ValueError("invalid or duplicate exterior wall label")
        boundary[key] = int(tag)
    faces, heights, candidates, before = _surface(p, t, r, boundary)
    if before["min_height_m"] < height:
        raise ValueError("input wall height below min_height")
    p = p.astype(float, copy=False)
    t = t.astype(np.intp, copy=False)
    lengths = {e:float(np.linalg.norm(p[e[0]]-p[e[1]])) for e in candidates}
    stars = {e:[] for e in lengths if lengths[e] > target}
    for i, cell in enumerate(t.tolist()):
        for edge in combinations(sorted(cell), 2):
            if edge in stars:
                stars[edge].append(i)

    # Reserve complete, cell-disjoint stars. One midpoint ID serves both
    # materials and every split triangle on the common surface.
    q = np.empty((len(p)+min(len(stars), max_edges), 3))
    q[:len(p)] = p
    used = set(map(tuple, p))
    replacements, mids, history = {}, {}, []
    skipped = dict(quality=0, height=0, budget=0, conflict=0)
    swept = 0.
    if project is not None:
        skipped["projection"] = 0
    expected = {FLUID, SOLID} if SOLID in r else {FLUID}
    for edge in sorted(stars, key=lambda e: (-lengths[e], e)):
        ids = stars[edge]
        if set(r[ids]) != expected:
            raise ValueError("incomplete wall star")
        if any(i in replacements for i in ids):
            skipped["conflict"] += 1
            continue
        if len(t)+len(replacements)+len(ids) > max_cells:
            skipped["budget"] += 1
            continue
        # A bisected wall triangle halves area and volume, preserving
        # height. An unsplit wall triangle on a split cell loses half.
        if project is None and any(h*.5 < height for i in ids for face, h in heights.get(i, ())
               if not all(v in face for v in edge)):
            skipped["height"] += 1
            continue
        mid = len(p)+len(history)
        center = .5*(p[edge[0]]+p[edge[1]])
        q[mid] = center
        if project is not None:
            value = np.asarray(project(center.copy()))
            if value.shape != (3,) or value.dtype.kind not in "iuf" or not np.isfinite(value).all():
                raise ValueError("invalid projected wall point")
            q[mid] = value
            delta = q[mid]-center
            distance = float(np.linalg.norm(delta))
            if distance > max_displacement or distance >= .5*lengths[edge]:
                skipped["projection"] += 1
                continue
        if tuple(q[mid]) in used:
            raise ValueError("wall midpoint collides with an existing vertex")
        children = _bisect(t[ids], edge, mid)
        try:
            volumes, quality = _metrics(q[:mid+1], children)
        except ValueError:
            skipped["quality"] += 1
            continue
        if quality.min() < floor:
            skipped["quality"] += 1
            continue
        if project is not None:
            change = _projected_patch(q, mid, edge, ids, heights, volumes, height, delta,
                                      r[ids] == FLUID)
            if change is None:
                skipped["projection"] += 1
                continue
            swept += change
        used.add(tuple(q[mid]))
        replacements.update(zip(ids, children.reshape(-1,2,4)))
        mids[edge] = mid
        history.append(dict(edge=list(edge), midpoint=mid, cells=ids, length_m=lengths[edge]))
        if project is not None:
            history[-1].update(displacement_m=distance, swept_volume_m3=change)
        if len(history) == max_edges:
            break

    q = q[:len(p)+len(history)]
    cells = np.vstack([replacements.get(i, t[i:i+1]) for i in range(len(t))])
    counts = np.ones(len(t), dtype=np.intp)
    counts[list(replacements)] = 2
    regions = np.repeat(r, counts)
    expected_faces = set(_subdivide(faces, mids))
    if SOLID not in r:
        boundary = {face:tag for face,tag in boundary.items() if tag != WALL}
        boundary.update(dict.fromkeys(expected_faces, WALL))
    actual, _, remaining, after = _surface(q, cells, regions, boundary)
    if (set(map(tuple, actual.tolist())) != expected_faces
            or after["wall_faces"] != before["wall_faces"]+2*len(history)
            or (project is None and not np.isclose(before["area_m2"], after["area_m2"],
                                                     rtol=1e-11, atol=0))
            or after["min_height_m"] < height):
        raise ValueError("wall surface or height audit failed")
    for tag, volume in before["volumes_m3"].items():
        predicted = volume + (swept if tag == str(FLUID) else -swept)
        if not np.isclose(predicted, after["volumes_m3"][tag], rtol=1e-11, atol=0):
            raise ValueError("wall refinement regional volume mismatch")
    residual = sum(float(np.linalg.norm(q[a]-q[b])) > target for a,b in remaining)
    mesh = dict(points=q, tets=cells, regions=regions, boundary=list(boundary.items()))
    report = dict(before=before, after=after, target_size_m=target, splits=history,
                  skipped=skipped, initial_oversized=len(stars), final_oversized=residual,
                  converged=residual == 0)
    if project is not None:
        report.update(swept_volume_m3=swept, max_displacement_m=max_displacement,
                      area_change_m2=after["area_m2"]-before["area_m2"])
    if max_surface_error is not None:
        from .surface_projection import sampled_error
        audit = sampled_error(q, actual, project)
        if audit["max_m"] > max_surface_error:
            raise ValueError(f"sampled wall error {audit['max_m']} exceeds {max_surface_error} m")
        report["surface_error"] = dict(audit, limit_m=max_surface_error)
    return mesh, report
