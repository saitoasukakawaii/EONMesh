"""Bind labelled inlet-to-outlet paths to a conforming Tet4 lumen."""
import numpy as np

from .bifurcation import refine_junction
from .centerline_sizing import CenterlineSizing
from .config import FLUID, is_outlet, number
from .domains import label_faces
from .lumen_path import audit_paths
from .quality import analyze
from .radius_clearance import audit_clearance


def _points(value):
    p = np.asarray(value)
    if (p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all()):
        raise ValueError("invalid centerline coordinates")
    return p.astype(float, copy=False)


def _radii(value, count, scale):
    r = np.asarray(value)
    if r.shape != (count,) or r.dtype.kind not in "iuf":
        raise ValueError("invalid centerline radii")
    r = r.astype(float, copy=False)*scale
    if not np.isfinite(r).all() or np.any(r <= 0):
        raise ValueError("invalid centerline radii")
    return r


def _paths(lines, require_radius):
    if isinstance(lines, dict):
        if (lines.get("coordinate_system") != "LPS" or lines.get("units") != "mm"
                or not isinstance(lines.get("paths"), list)):
            raise ValueError("expected EONMedImage LPS/mm paths")
        for item in lines["paths"]:
            if not isinstance(item, dict):
                raise ValueError("invalid medical path")
            p = _points(item.get("points"))
            yield None, p*.001, _radii(item.get("radii_mm"), len(p), .001)
        return

    p = _points(lines.points)
    e, tags = np.asarray(lines.edges), np.asarray(lines.outlet)
    if (e.ndim != 2 or e.shape[1] != 2 or e.dtype.kind not in "iu" or not len(e)
            or e.min() < 0 or e.max() >= len(p) or tags.shape != (len(e),)
            or tags.dtype.kind not in "iu" or len(np.unique(e)) != len(p)):
        raise ValueError("invalid tagged centerline edges")
    radii = _radii(getattr(lines, "radius", None), len(p), 1.) if require_radius else None
    groups = {}
    for index, tag in enumerate(tags.tolist()):
        if not is_outlet(tag):
            raise ValueError("invalid centerline outlet tag")
        groups.setdefault(tag, []).append(index)
    for tag, indices in groups.items():
        edges = e[indices]
        if not np.array_equal(edges[:-1,1], edges[1:,0]):
            raise ValueError("discontinuous centerline")
        ids = np.r_[edges[:,0], edges[-1,1]]
        yield tag, p[ids], None if radii is None else radii[ids]


def _cap_centers(points, cells, regions, exterior):
    a = analyze(points, cells, regions)
    tags = label_faces(a, exterior)
    points = points.astype(float, copy=False)
    groups = {}
    mask = (a.neighbors < 0) & (regions[a.owners] == FLUID)
    for f, tag in zip(a.faces[mask], tags[mask]):
        if tag == 1 or is_outlet(tag):
            groups.setdefault(int(tag), []).append(f)
    centers = {}
    for tag, faces in groups.items():
        # A repeated ID on disconnected caps cannot represent one terminal.
        edges = {}
        graph = [set() for _ in faces]
        for i, (u,v,w) in enumerate(faces):
            for edge in ((u,v),(v,w),(w,u)):
                j = edges.setdefault(tuple(sorted(edge)), i)
                graph[i].add(j)
                graph[j].add(i)
        seen, stack = {0}, [0]
        while stack:
            new = graph[stack.pop()] - seen
            seen.update(new)
            stack.extend(new)
        if len(seen) != len(faces):
            raise ValueError("disconnected centerline cap")
        x,y,z = points[np.asarray(faces)].transpose(1,0,2)
        area = np.linalg.norm(np.cross(y-x,z-x), axis=1)
        centers[tag] = np.average((x+y+z)/3, axis=0, weights=area)
    if 1 not in centers or len(centers) < 3:
        raise ValueError("expected an inlet and at least two outlets")
    fluid = regions[a.owners] == FLUID
    physical = {tuple(sorted(face)): int(tag)
                for face, tag in zip(a.faces[fluid], tags[fluid])}
    return centers, physical


def _infer(lines, caps, tolerance, prefix_tolerance, allow_multifurcation, require_radius):
    paths, radii = {}, {}
    parent, children, terminals = {}, {}, {}
    matches = []
    root = None
    keys = sorted(caps)
    xyz = np.array([caps[k] for k in keys])
    for i, (label, path, samples) in enumerate(_paths(lines, require_radius)):
        start = tuple(path[0])
        if root is None:
            root = start
        d = np.linalg.norm(xyz-path[0], axis=1)
        if d[0] > tolerance or np.count_nonzero(d <= tolerance) != 1:
            raise ValueError("unmatched or ambiguous centerline inlet")
        if not prefix_tolerance and start != root:
            raise ValueError("centerlines must share the same inlet sample")
        d = np.linalg.norm(xyz-path[-1], axis=1)
        hits = np.flatnonzero(d <= tolerance)
        if len(hits) != 1 or hits[0] == 0:
            raise ValueError("unmatched or ambiguous centerline outlet")
        tag = keys[hits[0]]
        if label is not None and label != tag:
            raise ValueError("centerline tag disagrees with outlet position")
        if tag in paths:
            raise ValueError("multiple paths matched one outlet")
        paths[tag] = path
        radii[tag] = samples
        matches.append(dict(path_index=i, outlet=tag, distance_m=float(d[hits[0]])))
        if prefix_tolerance:
            continue
        previous = root
        for point in path[1:]:
            node = tuple(point)
            if node == root or node == previous or parent.setdefault(node, previous) != previous:
                raise ValueError("centerline cycle, repeated point or reconvergence")
            children.setdefault(previous, set()).add(node)
            previous = node
        if previous in terminals:
            raise ValueError("duplicate centerline endpoint")
        terminals[previous] = tag
    if set(paths) != set(keys[1:]):
        raise ValueError("centerlines must cover all outlets")
    if prefix_tolerance:
        from .prefix_match import infer_prefixes
        tree, locations = infer_prefixes(paths, prefix_tolerance, allow_multifurcation)
        return tree, matches, locations, paths, radii
    if terminals.keys() & children.keys():
        raise ValueError("centerline ends inside another path")

    locations = {}
    def visit(node, depth):
        if depth > 64:
            raise ValueError("outlet tree too deep")
        while len(children.get(node, ())) == 1:
            node = next(iter(children[node]))
        if node in terminals:
            return terminals[node], [terminals[node]]
        if len(children[node]) != 2 and not allow_multifurcation:
            raise ValueError("expected a binary centerline split")
        branches = [visit(child, depth+1) for child in children[node]]
        branches.sort(key=lambda item: item[1])
        leaves = sorted(t for _,group in branches for t in group)
        locations[tuple(leaves)] = np.asarray(node)
        return tuple(subtree for subtree,_ in branches), leaves

    tree, _ = visit(root, 0)
    return tree, matches, locations, paths, radii


def refine_from_centerlines(points, tets, regions, exterior, lines, *, radius,
                            match_tolerance, max_edges=32, min_quality=.01,
                            prefix_tolerance=0., allow_multifurcation=False,
                            radius_tolerance=None, sizing=None, adaptation=None):
    """Infer an outlet tree from EONMesh Lines or an EONMedImage paths document.

    The input mesh, radius and cap matching tolerance use metres. Medical
    samples are LPS/mm and require a registered LPS mesh. Set radius_tolerance
    in metres to check continuous wall clearance (zero for strict checking).
    Pass adaptation with sizing for bounded passes and a final size audit.
    """
    tolerance = number(match_tolerance, "match_tolerance")
    prefix_tolerance = number(prefix_tolerance, "prefix_tolerance", positive=False)
    if prefix_tolerance < 0 or type(allow_multifurcation) is not bool:
        raise ValueError("invalid prefix tolerance or multifurcation option")
    radius = number(radius, "radius")
    if radius_tolerance is not None:
        radius_tolerance = number(radius_tolerance, "radius_tolerance", positive=False)
        if radius_tolerance < 0:
            raise ValueError("negative radius_tolerance")
    p, t, r = map(np.asarray, (points, tets, regions))
    if t.ndim != 2 or len(t) > 50000:
        raise ValueError("invalid centerline mesh or cell budget")
    boundary = dict(exterior)
    caps, physical = _cap_centers(p, t, r, boundary)
    if len(t)*(len(caps)-1) > 4000000:
        raise ValueError("outlet distance work budget exceeded")
    require_radius = radius_tolerance is not None or sizing is not None
    tree, matches, locations, paths, radii = _infer(
        lines, caps, tolerance, prefix_tolerance, allow_multifurcation, require_radius)
    coverage = audit_paths(p, t, r, physical, paths)
    if radius_tolerance is not None:
        coverage["radius_clearance"] = audit_clearance(p, physical, paths, radii, radius_tolerance)
    field = None if sizing is None else CenterlineSizing(paths, radii, locations, sizing)
    mesh, report = refine_junction(p, t, r, boundary, radius=radius, outlet_tree=tree,
                                   max_edges=max_edges, min_quality=min_quality,
                                   allow_multifurcation=allow_multifurcation, sizing=field,
                                   adaptation=adaptation)
    for item in report["junctions"]:
        center = locations[tuple(item["outlets"])]
        offset = float(np.linalg.norm(center-item["junction_m"]))
        if not np.isfinite(offset) or offset > radius:
            raise ValueError("centerline junction outside refinement radius")
        item.update(centerline_m=center.tolist(), offset_m=offset)
    report.update(lumen_audit=coverage, outlet_tree=tree,
                  path_matches=matches, prefix_tolerance_m=prefix_tolerance,
                  allow_multifurcation=allow_multifurcation)
    return mesh, report
