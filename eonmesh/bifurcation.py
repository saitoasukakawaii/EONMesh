"""Three-port lumen meshing and protected junction refinement."""
import heapq
from pathlib import Path

import numpy as np

from .config import FLUID, number
from .domains import label_faces
from .quality import _tet_face_order, analyze


def _vector(value):
    a = np.asarray(value)
    if a.shape != (3,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("expected a finite three-vector")
    return a.astype(float)


def assign_ports(openings, inlet_hint, outlet_axis):
    """Select the nearest inlet and order the two outlets by projection."""
    if (len(openings) != 3 or not all(item["planar"] for item in openings)
            or sorted(item["id"] for item in openings) != [1,2,3]):
        raise ValueError("expected three planar openings")
    centers = np.array([_vector(item["center"]) for item in openings])
    direction = _vector(outlet_axis)
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("invalid outlet ordering axis")
    span = np.linalg.norm(np.ptp(centers, axis=0))
    distance = np.linalg.norm(centers - _vector(inlet_hint), axis=1)
    inlet, a, b = np.argsort(distance)
    if not np.isfinite(distance).all() or distance[a]-distance[inlet] <= 1e-8*span:
        raise ValueError("ambiguous inlet hint")
    separation = (centers[b]-centers[a]) @ (direction/norm)
    if not np.isfinite(separation) or abs(separation) <= 1e-8*span:
        raise ValueError("ambiguous outlet ordering")
    if separation < 0:
        a, b = b, a
    return [dict(id=openings[i]["id"], tag=tag) for i, tag in
            ((inlet,1), (a,101), (b,102))]


def _distances(graph, sources):
    distances = np.full(len(graph), np.inf)
    queue = []
    for node in set(sources):
        distances[node] = 0.
        heapq.heappush(queue, (0., node))
    while queue:
        cost, i = heapq.heappop(queue)
        if cost > distances[i]:
            continue
        for j, length in graph[i]:
            new = cost + length
            if new < distances[j]:
                distances[j] = new
                heapq.heappush(queue, (new, j))
    return distances


def _junction(points, cells, regions, analysis, tags, radius):
    # Dual edges stay in the fluid and cannot shortcut across the wall.
    centers = points[cells].mean(axis=1)
    order, paired = _tet_face_order(cells)
    left, right = order[:-1][paired]//4, order[1:][paired]//4
    fluid = regions == FLUID
    keep = fluid[left] & fluid[right]
    left, right = left[keep], right[keep]
    graph = [[] for _ in cells]
    lengths = np.linalg.norm(centers[left]-centers[right], axis=1)
    for i, j, length in zip(left.tolist(), right.tolist(), lengths.tolist()):
        graph[i].append((j, length))
        graph[j].append((i, length))
    total = np.zeros(len(cells))
    for tag in (1,101,102):
        seeds = analysis.owners[(analysis.neighbors < 0) & (tags == tag)]
        if not len(seeds) or not fluid[seeds].all():
            raise ValueError("missing or nonfluid branch cap")
        total += _distances(graph, seeds.tolist())
    if not np.isfinite(total[fluid]).all():
        raise ValueError("disconnected lumen")
    root = int(total.argmin())
    distance = _distances(graph, [root])
    marked = np.flatnonzero(distance <= radius)
    return centers[root], marked[np.argsort(distance[marked], kind="stable")]


def bifurcation_mesh(path, *, inlet_hint, outlet_axis, max_volume, junction_radius,
                     scale=1., wall=None, max_edges=32, min_quality=.01):
    """Mesh an open Y surface. Length inputs use source units, output is SI."""
    from .surface_prep import inspect
    from .surface import generate

    path = Path(path)
    scale = number(scale, "scale")
    radius = number(junction_radius, "junction_radius") * scale
    if not np.isfinite(radius):
        raise ValueError("invalid scaled junction radius")
    ports = assign_ports(inspect(path)["openings"], inlet_hint, outlet_axis)
    config = dict(type="surface", path=path.name, ports=ports, max_volume=max_volume)
    if wall is not None:
        config["wall"] = wall
    p, t, r, boundary = generate(config, scale, path)
    mesh, report = refine_junction(p, t, r, boundary, radius=radius,
                                   max_edges=max_edges, min_quality=min_quality)
    report["ports"] = ports
    return mesh, report


def refine_junction(points, tets, regions, exterior, *, radius, max_edges=32, min_quality=.01):
    """Refine existing SI Tet4 data with sorted exterior triangle keys and tags 1/101/102."""
    from .refine import refine, evaluate_star

    radius = number(radius, "radius")
    p, t, r = map(np.asarray, (points, tets, regions))
    if p.dtype.kind not in "iuf" or t.ndim != 2 or not np.isin(r, [10,20]).all():
        raise ValueError("invalid branch mesh arrays")
    p = p.astype(float, copy=False)
    boundary = dict(exterior)
    if len(t) > 50000:
        raise ValueError("branch exceeds transition cell budget")
    before = analyze(p, t, r)
    t = t.astype(np.intp, copy=False)
    tags = label_faces(before, boundary)
    fluid_tags = set(tags[(before.neighbors < 0) & (r[before.owners] == FLUID)])
    if fluid_tags - {1, 3, 101, 102}:
        raise ValueError("unexpected fluid boundary tag")
    center, marked = _junction(p, t, r, before, tags, radius)
    selected = set(marked.tolist())

    def local_stars(tasks):
        # Bisect only whole stars whose parent centroids all lie in the ball.
        return [evaluate_star(task) for task in tasks if selected.issuperset(task[1])]

    q, cells, regions, history = refine(
        p, t, r, marked, dict(max_edges=max_edges, min_quality=min_quality,
                              edge_policy="interior"), evaluator=local_stars)
    if not history:
        raise ValueError("no eligible junction star within radius and quality bounds")
    if len(cells) > 50000:
        raise ValueError("refined branch exceeds transition cell budget")
    after = analyze(q, cells, regions)
    label_faces(after, boundary)
    for region in np.unique(r):
        if not np.isclose(before.volumes[r == region].sum(), after.volumes[regions == region].sum(),
                          rtol=1e-11, atol=0):
            raise ValueError("branch refinement changed regional volume")
    def interface(a):
        return {tuple(sorted(row)) for row in a.faces[a.neighbors >= 0].tolist()}
    if interface(before) != interface(after):
        raise ValueError("branch refinement changed interface")
    mesh = dict(points=q, tets=cells, regions=regions, boundary=list(boundary.items()))
    return mesh, dict(junction_m=center.tolist(), radius_m=radius,
                      marked_cells=len(marked), initial_cells=len(t), final_cells=len(cells),
                      splits=history)
