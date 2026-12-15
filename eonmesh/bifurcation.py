"""Multi-outlet lumen meshing and protected junction refinement."""
import heapq
from pathlib import Path

import numpy as np

from .config import FLUID, keys, is_outlet, number
from .domains import label_faces
from .quality import _tet_face_order, analyze


def _vector(value):
    a = np.asarray(value)
    if a.shape != (3,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("expected a finite three-vector")
    return a.astype(float)


def assign_ports(openings, inlet_hint, outlet_axis):
    """Preserve the explicit three-opening API."""
    if len(openings) != 3:
        raise ValueError("expected three planar openings")
    return assign_tree_ports(openings, inlet_hint, outlet_axis)


def assign_tree_ports(openings, inlet_hint, outlet_axis):
    """Use increasing outlet projection, independent of file order."""
    if (len(openings) < 3 or not all(item["planar"] for item in openings)
            or sorted(item["id"] for item in openings) != list(range(1,len(openings)+1))):
        raise ValueError("expected indexed planar openings")
    centers = np.array([_vector(item["center"]) for item in openings])
    direction = _vector(outlet_axis)
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("invalid outlet ordering axis")
    span = np.linalg.norm(np.ptp(centers, axis=0))
    distance = np.linalg.norm(centers - _vector(inlet_hint), axis=1)
    inlet, *rest = np.argsort(distance)
    if not np.isfinite(distance).all() or distance[rest[0]]-distance[inlet] <= 1e-8*span:
        raise ValueError("ambiguous inlet hint")
    projection = (centers[rest]-centers[inlet]) @ (direction/norm)
    order = np.argsort(projection)
    if not np.isfinite(projection).all() or np.any(np.diff(projection[order]) <= 1e-8*span):
        raise ValueError("ambiguous outlet ordering")
    return [dict(id=openings[inlet]["id"], tag=1)] + [
        dict(id=openings[rest[i]]["id"], tag=101+j) for j,i in enumerate(order)]


def _outlets(tree, allow_multifurcation=False):
    if type(allow_multifurcation) is not bool:
        raise ValueError("allow_multifurcation must be boolean")
    leaves = set()
    def visit(node, depth):
        if depth > 64:
            raise ValueError("outlet tree too deep")
        if type(node) is int and is_outlet(node):
            if node in leaves:
                raise ValueError("duplicate outlet in tree")
            leaves.add(node)
        elif (isinstance(node, (tuple, list)) and len(node) >= 2
              and (allow_multifurcation or len(node) == 2)):
            for child in node:
                visit(child, depth+1)
        else:
            raise ValueError("expected a binary outlet tree with integer tags 2 or >= 100")
    visit(tree, 0)
    if len(leaves) < 2:
        raise ValueError("expected at least two outlets")
    return leaves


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


def _junctions(points, cells, regions, analysis, tags, radius, tree):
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
    def cap_distance(tag):
        seeds = analysis.owners[(analysis.neighbors < 0) & (tags == tag)]
        if not len(seeds) or not fluid[seeds].all():
            raise ValueError("missing or nonfluid branch cap")
        return _distances(graph, seeds.tolist())

    inlet = cap_distance(1)
    if not np.isfinite(inlet[fluid]).all():
        raise ValueError("disconnected lumen")
    nodes = []
    def locate(node):
        if type(node) is int:
            return cap_distance(node), [node], None
        children = [locate(child) for child in node]
        children.sort(key=lambda child: child[1])
        distances = [child[0] for child in children]
        root = int(np.argmin(inlet + sum(distances)))
        if any(i is not None and inlet[i] <= inlet[root] for _,_,i in children):
            raise ValueError("outlet tree has unresolved or reversed junctions")
        leaves = sorted(t for _,group,_ in children for t in group)
        nodes.append((root, leaves))
        return np.minimum.reduce(distances), leaves, root

    locate(tree)
    if len({i for i,_ in nodes}) != len(nodes):
        raise ValueError("outlet tree has coincident junctions")
    # Nearest junction wins. Ties follow the outlet sets, not traversal order.
    best = np.full(len(cells), np.inf)
    owner = np.full(len(cells), -1, dtype=np.intp)
    reports = []
    for j, (root, outlets) in enumerate(sorted(nodes, key=lambda item: item[1])):
        distance = _distances(graph, [root])
        closer = (distance <= radius) & (distance < best)
        best[closer] = distance[closer]
        owner[closer] = j
        reports.append(dict(outlets=outlets, junction_m=centers[root].tolist()))
    marked = np.flatnonzero(owner >= 0)
    return reports, owner, marked[np.argsort(best[marked], kind="stable")]


def bifurcation_mesh(path, *, inlet_hint, outlet_axis, max_volume, junction_radius,
                     scale=1., wall=None, max_edges=32, min_quality=.01,
                     outlet_tree=(101,102), allow_multifurcation=False):
    """Mesh an open branching surface. Length inputs use source units, output is SI."""
    from .surface_prep import inspect
    from .surface import generate

    path = Path(path)
    scale = number(scale, "scale")
    radius = number(junction_radius, "junction_radius") * scale
    if not np.isfinite(radius):
        raise ValueError("invalid scaled junction radius")
    ports = assign_tree_ports(inspect(path)["openings"], inlet_hint, outlet_axis)
    if _outlets(outlet_tree, allow_multifurcation) != {port["tag"] for port in ports[1:]}:
        raise ValueError("outlet tree does not cover every surface outlet")
    config = dict(type="surface", path=path.name, ports=ports, max_volume=max_volume)
    if wall is not None:
        config["wall"] = wall
    p, t, r, boundary = generate(config, scale, path)
    mesh, report = refine_junction(p, t, r, boundary, radius=radius,
                                   max_edges=max_edges, min_quality=min_quality,
                                   outlet_tree=outlet_tree, allow_multifurcation=allow_multifurcation)
    report["ports"] = ports
    return mesh, report


def _junction_pass(p, t, r, owner, marked, n, max_edges, min_quality, sizing,
                   limit, cell_limit, audit_only, lumen):
    from .refine import refine, evaluate_star

    counts = [0]*n

    targets = {}
    peak = 0.
    space = cell_limit - len(t)
    budget_skips = quality_skips = 0
    demand = [0]*n
    eligible = [0]*n

    def rank_edges(incidence):
        nonlocal peak
        # A complete star must lie in one protected junction neighborhood.
        edges = [e for e, ids in incidence.items()
                 if owner[ids[0]] >= 0 and np.all(owner[ids] == owner[ids[0]])]
        if edges:
            xyz = p[np.asarray(edges)]
            sizes = sizing.sample(xyz.mean(axis=1))
            lengths = np.linalg.norm(xyz[:,1]-xyz[:,0], axis=1)
            ratios = lengths/sizes
            if not np.isfinite(ratios).all():
                raise ValueError("nonfinite edge size ratio")
            peak = float(ratios.max())
            for edge, size, ratio in zip(edges, sizes, ratios):
                j = owner[incidence[edge][0]]
                eligible[j] += 1
                if ratio > limit:
                    demand[j] += 1
                    targets[edge] = (float(size), float(ratio))
        if audit_only:
            return []
        return sorted(targets, key=lambda e: (-targets[e][1], e))

    def local_stars(tasks):
        nonlocal space, budget_skips, quality_skips
        accepted = []
        for task in tasks:
            ids = task[1]
            j = owner[ids[0]]
            if j < 0 or counts[j] >= max_edges or not np.all(owner[ids] == j):
                continue
            if len(ids) > space:
                budget_skips += 1
                continue
            result = evaluate_star(task)
            if result is not None:
                space -= len(ids)
                counts[j] += 1
                accepted.append(result)
            else:
                quality_skips += 1
        return accepted

    q, cells, regions, history = refine(
        p, t, r, marked, dict(max_edges=max_edges if lumen or (n==1 and sizing is None) else len(t),
                              min_quality=min_quality, edge_policy="interior"), evaluator=local_stars,
        rank_edges=rank_edges if sizing is not None else None,
        check_before_reserving=lumen)
    if sizing is not None and not all(eligible):
        raise ValueError("no eligible junction star for sizing")
    for split in history:
        if sizing is not None:
            size, ratio = targets[tuple(split["edge"])]
            split.update(target_size_m=size, length_over_target=ratio)
        if not lumen:
            split["junction_index"] = int(owner[split["cells"][0]])
    stats = dict(eligible_edges=sum(eligible), oversized_edges=sum(demand),
                 max_length_over_target=peak, budget_skips=budget_skips, quality_skips=quality_skips)
    return q, cells, regions, history, counts, eligible, demand, stats


def _controls(options, initial, sizing):
    if options is None:
        # Retain the original fail-on-overflow behavior for single passes.
        return 1, 2*initial, 1., "junctions"
    if sizing is None:
        raise ValueError("adaptation requires centerline sizing")
    keys(options, ("max_passes",), ("max_cells", "relative_tolerance", "scope"))
    scope = options.get("scope", "junctions")
    if type(scope) is not str or scope not in ("junctions", "lumen"):
        raise ValueError("invalid adaptation scope")
    passes = options["max_passes"]
    cells = options.get("max_cells", 50000)
    tol = number(options.get("relative_tolerance", 0.), "relative_tolerance", positive=False)
    if (type(passes) is not int or not 1 <= passes <= 32 or type(cells) is not int
            or not initial <= cells <= 50000 or not 0 <= tol < 1):
        raise ValueError("invalid junction adaptation controls")
    return passes, cells, 1.+tol, scope


def refine_junction(points, tets, regions, exterior, *, radius, max_edges=32, min_quality=.01,
                    outlet_tree=(101,102), allow_multifurcation=False, sizing=None,
                    adaptation=None):
    """Refine existing SI Tet4 data with one inlet and an explicit outlet tree."""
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
    outlets = _outlets(outlet_tree, allow_multifurcation)
    if len(t)*len(outlets) > 4000000:
        raise ValueError("outlet distance work budget exceeded")
    if fluid_tags - {1, 3} - outlets:
        raise ValueError("unexpected fluid boundary tag")
    reports, owner, marked = _junctions(p, t, r, before, tags, radius, outlet_tree)
    if type(max_edges) is not int or not 1 <= max_edges <= 100000:
        raise ValueError("invalid per-junction edge budget")
    passes, cell_limit, limit, scope = _controls(adaptation, len(t), sizing)
    lumen = scope == "lumen"
    groups = reports
    if lumen:
        # A star spanning the original junction neighborhoods is eligible
        # as long as all incident cells are fluid and the edge is interior.
        owner = np.where(r == FLUID, 0, -1)
        marked = np.flatnonzero(owner >= 0)
        groups = [dict()]
    q, cells, regions = p, t, r
    history, rounds = [], []
    current = marked
    for index in range(passes+1):
        audit_only = index == passes or len(cells) == cell_limit
        start_count = len(cells)
        q, cells, regions, splits, counts, eligible, demand, stats = _junction_pass(
            q, cells, regions, owner, current, len(groups), max_edges, min_quality,
            sizing, limit, cell_limit, audit_only, lumen)
        if index == 0:
            if sizing is not None:
                sizing.report.update(eligible_edges=sum(eligible), oversized_edges=sum(demand))
            for j, item in enumerate(groups):
                if sizing is not None:
                    item.update(eligible_edges=eligible[j], oversized_edges=demand[j])
                item.update(marked_cells=int(np.count_nonzero(owner == j)), split_count=0)
        for item, count in zip(groups, counts):
            item["split_count"] += count
        if adaptation is None:
            if any(not count and (sizing is None or demand[j]) for j, count in enumerate(counts)):
                raise ValueError("no eligible junction star within radius and quality bounds")
            history = splits
            break
        if not splits:
            if not sum(demand):
                reason = "converged"
            elif stats["budget_skips"] or start_count == cell_limit:
                reason = "cell_limit"
            elif audit_only:
                reason = "pass_limit"
            else:
                reason = "stalled"
            break
        # refine emits children contiguously in parent order. Freeze the
        # original neighborhood so graph movement cannot hide residuals.
        multiplicity = np.ones(start_count, dtype=np.intp)
        for split in splits:
            split["pass_index"] = index
            multiplicity[split["cells"]] = 2
        owner = np.repeat(owner, multiplicity)
        current = np.flatnonzero(owner >= 0)
        history.extend(splits)
        rounds.append(dict(input_cells=start_count, output_cells=len(cells),
                           split_count=len(splits), **stats))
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
    report = dict(junctions=reports, radius_m=radius, marked_cells=len(marked),
                  initial_cells=len(t), final_cells=len(cells), splits=history)
    if sizing is not None:
        report["sizing"] = sizing.report
    if adaptation is not None:
        report["adaptation"] = dict(scope=scope, max_passes=passes, max_cells=cell_limit,
                                    ratio_limit=limit, passes=rounds, final=stats,
                                    stop_reason=reason, converged=reason == "converged")
    if lumen:
        report["lumen"] = dict(groups[0], max_edges_per_pass=max_edges,
                               initial_min_mean_ratio=float(before.mean_ratio[r == FLUID].min()),
                               final_min_mean_ratio=float(after.mean_ratio[regions == FLUID].min()))
    if len(reports) == 1:
        report["junction_m"] = reports[0]["junction_m"]
    return mesh, report
