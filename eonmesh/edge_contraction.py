"""Conservative endpoint-only contraction of an interior tetrahedral edge.

This reference operation assumes an embedded conforming input complex.
It is a mesh topology/geometry operation, not a solution-field transfer.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .cavity import admissible
from .config import number
from .quality import analyze


class ContractionRejected(ValueError):
    """The requested directed contraction did not pass a geometric gate."""


@dataclass(frozen=True)
class EdgeContraction:
    points: np.ndarray
    cells: np.ndarray
    regions: np.ndarray
    tags: np.ndarray | None  # aligned to the new analysis.faces
    point_ids: np.ndarray   # new point -> original point, zero based
    cell_ids: np.ndarray    # surviving cell identity, NOT a field transfer map
    report: dict


def _connected(graph):
    if not graph:
        return False
    seen = set()
    stack = [next(iter(graph))]
    while stack:
        v = stack.pop()
        if v in seen:
            continue
        seen.add(v)
        stack.extend(graph[v]-seen)
    return len(seen) == len(graph)


def _cycle(edges):
    """A nonempty simple closed one-dimensional link."""
    edges = [tuple(sorted(row)) for row in edges]
    if len(edges) < 3 or len(set(edges)) != len(edges):
        return False
    adj = defaultdict(set)
    for a, b in edges:
        if a == b:
            return False
        adj[a].add(b)
        adj[b].add(a)
    return all(len(v) == 2 for v in adj.values()) and _connected(adj)


def _sphere(triangles):
    """Check a connected triangulated 2-manifold link with Euler number 2.

    Edge incidence alone is insufficient: vertex links must each be one
    simple cycle, which also rejects pinched or disconnected vertex stars.
    """
    tris = [tuple(sorted(row)) for row in triangles]
    if len(tris) < 4 or len(set(tris)) != len(tris):
        return False
    incidence = Counter()
    adj = defaultdict(set)
    links = defaultdict(list)
    for tri in tris:
        if len(tri) != 3 or len(set(tri)) != 3:
            return False
        for a, b in combinations(tri, 2):
            incidence[(a, b)] += 1
            adj[a].add(b)
            adj[b].add(a)
        for v in tri:
            links[v].append(tuple(a for a in tri if a != v))
    return (all(count == 2 for count in incidence.values())
            and _connected(adj)
            and len(adj)-len(incidence)+len(tris) == 2
            and all(_cycle(e) for e in links.values()))


def _closure(maximal):
    result = {()}
    for simplex in maximal:
        for k in range(1, len(simplex)+1):
            result.update(combinations(sorted(simplex), k))
    return result


def _links(t, u, v):
    us = t[np.any(t == u, axis=1)]
    vs = t[np.any(t == v, axis=1)]
    both = us[np.any(us == v, axis=1)]
    lu = [tuple(int(i) for i in row if i != u) for row in us]
    lv = [tuple(int(i) for i in row if i != v) for row in vs]
    le = [tuple(int(i) for i in row if i != u and i != v) for row in both]
    a, b, c = _closure(lu), _closure(lv), _closure(le)
    return dict(edge_exists=bool(len(both)), keep_link_sphere=_sphere(lu),
                remove_link_sphere=_sphere(lv), edge_link_cycle=_cycle(le),
                link_condition=bool(len(both)) and a.intersection(b) == c,
                edge_star_cells=len(both), keep_star_cells=len(us),
                remove_star_cells=len(vs))


def _validate_edge(edge, n):
    if (not isinstance(edge, (tuple, list, np.ndarray))
            or isinstance(edge, np.ndarray) and edge.ndim != 1
            or len(edge) != 2
            or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                   or not 0 <= i < n for i in edge) or edge[0] == edge[1]):
        raise ValueError("invalid directed contraction edge")
    return tuple(map(int, edge))


def audit_link(cells, edge):
    """Inspect full simplicial links (vertices, edges and triangles)."""
    t = np.asarray(cells)
    if (t.ndim != 2 or t.shape[1] != 4 or t.dtype.kind not in "iu"
            or not len(t) or t.min() < 0 or len(t) > 500000
            or np.any(np.diff(np.sort(t, axis=1), axis=1) == 0)
            or len(np.unique(np.sort(t, axis=1), axis=0)) != len(t)):
        raise ValueError("invalid Tet4 topology")
    u, v = _validate_edge(edge, int(t.max())+1)
    return _links(t, u, v)


def _face_key(face):
    ids = tuple(map(int, face))
    k = ids.index(min(ids))
    return ids[k:]+ids[:k]


def _boundary(analysis, regions, ids, tags):
    out = {}
    for k, (face, owner, neighbor) in enumerate(
            zip(ids[analysis.faces], analysis.owners, analysis.neighbors)):
        out[_face_key(face)] = (
            int(regions[owner]), int(regions[neighbor]) if neighbor >= 0 else 0,
            None if tags is None else int(tags[k]))
    return out


def contract_edge(points, cells, regions, edge, *, tags=None, protected_nodes=(),
                  min_quality=.05, max_star_cells=4096):
    """Contract directed (keep, remove) edge without moving surviving vertices.

    Both endpoints must be interior to the same material, with spherical
    vertex links and a cyclic edge link. Every boundary/interface vertex
    and optional protected node is locked. Optional physical tags follow
    analyze(points,cells,regions).faces. No automatic reorientation of
    replacement tets is allowed, so the determinant signs along the
    endpoint-collapse path cannot be hidden by changing connectivity order.

    Returns a new array mesh, or raises without modifying the source.
    The retained cell identity is not an overlap or conservative transfer
    map: general edge contraction is not necessarily nested.
    """
    p, t, r = map(np.asarray, (points, cells, regions))
    if len(t) > 500000:
        raise ValueError("reference contraction mesh size exceeded")
    before = analyze(p, t, r)
    p = p.astype(float, copy=False)
    t = t.astype(np.intp, copy=False)
    u, v = _validate_edge(edge, len(p))
    floor = number(min_quality, "contraction minimum quality")
    if floor > 1 or type(max_star_cells) is not int or not 4 <= max_star_cells <= 100000:
        raise ValueError("invalid contraction controls")
    protected = np.asarray(protected_nodes)
    if (protected.ndim != 1 or (len(protected) and
            (protected.dtype.kind not in "iu" or protected.min() < 0
             or protected.max() >= len(p) or len(np.unique(protected)) != len(protected)))):
        raise ValueError("invalid protected nodes")
    locked = set(map(int, before.faces.ravel())) | set(map(int, protected))
    if u in locked or v in locked:
        raise ContractionRejected("contraction touches a protected endpoint")
    tags = None if tags is None else np.asarray(tags)
    if tags is not None and (tags.shape != (len(before.faces),) or
                            tags.dtype.kind not in "iu" or np.any(tags <= 0)):
        raise ValueError("invalid boundary tags")

    use_u = np.any(t == u, axis=1)
    use_v = np.any(t == v, axis=1)
    union = use_u | use_v
    if np.count_nonzero(union) > max_star_cells:
        raise ContractionRejected("contraction star budget exceeded")
    if len(np.unique(r[union])) != 1:
        raise ContractionRejected("contraction crosses a material junction")
    link = _links(t[union], u, v)
    if not all(link[k] for k in ("edge_exists", "keep_link_sphere",
                               "remove_link_sphere", "edge_link_cycle", "link_condition")):
        raise ContractionRejected("interior simplicial link condition failed")

    vanish = use_u & use_v
    changed = use_v & ~use_u
    new_star = t[changed].copy()
    new_star[new_star == v] = u
    if not len(new_star):
        raise ContractionRejected("empty replacement cavity")
    # The deleted star's oriented boundary and integrated volume must
    # match the replacement exactly, in addition to positive endpoint
    # determinants and local quality improvement.
    gain = admissible(p, t[use_v], new_star, floor)
    if gain is None:
        raise ContractionRejected("contraction cavity orientation, volume or quality gate failed")

    cell_ids = np.flatnonzero(~vanish)
    raw = t[cell_ids].copy()
    raw[raw == v] = u
    ids = np.flatnonzero(np.arange(len(p)) != v)
    inverse = np.full(len(p), -1, dtype=np.intp)
    inverse[ids] = np.arange(len(ids))
    newp, newt, newr = p[ids].copy(), inverse[raw], r[cell_ids].copy()
    try:
        after = analyze(newp, newt, newr)
    except ValueError as exc:
        raise ContractionRejected("contracted global mesh is invalid") from exc
    merged_link = [tuple(int(i) for i in row if i != u)
                   for row in raw[np.any(raw == u, axis=1)]]
    if not _sphere(merged_link):
        raise ContractionRejected("contracted vertex link is not spherical")

    original = _boundary(before, r, np.arange(len(p)), tags)
    try:
        newtags = None if tags is None else np.asarray(
            [original[_face_key(f)][2] for f in ids[after.faces]], dtype=tags.dtype)
    except KeyError as exc:
        raise ContractionRejected("contraction changed protected triangles") from exc
    if _boundary(after, newr, ids, newtags) != original:
        raise ContractionRejected("contraction changed oriented boundary, interface or tags")
    if before.report["regions"].keys() != after.report["regions"].keys():
        raise ContractionRejected("contraction changed material set")
    drift = {}
    for label, old in before.report["regions"].items():
        new = after.report["regions"][label]
        drift[label] = float(new["volume"]["sum"]/old["volume"]["sum"]-1.)
        if (not np.isclose(new["volume"]["sum"], old["volume"]["sum"], rtol=1e-12, atol=0)
                or any(new["mean_ratio"][k]+1e-12 < old["mean_ratio"][k]
                       for k in ("min", "p05", "mean"))):
            raise ContractionRejected("contraction degraded regional volume or quality")
    report = dict(format=1, operation="interior-endpoint-edge-contraction",
                  keep_node=u, removed_node=v, cell_id_base=0, node_id_base=0,
                  deleted_cells=np.flatnonzero(vanish).tolist(),
                  changed_cells=np.flatnonzero(changed).tolist(),
                  link=link, merged_link_sphere=True,
                  min_quality=floor, cavity_min_gain=gain, regional_volume_change=drift,
                  before=before.report, after=after.report,
                  boundary_preserved=True, tags_verified=tags is not None,
                  surviving_coordinates_unchanged=True, field_transfer_verified=False,
                  global_intersection_certificate=False)
    return EdgeContraction(newp, newt, newr, newtags, ids, cell_ids, report)
