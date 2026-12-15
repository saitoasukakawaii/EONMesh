"""Bounded reference-domain subdivision for unresolved quadratic Tet10 cells."""
import numpy as np

from .tet10_quality import _LATTICE, _TO_BERNSTEIN, _grad, jacobian_audit

_EDGES = np.array([(i, j) for i in range(4) for j in range(i+1, 4)])


def _children(vertices):
    # Longest edge in the symmetric barycentric reference metric, with
    # lexicographic tie-breaking. Both children partition the parent exactly.
    d = vertices[_EDGES[:, 0]]-vertices[_EDGES[:, 1]]
    i, j = _EDGES[np.argmax(np.einsum('ei,ei->e', d, d))]
    middle = (vertices[i]+vertices[j])*.5
    a, b = vertices.copy(), vertices.copy()
    a[i], b[j] = middle, middle
    return a, b


def _evaluate(x, vertices):
    # Restrict the original cubic determinant to this sub-tetrahedron.
    # Differentiate in the ORIGINAL reference coordinates: no child-map
    # volume factor enters, so all bounds share the original scaled units.
    locations = _LATTICE@vertices
    jac = np.einsum('ni,snj->sij', x, _grad(locations))
    det = np.linalg.det(jac)
    coeff = _TO_BERNSTEIN@det
    if not np.isfinite(det).all() or not np.isfinite(coeff).all():
        raise ValueError('nonfinite subdivided Tet10 determinant')
    return locations, det, coeff


def audit_recursive(points, cells, *, relative_floor=1e-10, max_depth=12,
                    max_subcells=4094, max_total_subcells=200000, backend="python"):
    """Refine only unresolved root bounds, without changing the actual mesh.

    +1: every covering leaf has Bernstein lower bound above the floor;
    -1: a directly evaluated determinant is nonpositive;
     0: unresolved (including depth or work exhaustion).

    The original root audit is unchanged. Each binary subdivision uses
    the original normalized geometry and cubic interpolation at mapped
    lattice nodes, not a new Tet10 geometric approximation. This is a
    floating-point sufficient gate, not an interval-arithmetic proof.
    Budgets count additional evaluated subcells, not root evaluations.
    """
    for name, value, limit in (('max_depth', max_depth, 24),
                               ('max_subcells', max_subcells, 100000),
                               ('max_total_subcells', max_total_subcells, 1000000)):
        if type(value) is not int or not 0 <= value <= limit:
            raise ValueError('invalid '+name)
    root = jacobian_audit(points, cells, relative_floor=relative_floor, backend=backend)
    p, t = np.asarray(points, dtype=float), np.asarray(cells)
    status = root['status'].copy()
    lower = root['min_bernstein_scaled'].copy()
    sampled = root['min_sampled_scaled'].copy()
    visits = np.zeros(len(t), dtype=np.int64)
    depth = np.zeros(len(t), dtype=np.int8)
    total = 0
    witnesses = []
    root_vertices = np.eye(4)
    stop = {'depth': 0, 'cell_budget': 0, 'total_budget': 0}
    for i in np.flatnonzero(status == 0):
        if max_depth == 0:
            stop['depth'] += 1
            continue
        if max_subcells == 0:
            stop['cell_budget'] += 1
            continue
        if total >= max_total_subcells:
            stop['total_budget'] += 1
            continue
        x = p[t[i]].copy()
        x -= x[:1].copy()
        x /= np.max(np.abs(x))  # same normalization as the root gate
        stack = [(v, 1) for v in reversed(_children(root_vertices))]
        certified_min = np.inf
        depth_exhausted = False
        while stack and visits[i] < max_subcells and total < max_total_subcells:
            v, level = stack.pop()
            locations, values, coeff = _evaluate(x, v)
            total += 1
            visits[i] += 1
            depth[i] = max(depth[i], level)
            k = int(np.argmin(values))
            s, lo = float(values[k]), float(coeff.min())
            sampled[i] = min(sampled[i], s)
            if s <= 0.:
                status[i] = -1
                witnesses.append(dict(cell_id=int(i), barycentric=locations[k].tolist(),
                                      determinant_scaled=s, depth=level))
                break
            if lo > relative_floor:
                certified_min = min(certified_min, lo)
            elif level < max_depth:
                stack.extend((w, level+1) for w in reversed(_children(v)))
            else:
                depth_exhausted = True
        if status[i] == -1:
            continue
        if not stack and not depth_exhausted:
            # Both branches of every split are represented by certified
            # leaves. Partial traversal must never produce a positive result.
            status[i] = 1
            lower[i] = certified_min
        elif stack:
            if total >= max_total_subcells:
                stop['total_budget'] += 1
            else:
                stop['cell_budget'] += 1
        else:
            stop['depth'] += 1
    return dict(status=status, root_status=root['status'],
                lower_bound_scaled=lower, min_sampled_scaled=sampled,
                subcells_evaluated=visits, max_depth_reached=depth,
                total_subcells_evaluated=total, max_depth=max_depth,
                max_subcells=max_subcells, max_total_subcells=max_total_subcells,
                relative_floor=float(relative_floor), unresolved_reasons=stop,
                refined_positive=int(np.count_nonzero((root['status'] == 0)&(status == 1))),
                refined_nonpositive=int(np.count_nonzero((root['status'] == 0)&(status == -1))),
                new_nonpositive_witnesses=witnesses, cell_id_base=0,
                all_positive=bool(np.all(status == 1)),
                sampled_nonpositive=int(np.count_nonzero(status == -1)),
                unresolved=int(np.count_nonzero(status == 0)),
                exact_arithmetic_certificate=False, geometry_changed=False)
