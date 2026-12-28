"""Constrained junction normals and bounded local repair of complete layer stacks."""
import json

import numpy as np

from .collision import TriangleContactError, check_intersections
from .layer_clearance import _propagate, limit
from .layer_clearance import settings as clearance_settings
from .layer_feedback import CoreFeedback, _check_field, _inner, _validate, settings
from .layer_feedback_bundle import _source
from .layer_thickness import wall_targets
from .schema import WALL, keys, number
from .wedge_quality import _wedge_status


def controls(config, ratio):
    if "feedback_guard" in config:
        raise ValueError("branch_repair and feedback_guard are mutually exclusive")
    guard = config["branch_repair"]
    keys(guard, (), ("shrink_factor", "min_fraction", "max_retries", "min_cosine", "balance_above_deg"))
    floor = number(guard.get("min_cosine", .02), "branch_repair.min_cosine")
    if floor >= 1:
        raise ValueError("branch_repair.min_cosine must be in (0,1)")
    policy = settings({**{k: v for k, v in guard.items() if k not in ("min_cosine", "balance_above_deg")},
                       "max_neighbor_ratio": ratio})
    if "clearance_guard" in config:
        policy["min_fraction"] = max(
            policy["min_fraction"], clearance_settings(config["clearance_guard"])["min_fraction"])
    if "balance_above_deg" in guard:
        angle = number(guard["balance_above_deg"], "balance_above_deg", positive=False)
        if not 0 <= angle <= 90:
            raise ValueError("balance_above_deg must be in [0,90]")
        policy["balance_above_deg"] = angle
    return dict(policy, min_cosine=floor)


def _balance(out, local, normals, tangent, threshold):
    """Improve worst incident cosines by minimizing norm in each normal hull.

    Project face normals onto the permitted subspace first. A minimum-norm
    convex combination gives the max-min direction when the hull excludes
    zero. Keep the best *measured* candidate during bounded Frank-Wolfe steps.
    """
    ids = local.ravel()
    face = np.repeat(normals, 3, axis=0)
    plane = tangent[ids]
    face -= np.einsum("ij,ij->i", face, plane)[:, None]*plane
    rows = np.arange(len(ids))
    guess = np.zeros_like(out)
    np.add.at(guess, ids, face)
    guess /= np.bincount(ids)[:, None]
    best = np.full(len(out), np.inf)
    np.minimum.at(best, ids, np.einsum("ij,ij->i", face, out[ids]))
    changed = np.zeros(len(out), dtype=bool)
    active = best < np.cos(np.radians(threshold))
    if not active.any():
        return changed
    for _ in range(32):
        dot = np.einsum("ij,ij->i", face, guess[ids])
        low = np.full(len(out), np.inf)
        np.minimum.at(low, ids, dot)
        length = np.linalg.norm(guess, axis=1)
        score = np.divide(low, length, out=np.full_like(low, -np.inf), where=length > 1.e-14)
        improve = active & (score > best + 1.e-10)
        out[improve] = guess[improve]/length[improve, None]
        best[improve] = score[improve]
        changed |= improve
        gap = length**2-low
        if gap[active].max() < 1.e-10:
            break
        # Break ties in input order for reproducible geometric replay.
        hit = dot == low[ids]
        worst = np.full(len(out), len(ids))
        np.minimum.at(worst, ids[hit], rows[hit])
        step = face[worst]-guess
        norm2 = np.einsum("ij,ij->i", step, step)
        alpha = np.divide(gap, norm2, out=np.zeros_like(gap), where=norm2 > 1.e-20)
        guess += np.clip(alpha, 0., 1.)[:, None]*step
    return changed


def _directions(p, wall, nodes, planes, smoothing, floor, balance=None):
    """Project the smoothed angle average into the incident normal half-spaces."""
    from .surface import _directions as average
    from .surface import normals

    out = average(p, wall, nodes, planes, smoothing, weighting="angle")
    n = normals(p, wall)
    n /= np.linalg.norm(n, axis=1)[:, None]
    local = np.searchsorted(nodes, wall)
    tangent = np.zeros_like(out)
    for rim, normal in planes:
        tangent[np.searchsorted(nodes, rim)] = normal
    # Correct the worst incident constraint of each affected vertex at once.
    # Projecting the gradient too keeps all corrections in the port plane.
    changed = (_balance(out, local, n, tangent, balance) if balance is not None
               else np.zeros(len(nodes), dtype=bool))
    for _ in range(64):
        dot = np.einsum("ijk,ik->ij", out[local], n)
        face, corner = np.nonzero(dot < floor)
        if not len(face):
            if not np.isfinite(dot).all():
                raise ValueError("invalid branch direction")
            return -out, int(changed.sum()), float(dot.min())
        idx = local[face, corner]
        order = np.argsort(dot[face, corner], kind="stable")
        active, first = np.unique(idx[order], return_index=True)
        worst = face[order[first]]
        grad = n[worst].copy()
        plane = tangent[active]
        grad -= np.einsum("ij,ij->i", grad, plane)[:, None]*plane
        length2 = np.einsum("ij,ij->i", grad, grad)
        if np.any(length2 < floor**2):
            break
        error = floor+1e-8-np.einsum("ij,ij->i", out[active], grad)
        out[active] += (error/length2)[:, None]*grad
        out[active] /= np.linalg.norm(out[active], axis=1)[:, None]
        changed[active] = True
    raise ValueError("branch_repair could not satisfy incident faces and locked port planes")


def _folds(x, wedges):
    """Check exact Wedge6 minima and every possible middle tetrahedron.

    The core mesher may renumber boundary nodes. The other two tetrahedra
    use corner Jacobians already checked by _wedge_status.
    """
    _, _, bad = _wedge_status(x, wedges)
    low, high = x[wedges[:, :3]], x[wedges[:, 3:]]
    split = np.zeros(len(wedges), dtype=bool)
    for b in range(3):
        lift = high[:, b]-low[:, b]
        for sign in (1, -1):
            a, c = (b-sign) % 3, (b+sign) % 3
            cross = np.cross(low[:, b]-low[:, a], high[:, c]-high[:, b])
            det = sign*np.einsum("ij,ij->i", cross, lift)
            split |= ~np.isfinite(det) | (det <= 0)
    return bad, split


def _stack(p, inner, nodes, local, rim, fractions):
    """Use the same linear interpolation as actual assembly, from core to wall."""
    positions = [inner]
    levels, bands, wedges = [], [], []
    lower = nodes
    wall = p[nodes]
    offset = wall-inner[nodes]
    for k, s in enumerate(fractions[-2::-1]):
        positions.append(wall if s == 0 else wall-s*offset)
        upper = np.arange(len(nodes))+len(p)+k*len(nodes)
        levels.append(lower[local])
        wedges.append(np.column_stack((lower[local], upper[local])))
        i, j = lower[rim].T
        u, v = upper[rim].T
        bands.extend((np.column_stack((i, j, v)), np.column_stack((i, u, v))))
        lower = upper
    levels.append(lower[local])
    return np.vstack(positions), np.vstack(wedges), np.vstack((*levels, *bands))


def _contact(x, shell, witness):
    """Check a recorded contact pair on replay or search the complete shell."""
    if witness is not None:
        if (not isinstance(witness, list) or len(witness) != 2
                or any(type(i) is not int for i in witness)
                or not 0 <= witness[0] < witness[1] < len(shell)):
            raise ValueError("invalid branch_repair contact witness")
        shell = shell[witness]
    try:
        check_intersections(x, shell, context="branch layer shells")
    except TriangleContactError as exc:
        return list(exc.triangles) if witness is None else witness
    if witness is not None:
        raise ValueError("recorded branch_repair pair is not a collision")
    return None


def repair(points, faces, tags, config, scale, *, replay=None):
    """Preflight the whole inward layer stack. Never run a volume mesher."""
    from .surface import normals
    from .surface_layers import port_geometry
    from .surface_layers import settings as layer_settings

    _, fractions, smoothing = layer_settings(config)
    p, f, t = _source(points, faces, tags)
    wall, caps = f[t == WALL], f[t != WALL]
    nodes, requested, field = wall_targets(p*scale, wall, config, scale)
    policy = controls(config, field["neighbor_ratio_limit"])
    planes, edge_tags = port_geometry(p, f, t, nodes)
    rim = np.asarray([edge for edge, labels in edge_tags.items() if len(labels) == 1], dtype=int)
    work = len(f)+(len(wall)+2*len(rim))*config["layers"]
    if work*(policy["max_retries"]+1) > 4000000:
        raise ValueError("branch_repair swept layer work budget exceeded")
    check_intersections(p, f, context="branch source")
    d, corrected, cosine = _directions(p, wall, nodes, planes, smoothing, policy["min_cosine"],
                                      policy.get("balance_above_deg"))
    initial, rays = requested, None
    if "clearance_guard" in config:
        initial, rays = limit(p*scale/scale, wall, nodes, d, requested, config["clearance_guard"],
                              max_neighbor_ratio=policy["max_neighbor_ratio"])
    p, f, d, requested, h, nodes, edges, inv, _, normal = _validate(
        p, f, t, d, requested, initial, policy)
    if not len(rim) or np.any(inv[rim] < 0):
        raise ValueError("invalid branch_repair port rims")
    source = np.r_[np.arange(len(p)), np.tile(nodes, config["layers"])]
    recorded = [] if replay is None else replay.get("operations")
    if not isinstance(recorded, list) or len(recorded) > policy["max_retries"]:
        raise ValueError("invalid branch_repair operation budget")
    steps = []
    while True:
        inner = _inner(p, nodes, d, h, move_caps=len(p) != len(nodes), faces=f, tags=t)
        dot = np.einsum("ij,ij->i", normals(inner, f), normal)
        if not np.isfinite(dot).all():
            raise ValueError("invalid branch_repair candidate orientation")
        flipped = np.flatnonzero(dot <= 0)
        x, wedges, shell = _stack(p, inner, nodes, inv[wall], inv[rim], fractions)
        folded, split = _folds(x, wedges)
        bad = (folded | split).reshape(-1, len(wall)).any(axis=0)
        if len(flipped) or bad.any():
            affected = np.vstack((f[flipped], wall[bad]))
            step = dict(kind="fold", reversed_faces=int(len(flipped)),
                        invalid_wedges=int(folded.sum()), invalid_splits=int(split.sum()))
        else:
            entry = recorded[len(steps)] if len(steps) < len(recorded) else {}
            if not isinstance(entry, dict):
                raise ValueError("invalid branch_repair operation")
            shell = np.vstack((shell, caps))
            pair = _contact(x, shell, entry.get("triangles"))
            if pair is None:
                break
            affected = source[shell[pair]]
            step = dict(kind="contact", triangles=pair)
        if len(steps) >= policy["max_retries"]:
            raise ValueError("branch_repair retry budget exhausted")
        # Cap-interior coordinates depend on their own rim, not on other ports.
        ids = np.unique(affected)
        if np.any(inv[ids] < 0):
            for port, (ring, _) in zip(np.unique(t[t != WALL]), planes):
                if np.intersect1d(ids[inv[ids] < 0], f[t == port]).size:
                    ids = np.union1d(ids, ring)
        movable = inv[ids]
        movable = movable[movable >= 0]
        cap = h.copy()
        cap[movable] = np.maximum(h[movable]*policy["shrink_factor"],
                                  requested[movable]*policy["min_fraction"])
        out = _propagate(cap, edges, policy["max_neighbor_ratio"])
        worst = _check_field(out, requested, edges, policy)
        if np.any(out > h) or not np.any(out < h):
            raise ValueError("branch_repair reached minimum thickness fraction")
        step.update(affected_nodes=int(len(movable)), reduced_nodes=int(np.sum(out < h)),
                    min_retained_fraction=float(np.min(out/requested)), max_neighbor_ratio=worst)
        steps.append(step)
        h = out
    report = dict(format=1, settings=policy, operations=steps, retries=len(steps),
                  corrected_directions=corrected, min_incident_cosine=cosine,
                  reduced_nodes=int(np.sum(h < requested)), min_retained_fraction=float(np.min(h/requested)),
                  min_effective_thickness=float(h.min()), max_effective_thickness=float(h.max()),
                  max_effective_neighbor_ratio=_check_field(h, requested, edges, policy),
                  checked_wedges=int(len(wedges)), checked_shell_triangles=int(len(shell)),
                  wedge_jacobian_checked=True, all_split_orders_checked=True,
                  discrete_shell_contact_checked=True, locked_port_planes=len(planes))
    if rays is not None:
        report["clearance_guard"] = rays
    if replay is not None and json.dumps(report, sort_keys=True) != json.dumps(replay, sort_keys=True):
        raise ValueError("branch_repair receipt differs from geometric replay")
    return CoreFeedback(inner, nodes, h, report)
