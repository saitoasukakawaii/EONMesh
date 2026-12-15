"""Registered planar sections along a curved, single-branch vessel."""
import numpy as np

from .config import FLUID, SOLID, WALL, EXTERIOR
from .quality import _metrics, analyze


def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or np.any(length <= 0):
        raise ValueError("undefined vessel direction")
    return v / length


def sweep_sections(centerline, profiles, initial_axis):
    """Lift corresponding local (u,v) samples using minimal tangent rotations."""
    c, q, axis = map(np.asarray, (centerline, profiles, initial_axis))
    if (c.ndim != 2 or c.shape[1] != 3 or len(c) < 2 or axis.shape != (3,)
            or q.ndim != 3 or q.shape[0] != len(c) or q.shape[1] < 3 or q.shape[2] != 2
            or any(a.dtype.kind not in "iuf" or not np.isfinite(a).all()
                   for a in (c, q, axis))):
        raise ValueError("invalid centerline or profiles")
    c = c.astype(float, copy=False)
    edges = _unit(np.diff(c, axis=0))
    inner = edges[1:] + edges[:-1]
    if np.any(np.linalg.norm(inner, axis=1) < 1e-8):
        raise ValueError("centerline reversal")
    tangents = np.vstack((edges[0], _unit(inner), edges[-1]))
    u = _unit(axis.astype(float))
    u = u - (u @ tangents[0])*tangents[0]
    if np.linalg.norm(u) < 1e-10:
        raise ValueError("initial axis parallel to tangent")
    frames = []
    for i, t in enumerate(tangents):
        if i:
            previous = tangents[i-1]
            k = np.cross(previous, t)
            denom = 1 + previous @ t
            if denom < 1e-10:
                raise ValueError("ambiguous frame transport")
            u = u + np.cross(k, u) + np.cross(k, np.cross(k, u))/denom
        u = _unit(u - (u @ t)*t)
        frames.append((u, np.cross(t, u)))
    return c[:, None, :] + q @ np.asarray(frames)


def _check_rings(offsets, centers, outer):
    scale = np.linalg.norm(offsets, axis=2).max(axis=1)
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("invalid section radius")
    rays = offsets / scale[:, None, None]
    following = np.roll(rays, -1, axis=1)
    cross = np.cross(rays, following)
    normals = _unit(cross.sum(axis=1))
    if np.any(np.abs((rays*normals[:, None]).sum(axis=2)) > 1e-10):
        raise ValueError("nonplanar section or off-plane center")
    angles = np.arctan2((cross*normals[:, None]).sum(axis=2), (rays*following).sum(axis=2))
    if np.any(angles <= 0) or np.any(np.abs(angles.sum(axis=1) - 2*np.pi) > 1e-10):
        raise ValueError("expected one star-shaped turn around each center")
    # Require each plane to separate earlier and later rings, including
    # the solid wall. Process one plane at a time to bound memory.
    for i, (origin, normal) in enumerate(zip(centers, normals)):
        depth = (outer - origin) @ normal
        if np.any(depth[:i] >= 0) or np.any(depth[i+1:] <= 0):
            raise ValueError("section planes do not separate ordered rings")


def _split(faces, width, reverse, priority):
    # A single vertex order for the whole slab induces one diagonal
    # on every shared side. Correct permutation parity, never geometry.
    order = np.argsort(priority[faces], axis=1)
    if reverse:
        order = order[:, ::-1]
    a, b, c = np.take_along_axis(faces, order, axis=1).T
    A, B, C = a+width, b+width, c+width
    cells = np.stack((a,b,c,C, a,b,C,B, a,A,B,C), axis=1).reshape(-1,3,4)
    odd = (order[:,1] - order[:,0]) % 3 != 1
    cells[odd] = cells[odd][:,:, [1,0,2,3]]
    return cells.reshape(-1,4)


def curved_vessel(sections, *, centers=None, core_fraction=.7, wall_fraction=0.,
                  min_mean_ratio=0.):
    """Build a tagged Tet4 sweep, returning write_transition_msh inputs and quality."""
    s = np.asarray(sections)
    if (s.ndim != 3 or s.shape[2] != 3 or len(s) < 2 or s.shape[1] < 3
            or s.dtype.kind not in "iuf" or not np.isfinite(s).all()
            or type(core_fraction) not in (int, float) or not 0 < core_fraction < 1
            or type(wall_fraction) not in (int, float) or not 0 <= wall_fraction < np.inf):
        raise ValueError("invalid vessel sections or wall fraction")
    m, n = s.shape[:2]
    if (m-1)*n*(15 if wall_fraction else 9) > 50000:
        raise ValueError("curved vessel exceeds transition cell budget")
    s = s.astype(float, copy=False)
    c = s.mean(axis=1) if centers is None else np.asarray(centers)
    if c.shape != (m,3) or c.dtype.kind not in "iuf" or not np.isfinite(c).all():
        raise ValueError("invalid section centers")
    c = c.astype(float, copy=False)
    offsets = s-c[:,None]
    blocks = [c[:,None], c[:,None] + core_fraction*offsets, s]
    if wall_fraction:
        blocks.append(s + wall_fraction*offsets)
    _check_rings(offsets, c, blocks[-1])
    points = np.concatenate(blocks, axis=1).reshape(-1,3)
    width = len(points)//m
    a = 1 + np.arange(n)
    b = np.roll(a,-1)
    faces = [np.column_stack((np.zeros_like(a),a,b))]
    for band in range(len(blocks)-2):
        u, v = a+band*n, b+band*n
        faces.extend((np.column_stack((u,u+n,v+n)), np.column_stack((u,v+n,v))))
    faces = np.vstack(faces)
    tags = np.full(3*len(faces), FLUID)
    tags[9*n:] = SOLID
    regions = np.tile(tags, m-1)
    radial = np.arange(width)
    angular = radial.copy()
    angular[1:] = 1 + np.arange(width-1).reshape(-1,n).T.ravel().argsort()
    splits = [_split(faces, width, reverse, priority)
              for priority in (radial, angular) for reverse in (False, True)]
    cells, scores = [], []
    for k in range(m-1):
        choices = []
        for split in splits:
            candidate = split + k*width
            try:
                score = float(_metrics(points, candidate)[1].min())
            except ValueError:
                score = 0.
            choices.append(score)
        best = int(np.argmax(choices))
        if choices[best] <= 0:
            raise ValueError(f"no positive tetrahedral split for slab {k}")
        cells.append(splits[best] + k*width)
        scores.append(choices)
    tets = np.vstack(cells)
    audit = analyze(points, tets, regions, min_mean_ratio=min_mean_ratio)
    boundary = []
    for face, owner, neighbor in zip(audit.faces, audit.owners, audit.neighbors):
        if neighbor >= 0:
            continue
        if face.max() < width or face.min() >= len(points)-width:
            tag = (11 if regions[owner] == SOLID else 1) + int(face.min() >= len(points)-width)
        elif np.all(face % width >= width-n):
            tag = EXTERIOR if wall_fraction else WALL
        else:
            raise ValueError("unexpected opening in curved vessel")
        boundary.append((tuple(face), tag))
    mesh = dict(points=points, tets=tets, regions=regions, boundary=boundary)
    return mesh, dict(slab_scores=scores, min_mean_ratio=float(audit.mean_ratio.min()))
