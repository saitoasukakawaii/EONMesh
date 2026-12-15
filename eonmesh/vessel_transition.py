"""Single-branch mixed vessel mesh from registered, parallel lumen rings."""
import numpy as np

from .config import FLUID, SOLID, EXTERIOR, WALL
from .pyramid_transition import build_transitions, _check_plane
from .layers import fractions as layer_fractions
from .quality import _metrics
from .transition_msh import _triangles


def _profile(points):
    if np.any(np.diff(points[:, 0, 2]) <= 0) or np.any(np.ptp(points[:, :, 2], axis=1)):
        raise ValueError("expected constant z per ring and increasing station z")
    centers = points[:, :1] + (points - points[:, :1]).mean(axis=1, keepdims=True)
    offsets = points - centers
    scale = np.abs(offsets).max(axis=(1, 2))
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("invalid ring extent")
    profile = offsets / scale[:, None, None]
    if not np.allclose(profile, profile[:1], atol=1e-12, rtol=0):
        raise ValueError("registered rings must agree up to translation and uniform scaling")
    x, y = profile[0, :, :2].T
    u, v = np.roll(x, -1), np.roll(y, -1)
    turns = np.arctan2(x*v-y*u, x*u+y*v)
    if np.any(turns <= 0) or not np.isclose(turns.sum(), 2*np.pi, atol=1e-12, rtol=0):
        raise ValueError("expected a single counterclockwise star-shaped ring")
    return centers, offsets


def _core(points, lower, upper, ring, next_ring):
    # A common apex choice across the slab keeps radial faces conforming.
    candidates = [[], []]
    for i, j in zip(range(len(ring)), np.roll(np.arange(len(ring)), -1)):
        a, b, A, B = ring[i], ring[j], next_ring[i], next_ring[j]
        for tri in _triangles((a,A,B,b)):
            candidates[0].append((*tri, lower))
            candidates[1].append((*tri, upper))
        candidates[0].append((lower, upper, A, B))
        candidates[1].append((lower, a, b, upper))
    scores = [float(_metrics(points, np.asarray(t))[1].min()) for t in candidates]
    choice = int(scores[1] > scores[0])
    return candidates[choice], scores, choice


def vessel_transition(sections, *, core_fraction=0.7, wall_fraction=0.0,
                      fluid_layers=1, solid_layers=1, fluid_growth=1., solid_growth=1.):
    """Generate Tet4/Pyramid5 core and Wedge6 layers from SI lumen points.

    sections has shape (stations, sectors, 3), without a repeated endpoint.
    The optional solid thickness is a fraction of each local radial vector.
    The returned mesh dictionary can be passed to write_transition_msh.
    """
    s = np.asarray(sections)
    if (s.ndim != 3 or s.shape[2] != 3 or len(s) < 2 or s.shape[1] < 3
            or s.dtype.kind not in "iuf" or not np.isfinite(s).all()):
        raise ValueError("invalid lumen sections")
    if (type(core_fraction) not in (float, int) or not 0 < core_fraction < 1
            or type(wall_fraction) not in (float, int) or not 0 <= wall_fraction < np.inf):
        raise ValueError("invalid radial fractions")
    m, n = s.shape[:2]
    fluid = layer_fractions(fluid_layers, fluid_growth)
    solid = layer_fractions(solid_layers, solid_growth)
    if not wall_fraction and (solid_layers != 1 or solid_growth != 1):
        raise ValueError("solid spacing requires a solid wall")
    bands = fluid_layers + (solid_layers if wall_fraction else 0)
    if (m-1)*n*(3+2*bands) > 50000:
        raise ValueError("vessel exceeds transition cell budget")
    s = s.astype(float, copy=False)
    centers, offsets = _profile(s)
    # Both progressions start at the prescribed lumen. Connectivity runs
    # from the core outward, so traverse fluid spacings in reverse order.
    blocks = [centers, centers + core_fraction*offsets]
    blocks.extend(s - d*(1-core_fraction)*offsets for d in fluid[-2:0:-1])
    blocks.append(s)
    if wall_fraction:
        blocks.extend(s + d*wall_fraction*offsets for d in solid[1:])
    points = np.concatenate(blocks, axis=1).reshape(-1, 3)
    width = 1 + (bands+1)*n
    ids = np.arange(len(points)).reshape(m, width)
    rings = ids[:, 1:].reshape(m, bands+1, n)
    tets, wedges, materials, scores, choices = [], [], [], [], []
    for k in range(m-1):
        core, score, choice = _core(points, ids[k,0], ids[k+1,0],
                                    rings[k,0], rings[k+1,0])
        tets.extend(core)
        scores.append(score)
        choices.append(choice)
        for band in range(bands):
            inner, outer = rings[k, band:band+2]
            for i in range(n):
                j = (i+1) % n
                for tri in ((inner[i], outer[i], outer[j]), (inner[i], outer[j], inner[j])):
                    wedges.append((*tri, *(v+width for v in tri)))
                    materials.append(SOLID if band >= fluid_layers else FLUID)
    result = build_transitions(points, tets=tets, wedges=wedges)
    if len(result["pyramids"]) != n*(m-1):
        raise ValueError("incomplete vessel transition")
    regions = np.asarray([FLUID]*len(result["tets"]) + materials
                         + [FLUID]*len(result["pyramids"]))
    boundary = []
    for face, owner, neighbor in result["audit"]["faces"]:
        if len(face) == 4:
            _check_plane(points[list(face)])
        if neighbor >= 0:
            continue
        if max(face) < width or min(face) >= len(points)-width:
            tag = (11 if regions[owner] == SOLID else 1) + int(min(face) >= len(points)-width)
        else:
            if any(v % width < width-n for v in face):
                raise ValueError("unexpected interior crack")
            tag = EXTERIOR if wall_fraction else WALL
        boundary.append((face, tag))
    mesh = dict(points=points, regions=regions, boundary=boundary,
                **{name: result[name] for name in ("tets", "wedges", "pyramids")})
    return mesh, dict(core_mean_ratio_candidates=scores, upper_apex=choices,
                      fluid_spacing=((1-core_fraction)*np.diff(fluid)).tolist(),
                      solid_spacing=(wall_fraction*np.diff(solid)).tolist() if wall_fraction else [],
                      minima=result["audit"]["minima"])


def optimize_vessel_transition(sections, *, core_fractions, wall_fraction=0.,
                               min_tet_ratio=.01, min_pyramid_jacobian=.01,
                               fluid_layers=1, solid_layers=1, fluid_growth=1., solid_growth=1.):
    """Choose a registered-ring core fraction by worst fluid Wedge6 quality.

    Score each prism by minimum Jacobian divided by cubed vertex diameter.
    All candidate meshes use the same lumen and outer wall coordinates.
    """
    from .config import number
    from .wedge_quality import _wedge_metrics

    if not isinstance(core_fractions, (list, tuple)) or not 1 <= len(core_fractions) <= 16:
        raise ValueError("expected one to sixteen core fractions")
    fractions = [number(x, "core_fraction") for x in core_fractions]
    if max(fractions) >= 1 or len(set(fractions)) != len(fractions):
        raise ValueError("expected distinct core fractions in (0,1)")
    tet = number(min_tet_ratio, "min_tet_ratio")
    pyramid = number(min_pyramid_jacobian, "min_pyramid_jacobian")
    best = None
    trials = []
    for fraction in fractions:
        trial = dict(core_fraction=fraction)
        trials.append(trial)
        try:
            mesh, report = vessel_transition(sections, core_fraction=fraction,
                                             wall_fraction=wall_fraction, fluid_layers=fluid_layers,
                                             solid_layers=solid_layers, fluid_growth=fluid_growth,
                                             solid_growth=solid_growth)
        except ValueError as exc:
            trial["rejected"] = str(exc)
            continue
        minima = report["minima"]
        if (minima["tet4_mean_ratio"] < tet or
                minima["pyramid5_reduced_scaled_jacobian"] < pyramid):
            trial["rejected"] = "core quality floor"
            continue
        start = len(mesh["tets"])
        wedges = mesh["wedges"]
        fluid = mesh["regions"][start:start+len(wedges)] == FLUID
        cells = np.asarray(wedges)[fluid]
        points = mesh["points"]
        det, _ = _wedge_metrics(points, cells)
        xyz = points[cells]
        diameter = np.maximum.reduce([np.linalg.norm(xyz[:,i]-xyz[:,j], axis=1)
                                      for i in range(6) for j in range(i)])
        score = float(np.min(det / diameter**3))
        if not np.isfinite(score) or score <= 0:
            raise ValueError("invalid normalized wedge quality")
        trial["min_fluid_wedge_quality"] = score
        if best is None or score > best[0]:
            best = score, fraction, mesh, report
    if best is None:
        raise ValueError(f"no admissible vessel core fraction: {trials[0]['rejected']}")
    score, fraction, mesh, report = best
    report.update(core_fraction=fraction, min_fluid_wedge_quality=score, trials=trials)
    return mesh, report
