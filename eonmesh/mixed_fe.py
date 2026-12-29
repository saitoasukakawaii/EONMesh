"""Consistent mass, unit-diffusion stiffness and affine tests on conforming mixed VTU."""

from collections import Counter
from pathlib import Path

import meshio
import numpy as np

from . import mesh_archive
from . import mixed_basis as basis
from .bundle_io import _hash, _read
from .mixed_transition import _cells, _incidence
from .schema import keys, load_json, number


def settings(raw):
    cfg = dict(tolerance=1e-5, max_order=6, solve=True, require_convergence=False)
    keys(raw, (), (*cfg, "pyramid_rule"))
    cfg.update(raw)
    if (
        number(cfg["tolerance"], "tolerance") > 1
        or type(cfg["max_order"]) is not int
        or not 4 <= cfg["max_order"] <= 20
        or cfg.get("pyramid_rule", "tensor") not in ("tensor", "axial_exact")
        or any(type(cfg[k]) is not bool for k in ("solve", "require_convergence"))
    ):
        raise ValueError("invalid mixed quadrature controls")
    return cfg


def _integrate(p, c, name, cfg):
    axial = name == "pyramid" and cfg.get("pyramid_rule") == "axial_exact"

    def evaluate(x, k):
        return basis.integrate_pyramid(x, k) if axial else basis.integrate(name, x, k)

    m, n = c.shape
    M = np.empty((m, n, n))
    K = np.empty_like(M)
    volume = np.empty(m)
    jac = np.empty(m)
    order = np.full(m, 2 if name == "tetra" else 3, dtype=int)
    change = np.zeros(m)
    power = 2 if axial else 3
    batch = 4096 if name == "tetra" else max(1, 35000 // min(10, cfg["max_order"]) ** power)
    for a in range(0, m, batch):
        block = slice(a, min(a + batch, m))
        ids = c[block]
        jac[block], volume[block] = basis.geometry(name, p, ids)
        x = p[ids] - p[ids[:, :1]]
        M[block], K[block] = evaluate(x, order[a])
        if name == "tetra":
            continue
        active = np.arange(len(ids))
        for k in range(4, cfg["max_order"] + 1):
            chunk = max(1, 35000 // k**power)
            for first in range(0, len(active), chunk):
                selected = active[first : first + chunk]
                mass, stiffness = evaluate(x[selected], k)
                idx = a + selected
                scale = np.linalg.norm(stiffness, axis=(1, 2))
                change[idx] = np.linalg.norm(stiffness - K[idx], axis=(1, 2)) / scale
                order[idx] = k
                M[idx] = mass
                K[idx] = stiffness
            active = active[change[a + active] > cfg["tolerance"]]
            if not len(active):
                break
    diff = np.max(abs(M.sum(axis=(1, 2)) / volume - 1))
    if (
        not np.isfinite(jac + volume + change).all()
        or not np.isfinite(K).all()
        or not np.isfinite(M).all()
        or diff > 2.0e-10
        or np.any(M.sum(axis=2) <= 0)
    ):
        raise ValueError("inconsistent integrated mass, geometry or stiffness")
    if cfg["require_convergence"] and change.max() > cfg["tolerance"]:
        raise ValueError(
            f"mixed stiffness quadrature did not reach requested tolerance for "
            f"{name} {change.argmax()} in block (change {change.max():.6g}, "
            f"order {cfg['max_order']})"
        )
    return (
        M,
        K,
        dict(
            Volume_m3=volume,
            JacobianBound_m3=jac,
            QuadratureOrder=order,
            RelativeStiffnessChange=change,
        ),
        float(diff),
    )


def _surface_load(p, faces):
    """Integral of each shape function times the outward area vector."""
    flux = np.zeros_like(p)
    for n in (3, 4):
        ids = np.array([f for f in faces if len(f) == n], dtype=int)
        if not len(ids):
            continue
        x = p[ids] - p[ids[:, :1]]
        if n == 3:
            local = np.cross(x[:, 1], x[:, 2])[:, None, :] / 6.0
        else:
            u = np.array([0.5 - 1.0 / np.sqrt(12), 0.5 + 1.0 / np.sqrt(12)])
            val, grad = basis.plane(4, np.stack(np.meshgrid(u, u), axis=-1).reshape(4, 2))
            d = grad.transpose(0, 2, 1)[None] @ x[:, None]
            local = val.T @ np.cross(d[:, :, 0], d[:, :, 1]) * 0.25
        np.add.at(flux, ids, local)
    return flux


def _solve(x, K, skin):
    """Solve three independent homogeneous Laplace problems with exact affine traces."""
    from scipy.sparse.linalg import spsolve

    wall = np.unique(np.fromiter((v for f in skin for v in f), int))
    free = np.setdiff1d(np.arange(len(x)), wall)
    if not len(free):
        return None, 0, None
    if len(free) > 60000:
        raise ValueError(
            "direct mixed patch solve limited to 60000 interior nodes, set solve=false"
        )
    ans = x.copy()
    ans[free] = np.asarray(spsolve(K[free][:, free], -(K[free][:, wall] @ x[wall]))).reshape(-1, 3)
    error = np.linalg.norm(ans - x, axis=1)
    diff = float(error.max() / np.ptp(x, axis=0).max())
    if not np.isfinite(diff) or diff > 1.0e-8:
        raise ValueError("mixed affine Dirichlet patch test failed")
    return error, len(free), diff


def _copy_arrays(M, K):
    arrays = {}
    for name, operator in (("mass", M), ("stiffness", K)):
        operator.sort_indices()
        for field in ("data", "indices", "indptr"):
            arrays[f"{name}_{field}"] = getattr(operator, field)
    arrays["shape"] = np.asarray(M.shape)
    return arrays


def assemble(mesh, options):
    from scipy.sparse import coo_matrix

    cfg = settings(options)
    p = np.asarray(mesh.points)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not len(p)
        or not mesh.cells
        or p.dtype.kind not in "fiu"
        or not np.isfinite(p).all()
        or len(np.unique(p, axis=0)) != len(p)
    ):
        raise ValueError("invalid or duplicate mixed coordinates")
    p = p.astype(float)
    x = p - p.mean(axis=0)
    count = sum(len(b.data) for b in mesh.cells)
    if not 0 < count <= 200000 or len(p) > 300000:
        raise ValueError("mixed operator assembly budget exceeded")
    blocks = []
    types = []
    regs = []
    traces = {}
    for i, b in enumerate(mesh.cells):
        if b.type not in basis.FACES or not len(b.data):
            raise ValueError("expected nonempty Tet4, Wedge6, Pyramid5 or Hex8 blocks")
        cells = _cells(b.data, len(basis.REFERENCE[b.type]), len(p))
        blocks.append((cells, basis.FACES[b.type]))
        types.extend([b.type] * len(cells))
        labels = mesh.cell_data.get("RegionID")
        r = np.asarray(labels[i]) if labels is not None else np.ones(len(cells), dtype=int)
        if r.shape != (len(cells),) or r.dtype.kind not in "iu" or r.min() < 1:
            raise ValueError("invalid mixed RegionID")
        regs.append(r)
        traces[b.type] = basis.trace_error(b.type)
    if max(traces.values()) > 1.0e-12:
        raise ValueError("incompatible mixed trace basis")
    if len(np.unique(np.concatenate([c.ravel() for c, _ in blocks]))) != len(p):
        raise ValueError("unreferenced mixed finite element nodes")
    regions = np.concatenate(regs)
    labels = np.unique(regions)
    if len(labels) > 128 or len(labels) * len(p) > 5000000:
        raise ValueError("mixed material patch budget exceeded")
    skin = []
    surfaces = {int(k): [] for k in labels}
    junction = Counter()
    for f, i, j in _incidence(blocks):
        if j < 0:
            skin.append(f)
        elif types[i] != types[j]:
            junction["/".join(sorted([types[i], types[j]]))] += 1
        if j < 0 or regions[i] != regions[j]:
            surfaces[regions[i]].append(f)
            if j >= 0:
                surfaces[regions[j]].append(f[::-1])
    region_weak = {k: np.zeros_like(x) for k in surfaces}
    rows = []
    cols = []
    mass = []
    stiffness = []
    cell_data = {"RegionID": regs}
    mass_err = 0.0
    for index, ((c, _), b, r) in enumerate(zip(blocks, mesh.cells, regs, strict=True)):
        M, K, data, diff = _integrate(p, c, b.type, cfg)
        if "Volume_m3" in mesh.cell_data:
            src = np.asarray(mesh.cell_data["Volume_m3"][index])
            if src.shape != (len(c),) or not np.allclose(src, data["Volume_m3"], rtol=1e-9, atol=0):
                raise ValueError("input cell volume differs from the mixed mapping")
        for name, v in data.items():
            cell_data.setdefault(name, []).append(v)
        mass_err = max(mass_err, diff)
        gradient = K @ (p[c] - p[c[:, :1]])
        for k in np.unique(r):
            keep = r == k
            np.add.at(region_weak[k], c[keep], gradient[keep])
        rows.append(np.repeat(c, c.shape[1], axis=1).ravel())
        cols.append(np.tile(c, (1, c.shape[1])).ravel())
        mass.append(M.ravel())
        stiffness.append(K.ravel())
    indices = np.concatenate(rows), np.concatenate(cols)

    def matrix(data):
        m = coo_matrix((np.concatenate(data), indices), shape=(len(p), len(p))).tocsr()
        return (m + m.T) * 0.5

    M = matrix(mass)
    K = matrix(stiffness)
    expected = _surface_load(p, skin)
    residual = K @ x - expected
    global_error = float(np.linalg.norm(residual) / np.linalg.norm(expected))
    ones_error = float(np.max(abs(K @ np.ones(len(p)))) / np.max(K.diagonal()))
    patch = {}
    for k, faces in surfaces.items():
        flux = _surface_load(p, faces)
        patch[str(k)] = float(np.linalg.norm(region_weak[k] - flux) / np.linalg.norm(flux))
    errors = [global_error, ones_error, *patch.values()]
    if not np.isfinite(errors).all() or max(errors) > 1.0e-9:
        raise ValueError("mixed flux or partition-of-unity patch test failed")
    nodal = dict(LumpedMass_m3=M @ np.ones(len(p)), FluxResidual_m2=residual)
    solved = 0
    solve_error = None
    if cfg["solve"]:
        err, solved, solve_error = _solve(x, K, skin)
        if err is not None:
            nodal["AffineError_m"] = err
    variation = np.concatenate(cell_data["RelativeStiffnessChange"])
    output = meshio.Mesh(
        p,
        [(b.type, c) for b, (c, _) in zip(mesh.cells, blocks, strict=True)],
        point_data=nodal,
        cell_data=cell_data,
    )
    report = dict(
        format=1,
        settings=cfg,
        nodes=len(p),
        cells=count,
        by_type=dict(Counter(types)),
        material_labels_provided="RegionID" in mesh.cell_data,
        transitions=dict(junction),
        trace_error=traces,
        volume_m3=float(M.sum()),
        mass_volume_error=mass_err,
        constant_error=ones_error,
        flux_error=global_error,
        regional_flux_error=patch,
        solved_nodes=solved,
        relative_affine_error=solve_error,
        max_quadrature_change=float(variation.max()),
        unresolved_quadrature=int((variation > cfg["tolerance"]).sum()),
    )
    return {"patch.vtu": output}, {"operators.npz": _copy_arrays(M, K)}, report


def _compute(source, cfg):
    src = Path(source)
    if src.suffix.lower() != ".vtu":
        raise ValueError("mixed-fe expects a VTU volume file")
    digest = _hash(src)
    result = assemble(_read(src), cfg)
    if _hash(src) != digest:
        raise ValueError("mixed volume changed during finite element assembly")
    result[-1].update(source_sha256=digest)
    return result


def export(source, options, out):
    return mesh_archive.publish(out, "elements.json", *_compute(source, options))


def verify(source, out):
    cfg = load_json(Path(out) / "elements.json")["settings"]
    return mesh_archive.replay(out, "elements.json", *_compute(source, cfg))
