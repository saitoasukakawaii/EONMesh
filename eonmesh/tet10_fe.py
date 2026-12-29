"""Continuous P1 and constrained P1/P2 operators on Tet4/Tet10 geometry."""

from pathlib import Path

import meshio
import numpy as np

from . import adaptive_tet10, mesh_archive, quadratic_tet
from . import tet10_integrals as integrals
from .bundle_io import _hash, _read
from .midpoint_constraints import prolongation
from .quality import analyze
from .schema import keys, load_json, number
from .tet10_subdivision import audit_recursive
from .tri6 import EDGES


def settings(raw):
    cfg = dict(
        field_order="matching", max_order=12, tolerance=1e-6, require_convergence=True, solve=True
    )
    keys(raw, (), cfg)
    cfg.update(raw)
    if (
        cfg["field_order"] not in ("matching", "linear")
        or type(cfg["max_order"]) is not int
        or not 4 <= cfg["max_order"] <= 20
        or number(cfg["tolerance"], "tolerance") > 1
        or any(type(cfg[name]) is not bool for name in ("solve", "require_convergence"))
    ):
        raise ValueError("invalid Tet10 FE settings")
    return cfg


def _spaces(mesh, records, cfg):
    """Check actual edge incidence and reconstruct each physical face once."""
    p = np.asarray(mesh.points)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or p.dtype.kind not in "fiu"
        or not np.isfinite(p).all()
        or not mesh.cells
        or "RegionID" not in mesh.cell_data
    ):
        raise ValueError("invalid Tet4/Tet10 mesh or missing RegionID")
    p = p.astype(float, copy=False)
    blocks = []
    count = 0
    for b in mesh.cells:
        c = np.asarray(b.data)
        if (
            b.type not in ("tetra", "tetra10")
            or c.ndim != 2
            or not len(c)
            or c.shape[1] != (10 if b.type == "tetra10" else 4)
            or c.dtype.kind not in "iu"
            or c.min() < 0
            or c.max() >= len(p)
        ):
            raise ValueError("expected Tet4 or Tet10 connectivity")
        blocks.append(c.astype(np.intp, copy=False))
        count += len(c)
    if count > 200000 or len(p) > 450000:
        raise ValueError("Tet10 operator assembly budget exceeded")
    t = np.vstack([c[:, :4] for c in blocks])
    r = np.concatenate(mesh.cell_data["RegionID"])
    high = np.concatenate([np.full(len(c), c.shape[1] == 10) for c in blocks])
    n = int(t.max()) + 1
    if len(np.unique(t)) != n or r.shape != (len(t),) or r.dtype.kind not in "iu":
        raise ValueError("noncanonical Tet4/Tet10 corner numbering or material labels")
    a = analyze(p[:n], t, r)
    if len(np.unique(r)) > 128 or len(np.unique(r)) * len(p) > 5_000_000:
        raise ValueError("Tet10 material patch budget exceeded")
    u, index, lookup = adaptive_tet10._edges(p[:n], t)
    node = np.full(len(u), -1, dtype=np.intp)
    if high.any():
        ten = np.vstack([c for c in blocks if c.shape[1] == 10])
        node[index[high]] = ten[:, 4:]
        if not np.array_equal(node[index[high]], ten[:, 4:]):
            raise ValueError("Tet10 cells disagree on a shared midside node")
        if not audit_recursive(p, ten)["all_positive"]:
            raise ValueError("invalid Tet10 mapping in FE assembly")
    active = node >= 0
    if not np.array_equal(np.sort(node[active]), np.arange(n, len(p))):
        raise ValueError("nonunique or missing edge DOFs")
    linear = np.zeros(len(u), bool)
    linear[index[~high]] = True
    shared = linear & active
    if records is not None:
        prolongation(len(p), records)
        slave = np.asarray(records["slaves"])
        order = np.argsort(slave)
        expected = np.flatnonzero(shared)
        expected = expected[np.argsort(node[expected])]
        if not np.array_equal(slave[order], node[expected]) or not np.array_equal(
            np.sort(np.asarray(records["masters"])[order], axis=1), u[expected]
        ):
            raise ValueError("midpoint constraints differ from the Tet4/Tet10 transition")
    if not np.array_equal(p[node[shared]], p[u[shared]].mean(axis=1)):
        raise ValueError("curved edge next to a linear cell")
    mid = shared if cfg["field_order"] == "matching" else active
    independent, P = prolongation(
        len(p), dict(slaves=node[mid], masters=u[mid], weights=np.full((int(mid.sum()), 2), 0.5))
    )
    # Agreement at both endpoints and the midpoint determines the entire
    # quadratic trace. Check this for every edge shared with a linear cell.
    jump = P[node[shared]] - 0.5 * (P[u[shared, 0]] + P[u[shared, 1]])
    if np.any(jump.data != 0):
        raise ValueError("nonconforming P1/P2 field trace")
    face_high = high[a.owners]
    interfaces = a.neighbors >= 0
    if np.any(face_high[interfaces] != high[a.neighbors[interfaces]]):
        raise ValueError("material interfaces require matching geometry order")
    faces = np.column_stack([a.faces, node[lookup(a.faces[:, EDGES])]])
    return p, blocks, r, a, faces, face_high, independent, P, int(shared.sum())


def _flux(p, regions, a, faces, face_high):
    """Integrate the oriented physical boundary of each region separately."""
    exterior = []
    values = {int(k): np.zeros_like(p) for k in np.unique(regions)}
    for n, mask in ((3, ~face_high), (6, face_high)):
        if not mask.any():
            continue
        f = faces[mask, :n]
        owner, other = a.owners[mask], a.neighbors[mask]
        exterior.append(f[other < 0].ravel())
        local = integrals.surface(p, f)
        for k, v in values.items():
            out = regions[owner] == k
            inside = (other >= 0) & (regions[other] == k)
            np.add.at(v, f[out], local[out])
            np.add.at(v, f[inside], -local[inside])
    return values, np.unique(np.concatenate(exterior))


def _operator(rows, cols, data, P):
    from scipy.sparse import coo_matrix

    full = coo_matrix((np.concatenate(data), (rows, cols)), shape=(P.shape[0], P.shape[0])).tocsr()
    reduced = P.T @ full @ P
    reduced = ((reduced + reduced.T) * 0.5).tocsr()
    reduced.sort_indices()
    return reduced


def _array(data, name, A):
    data[name + "_shape"] = np.asarray(A.shape)
    for part in ("data", "indices", "indptr"):
        data[name + "_" + part] = getattr(A, part)


def _relative(residual, reference):
    scale = float(np.linalg.norm(reference))
    if not scale > 0:
        raise ValueError("degenerate boundary load")
    result = float(np.linalg.norm(residual) / scale)
    if not np.isfinite(result):
        raise ValueError("nonfinite Tet10 diagnostic")
    return result


def _solve(p, blocks, field_order, data, fields, arrays, M, K, P):
    """Three coordinate Laplace fields and a dimensionless Poisson solution."""
    from scipy.sparse.linalg import spsolve

    free = arrays["independent"]
    wall = arrays["dirichlet"]
    inside = np.setdiff1d(np.arange(len(free)), wall)
    if len(inside) > 60000:
        raise ValueError("direct Tet10 patch solve exceeds 60000 interior DOFs, set solve=false")
    # The same manufactured field for all elevations of a given Tet4 mesh.
    corners = p[: 1 + max(int(c[:, :4].max()) for c in blocks)]
    center = (corners.min(axis=0) + corners.max(axis=0)) * 0.5
    length = float(np.ptp(corners, axis=0).max())
    x = (p - center) / length
    exact = np.column_stack([x, 0.5 * np.sum(x * x, axis=1)])
    solution = exact[free].copy()
    rhs = np.zeros_like(solution)
    rhs[:, 3] = (-3 / length**2) * (M @ np.ones(len(free)))
    if len(inside):
        B = rhs[inside] - K[inside][:, wall] @ solution[wall]
        A = K[inside][:, inside]
        solution[inside] = spsolve(A, B)
    if not np.isfinite(solution).all():
        raise ValueError("nonfinite Tet10 patch solution")
    full = P @ solution
    affine = np.linalg.norm(full[:, :3] - x, axis=1)
    if field_order == "matching" and affine.max() > 1e-8:
        raise ValueError("constrained physical affine field reproduction failed")
    fields.update(
        AffineError_m=length * affine,
        Poisson=full[:, 3],
        ExactPoisson=exact[:, 3],
        PoissonError=full[:, 3] - exact[:, 3],
    )
    arrays.update(
        poisson_rhs=rhs[:, 3],
        poisson_solution=solution[:, 3],
        center_m=center,
        length_m=np.array([length]),
        affine_solution=solution[:, :3],
    )
    for c, k, v in zip(blocks, data["QuadratureOrder"], data["Volume_m3"], strict=True):
        val, slope = integrals.error_integrals(p, c, k, full[:, 3], center, length)
        data.setdefault("PoissonValueRMS", []).append(np.sqrt(val / v))
        data.setdefault("ScaledGradientRMS", []).append(np.sqrt(slope / v))
    weights = np.concatenate(data["Volume_m3"])

    def rms(name):
        return float(np.sqrt(np.average(np.concatenate(data[name]) ** 2, weights=weights)))

    return dict(
        interior_dofs=len(inside),
        relative_affine_error=float(affine.max()),
        poisson_value_rms=rms("PoissonValueRMS"),
        poisson_scaled_gradient_rms=rms("ScaledGradientRMS"),
    )


def assemble(mesh, records, options):
    cfg = settings(options)
    p, blocks, regions, a, faces, face_high, independent, P, shared = _spaces(mesh, records, cfg)
    flux, exterior = _flux(p, regions, a, faces, face_high)
    weak = {k: np.zeros_like(p) for k in flux}
    rows, cols, mass, stiffness = [], [], [], []
    source_fields = (
        "RegionID",
        "AnatomyID",
        "SourceCellID",
        "GeometryOrder",
        "ScaledDetLowerBound",
    )
    data = {name: list(mesh.cell_data[name]) for name in source_fields if name in mesh.cell_data}
    for c, r in zip(blocks, data["RegionID"], strict=True):
        m, k, attrs = integrals.integrate(p, c, cfg)
        for name, v in attrs.items():
            data.setdefault(name, []).append(v)
        gradient = k @ (p[c] - p[c[:, :1]])
        for label in np.unique(r):
            mask = r == label
            np.add.at(weak[int(label)], c[mask], gradient[mask])
        rows.append(np.repeat(c, c.shape[1], axis=1).ravel())
        cols.append(np.tile(c, (1, c.shape[1])).ravel())
        mass.append(m.ravel())
        stiffness.append(k.ravel())
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    M = _operator(rows, cols, mass, P)
    K = _operator(rows, cols, stiffness, P)
    volumes = np.concatenate(data["Volume_m3"])
    x = p - p.mean(axis=0)
    patch = {}
    for k, v in flux.items():
        load = P.T @ v
        residual = P.T @ (weak[k] - v)
        error = _relative(residual, load)
        volume = float(volumes[regions == k].sum())
        boundary = float(np.sum(x * v) / 3)
        if not np.isfinite(boundary) or abs(boundary / volume - 1) > 1e-9 or error > 1e-9:
            raise ValueError(f"curved boundary flux or volume mismatch for region {k}")
        patch[str(k)] = dict(
            volume_m3=volume, boundary_volume_m3=boundary, relative_flux_error=error
        )
    load = P.T @ sum(flux.values())
    residual = P.T @ (sum(weak.values()) - sum(flux.values()))
    physical = _relative(residual, load)
    field_flux = _relative(K @ x[independent] - load, load)
    constant = float(np.max(np.abs(K @ np.ones(len(independent)))) / K.diagonal().max())
    weight = M @ np.ones(len(independent))
    consistent = float(abs(weight.sum() / volumes.sum() - 1))
    if (
        not np.isfinite([consistent, constant]).all()
        or max(physical, constant, consistent) > 1e-9
        or (cfg["field_order"] == "matching" and field_flux > 1e-9)
    ):
        raise ValueError("Tet10 mass, flux or constant field patch test failed")
    arrays = dict(
        independent=independent,
        dirichlet=np.unique(P[exterior].indices),
        coordinate_boundary_load_m2=load,
        coordinate_flux_residual_m2=residual,
        basis_integral_m3=weight,
    )
    for key, operator in (("mass", M), ("stiffness", K), ("prolongation", P)):
        _array(arrays, key, operator)
    fields = dict(IndependentDOF=np.isin(np.arange(len(p)), independent).astype(np.uint8))
    solve = (
        _solve(p, blocks, cfg["field_order"], data, fields, arrays, M, K, P)
        if cfg["solve"]
        else None
    )
    variation = np.concatenate(data["RelativeStiffnessChange"])
    result = meshio.Mesh(
        p,
        [(b.type, c) for b, c in zip(mesh.cells, blocks, strict=True)],
        cell_data=data,
        point_data=fields,
    )
    row = dict(
        settings=cfg,
        geometry_nodes=len(p),
        independent_dofs=len(independent),
        constrained_dofs=len(p) - len(independent),
        transition_edges=shared,
        tet4=sum(len(c) for c in blocks if c.shape[1] == 4),
        tet10=sum(len(c) for c in blocks if c.shape[1] == 10),
        regions=patch,
        volume_m3=float(volumes.sum()),
        relative_mass_error=consistent,
        relative_constant_error=constant,
        negative_basis_integrals=int(np.sum(weight < 0)),
        relative_geometry_flux_error=physical,
        relative_field_flux_defect=field_flux,
        max_quadrature_order=int(np.concatenate(data["QuadratureOrder"]).max()),
        max_relative_stiffness_change=float(variation.max()),
        unresolved_quadrature=int(np.count_nonzero(variation > cfg["tolerance"])),
        solve=solve,
    )
    return {"patch.vtu": result}, {"operators.npz": arrays}, row


def _compute(source, archive, options, prescription):
    archive = Path(archive)
    if (archive / "order.json").is_file():
        metadata = archive / "order.json"
        digest = _hash(metadata)
        row = adaptive_tet10.verify(source, archive, prescription)
        path = archive / "volume.vtu"
        hashed = row["sha256"][path.name]
        cs = archive / "constraints.npz"
        with np.load(cs, allow_pickle=False) as z:
            records = {k: z[k] for k in ("slaves", "masters", "weights")}
        if _hash(cs) != row["sha256"][cs.name]:
            raise ValueError("Tet10 constraints changed during assembly")
    else:
        metadata = archive / "quadratic.json"
        digest = _hash(metadata)
        row = quadratic_tet.verify(source, archive, prescription=prescription)
        path = archive / "quadratic.vtu"
        hashed = row["sha256"]
        records = None
    result = assemble(_read(path), records, options)
    if _hash(metadata) != digest or _hash(path) != hashed:
        raise ValueError("elevated geometry changed during assembly")
    result[-1].update(elevation_sha256=digest, source_manifest_sha256=row["source_manifest_sha256"])
    return result


def export(source, archive, options, out, prescription=None):
    return mesh_archive.publish(
        out, "elements.json", *_compute(source, archive, options, prescription)
    )


def verify(source, archive, out, prescription=None):
    options = load_json(Path(out) / "elements.json")["settings"]
    return mesh_archive.replay(
        out, "elements.json", *_compute(source, archive, options, prescription)
    )
