"""Prescribed Tet4 mesh motion on a fixed, conforming reference complex."""

from pathlib import Path
from tempfile import TemporaryDirectory

import meshio
import numpy as np

from .bundle_io import _hash, _read, _write_json
from .quality import analyze
from .schema import number
from .tet_angles import _PAIRS

METHODS = ("spring", "diffusion", "elasticity", "rbf")


def _matrix(p, t, volume, method):
    from scipy.sparse import coo_matrix

    if method == "spring":
        edges = np.unique(np.sort(t[:, _PAIRS].reshape(-1, 2), axis=1), axis=0)
        i, j = edges.T
        w = 1 / np.linalg.norm(p[i] - p[j], axis=1)
        return coo_matrix(
            (np.r_[w, w, -w, -w], (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(len(p), len(p))
        ).tocsc()
    block = 3 if method == "elasticity" else 1
    n = block * len(p)
    result = None
    for begin in range(0, len(t), 16384):
        cells = t[begin : begin + 16384]
        x = p[cells]
        inv = np.linalg.inv(x[:, 1:] - x[:, :1])
        grad = np.concatenate((-inv.sum(axis=2, keepdims=True), inv), axis=2).transpose(0, 2, 1)
        gram = grad @ grad.transpose(0, 2, 1)
        if block == 3:
            # Isotropic P1 small-strain extension. mu=1, nu=.3, lambda=1.5.
            local = (
                np.einsum("eij,ab->eiajb", gram, np.eye(3))
                + np.einsum("eib,eja->eiajb", grad, grad)
                + 1.5 * np.einsum("eia,ejb->eiajb", grad, grad)
            )
            gram = local.reshape(-1, 12, 12)
        dof = (block * cells[:, :, None] + np.arange(block)).reshape(len(cells), -1)
        row, col = np.broadcast_arrays(dof[:, :, None], dof[:, None, :])
        k = gram * volume[begin : begin + len(cells), None, None]
        chunk = coo_matrix((k.ravel(), (row.ravel(), col.ravel())), shape=(n, n)).tocsc()
        result = chunk if result is None else result + chunk
    return result


def _rbf(points, cells, boundary, regions):
    """Build separate interpolation problems on either side of each fixed trace."""
    from scipy.interpolate import RBFInterpolator

    from .connectivity import tet_components

    labels = tet_components(cells, regions)
    order = np.argsort(labels, kind="stable")
    fixed = np.zeros(len(points), dtype=bool)
    fixed[boundary] = True
    assigned = fixed.copy()
    parts = []
    for ids in np.split(order, np.cumsum(np.bincount(labels))[:-1]):
        nodes = np.unique(cells[ids])
        controls, free = nodes[fixed[nodes]], nodes[~fixed[nodes]]
        if not len(free):
            continue
        if assigned[free].any():
            raise ValueError("RBF components share a free node")
        if len(controls) > 3000:
            raise ValueError("RBF limited to 3000 controls per component, use a sparse method")
        if len(controls) < 4:
            raise ValueError("insufficient RBF controls on a connected component")
        assigned[free] = True
        x = points[controls]
        center, scale = x.mean(axis=0), np.ptp(x, axis=0).max()
        parts.append((controls, free, (x - center) / scale, (points[free] - center) / scale))
    if not assigned.all():
        raise ValueError("missing RBF interpolation domain")

    def interpolate(u):
        for controls, free, x, y in parts:
            prescribed = u[controls]
            if np.all(prescribed == prescribed[0]):
                u[free] = prescribed[0]
            else:
                model = RBFInterpolator(x, prescribed, kernel="cubic", degree=1)
                u[free] = model(y)

    return interpolate


def _extension(points, cells, volume, boundary, method, *, regions=None):
    from scipy.sparse.linalg import splu

    free = np.setdiff1d(np.arange(len(points)), boundary)
    if not len(free):
        return lambda u: None
    if method == "rbf":
        return _rbf(points, cells, boundary, regions)
    k = _matrix(points, cells, volume, method)
    vector = method == "elasticity"
    if vector:
        free = (3 * free[:, None] + np.arange(3)).ravel()
        boundary = (3 * boundary[:, None] + np.arange(3)).ravel()
    factor = splu(k[free][:, free].tocsc())
    coupling = k[free][:, boundary]

    def solve(u):
        values = u.reshape(-1) if vector else u
        values[free] = factor.solve(-(coupling @ values[boundary]))

    return solve


def _triple(x, y, z):
    return np.einsum("ij,ij->i", x, np.cross(y, z))


def segment_minimum(start, end, cells, reference_volumes):
    """Minimum det(F) along a linear nodal path, including cubic stationary points."""
    values = np.empty(len(cells))
    times = np.empty(len(cells))
    for begin in range(0, len(cells), 65536):
        section = slice(begin, begin + 65536)
        x, y = start[cells[section]], end[cells[section]]
        a, b, c = (x[:, 1:] - x[:, :1]).transpose(1, 0, 2)
        u, v, w = (y[:, 1:] - y[:, :1]).transpose(1, 0, 2)
        left, right = _triple(a, b, c), _triple(u, v, w)
        u, v, w = u - a, v - b, w - c
        d = _triple(u, b, c) + _triple(a, v, c) + _triple(a, b, w)
        e = _triple(u, v, c) + _triple(a, v, w) + _triple(u, b, w)
        f = _triple(u, v, w)
        low = np.minimum(left, right)
        when = (right < left).astype(float)
        # Stable roots of 3*f*t^2 + 2*e*t + d, including f=0.
        scale = np.maximum.reduce([np.abs(d), np.abs(e), np.abs(f)])
        scale[scale == 0] = 1
        d, e, f = d / scale, e / scale, f / scale
        disc = e * e - 3 * f * d
        q = -e - np.copysign(np.sqrt(np.maximum(disc, 0)), e)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            roots = (q / (3 * f), d / q)
        for t in roots:
            t = np.where((disc >= 0) & (t > 0) & (t < 1), t, 0)
            z = t[:, None]
            value = _triple(a + z * u, b + z * v, c + z * w)
            when[value < low] = t[value < low]
            low = np.minimum(low, value)
        values[section] = low / (6 * reference_volumes[section])
        times[section] = when
    if not np.isfinite(values).all():
        raise ValueError("nonfinite swept Jacobian")
    return values, times


def frames(
    points,
    cells,
    regions,
    node_ids,
    displacement_m,
    *,
    method="diffusion",
    min_jacobian=0.01,
    min_mean_ratio=0.0,
):
    """Yield accepted frames from absolute displacements, starting at rest."""
    p, t, r, ids, offsets = map(np.asarray, (points, cells, regions, node_ids, displacement_m))
    a = analyze(p, t, r)
    p = p.astype(float, copy=False)
    t = t.astype(np.intp, copy=False)
    boundary = np.unique(a.faces)
    floor = number(min_jacobian, "min_jacobian")
    quality = number(min_mean_ratio, "min_mean_ratio", positive=False)
    if (
        method not in METHODS
        or not 0 <= quality <= 1
        or floor > 1
        or ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not len(ids)
        or len(np.unique(ids)) != len(ids)
        or not np.isin(ids, boundary).all()
        or offsets.ndim != 3
        or not len(offsets)
        or offsets.shape[1:] != (len(ids), 3)
        or offsets.dtype.kind not in "iuf"
        or not np.isfinite(offsets).all()
    ):
        raise ValueError("invalid motion method, thresholds or boundary displacements")
    previous = p
    try:
        extend = _extension(p, t, a.volumes, boundary, method, regions=r)
        for step, offset in enumerate(offsets, 1):
            u = np.zeros_like(p)
            u[ids] = offset
            extend(u)
            current = p + u
            b = analyze(current, t, r, min_mean_ratio=quality)
            swept, time = segment_minimum(previous, current, t, a.volumes)
            worst = int(swept.argmin())
            if swept[worst] < floor:
                raise ValueError(
                    f"motion step {step}, cell {worst}, fraction {time[worst]:.8g}: "
                    f"swept Jacobian {swept[worst]:.8g} below {floor}"
                )
            ratio = b.volumes / a.volumes
            row = dict(
                step=step,
                min_mean_ratio=float(b.mean_ratio.min()),
                min_jacobian=float(ratio.min()),
                min_swept_jacobian=float(swept[worst]),
                worst_swept_cell=worst,
                segment_fraction=float(time[worst]),
                max_displacement_m=float(np.linalg.norm(u, axis=1).max()),
            )
            yield current, u, b.mean_ratio, ratio, swept, row
            previous = current
    except np.linalg.LinAlgError as exc:
        raise ValueError("singular mesh motion extension") from exc


def export(source, motion, out, **options):
    from .partition import _load

    source, motion, out = map(Path, (source, motion, out))
    if out.exists():
        raise ValueError("choose a new motion directory")
    p, t, r, _, _, _ = _load(source)
    mesh = _read(source / "volume.vtu")
    with np.load(motion, allow_pickle=False) as data:
        if set(data.files) != {"node_ids", "displacement_m"}:
            raise ValueError("motion NPZ requires node_ids and displacement_m")
        ids, offsets = data["node_ids"], data["displacement_m"]
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "motion"
        root.mkdir()
        for x, u, q, ratio, swept, row in frames(p, t, r, ids, offsets, **options):
            path = root / f"frame_{row['step']:06d}.vtu"
            fields = {k: v for k, v in mesh.cell_data.items() if k.endswith("ID")}
            fields.update(MeanRatio=[q], DeformationJacobian=[ratio], MinSweptJacobian=[swept])
            meshio.write_points_cells(
                path, x, [("tetra", t)], cell_data=fields, point_data={"Displacement_m": u}
            )
            saved = _read(path)
            if (
                not np.array_equal(x, saved.points)
                or not np.array_equal(t, saved.cells[0].data)
                or not np.array_equal(u, saved.point_data["Displacement_m"])
                or any(not np.array_equal(v[0], saved.cell_data[k][0]) for k, v in fields.items())
            ):
                raise ValueError("motion VTU readback mismatch")
            rows.append({**row, "file": path.name, "sha256": _hash(path)})
        report = dict(
            format=1,
            source_manifest_sha256=_hash(source / "manifest.json"),
            motion_sha256=_hash(motion),
            settings=options,
            frames=rows,
            worst_swept_jacobian=min(row["min_swept_jacobian"] for row in rows),
            worst_frame_mean_ratio=min(row["min_mean_ratio"] for row in rows),
        )
        _write_json(root / "motion.json", report)
        root.rename(out)
    return report
