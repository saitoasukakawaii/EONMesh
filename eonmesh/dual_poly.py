"""Material-separated barycentric median dual with optional convex-piece recovery."""

from itertools import combinations
from pathlib import Path

import numpy as np

from . import mesh_archive
from .ale_regrid import _field
from .bundle_io import _hash
from .domains import split
from .polyhedral import _geometry, audit, rotate
from .quality import _OUTWARD, analyze
from .schema import keys, load_json
from .topology import audit_domains, source_components
from .transform import _input


def _pieces(p, t, a, labels):
    e, ei = np.unique(
        np.sort(t[:, np.array(list(combinations(range(4), 2)))].reshape(-1, 2), axis=1),
        axis=0,
        return_inverse=True,
    )
    f, fi = np.unique(np.sort(t[:, _OUTWARD].reshape(-1, 3), axis=1), axis=0, return_inverse=True)
    edge = ei.reshape(-1, 6) + len(p)
    face = fi.reshape(-1, 4) + len(p) + len(e)
    start = len(p) + len(e) + len(f)
    xyz = np.vstack((p, p[e].mean(axis=1), p[f].mean(axis=1), p[t].mean(axis=1)))
    source = {
        tuple(sorted(row)): int(tag) for row, tag in zip(a.faces.tolist(), labels, strict=True)
    }
    pieces = []
    tags = {}
    for k, tet in enumerate(t.tolist()):
        sides = [[] for _ in range(4)]
        mid = {ij: int(id_) for ij, id_ in zip(combinations(range(4), 2), edge[k], strict=True)}
        for i, row in enumerate(_OUTWARD.tolist()):
            parent = tuple(sorted(tet[j] for j in row))
            marker = source.get(parent)
            for j, v in enumerate(row):
                left, right = row[j - 1], row[(j + 1) % 3]
                q = (
                    tet[v],
                    mid[tuple(sorted((v, right)))],
                    int(face[k, i]),
                    mid[tuple(sorted((v, left)))],
                )
                sides[v].append(q)
                if marker is not None:
                    tags[tuple(sorted(q))] = marker
        for (u, v), m in mid.items():
            left, right = [j for j in range(4) if j not in (u, v)]
            loop = (m, int(face[k, left]), start + k, int(face[k, right]))
            # Adjacent exterior quadrants already prescribe a directed segment.
            # Use the reverse direction on the separating interior face.
            forward = any(
                any(poly[h] == loop[0] and poly[(h + 1) % 4] == loop[1] for h in range(4))
                for poly in sides[u][:3]
            )
            if forward:
                loop = loop[::-1]
            sides[u].append(loop)
            sides[v].append(loop[::-1])
        pieces.extend(sides)
    return xyz, pieces, tags


def _convex_groups(x, parts, owners, bad):
    """Use shared-face area to prioritize merges. All exposed planes must support the union."""
    from collections import defaultdict

    pieces = defaultdict(list)
    for i, key in enumerate(owners):
        if key in bad:
            pieces[key].append(i)
    groups = {}
    for ids in pieces.values():
        faces = [face for i in ids for face in parts[i]]
        normal, center, area = _geometry(x, faces)
        boundaries = {}
        adjacency = []
        found = {}
        for k, i in enumerate(ids):
            cell = {}
            for j, f in enumerate(parts[i]):
                key = tuple(sorted(f))
                n = k * 6 + j
                cell[key] = n
                if key in found:
                    adjacency.append((-float(area[n]), found[key], i))
                else:
                    found[key] = i
            boundaries[i] = cell
            groups[i] = i
        for _, i, j in sorted(adjacency):
            a, b = groups[i], groups[j]
            if a == b:
                continue
            left, right = boundaries[a], boundaries[b]
            merged = {k: v for k, v in left.items() if k not in right}
            merged.update({k: v for k, v in right.items() if k not in left})
            indices = np.asarray(list(merged.values()))
            pts = x[np.unique(np.asarray(list(merged)))]
            extent = np.ptp(pts, axis=0).max()
            signed = np.einsum("vni,ni->vn", pts[:, None, :] - center[indices], normal[indices])
            if signed.max() > 1.0e-11 * extent:
                continue
            boundaries[a] = merged
            for vertex in ids:
                if groups[vertex] == b:
                    groups[vertex] = a
    return groups


def _assemble(x, parts, markers, owners, groups, max_cells):
    buckets = {}
    mapping = []
    source = []
    blocks = []
    for i, faces in enumerate(parts):
        key = (owners[i], groups.get(i, -1))
        if key not in buckets:
            if len(blocks) >= max_cells:
                raise ValueError("dual exceeds max_cells")
            buckets[key] = len(blocks)
            blocks.append({})
            source.append(owners[i])
        idx = buckets[key]
        mapping.append(idx)
        cells = blocks[idx]
        for f in faces:
            k = tuple(sorted(f))
            if k in cells:
                if rotate(cells.pop(k)) != rotate(f[::-1]):
                    raise ValueError("dual pieces have inconsistent internal faces")
            else:
                cells[k] = f
    rows = [list(block.values()) for block in blocks]
    keep = np.unique(np.array([f for row in rows for f in row]))
    old = np.full(len(x), -1, dtype=np.int64)
    old[keep] = np.arange(len(keep))
    cells = [[tuple(int(old[j]) for j in f) for f in row] for row in rows]
    labels = {tuple(int(old[j]) for j in key): v for key, v in markers.items()}
    regions, nodes = np.asarray(source).T
    poly = audit(x[keep], cells, regions, labels)
    return poly, nodes, np.asarray(mapping)


def generate(
    points, cells, regions, labels, options, *, nodal=None, cell_density=None, fluid_components=1
):
    keys(options, (), ("split_nonconvex", "max_cells", "optimization"))
    limit = options.get("max_cells", 250000)
    decompose = options.get("split_nonconvex", False)
    if type(limit) is not int or not 1 <= limit <= 500000 or type(decompose) is not bool:
        raise ValueError("invalid median-dual controls")
    p, t, r, labels = map(np.asarray, (points, cells, regions, labels))
    a = analyze(p, t, r)
    if (
        len(t) > 100000
        or labels.shape != (len(a.faces),)
        or not audit_domains(
            split(p, t, r, a, labels),
            geometry=dict(type="tet_mesh", fluid_components=fluid_components),
        )["strict_pass"]
    ):
        raise ValueError("dual requires a strict source of at most 100000 tetrahedra")
    x, parts, marks = _pieces(p, t, a, labels)
    owners = [(int(r[k]), int(node)) for k, tet in enumerate(t) for node in tet]
    poly, nodes, idx = _assemble(x, parts, marks, owners, {}, limit)
    concave = ~poly.fields["convex"]
    combined = 0
    if decompose and concave.any():
        bad = set(zip(poly.fields["regions"][concave].tolist(), nodes[concave].tolist()))
        groups = _convex_groups(x, parts, owners, bad)
        combined = len(groups) - len(set(groups.values()))
        poly, nodes, idx = _assemble(x, parts, marks, owners, groups, limit)
        if not poly.fields["convex"].all():
            raise ValueError("dual still contains nonconvex cells after subdivision")
    from .polyhedral import match_tet_domain

    match_tet_domain(poly, p, t, r, a, labels)
    ar = poly.fields
    vol = ar["volumes"]
    weights = np.repeat(a.volumes / 4, 4)
    if not np.allclose(np.bincount(idx, weights=weights), vol, rtol=2e-10, atol=0):
        raise ValueError("dual volume differs from the contributing tetrahedra")
    original = np.repeat(np.arange(len(t)), 4)

    def average(values):
        averaged = np.zeros((len(nodes), values.shape[1]))
        np.add.at(averaged, idx, values * weights[:, None])
        return averaged / vol[:, None]

    def integrate(v):
        # Mean of the six equal barycentric sub-tets incident to the corner.
        data = v.reshape(len(p), -1)[t]
        return average(
            (13 / 36 * data + (23 / 144) * data.sum(axis=1, keepdims=True)).reshape(len(idx), -1)
        )

    centroid = integrate(p - p[0]) + p[0]
    if not np.allclose(centroid, ar["centroids"], rtol=1e-10, atol=1e-11 * np.ptp(p, axis=0).max()):
        raise ValueError("dual first moments differ")
    extra = {"SourceNodeID": nodes}
    fields = {}
    errors = {}
    for name, raw, cell in (("MaterialP1", nodal, False), ("DensityP0", cell_density, True)):
        if raw is None:
            continue
        f = _field(raw, len(t) if cell else len(p))
        values = f.reshape(len(f), -1)
        out = average(values[original]) if cell else integrate(values)
        source = values if cell else values[t].mean(axis=1)
        magnitude = abs(values) if cell else abs(values[t]).mean(axis=1)
        residuals = {}
        for code in np.unique(r):
            i, j = r == code, ar["regions"] == code
            residual = abs(a.volumes[i] @ source[i] - vol[j] @ out[j])
            scale = np.maximum(a.volumes[i] @ magnitude[i], 1.0e-300)
            err = float((residual / scale).max())
            if not np.isfinite(err) or err > 1e-10:
                raise ValueError("dual field integral differs")
            residuals[str(int(code))] = err
        fields[name] = out.reshape(len(nodes), *f.shape[1:])
        extra[name] = fields[name]
        errors[name] = residuals
    mapping = dict(source_node=nodes, tet_corner_to_dual=idx.reshape(-1, 4), **fields)
    arrays = {}
    adjustment = None
    if "optimization" in options:
        from .poly_adjust import improve

        linear = None
        if nodal is not None:
            raw = _field(nodal, len(p)).reshape(len(p), -1)
            gradient = np.linalg.solve(p[t[:, 1:]] - p[t[:, :1]], raw[t[:, 1:]] - raw[t[:, :1]])
            dual_gradient = average(gradient[original].reshape(len(original), -1)).reshape(
                len(nodes), 3, -1
            )
            lower = np.empty((len(nodes), raw.shape[1]))
            upper = np.empty_like(lower)
            for region in np.unique(r):
                values = raw[np.unique(t[r == region])]
                which = ar["regions"] == region
                lower[which] = values.min(axis=0)
                upper[which] = values.max(axis=0)
            linear = dual_gradient, lower, upper
        poly, record, moved, adjustment = improve(
            poly, options["optimization"], fields, convex=decompose, linear=linear
        )
        match_tet_domain(poly, p, t, r, a, labels)
        ar = poly.fields
        arrays["adjustment.npz"] = record
        mapping = dict(source_node=nodes, initial_tet_corner_to_dual=idx.reshape(-1, 4))
        extra = dict(SourceNodeID=nodes)
        for name, field in fields.items():
            mapping["Initial" + name] = field
            mapping[name] = extra[name] = moved[name]
            # Cells have moved. Compare against the original, unshifted Tet4 data.
            values = _field(
                nodal if name == "MaterialP1" else cell_density,
                len(p) if name == "MaterialP1" else len(t),
            )
            values = values.reshape(len(values), -1)
            if name == "MaterialP1":
                orig = values[t].mean(axis=1)
                scale = abs(values[t]).mean(axis=1)
            else:
                orig, scale = values, abs(values)
            target = moved[name].reshape(len(nodes), -1)
            for code in np.unique(r):
                i, j = r == code, ar["regions"] == code
                error = abs(a.volumes[i] @ orig[i] - ar["volumes"][j] @ target[j])
                m = float(np.max(error / np.maximum(a.volumes[i] @ scale[i], 1.0e-300)))
                if not np.isfinite(m) or m > 1e-10:
                    raise ValueError("adjusted dual field integral differs from source")
                errors[name][str(int(code))] = m
    info = poly.summary()
    if adjustment is not None:
        info["optimization"] = adjustment
    info.update(
        format=1,
        settings=options,
        tetrahedra=len(t),
        nonconvex_before_split=int(concave.sum()),
        convex_piece_merges=combined,
        regional_integral_error=errors,
    )
    return poly.views(extra), {"polyhedra.npz": ar, "mapping.npz": mapping, **arrays}, info


def _compute(source, cfg, fields):
    src = Path(source)
    digest = _hash(src / "manifest.json")
    p, t, r, _, tags, _ = _input(src)
    data = {}
    field_id = None
    if fields is not None:
        fields = Path(fields)
        field_id = _hash(fields)
        with np.load(fields, allow_pickle=False) as z:
            if not z.files or set(z.files) - {"nodal", "cell_density"}:
                raise ValueError("expected nodal and/or cell_density in dual field NPZ")
            data = dict(z)
    result = generate(p, t, r, tags, cfg, fluid_components=source_components(src), **data)
    if digest != _hash(src / "manifest.json") or (field_id and field_id != _hash(fields)):
        raise ValueError("dual inputs changed")
    result[-1].update(source_manifest_sha256=digest, fields_sha256=field_id)
    return result


def export(source, options, out, fields=None):
    return mesh_archive.publish(out, "dual.json", *_compute(source, options, fields))


def verify(source, out, fields=None):
    cfg = load_json(Path(out) / "dual.json")["settings"]
    return mesh_archive.replay(out, "dual.json", *_compute(source, cfg, fields))
