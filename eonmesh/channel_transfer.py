"""Conservation regions for two explicitly declared, noncommunicating lumens.

Public VTU and solver material IDs remain 10 and 20. Channel IDs are 1 and
2. Only the internal integration masks combine those IDs with solid ID 20.
"""

import numpy as np

from .connectivity import tet_components
from .schema import FLUID, SOLID
from .topology import channel_key, patch_measure


def trace_channels(cells, labels, npoints, ids):
    """At a shared wall the fluid side identifies the channel."""
    values = np.zeros(npoints, dtype=np.int32)
    mask = labels > 0
    values[cells[mask]] = labels[mask, None]
    if not np.all(values[cells[mask]] == labels[mask, None]):
        raise ValueError("fluid channels share a node")
    return values[ids]


def identify(p, t, r, a, tags, count, *, trace=None):
    """Identify fluid cells, reusing persistent boundary anchors after motion."""
    if type(count) is not int or count not in (1, 2):
        raise ValueError("invalid declared channel count")
    fluid = r == FLUID
    labels = fluid.astype(np.int32)
    if count == 1:
        if trace is not None:
            raise ValueError("unexpected channel trace")
        return labels
    if not fluid.any() or not (r == SOLID).any():
        raise ValueError("two channels require a common solid")
    labels[fluid] = 1 + tet_components(t[fluid])
    if labels.max() != 2:
        raise ValueError("expected two independent fluid channels")
    if trace is None:
        # A spatial order is suitable only for initialization. A moving inlet
        # can pass the other inlet along any one coordinate.
        scale = np.ptp(p[np.unique(t[fluid])], axis=0).max()
        keys = []
        for k in (1, 2):
            inlet = a.faces[(tags == 1) & (labels[a.owners] == k)]
            if not len(inlet):
                raise ValueError("missing channel inlet")
            keys.append(channel_key(patch_measure(p, inlet), scale))
        flip = keys[1] < keys[0]
        trace_channels(t, labels, len(p), np.unique(a.faces))
    else:
        ids, expected = map(np.asarray, trace)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or not len(ids)
            or ids.min() < 0
            or ids.max() >= len(p)
            or len(np.unique(ids)) != len(ids)
            or expected.shape != ids.shape
            or expected.dtype.kind not in "iu"
            or set(np.unique(expected)) - {0, 1, 2}
            or not {1, 2} <= set(np.unique(expected))
            or not np.isin(ids, a.faces).all()
        ):
            raise ValueError("invalid channel trace")
        actual = trace_channels(t, labels, len(p), ids)
        flip = not np.array_equal(actual, expected)
        if flip and not np.array_equal(np.where(actual > 0, 3 - actual, 0), expected):
            raise ValueError("channel trace reassigned during transfer")
    if flip:
        labels[fluid] = 3 - labels[fluid]
    return labels


def masks(channels):
    """Give every channel its own integral row, retaining one common solid."""
    return np.where(channels > 0, channels, SOLID)


def inventory(cells, groups, volumes, nodal, density):
    """Physical integrals. P1 is conserved across a remesh, P0 also during motion."""
    out = {}
    for k in np.unique(groups):
        take = groups == k
        weight = volumes[take]
        row = dict(cells=int(take.sum()), volume_m3=float(weight.sum()))
        for key, field in (("p1", nodal), ("p0", density)):
            if field is None:
                continue
            if key == "p1":
                samples = field[cells[take]]
                values, scale = samples.mean(axis=1), abs(samples).mean(axis=1)
            else:
                values = field[take]
                scale = abs(values)
            total = weight @ values.reshape(len(weight), -1)
            magnitude = weight @ scale.reshape(len(weight), -1)
            if not np.isfinite(total).all() or not np.isfinite(magnitude).all():
                raise ValueError("nonfinite component integral")
            row[key + "_integral"] = total.tolist()
            row[key + "_absolute_scale"] = magnitude.tolist()
        out[str(k)] = row
    return out


def check_inventory(before, after):
    """Check volumes and all transferred columns at a fixed configuration."""
    if before.keys() != after.keys():
        raise ValueError("remeshing changed conservation groups")
    for k, row in before.items():
        if not np.isclose(row["volume_m3"], after[k]["volume_m3"], rtol=1e-11, atol=0):
            raise ValueError("remesh changed component volume")
        for key in ("p1", "p0"):
            if key + "_integral" not in row:
                continue
            error = np.abs(np.asarray(row[key + "_integral"]) - after[k][key + "_integral"])
            scale = np.asarray(row[key + "_absolute_scale"])
            if np.any(error > 5e-9 * scale):
                raise ValueError(f"{key} integral changed in component {k}")


def mass_reference(groups, volumes, density):
    initial = {}
    if density is not None:
        for k in np.unique(groups):
            select = groups == k
            weight = volumes[select]
            values = density[select]
            initial[k] = (weight @ values, weight @ abs(values))
    return initial


def mass_errors(initial, groups, volumes, density):
    errors = {}
    if set(np.unique(groups)) != set(initial):
        raise ValueError("density balance groups changed")
    for k, (before, scale) in initial.items():
        select = groups == k
        after = volumes[select] @ density[select]
        err = float(np.max(abs(after - before) / np.maximum(scale, 1e-300)))
        if not np.isfinite(err) or err > 5e-9:
            raise ValueError(f"density balance failed in component {k}")
        errors[str(k)] = err
    return errors


def transfer(geometry, nodal, density, max_pairs, *, fixed_nodes, fixed_values):
    """Search for intersecting tetrahedra once for both kinds of history."""
    from .conservative_remap import build_map
    from .p1_projection import project

    report = {}
    overlap = None
    if nodal is not None:
        nodal, _, report["p1"], overlap = project(
            *geometry,
            nodal,
            fixed_nodes=fixed_nodes,
            fixed_values=fixed_values,
            max_pairs=max_pairs,
            return_cell_map=True,
        )
    if density is not None:
        if overlap is None:
            overlap = build_map(*geometry, max_pairs=max_pairs)
        density, report["p0"] = overlap.apply(density)
    return nodal, density, report


def paired_bundles(source, target, old, new):
    """Group two verified meshes in the same physical configuration."""
    from .topology import source_components

    count = source_components(source)
    if source_components(target) != count:
        raise ValueError("transfer cannot change the declared number of fluid channels")
    if count == 1:
        return old, new, {}

    def grouped(data):
        p, t, r, a, tags, anatomy = data
        component = identify(p, t, r, a, tags, count)
        return p, t, masks(component), a, tags, anatomy

    meta = dict(
        fluid_components=2, conservation_groups={"1": "channel_1", "2": "channel_2", "20": "solid"}
    )
    return grouped(old), grouped(new), meta


def evidence(groups, meta, material, component):
    """Keep physical material IDs distinct from the extra integral constraints."""
    if not meta:
        return {material: groups}
    return {
        material: np.where(groups == SOLID, SOLID, FLUID),
        component: np.where(groups == SOLID, 0, groups),
    }


def frame_view(p, t, r, nodal, density, component):
    import meshio

    data = {"RegionID": [r]}
    if density is not None:
        data["DensityP0"] = [density]
    if component is not None:
        data["Component"] = [component]
    return meshio.Mesh(
        p,
        [("tetra", t)],
        point_data={} if nodal is None else {"MaterialP1": nodal},
        cell_data=data,
    )


def check_terminal(root, receipt, geometry, history, labels):
    """Require the continuation state, last VTU and actual mesh to agree."""
    from .bundle_io import _hash, _read
    from .partition import _same_mesh

    rows = receipt.get("frames")
    if not isinstance(rows, list) or not rows or not isinstance(rows[-1], dict):
        raise ValueError("missing terminal motion frame")
    last = rows[-1]
    path = root / f"frame_{len(rows):06d}.vtu"
    if (
        last.get("step") != len(rows)
        or last.get("file", path.name) != path.name
        or path.is_symlink()
        or not path.is_file()
        or _hash(path) != last.get("sha256")
    ):
        raise ValueError("terminal motion frame mismatch")
    expected = frame_view(*geometry, history.get("nodal"), history.get("cell_density"), labels)
    if not _same_mesh(_read(path), expected):
        raise ValueError("terminal frame differs from continuation trace or history")


def projection_channels(source, target, old, new, domain):
    """Conservation IDs in the local fluid-domain cell order of project-field."""
    if domain != "fluid":
        return None
    first, second, meta = paired_bundles(source, target, old, new)
    if not meta:
        return None
    return first[2][old[2] == FLUID], second[2][new[2] == FLUID]


def projection_parts(t, u, ids, degree):
    """Disjoint DOF sets for componentwise normalization of P0 and P1."""
    if ids is None:
        ids = (np.full(len(t), FLUID), np.full(len(u), FLUID))
    left, right = map(np.asarray, ids)
    if (
        left.shape != (len(t),)
        or right.shape != (len(u),)
        or left.dtype.kind not in "iu"
        or right.dtype.kind not in "iu"
        or set(np.unique(left)) not in ({FLUID}, {1, 2})
        or set(np.unique(left)) != set(np.unique(right))
    ):
        raise ValueError("invalid projection channels")

    def rows(cells, active):
        return np.unique(cells[active]) if degree else np.flatnonzero(active)

    parts = []
    for tag in np.unique(left):
        s, d = left == tag, right == tag
        parts.append((str(tag), s, d, rows(t, s), rows(u, d)))
    if degree and len(parts) > 1:
        for k in (3, 4):
            if np.intersect1d(parts[0][k], parts[1][k]).size:
                raise ValueError("projection channels share a vertex")
    return left, right, parts
