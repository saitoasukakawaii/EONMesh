"""Spatially varying wall-normal Tet4 columns on a shared CAD triangulation."""

from dataclasses import dataclass

import numpy as np

from .layers import fractions
from .schema import keys, number, vector


def enabled(geom):
    return geom.get("type") == "cad" and "boundary_layer" in geom


def settings(geom):
    layer = geom["boundary_layer"]
    profiles_for_wall = profiles(geom)
    if any(name in geom for name in ("near_wall", "surface_slip")):
        raise ValueError("CAD boundary_layer cannot be combined with near_wall or surface_slip")
    if geom.get("algorithm", "delaunay") not in ("delaunay", "pdel3d", "tetgen") or geom.get("kernel", "python") != "python":
        raise ValueError("CAD boundary_layer requires Delaunay and the Python kernel")
    smooth = layer.get("smoothing_iterations", 4)
    if type(smooth) is not int or not 0 <= smooth <= 100:
        raise ValueError("smoothing_iterations must be in [0,100]")
    return profiles_for_wall, smooth


def local(geom):
    layer = geom.get("boundary_layer")
    return isinstance(layer, dict) and any(
        k in layer for k in ("patches", "ball", "surfaces", "geodesic")
    )


def _depths(spec):
    first = number(spec["first_height"], "first_height")
    growth = number(spec.get("growth", 1.0), "growth")
    if growth < 1:
        raise ValueError("growth must be at least one from wall to core")
    f = fractions(spec["layers"], growth)
    if f[1] <= 0 or not np.isfinite(first / f[1]):
        raise ValueError("unrepresentable CAD boundary layer")
    return f * (first / f[1])


def profiles(geom):
    layer = geom["boundary_layer"]
    keys(
        layer,
        (),
        (
            "patches",
            "layers",
            "first_height",
            "growth",
            "smoothing_iterations",
            "max_layer_tetrahedra",
            "ball",
            "geodesic",
            "surfaces",
            "size",
        ),
    )
    if "max_layer_tetrahedra" in layer:
        budget = layer["max_layer_tetrahedra"]
        if type(budget) is not int or budget < 1:
            raise ValueError("max_layer_tetrahedra must be a positive integer")
    outer = {
        k: v
        for k, v in layer.items()
        if k not in ("patches", "smoothing_iterations", "max_layer_tetrahedra")
    }
    patches = layer.get("patches", [])
    if "patches" in layer:
        if not isinstance(patches, list) or not patches:
            raise ValueError("boundary_layer.patches must be a nonempty list")
        if outer:
            keys(outer, ("first_height", "layers"), ("growth",))
    else:
        patches = [outer]
        outer = {}
    result = []
    for p in patches:
        keys(p, ("first_height", "layers"), ("growth", "surfaces", "ball", "geodesic", "size"))
        faces = p.get("surfaces")
        if "surfaces" in p and (
            not isinstance(faces, list)
            or not faces
            or any(type(i) is not int or i <= 0 for i in faces)
            or len(set(faces)) != len(faces)
        ):
            raise ValueError("surfaces requires distinct positive CAD face IDs")
        if "ball" in p:
            keys(p["ball"], ("center", "radius"))
            vector(p["ball"]["center"], "ball.center")
            number(p["ball"]["radius"], "ball.radius")
        if "geodesic" in p:
            from .geodesic import validate

            validate(p["geodesic"])
            if "ball" in p:
                raise ValueError("choose one of ball and geodesic per patch")
        if local(geom) and not {"ball", "surfaces", "geodesic"}.intersection(p):
            raise ValueError("each layer patch needs surfaces, a ball or a geodesic")
        if "size" in p:
            h = number(p["size"], "layer patch size")
            if not local(geom) or h >= number(geom["size"], "cad.size"):
                raise ValueError("local patch size must be smaller than cad.size")
        result.append((p, _depths(p)))
    if outer:
        result.append((outer, _depths(outer)))
    return result


def surface_fields(model, exterior, profiles):
    """Limit optional tangential refinement to fluid-solid faces and their edges."""
    interface = {i for _, i in model.getEntities(2) if i not in exterior}
    fields = []
    field = model.mesh.field
    for p, _ in profiles:
        faces = p.get("surfaces", sorted(interface))
        if not set(faces) <= interface:
            raise ValueError("layer surfaces must be FSI interface CAD face IDs")
        if "size" not in p or "geodesic" in p:
            continue
        if "ball" in p:
            f = field.add("Ball")
            for key, value in zip(("XCenter", "YCenter", "ZCenter"), p["ball"]["center"]):
                field.setNumber(f, key, value)
            field.setNumber(f, "Radius", p["ball"]["radius"])
            field.setNumber(f, "VIn", p["size"])
            field.setNumber(f, "VOut", 1.0e22)
        else:
            f = field.add("MathEval")
            field.setString(f, "F", str(p["size"]))
        restriction = field.add("Restrict")
        field.setNumber(restriction, "InField", f)
        field.setNumbers(restriction, "SurfacesList", faces)
        field.setNumber(restriction, "IncludeBoundary", 1)
        fields.append(restriction)
    return fields


@dataclass
class Plan:
    profiles: list
    selected: np.ndarray
    zone: np.ndarray
    counts: np.ndarray
    top: np.ndarray
    depths: np.ndarray

    @property
    def intermediate(self):
        return int(np.maximum(self.counts - 1, 0).sum())

    def steps(self, first_extra):
        """Advance only live columns. A completed column stays at its last ID."""
        start = np.arange(len(self.zone))
        for level in range(1, int(self.counts.max()) + 1):
            end = start.copy()
            final = self.counts == level
            end[final] = self.top[final]
            moving = np.flatnonzero(self.counts > level)
            end[moving] = first_extra + np.arange(len(moving))
            first_extra += len(moving)
            distance = np.zeros(len(start))
            for k, (_, depths) in enumerate(self.profiles, 1):
                if level < len(depths):
                    distance[self.zone == k] = depths[level]
            yield level, start, end, moving, distance
            start = end


def plan(points, wall, cad_ids, profiles, budget=None):
    """Use dense interface IDs. A shared corner takes the first matching patch."""
    n = len(points)
    selected = np.zeros(len(wall), dtype=np.int32)
    zone = np.zeros(n, dtype=np.int32)
    counts = np.zeros(n, dtype=np.int32)
    total = np.zeros(n)
    available = set(cad_ids)
    centers = points[np.sort(wall, axis=1)].mean(axis=1)
    for k, (p, d) in enumerate(profiles, 1):
        mask = np.ones(len(wall), bool)
        if "surfaces" in p:
            if not set(p["surfaces"]) <= available:
                raise ValueError("layer surfaces must be FSI interface CAD face IDs")
            mask &= np.isin(cad_ids, p["surfaces"])
        if "ball" in p:
            b = p["ball"]
            # A point on the sphere must stay selected after an SI round trip.
            distance = np.linalg.norm(centers - b["center"], axis=1)
            tolerance = (
                32 * np.finfo(float).eps * np.maximum(np.max(np.abs(centers), axis=1), b["radius"])
            )
            mask &= distance <= b["radius"] + tolerance
        if "geodesic" in p:
            from .geodesic import select

            mask = select(points, wall, mask, p["geodesic"])
        if not {"ball", "surfaces", "geodesic"}.intersection(p):
            mask = selected == 0
        if np.any(selected[mask]):
            raise ValueError("overlapping CAD layer patches select the same triangle")
        selected[mask] = k
        nodes = np.unique(wall[mask])
        nodes = nodes[zone[nodes] == 0]
        if not len(nodes):
            raise ValueError(f"CAD layer patch {k} selects no new interface columns")
        zone[nodes] = k
        counts[nodes] = len(d) - 1
        total[nodes] = d[-1]
    if budget is not None:
        required = int(counts[wall].sum(dtype=np.int64))
        if required > budget:
            raise ValueError(
                f"need {required} layer tetrahedra including transitions, max_layer_tetrahedra={budget}"
            )
    top = np.arange(n)
    top[zone > 0] = n + np.arange(np.count_nonzero(zone))
    return Plan(profiles, selected, zone, counts, top, total)


def _band(wall, rims, upper, lower):
    # A single vertex order gives matching diagonals across adjoining columns.
    base = np.sort(wall, axis=1)
    i, j, k = wall.T
    reverse = (i > j) ^ (j > k) ^ (i > k)
    a, b, c = lower[base].T
    u, v, w = upper[base].T
    block = np.column_stack((a, b, c, w, a, v, b, w, a, u, v, w)).reshape(-1, 3, 4)
    block[reverse] = block[reverse][:, :, [1, 0, 2, 3]]
    i, j = np.sort(rims, axis=1).T
    ends = np.vstack(
        [
            np.column_stack((lower[i], lower[j], upper[j])),
            np.column_stack((lower[i], upper[i], upper[j])),
        ]
    )
    return block.reshape(-1, 4), ends


def band(wall, rims, start, end, zone):
    """Keep exactly one Tet4 per advancing corner of each wall triangle."""
    active = start != end
    moving = active[wall].any(axis=1)
    tri = wall[moving]
    block, strip = _band(tri, rims, start, end)
    # The three templates in _band advance the largest, middle, smallest ID.
    columns = np.sort(tri, axis=1)[:, ::-1].ravel()
    live = active[columns]
    valid = np.all(np.diff(np.sort(strip, axis=1), axis=1) > 0, axis=1)
    return block[live], zone[columns[live]], strip[valid], valid, moving


def align(evidence, analysis):
    """Align the CAD face and selected patch IDs with exported triangles."""
    mapping, patch_ids = evidence
    interface = analysis.neighbors >= 0
    pairs = np.zeros((len(interface), 2), dtype=np.int64)
    faces = np.sort(analysis.faces[interface], axis=1)
    if len(faces) != len(mapping):
        raise ValueError("changed CAD layer interface")
    try:
        pairs[interface] = [mapping[tuple(t)] for t in faces.tolist()]
    except KeyError as exc:
        raise ValueError("missing CAD layer interface triangle") from exc
    return pairs[:, 0], pairs[:, 1], patch_ids


def read_fields(geom, volume, surface):
    result = (
        surface.cell_data.get("CADFaceID", [None])[0],
        surface.cell_data.get("LayerPatchID", [None])[0],
        volume.cell_data.get("LayerPatchID", [None])[0],
    )
    if geom["type"] == "cad" and local(geom):
        if any(v is None for v in result):
            raise ValueError("missing CADFaceID or LayerPatchID")
        return result
    if any(v is not None for v in result):
        raise ValueError("unexpected CAD layer patch data")
    return None
