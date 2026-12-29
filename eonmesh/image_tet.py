"""Conforming image-material Tet4 meshes with bounded distortion and explicit port roles."""

from pathlib import Path

import meshio
import numpy as np

from . import image_fairing, material_fill, mesh_archive, voxel_hex
from .ale_motion import segment_minimum
from .bundle_io import _hash
from .collision import check_intersections
from .derived import staging, verify_tet, write_tet
from .quality import analyze
from .schema import is_outlet, keys, load_json, number
from .subdivide_bundle import prolong
from .tet_subdivision import refine
from .topology import audit_domains, declared_components

_PLANES = ("x-", "x+", "y-", "y+", "z-", "z+")
_FREUDENTHAL = np.array([[0, i, j, 6] for i, j in ((1, 2), (2, 3), (3, 7), (7, 4), (4, 5), (5, 1))])


def _ids(items, *, allow_empty=False):
    if (
        not isinstance(items, list)
        or (not items and not allow_empty)
        or any(type(i) is not int or not 1 <= i <= 2147483647 for i in items)
        or len(set(items)) != len(items)
    ):
        raise ValueError("expected distinct positive material IDs")
    return set(items)


def settings(raw):
    cfg = dict(
        iterations=5,
        relaxation=0.5,
        max_shift_vox=0.40,
        min_mean_ratio=0.05,
        min_jacobian=0.2,
        lock_planes=[],
        max_cells=1000000,
    )
    keys(raw, (), (*cfg, "flow", "refine", "simplify"))
    cfg.update(raw)
    for name in ("relaxation", "max_shift_vox", "min_mean_ratio", "min_jacobian"):
        if not 0 <= number(cfg[name], name, positive=False) <= 1:
            raise ValueError("image fitting tolerances must be in [0,1]")
    if (
        cfg["max_shift_vox"] >= 0.5
        or cfg["min_jacobian"] == 0
        or type(cfg["iterations"]) is not int
        or not 0 <= cfg["iterations"] <= 60
        or type(cfg["max_cells"]) is not int
        or not 1 <= cfg["max_cells"] <= 5000000
    ):
        raise ValueError("invalid image fitting limits")
    lock = cfg["lock_planes"]
    if (
        not isinstance(lock, list)
        or not all(k in _PLANES for k in lock)
        or len(lock) != len(set(lock))
    ):
        raise ValueError("expected unique image-axis planes")
    if "flow" in cfg:
        flow = cfg["flow"]
        keys(flow, ("fluid", "solid", "inlet", "outlets"), ("anatomy", "fluid_components"))
        fluid, solid = _ids(flow["fluid"]), _ids(flow["solid"], allow_empty=True)
        outlets = flow["outlets"]
        if (
            fluid & solid
            or type(flow.get("anatomy", False)) is not bool
            or flow["inlet"] not in _PLANES
            or not isinstance(outlets, dict)
            or not outlets
            or any(
                k not in _PLANES or k == flow["inlet"] or type(v) is not int or not is_outlet(v)
                for k, v in outlets.items()
            )
            or len(set(outlets.values())) != len(outlets)
        ):
            raise ValueError("invalid or overlapping flow regions or port planes")
        count = declared_components(
            dict(type="tet_mesh", fluid_components=flow.get("fluid_components", 1))
        )
        if count == 2 and (not solid or flow.get("anatomy") or list(outlets.values()) != [2]):
            raise ValueError(
                "two fluid components require a common solid and one shared outlet tag 2"
            )
        if flow.get("anatomy") and (fluid != {1, 2, 5} or solid != {3, 4}):
            raise ValueError("anatomy requires fluid labels 1,2,5 and solid labels 3,4")
    if "simplify" in cfg:
        material_fill.settings(cfg["simplify"])
    if "refine" in cfg:
        opts = cfg["refine"]
        keys(opts, ("labels",), ("levels", "method", "max_edge_m", "interface_only"))
        _ids(opts["labels"])
        if type(opts.get("interface_only", False)) is not bool:
            raise ValueError("invalid image interface selector")
    return cfg


def _planes(grid, a, cfg):
    # Resolve labels on the *input* lattice, before coordinate changes.
    ends = set(cfg["lock_planes"])
    if "flow" in cfg:
        ends.update([cfg["flow"]["inlet"], *cfg["flow"]["outlets"]])
    lock = np.zeros(len(grid), bool)
    ids = np.full(len(a.faces), 7, dtype=np.int64)
    for k, name in enumerate(_PLANES):
        coord = grid[:, k // 2]
        at = coord == (coord.max() if k % 2 else coord.min())
        match = at[a.faces].all(axis=1) & (a.neighbors < 0)
        ids[match] = k + 1
        if name in ends:
            lock |= at
    return lock, ids


def _solver(p, t, labels, a, ids, cfg):
    if "flow" not in cfg:
        return None
    from .domains import label_faces

    flow = cfg["flow"]
    if set(np.unique(labels)) != set(flow["fluid"] + flow["solid"]):
        raise ValueError("flow labels must cover exactly the occupied materials")
    groups = np.where(np.isin(labels, flow["fluid"]), 10, 20)
    inlet = _PLANES.index(flow["inlet"]) + 1
    outlets = {_PLANES.index(k) + 1: v for k, v in flow["outlets"].items()}
    exterior = {}
    fluid_ends = set()
    for f, i, owner, neighbor in zip(a.faces.tolist(), ids, a.owners, a.neighbors, strict=True):
        if neighbor >= 0:
            continue
        if groups[owner] == 10:
            tag = 1 if i == inlet else outlets.get(i, 3)
            if tag == 3 and flow["solid"]:
                raise ValueError("exposed fluid outside prescribed ports in image FSI")
            if tag != 3:
                fluid_ends.add(tag)
        else:
            tag = 11 if i == inlet else 12 if i in outlets else 14
        exterior[tuple(sorted(f))] = tag
    if fluid_ends != {1, *outlets.values()}:
        raise ValueError("missing image fluid inlet or outlet")
    b = analyze(p, t, groups)
    tags = label_faces(b, exterior)
    return (p, t, groups, b, tags), (labels if flow.get("anatomy") else None)


def _cells(p, t, labels, a, ids, cfg):
    nodes = np.empty((0, 4), dtype=np.int64)
    if "refine" not in cfg:
        return (p, t, labels, a, ids), np.arange(len(t)), nodes, {}
    options = cfg["refine"].copy()
    materials = options.pop("labels")
    if not set(materials) <= set(np.unique(labels)):
        raise ValueError("unknown image refinement label")
    selected = np.isin(labels, materials)
    if options.pop("interface_only", False):
        cut = np.zeros(len(t), bool)
        inside = a.neighbors >= 0
        cut[a.owners[inside]] = cut[a.neighbors[inside]] = True
        selected &= cut
    if not selected.any():
        raise ValueError("empty image refinement selection")
    options.update(max_cells=cfg["max_cells"], min_mean_ratio=cfg["min_mean_ratio"])
    mesh, lineage, report = refine(p, t, labels, ids, options, selected_cells=selected)
    return mesh, lineage["cell_parent"], lineage["node_parents"], report


def generate(labels_zyx, spacing_mm, origin_mm, direction, options):
    cfg = settings(options)
    image = np.asarray(labels_zyx)
    if (
        image.ndim != 3
        or image.dtype.kind not in "iu"
        or 6 * np.count_nonzero(image) > cfg["max_cells"]
    ):
        raise ValueError("invalid image labels or initial tetrahedron budget exceeded")
    body, skin, source = voxel_hex.generate(image, spacing_mm, origin_mm, direction)
    spacing = np.asarray(spacing_mm, dtype=float)
    rotation = np.asarray(direction, dtype=float)
    vox = np.argwhere(image)
    mat = body.cell_data["RegionID"][0]
    blocks = body.cells[0].data
    grid = np.empty((len(body.points), 3), dtype=np.int64)
    grid[blocks] = vox[:, None, ::-1] + voxel_hex._OFFSETS
    quad = skin.point_data["VolumePointID"][skin.cells[0].data]
    t = blocks[:, _FREUDENTHAL].reshape(-1, 4)
    labels = np.repeat(mat, 6)
    parts = image_fairing.components(vox, mat)
    components = np.repeat(parts, 6)
    p0 = body.points
    original = analyze(p0, t, labels, min_mean_ratio=cfg["min_mean_ratio"])
    if (
        len(original.faces) != 2 * len(quad)
        or (original.neighbors >= 0).sum() != 2 * source["interface_quads"]
    ):
        raise ValueError("inconsistent image face subdivision")
    lock, ids = _planes(grid, original, cfg)
    delta, fixed, stats = image_fairing.fit(
        grid, t, labels, original, quad, components, lock, spacing, cfg
    )
    p = p0 + ((delta * spacing) @ rotation.T) * 0.001
    if not np.array_equal(p[fixed], p0[fixed]):
        raise ValueError("moved an image junction or locked port")
    jac, _ = segment_minimum(p0, p, t, original.volumes)
    if jac.min() + 1e-12 < cfg["min_jacobian"]:
        raise ValueError("image motion violates swept determinant limit")
    a = analyze(p, t, labels, min_mean_ratio=cfg["min_mean_ratio"])
    if not np.array_equal(original.faces, a.faces):
        raise ValueError("image material faces changed during fitting")
    initial = np.bincount(parts) * np.prod(spacing)
    material = mat[np.unique(parts, return_index=True)[1]]
    base = dict(
        points=p0,
        lattice_xyz=grid,
        voxel_zyx=vox,
        voxel_labels=mat,
        source_component=parts,
        locked=fixed,
        fitted_points=p,
        components_mm3=initial,
        spacing_mm=spacing,
        direction=rotation,
        origin_mm=np.asarray(origin_mm, dtype=float),
    )
    coarse = {}
    displacement = p - p0
    reference_motion = displacement.copy()
    if "simplify" in cfg:
        new, components, kept, coarse = material_fill.simplify(
            p,
            t,
            a,
            components,
            material,
            ids,
            fixed,
            cfg["simplify"],
            cfg["max_cells"],
            cfg["min_mean_ratio"],
        )
        p, t, labels, a, ids = new
        base.update(retained_surface_nodes=kept, refill_cells=t, refill_components=components)
        reference_motion = np.zeros_like(p)
        reference_motion[: len(kept)] = displacement[kept]
    mesh, roots, ancestry, refined = _cells(p, t, labels, a, ids, cfg)
    p, t, labels, a, ids = mesh
    check_intersections(p, a.faces, context="fitted image interfaces")
    comp = components[roots]
    current = np.bincount(comp, weights=a.volumes) * 1e9
    error = np.abs(current / initial - 1)
    if error.max() > 2e-9 or not np.array_equal(labels, material[comp]):
        raise ValueError("image material volume or identity mismatch")
    norm = np.linalg.norm((displacement @ rotation) * 1000 / spacing, axis=1)
    if norm.max() > cfg["max_shift_vox"] + 1e-9:
        raise ValueError("physical motion exceeds the voxel displacement limit")
    motion_mm = np.linalg.norm(prolong(reference_motion, ancestry), axis=1) * 1000
    solver = _solver(p, t, labels, a, ids, cfg)
    base.update(node_parents=ancestry, output_components_mm3=current)
    if coarse:
        base["refill_parent"] = roots
        extra = {"RefillCellID": [roots]}
    else:
        base["source_cell"] = roots
        extra = {"VoxelID": [roots // 6]}
    view = meshio.Mesh(
        p,
        [("tetra", t)],
        point_data={} if coarse else {"Displacement_mm": motion_mm},
        cell_data={
            "RegionID": [labels],
            **extra,
            "ComponentID": [comp],
            "MeanRatio": [a.mean_ratio],
            "Volume_m3": [a.volumes],
        },
    )
    k, rev = np.unique(a.faces, return_inverse=True)
    other = np.where(a.neighbors >= 0, labels[a.neighbors], 0)
    surface = meshio.Mesh(
        p[k],
        [("triangle", rev.reshape(-1, 3))],
        point_data={"VolumePointID": k, "Displacement_mm": motion_mm[k]},
        cell_data={
            "OwnerRegion": [labels[a.owners]],
            "OtherRegion": [other],
            "ImagePlaneID": [np.where(ids == 7, 0, ids)],
        },
    )
    report = dict(
        format=1,
        settings=cfg,
        image=source,
        tet4=len(t),
        points=len(p),
        components=len(initial),
        max_component_volume_error=float(error.max()),
        interface_faces=int(np.count_nonzero(other)),
        exterior_faces=int(np.count_nonzero(other == 0)),
        min_mean_ratio=float(a.mean_ratio.min()),
        min_swept_jacobian=float(jac.min()),
        max_shift_vox=float(norm.max()),
        max_displacement_mm=float(np.linalg.norm(displacement, axis=1).max() * 1000),
        simplification=coarse,
        fairing=stats,
        refinement=refined,
    )
    if solver:
        if solver[1] is not None:
            from .anatomy import audit

            anatomy = audit(p, t, solver[1], solver[0][4], collision=True)
            if not anatomy["strict_pass"]:
                raise ValueError(f"invalid image anatomy: {anatomy['failures']}")
            report["anatomy"] = anatomy
        report["flow"] = {
            "interface_triangles": int((solver[0][3].neighbors >= 0).sum()),
            "anatomy": solver[1] is not None,
        }
        if cfg["flow"].get("fluid_components") == 2:
            from .domains import split

            result = audit_domains(
                split(*solver[0]), geometry=dict(type="tet_mesh", fluid_components=2)
            )
            if not result["strict_pass"]:
                raise ValueError("image requires two separate through channels and a common solid")
            report["flow"]["channels"] = result["domains"]["fluid"]["channels"]
    return ({"volume.vtu": view, "boundaries.vtu": surface}, {"mapping.npz": base}, report), solver


def _compute(image, options):
    path = Path(image)
    before = _hash(path)
    fields = ("labels_zyx", "spacing_mm", "origin_mm", "direction")
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(fields) or len(z.files) != len(fields):
            raise ValueError("invalid image NPZ fields")
        data, flow = generate(*(z[k] for k in fields), options)
    if before != _hash(path):
        raise ValueError("source image changed")
    data[-1]["image_sha256"] = before
    return data, flow


def export(image, options, out):
    data, flow = _compute(image, options)
    with staging(out) as root:
        if flow:
            data[-1].update(
                write_tet(
                    root,
                    *flow[0],
                    anatomy=flow[1],
                    fluid_components=options["flow"].get("fluid_components", 1),
                )
            )
        return mesh_archive.publish(root / "materials", "image.json", *data)


def verify(image, out):
    root = Path(out)
    options = load_json(root / "materials" / "image.json")["settings"]
    data, flow = _compute(image, options)
    expected = {"materials"}
    if flow:
        p, t, r, _, tags = flow[0]
        verify_tet(
            root,
            (p, t, r, tags),
            anatomy=flow[1],
            fluid_components=options["flow"].get("fluid_components", 1),
        )
        data[-1].update(
            input_sha256=_hash(root / "mesh.npz"),
            output_manifest_sha256=_hash(root / "mesh" / "manifest.json"),
        )
        expected.update(("mesh", "mesh.npz", "recipe.json"))
    if any(k.is_symlink() for k in root.iterdir()) or {p.name for p in root.iterdir()} != expected:
        raise ValueError("image mesh archive file set differs")
    return mesh_archive.replay(root / "materials", "image.json", *data)
