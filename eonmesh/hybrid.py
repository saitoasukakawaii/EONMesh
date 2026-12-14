"""管道径向棱柱层、四面体内核和配套的纯四面体求解网格。"""

from pathlib import Path
from tempfile import TemporaryDirectory

import meshio
import numpy as np

from . import __version__, bundle, quality
from .config import EXTERIOR, FLUID, INTERFACE, SOLID, WALL, keys, load_json

_FILES = (
    "volume.vtu",
    "boundaries.vtu",
    "hybrid.msh",
    "recipe.json",
    "quality.json",
    "tet4/manifest.json",
)
_TRI = np.array([[0, 2, 1], [3, 4, 5]])
_QUAD = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]])


def _companion(cfg):
    keys(cfg, ("version", "geometry", "units"), ("quality",))
    g = cfg["geometry"]
    if not isinstance(g, dict) or g.get("type") != "hybrid":
        raise ValueError("需要 geometry.type=hybrid")
    tube = {**g, "type": "tube"}
    n = tube.pop("prism_layers", None)
    if (
        type(n) is not int
        or type(g.get("radial_layers")) is not int
        or not 1 <= n < g["radial_layers"]
    ):
        raise ValueError("prism_layers 必须是正整数且小于 radial_layers")
    return {**cfg, "geometry": tube}


def _layout(g, tet4):
    """沿管壁三角面向外挤出，共用纯四面体包的节点，层间无需插值。"""
    sectors, radial = g["sectors"], g["radial_layers"]
    solid = g.get("wall_layers", 1) if "thickness" in g["stations"][0] else 0
    layers = radial + solid
    core = radial - g["prism_layers"]
    width = 1 + layers * sectors
    pts = tet4.points
    if len(pts) % width or len(pts) <= width:
        raise ValueError("截面节点总数不符")
    cells = tet4.cells[0].data
    tets = cells[np.all(cells % width <= core * sectors, axis=1)]

    rings = np.arange(len(pts)).reshape(-1, width)[:, 1:].reshape(-1, layers, sectors)
    a = rings[:-1, core - 1 : -1]
    b = np.roll(a, -1, axis=2)
    # 每个内侧四边形沿 a 到下一截面 b 的对角线分成两个三角形。
    # 三角形法线指向外环，在 Gmsh 的 Wedge6 编号下雅可比为正。
    faces = np.stack((a, b, b + width, a, b + width, a + width), axis=-1).reshape(-1, 3)
    wedges = np.column_stack((faces, faces + sectors))
    regions = np.where(wedges[:, 3] % width <= radial * sectors, FLUID, SOLID)
    if len(tets) + 3 * len(wedges) != len(cells):
        raise ValueError("四面体内核与棱柱层不匹配")
    return pts, tets, wedges, regions


def _wedge_metrics(points, wedges):
    """解析求出整个参考棱柱上的最小雅可比行列式与积分体积。"""
    low, high = points[wedges[:, :3]], points[wedges[:, 3:]]
    lift = high - low
    e, f = low[:, 1] - low[:, 0], low[:, 2] - low[:, 0]
    de, df = lift[:, 1] - lift[:, 0], lift[:, 2] - lift[:, 0]

    def dot(v):
        return np.einsum("ij,ikj->ik", v, lift)

    # 行列式对三角形内的重心坐标呈线性，对挤出坐标 t 呈二次多项式。
    # 在三个角点分别检查两个端点和区间内的抛物线极小点。
    a, b, c = dot(np.cross(de, df)), dot(np.cross(de, f) + np.cross(e, df)), dot(np.cross(e, f))
    inside = (a > 0) & (b < 0) & (-b < 2 * a)
    t = np.divide(-b, 2 * a, out=np.zeros_like(a), where=inside)
    minimum = np.minimum(np.minimum(c, a + b + c), c + t * (b + t * a)).min(axis=1)
    volumes = (a / 3 + b / 2 + c).sum(axis=1) / 6
    span = np.ptp(points[wedges], axis=1).max(axis=1)
    limit = 32 * np.finfo(float).eps * span**3
    bad = (minimum <= limit) | (volumes <= 0) | ~np.isfinite(minimum) | ~np.isfinite(volumes)
    if bad.any():
        raise ValueError(f"Wedge6 单元 {bad.argmax()} 的雅可比非正、退化或非有限")
    return minimum, volumes


def _separate(faces, regions):
    """检查每个三角面或四边形的关联数和绕向，提取外表面与共享界面。"""
    order, paired = quality._group_rows(np.sort(faces, axis=1))
    if np.any(paired[:-1] & paired[1:]):
        raise ValueError("非流形面")
    left, right = order[:-1][paired], order[1:][paired]

    def normalize(rows):
        start = rows.argmin(axis=1)
        ids = (start[:, None] + np.arange(rows.shape[1])) % rows.shape[1]
        return np.take_along_axis(rows, ids, axis=1)

    if not np.array_equal(normalize(faces[left]), normalize(faces[right, ::-1])):
        raise ValueError("共享面节点环序或法向不一致")
    outside = order[~(np.r_[paired, False] | np.r_[False, paired])]
    shared = regions[left] != regions[right]
    inner = np.where(regions[left] == FLUID, left, right)[shared]
    return faces[outside], regions[outside], faces[inner]


def _boundaries(points, core_faces, wedges, regions, g):
    """内核对接、外壁和界面必须逐面匹配，不允许悬挂节点或内部裂隙。"""
    tris = np.vstack((core_faces, wedges[:, _TRI].reshape(-1, 3)))
    owners = np.r_[np.full(len(core_faces), FLUID), np.repeat(regions, 2)]
    tri, tr, shared = _separate(tris, owners)
    quad, qr, unexpected = _separate(wedges[:, _QUAD].reshape(-1, 4), np.repeat(regions, 3))
    fsi = SOLID in regions
    n = g["sectors"]
    layers = g["radial_layers"] + (g.get("wall_layers", 1) if fsi else 0)
    width = 1 + layers * n
    steps = len(points) // width - 1

    def caps(faces, owners):
        first = (faces < width).all(axis=1)
        last = (faces >= steps * width).all(axis=1)
        return np.where(first | last, np.where(owners == FLUID, 1, 11) + last, 0)

    tri_tags, quad_tags = caps(tri, tr), caps(quad, qr)
    remaining = tri_tags == 0
    if len(unexpected) or not quad_tags.all():
        raise ValueError("棱柱层存在未配对的内部四边形")
    if (
        remaining.sum() != 2 * n * steps
        or np.any(tri[remaining] % width <= (layers - 1) * n)
        or len(shared) != (2 * n * steps if fsi else 0)
        or np.any((shared % width - 1) // n != g["radial_layers"] - 1)
    ):
        raise ValueError("四面体内核、外壁或流固界面存在缺口")
    tri_tags[remaining] = EXTERIOR if fsi else WALL
    faces = [np.vstack((tri, shared)), quad]
    tags = [np.r_[tri_tags, np.full(len(shared), WALL, dtype=int)], quad_tags]
    other = [np.where((tag == WALL) & fsi, INTERFACE, 0) for tag in tags]
    return faces, tags, other, len(shared)


def _evaluate(points, tets, wedges, regions, cfg, companion):
    ids, indices = np.unique(tets, return_inverse=True)
    core = quality.analyze(
        points[ids],
        indices.reshape(-1, 4),
        np.full(len(tets), FLUID),
        min_mean_ratio=cfg.get("quality", {}).get("min_mean_ratio", 0),
    )
    minimum, volumes = _wedge_metrics(points, wedges)
    sides, tags, other, interfaces = _boundaries(
        points, ids[core.faces], wedges, regions, cfg["geometry"]
    )
    by_region = {}
    for key, reference in companion["regions"].items():
        mask = regions == int(key)
        ntet = len(tets) if int(key) == FLUID else 0
        total = float(volumes[mask].sum() + (core.volumes.sum() if ntet else 0.0))
        if not np.isclose(total, reference["volume"]["sum"], rtol=1e-11, atol=0):
            raise ValueError("棱柱与四面体分域体积不一致")
        by_region[key] = {"tetrahedra": ntet, "wedges": int(mask.sum()), "volume_m3": total}
    total = sum(region["volume_m3"] for region in by_region.values())
    g = cfg["geometry"]
    rings = g["radial_layers"] + (g.get("wall_layers", 1) if SOLID in regions else 0)
    width = 1 + g["sectors"] * rings
    edge = wedges[:, (0, 3)]
    first = (edge[:, 1] % width - 1) // g["sectors"] == g["radial_layers"] - 1
    heights = np.linalg.norm(points[edge[first, 1]] - points[edge[first, 0]], axis=1)
    report = {
        "mode": companion["mode"],
        "interface_nodes": companion["interface_nodes"],
        "first_layer_radial_m": {"min": float(heights.min()), "max": float(heights.max())},
        "length_unit": "m",
        "volume_unit": "m^3",
        "points": len(points),
        "tetrahedra": len(tets),
        "wedges": len(wedges),
        "mean_ratio": core.report["mean_ratio"],
        "min_wedge_jacobian_m3": float(minimum.min()),
        "volume_m3": total,
        "regions": by_region,
        "interface_faces": interfaces,
        "exterior_triangles": len(sides[0]) - interfaces,
        "exterior_quads": len(sides[1]),
        "tet4_companion": "tet4",
    }
    blocks = [("tetra", tets), ("wedge", wedges)]
    region_ids = [np.full(len(tets), FLUID), regions]
    volume = meshio.Mesh(
        points,
        blocks,
        cell_data={
            "RegionID": region_ids,
            "Volume_m3": [core.volumes, volumes],
            "MinJacobian_m3": [core.volumes * 6, minimum],
        },
    )
    surface_blocks = [("triangle", sides[0]), ("quad", sides[1])]
    surface_ids = np.unique(np.concatenate([f.ravel() for f in sides]))
    surface = meshio.Mesh(
        points[surface_ids],
        [(kind, np.searchsorted(surface_ids, faces)) for kind, faces in surface_blocks],
        point_data={"VolumeNodeID": surface_ids + 1},
        cell_data={
            "BoundaryID": tags,
            "OtherSideID": other,
            "OwnerRegion": [np.where(tag < 10, FLUID, SOLID) for tag in tags],
        },
    )
    labels = tags + region_ids
    combined = meshio.Mesh(
        points,
        surface_blocks + blocks,
        cell_data={"gmsh:physical": labels, "gmsh:geometrical": labels},
    )
    return report, volume, surface, combined


def _verify(path, expected):
    data = bundle._read(path)
    if not np.array_equal(data.points, expected.points) or len(data.cells) != len(expected.cells):
        raise ValueError(f"{path.name} 节点或单元块不匹配")
    for name, values in expected.point_data.items():
        if not np.array_equal(data.point_data.get(name), values):
            raise ValueError(f"{path.name} 的 {name} 数据不一致")
    for i, (block, target) in enumerate(zip(data.cells, expected.cells)):
        if block.type != target.type or not np.array_equal(block.data, target.data):
            raise ValueError(f"{path.name} 的 {target.type} 连接关系不一致")
        for name, values in expected.cell_data.items():
            field = data.cell_data.get(name, [])
            if len(field) != len(data.cells) or field[i].shape != values[i].shape:
                raise ValueError(f"{path.name} 缺少 {name} 或数组长度错误")
            if values[i].dtype.kind == "f":
                match = np.allclose(field[i], values[i], rtol=1e-12, atol=0)
            else:
                match = np.array_equal(field[i], values[i])
            if not match:
                raise ValueError(f"{path.name} 的 {name} 数据不一致")


def check(directory: Path) -> dict:
    """从独立的纯四面体包重建混合拓扑并核对所有输出。"""
    directory = Path(directory)
    manifest = load_json(directory / "hybrid.json")
    if isinstance(manifest,dict) and manifest.get("format") in (2,3,4):
        from .mixed_workflow import verify

        return verify(directory)
    if not isinstance(manifest, dict) or manifest.get("format") != 1:
        raise ValueError("混合网格清单版本无效")
    if manifest.get("sha256") != {name: bundle._hash(directory / name) for name in _FILES}:
        raise ValueError("混合网格 SHA-256 校验失败")
    cfg = load_json(directory / "recipe.json")
    tet_dir = directory / "tet4"
    if (tet_dir / "hybrid.json").exists() or _companion(cfg) != load_json(tet_dir / "recipe.json"):
        raise ValueError("配套四面体网格的配方不一致")
    companion = bundle.check(tet_dir)
    arrays = _layout(cfg["geometry"], bundle._read(tet_dir / "volume.vtu"))
    report, volume, surface, combined = _evaluate(*arrays, cfg, companion)
    _verify(directory / "volume.vtu", volume)
    _verify(directory / "boundaries.vtu", surface)
    _verify(directory / "hybrid.msh", combined)
    if not bundle._consistent(load_json(directory / "quality.json"), report):
        raise ValueError("混合网格质量报告不一致")
    return report


def build(config_path: Path, destination: Path) -> dict:
    """先在临时目录生成并回读验证，再发布到空闲的目标路径。"""
    cfg = load_json(config_path)
    tube = _companion(cfg)
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"目标路径已存在 {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".eonmesh-") as tmp:
        path = Path(tmp) / "tube.json"
        bundle._write_json(path, tube)
        stage = Path(tmp) / "run"
        companion = bundle.build(path, stage / "tet4")
        arrays = _layout(cfg["geometry"], bundle._read(stage / "tet4" / "volume.vtu"))
        report, volume, surface, combined = _evaluate(*arrays, cfg, companion)
        meshio.write(stage / "volume.vtu", volume)
        meshio.write(stage / "boundaries.vtu", surface)
        meshio.write(stage / "hybrid.msh", combined, file_format="gmsh22", binary=False)
        bundle._write_json(stage / "quality.json", report)
        bundle._write_json(stage / "recipe.json", cfg)
        bundle._write_json(
            stage / "hybrid.json",
            {
                "format": 1,
                "eonmesh": __version__,
                "sha256": {name: bundle._hash(stage / name) for name in _FILES},
            },
        )
        verified = check(stage)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"目标路径已存在 {destination}")
        stage.rename(destination)
    return verified
