"""Local mesh jobs and a lightweight Plotly viewer. All case files stay in a temporary directory."""

import io
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import meshio
import numpy as np

from .config import load_json, recipe

EXAMPLES = Path(__file__).resolve().parent / "examples"
if not EXAMPLES.is_dir():
    EXAMPLES = EXAMPLES.parent.parent / "examples"

PRESETS = {
    "Gmsh 5 + TetGen · 分层 FSI": "gmsh-tetgen-fsi",
    "变径管 · FSI": "tube-fsi",
    "短管 · 网格处理示例": "regrid-tube",
    "缩颈管 · 对壁加密与跨缝复查": "narrow-channel",
    "FSI · 锁定界面与条件数平滑": "smooth-fsi",
    "FSI · 加权条件数与组合平滑": "wcn-fsi",
    "FSI · 狭缝加密与近壁层验收": "resolution-fsi",
    "非结构四面体 · 分层 FSI": "direct-fsi",
    "阵面推进 · CAD 分域优化": "direct-cad-fsi",
    "Delaunay · CAD 流体近壁加密": "cad-near-wall-fsi",
    "Delaunay · CAD 指定层高": "layered-cad-fsi",
    "Delaunay · 测地选区与总量控制": "planned-cad-fsi",
    "Growing SPR · 各向异性优化": "spr-fsi",
    "边界层 · 切向优化与层柱重构": "column-fsi",
    "Delaunay · 流固界面局部分层": "local-cad-fsi",
    "主动脉夹层 · 双破口": "dissection",
    "血管分叉 · Y 型": "branch-fsi",
    "分叉 FSI · 中心线加密与棱柱层": "vmtk-branch-fsi",
    "分叉 FSI · 层柱方向与覆盖率": "branch-resolution-fsi",
    "分叉 FSI · 前沿布点与核心重划": "branch-advanced-fsi",
    "分叉 FSI · 凹棱端点分区与全壁面验收": "branch-tips-fsi",
    "分叉 FSI · 凹棱分层与金字塔过渡": "branch-front-fsi",
    "CFD · 小缺口包裹与通道保护": "wrapped-lumen",
    "FSI · 阶梯减层": "stair-fsi",
    "FSI · 短边折叠与曲面回投": "remesh-fsi",
    "分叉 FSI · 曲面重构与分层": "branch-remesh-fsi",
    "棱柱近壁层 · 混合网格": "hybrid",
    "狭窄管 · 中心线与 MMG": "adaptive",
    "MMG · 固定界面": "mmg-fsi",
    "PDE · 固定界面（需 EONSim）": "pde-fsi",
    "Netgen · 表面挤出": "netgen-fsi",
    "TetGen · 表面挤出": "surface-fsi",
    "Gmsh · CAD 实体": "cad-fsi",
    "CAD 台阶 · 自动扫掠分区": "stepped-cfd",
    "直管 · CFD": "tube-cfd",
}
ANATOMY = {1: "真腔", 2: "假腔", 3: "内膜片", 4: "管壁及封盖", 5: "破口"}
PATCH = {1: "入口", 2: "出口", 3: "壁面 / 界面", 11: "近端壁", 12: "远端壁", 14: "外壁"}
COLORS = ["#117aa1", "#e38740", "#8a58a3", "#30a896", "#ce4c54", "#7891ab", "#4b6486"]


def run(raw, uploaded=None):
    """Execute native backends out of process, accepting only bundled or uploaded geometry."""
    with TemporaryDirectory(prefix="eonmesh-gui-") as tmp:
        root = Path(tmp)
        path = root / "case.json"
        path.write_text(raw, encoding="utf-8")
        cfg = load_json(path)
        if not isinstance(cfg, dict) or not isinstance(cfg.get("geometry"), dict):
            raise ValueError("缺少 geometry")
        geom = cfg["geometry"]
        if geom.get("type") in ("surface", "cad"):
            name = geom.get("path", "")
            if not isinstance(name, str) or not name or any(c in name for c in ("/", "\\", ":")):
                raise ValueError("几何路径只允许填写文件名")
            if Path(name).suffix.lower() not in {
                ".obj",
                ".ply",
                ".stl",
                ".vtk",
                ".vtu",
                ".vtp",
                ".brep",
                ".step",
                ".stp",
            }:
                raise ValueError("不支持的几何格式")
            if uploaded is not None:
                if uploaded[0] != name:
                    raise ValueError("请将 geometry.path 设为上传的几何文件名")
                data = uploaded[1]
            elif name in ("narrow-channel.obj", "branch.obj", "lumen.obj", "lumen-leak.obj", "two-solids.brep", "stepped.brep"):
                data = (EXAMPLES / name).read_bytes()
            else:
                raise ValueError("请上传配方对应的几何文件")
            (root / name).write_bytes(data)
        elif uploaded is not None:
            raise ValueError("参数化模板不读取文件，请切换到表面或 CAD 模板")
        recipe(path)
        out = root / "result"
        try:
            job = subprocess.run(
                [sys.executable, "-m", "eonmesh", "build", str(path), "-o", str(out)],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=960,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("构建超时，请减小算例规模") from exc
        if job.returncode:
            raise ValueError((job.stderr or job.stdout or f"构建进程退出 {job.returncode}")[-1200:])
        archive = io.BytesIO()
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
            for f in out.rglob("*"):
                if f.is_file():
                    z.write(f, f.relative_to(out))
        manifest = load_json(out / "manifest.json") if (out / "manifest.json").exists() else {}
        return {
            "recipe": cfg,
            "cad_file": data if geom.get("type") == "cad" else None,
            "summary": load_json(out / "quality.json"),
            "gmsh_meshing": manifest.get("gmsh_meshing"),
            "surface_stages": manifest.get("surface_stages"),
            "prisms": load_json(out / "prisms.json") if (out / "prisms.json").exists() else None,
            "mesh": meshio.read(out / "volume.vtu"),
            "boundary": meshio.read(out / "boundaries.vtu"),
            "line": meshio.read(out / "centerline.vtu")
            if (out / "centerline.vtu").exists()
            else None,
            "adapt": load_json(out / "adaptation.json")
            if (out / "adaptation.json").exists()
            else None,
            "meshopt": load_json(out / "meshopt.json") if (out / "meshopt.json").exists() else None,
            "operations": {name: load_json(out / (name + ".json"))
                           for name in ("direct", "cad_plan", "cad_slip", "repair", "spr", "layer_opt")
                           if (out / (name + ".json")).exists()},
            "zip": archive.getvalue(),
        }


def _shell(mesh, axis, fraction, field, *, with_edges=False):
    """Cut along element layers and remove paired, conforming faces."""
    from .mixed_basis import FACES

    triangles, values = [], []
    quad = []
    coords = mesh.points[:, axis]
    limit = coords.min() + fraction * np.ptp(coords)
    for i, block in enumerate(mesh.cells):
        selected = coords[block.data].mean(axis=1) <= limit
        data = block.data[selected]
        surface = block.type in ("triangle", "quad")
        local = [list(range(block.data.shape[1]))] if surface else FACES[block.type]
        for face in local:
            group = data[:, face]
            if len(face) == 4:
                if not surface:
                    # Match the same diagonal on both sides of a volume face.
                    col = (group.argmin(axis=1)[:, None] + np.arange(4)) % 4
                    group = np.take_along_axis(group, col, axis=1)
                triangles.append(group[:, [0, 2, 3]])
                values.append(mesh.cell_data[field][i][selected])
                quad.append(np.ones(len(group), dtype=np.int8))
            triangles.append(group[:, :3])
            values.append(mesh.cell_data[field][i][selected])
            quad.append(np.full(len(group), 2 if len(face) == 4 else 0, dtype=np.int8))
    faces = np.vstack(triangles)
    _, first, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    idx = first[counts == 1]
    result = mesh.points, faces[idx], np.concatenate(values)[idx]
    if not with_edges:
        return result
    outer = faces[idx]
    half = np.concatenate(quad)[idx]
    # For [0,2,3] omit the first side, for [0,1,2] omit the last.
    pairs = np.vstack((outer[:, [1, 2]], outer[half != 1][:, [0, 1]], outer[half != 2][:, [2, 0]]))
    return (*result, pairs)


def _poly_shell(poly, axis, fraction, field):
    """Expose faces of retained polyhedra, drawing only the original polygon edges."""
    from .polyhedral import triangulate

    points = poly["points"]
    coord = points[:, axis]
    selected = poly["centroids"][:, axis] <= coord.min() + fraction * np.ptp(coord)
    owner, neighbor = poly["owner"], poly["neighbor"]
    left = selected[owner]
    right = (neighbor >= 0) & selected[neighbor]
    offsets = poly["face_offsets"]
    added, triangles, values, pairs = [], [], [], []
    scalars = poly[{"RegionID": "regions", "Volume_m3": "volumes", "Convex": "convex"}[field]]
    for i in np.flatnonzero(left != right):
        face = poly["face_nodes"][offsets[i]:offsets[i + 1]]
        normal = poly["normals"][i]
        cell = owner[i]
        if right[i]:
            face, normal, cell = face[::-1], -normal, neighbor[i]
        parts = triangulate(points, face, poly["face_centers"][i], normal, added)
        triangles.extend(parts)
        values.extend([scalars[cell]] * len(parts))
        pairs.extend(zip(face, np.roll(face, 1), strict=True))
    if added:
        points = np.vstack((points, added))
    return (points, np.asarray(triangles, dtype=int).reshape(-1, 3), np.asarray(values),
            np.asarray(pairs, dtype=int).reshape(-1, 2))


def _boundary(mesh):
    faces, values = [], []
    for i, block in enumerate(mesh.cells):
        faces.append(block.data[:, :3])
        values.append(mesh.cell_data["BoundaryID"][i])
        if block.type == "quad":
            faces.append(block.data[:, [0, 2, 3]])
            values.append(mesh.cell_data["BoundaryID"][i])
    return mesh.points, np.vstack(faces), np.concatenate(values)


def _clip(archive, axis, fraction, field):
    """Clip the original VTU, keeping region and anatomical labels as cell data."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkPlane
    from vtkmodules.vtkFiltersCore import vtkTriangleFilter
    from vtkmodules.vtkFiltersGeneral import vtkTableBasedClipDataSet
    from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

    with ZipFile(io.BytesIO(archive)) as z:
        reader = vtkXMLUnstructuredGridReader()
        reader.ReadFromInputStringOn()
        reader.SetInputString(z.read("volume.vtu").decode("utf-8"))
        reader.Update()
    grid = reader.GetOutput()
    lower, upper = grid.GetBounds()[axis * 2 : axis * 2 + 2]
    origin = np.zeros(3)
    requested = lower + (upper - lower) * fraction
    # A plane passing through coplanar vertices may open holes in a VTK clip.
    # Approach from the retained side, then restore all cut points to the exact plane.
    epsilon = (upper - lower) * 1e-6
    origin[axis] = requested - epsilon if fraction < 1 else upper + epsilon
    plane = vtkPlane()
    plane.SetNormal(*np.eye(3)[axis])
    plane.SetOrigin(*origin)
    clip = vtkTableBasedClipDataSet()
    clip.SetInputData(grid)
    clip.SetClipFunction(plane)
    clip.InsideOutOn()
    surface = vtkDataSetSurfaceFilter()
    surface.SetInputConnection(clip.GetOutputPort())
    tri = vtkTriangleFilter()
    tri.SetInputConnection(surface.GetOutputPort())
    tri.Update()
    result = tri.GetOutput()
    if not result.GetNumberOfPolys():
        raise ValueError("当前切面没有三角形")
    points = vtk_to_numpy(result.GetPoints().GetData()).copy()
    faces = vtk_to_numpy(result.GetPolys().GetConnectivityArray()).reshape(-1, 3).copy()
    values = vtk_to_numpy(result.GetCellData().GetArray(field)).copy()
    if fraction < 1:
        cut = np.abs(points[:, axis] - origin[axis]) < epsilon / 2
        points[cut, axis] = requested
    a, b, c = points[faces.T]
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    keep = areas > 1e-14 * (upper - lower) ** 2
    return points, faces[keep], values[keep]


def figure(data, field, axis=2, cut=0.5, edges=True, exact=False):
    import plotly.graph_objects as go

    pairs = labels = witness = None
    if "order_boundary" in data:
        from .order_plot import WALL_FIELDS, shell

        points, tri, values, pairs, labels, witness = shell(data, field, axis, cut)
    elif "polyhedra" in data:
        points, tri, values, pairs = _poly_shell(data["polyhedra"], axis, cut, field)
    elif field == "InterfacePatch":
        mesh = data["boundary"]
        mask = mesh.cell_data["CADFaceID"][0] > 0
        points, tri = mesh.points, mesh.cells[0].data[mask]
        values = mesh.cell_data["LayerPatchID"][0][mask]
    elif field == "BoundaryID":
        points, tri, values = _boundary(data["boundary"])
    elif exact:
        points, tri, values = _clip(data["zip"], axis, cut, field)
    else:
        points, tri, values, pairs = _shell(data["mesh"], axis, cut, field, with_edges=True)
    points = points * 1000
    fig = go.Figure()
    continuous = field in ("ErrorUpperBound_um", "WitnessError_um", "SamplingMiss_um",
                           "PoissonValueRMS", "ScaledGradientRMS",
                           "ScaledDetLowerBound", "GapError", "MeanRatio", "MetricMeanRatio", "MinJacobian_m3", "Volume_m3",
                           "JacobianBound_m3", "QuadratureOrder", "RelativeStiffnessChange",
                           "CornerQuality", "WarpDeg", "MinFirstHeightFraction",
                           "MaxFirstHeightFraction", "MaxColumnAngle_deg",
                           "MaxRelativeGrowthError", "MinNormalThickness_mm")
    names = {"AnatomyID": ANATOMY, "BoundaryID": PATCH, "RegionID": {10: "流体", 20: "固体"}}
    if "material_names" in data:
        names["RegionID"] = data["material_names"]
    names["Convex"] = {0: "凹单元", 1: "凸单元"}
    names["SurfaceNodes"] = {3: "保留三角形", 4: "配对四边形"}
    names["ElementNodes"] = {4: "四面体", 5: "金字塔", 6: "三棱柱", 8: "六面体"}
    names["Component"] = {0: "固体", 1: "流体区 1", 2: "流体区 2"}
    names["Channel"] = {0: "固体", 1: "流体腔 1", 2: "流体腔 2"}
    names["SpacingPass"] = {0: "超限", 1: "达标"}
    names["GeometryOrder"] = {1: "Tet4", 2: "Tet10"}
    names["TraceOrder"] = {1: "Tri3", 2: "Tri6"}
    if field in ("MinLayerCount", "MaxLayerCount"):
        names[field] = {i: "推进层数" for i in np.unique(values)}
    if field == "Layer":
        names[field] = {i: f"近壁第 {i} 层" if i else "核心或固体" for i in np.unique(values)}
    if field in ("InterfacePatch", "LayerPatchID"):
        names[field] = {i: "局部选区" if i else "选区以外" for i in np.unique(values)}
    if field == "LayerID":
        names[field] = {i: "流体核心" if i == 0 else ("流体近壁层" if i > 0 else "固体层")
                        for i in np.unique(values)}
    groups = [None] if continuous and len(tri) else np.unique(values)
    for n, tag in enumerate(groups):
        mask = np.ones(len(tri), dtype=bool) if continuous else values == tag
        ids, local = np.unique(tri[mask].ravel(), return_inverse=True)
        x, y, z = points[ids].T
        i, j, k = local.reshape(-1, 3).T
        hover = "x %{x:.3f} · y %{y:.3f} · z %{z:.3f} mm"
        if continuous:
            options = {
                "intensity": values,
                "intensitymode": "cell",
                "colorscale": "Viridis",
                "colorbar": {"title": field, "thickness": 12, "len": 0.72},
            }
            if field in ("MeanRatio", "MetricMeanRatio", "GapError"):
                options.update(cmin=0, cmax=1)
            title = field
        else:
            title = f"{tag}  {names[field].get(int(tag), '材料' if field == 'RegionID' else '出口')}"
            color = int(tag) - 1 if field == "AnatomyID" else n
            if field == "RegionID" and "material_names" in data:
                color = sorted(data["material_names"]).index(int(tag))
            options = {"color": COLORS[color % len(COLORS)]}
        if labels is not None:
            origin = "源面" if field in WALL_FIELDS else "源单元"
            options["customdata"] = labels[ids]
            hover += f"<br>{origin} %{{customdata[0]:.0f}}"
            if continuous:
                unit = " µm" if field.endswith("_um") else ""
                hover += "<br>%{customdata[1]:.7g}" + unit
                options["colorbar"]["title"] = "µm" if unit else {
                    "ScaledDetLowerBound": "det", "PoissonValueRMS": "RMS",
                    "ScaledGradientRMS": "梯度 RMS", "QuadratureOrder": "积分阶数",
                    "RelativeStiffnessChange": "ΔK/K",
                }.get(field,field)
        fig.add_trace(
            go.Mesh3d(
                x=x,
                y=y,
                z=z,
                i=i,
                j=j,
                k=k,
                name=title,
                showlegend=not continuous,
                flatshading=True,
                lighting={"ambient": 0.73, "diffuse": 0.7, "specular": 0.15},
                opacity=0.42 if data["line"] is not None else 1,
                hovertemplate=hover + "<extra>%{fullData.name}</extra>",
                **options,
            )
        )
    if edges and len(tri):
        if pairs is None:
            pairs = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        pairs = np.unique(np.sort(pairs, axis=1), axis=0)
        path = np.full((len(pairs), 3, 3), np.nan)
        path[:, :2, :] = points[pairs]
        x, y, z = path.reshape(-1, 3).T
        fig.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="lines",
                line={"color": "#133751", "width": 1.5},
                opacity=1.0,
                showlegend=False,
                hoverinfo="skip",
            )
        )
    if witness is not None:
        value, face_id, position = witness
        x, y, z = position * 1000
        fig.add_trace(go.Scatter3d(
            x=[x], y=[y], z=[z], mode="markers",
            name=f"当前最大测点 · 面 {face_id} · {value:.6g} µm",
            marker={"color": "#fb5224", "size": 6, "line": {"color": "#fff", "width": 1.5}},
            hovertemplate="x %{x:.4f} · y %{y:.4f} · z %{z:.4f} mm<extra>%{fullData.name}</extra>",
        ))
    if data["line"] is not None:
        line = data["line"]
        for label in np.unique(line.cell_data["OutletID"][0]):
            path = line.cells[0].data[line.cell_data["OutletID"][0] == label]
            x, y, z = 1000 * line.points[np.r_[path[:, 0], path[-1, 1]]].T
            fig.add_trace(
                go.Scatter3d(
                    x=x,
                    y=y,
                    z=z,
                    mode="lines",
                    line={"color": "#ff562c", "width": 7},
                    name=f"中心线 · {label}",
                )
            )
    hidden = {"visible": False}
    spans = np.ptp(points, axis=0)
    ratio = np.maximum(spans / spans.max() * 2.25, 0.005)
    fig.update_layout(
        height=485,
        margin={"t": 5, "b": 0, "l": 0, "r": 0},
        scene={
            "xaxis": hidden,
            "yaxis": hidden,
            "zaxis": hidden,
            "aspectmode": "manual",
            "aspectratio": dict(zip("xyz", ratio)),
            "camera": {"eye": {"x": 0.38, "y": -0.94, "z": 1.52}},
            "bgcolor": "#f3f7fa",
        },
        legend={
            "orientation": "h",
            "x": 0.02,
            "y": 0.01,
            "font": {"color": "#193551"},
            "bgcolor": "#ffffff",
        },
        paper_bgcolor="#f3f7fa",
        uirevision="camera",
    )
    return fig
