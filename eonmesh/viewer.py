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
    "棱柱近壁层 · 混合网格": "hybrid",
    "狭窄管 · 中心线与 MMG": "adaptive",
    "MMG · 固定界面": "mmg-fsi",
    "PDE · 固定界面（需 EONSim）": "pde-fsi",
    "Netgen · 表面挤出": "netgen-fsi",
    "TetGen · 表面挤出": "surface-fsi",
    "Gmsh · CAD 实体": "cad-fsi",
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
            elif name in ("branch.obj", "lumen.obj", "two-solids.brep"):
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


def _shell(mesh, axis, fraction, field):
    """Cut along element layers, retaining the exact exposed tetra and wedge faces."""
    triangles, values = [], []
    topologies = {
        "tetra": ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)),
        "wedge": ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)),
    }
    coords = mesh.points[:, axis]
    limit = coords.min() + fraction * np.ptp(coords)
    for i, block in enumerate(mesh.cells):
        selected = coords[block.data].mean(axis=1) <= limit
        data = block.data[selected]
        for face in topologies[block.type]:
            group = data[:, face]
            if len(face) == 4:
                # Choose the diagonal from the smallest vertex to its opposite.
                col = (group.argmin(axis=1)[:, None] + np.arange(4)) % 4
                group = np.take_along_axis(group, col, axis=1)
                triangles.append(group[:, [0, 2, 3]])
                values.append(mesh.cell_data[field][i][selected])
            triangles.append(group[:, :3])
            values.append(mesh.cell_data[field][i][selected])
    faces = np.vstack(triangles)
    _, first, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    idx = first[counts == 1]
    return mesh.points, faces[idx], np.concatenate(values)[idx]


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

    if field == "InterfacePatch":
        mesh = data["boundary"]
        mask = mesh.cell_data["CADFaceID"][0] > 0
        points, tri = mesh.points, mesh.cells[0].data[mask]
        values = mesh.cell_data["LayerPatchID"][0][mask]
    elif field == "BoundaryID":
        points, tri, values = _boundary(data["boundary"])
    elif exact:
        points, tri, values = _clip(data["zip"], axis, cut, field)
    else:
        points, tri, values = _shell(data["mesh"], axis, cut, field)
    points = points * 1000
    fig = go.Figure()
    continuous = field in ("MeanRatio", "MetricMeanRatio", "MinJacobian_m3")
    names = {"AnatomyID": ANATOMY, "BoundaryID": PATCH, "RegionID": {10: "流体", 20: "固体"}}
    if field in ("InterfacePatch", "LayerPatchID"):
        names[field] = {i: "局部选区" if i else "选区以外" for i in np.unique(values)}
    if field == "LayerID":
        names[field] = {i: "流体核心" if i == 0 else ("流体近壁层" if i > 0 else "固体层")
                        for i in np.unique(values)}
    groups = [None] if continuous else np.unique(values)
    for n, tag in enumerate(groups):
        mask = np.ones(len(tri), dtype=bool) if continuous else values == tag
        ids, local = np.unique(tri[mask].ravel(), return_inverse=True)
        x, y, z = points[ids].T
        i, j, k = local.reshape(-1, 3).T
        if continuous:
            options = {
                "intensity": values,
                "intensitymode": "cell",
                "colorscale": "Viridis",
                "colorbar": {"title": field, "thickness": 12, "len": 0.72},
            }
            if field in ("MeanRatio", "MetricMeanRatio"):
                options.update(cmin=0, cmax=1)
            title = field
        else:
            title = f"{tag}  {names[field].get(int(tag), '出口')}"
            options = {"color": COLORS[(int(tag) - 1 if field == "AnatomyID" else n) % len(COLORS)]}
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
                hovertemplate="x %{x:.3f} · y %{y:.3f} · z %{z:.3f} mm<extra>%{fullData.name}</extra>",
                **options,
            )
        )
    if edges and len(tri):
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
