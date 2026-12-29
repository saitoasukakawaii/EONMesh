"""Verified, local processing of the current workbench mesh, isolated from the source."""

import hashlib
import io
import json
import stat
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import meshio
import numpy as np

from .layers import fractions
from .order_plot import WALL_FIELDS
from .schema import EXTERIOR, SCALES, WALL, keys, load_json
from .viewer import EXAMPLES, figure

ACTIONS = {
    "cad-sweep": ("CAD · 自动分区与共形扫掠", "mixed/sweep.json"),
    "mixed-fe": ("混合有限元 · 积分与线性场检验", "elements.json"),
    "recombine": ("近壁层 · 四面体重组成棱柱和金字塔", "recombine.json"),
    "advance-tet": ("近壁层 · 各向异性四面体推进", "march.json"),
    "quad-surface": ("壁面 · 三角形配对与特征边保护", "surface.json"),
    "quad-layers": ("近壁层 · 四边形铺层与金字塔过渡", "mixed/layers.json"),
    "cut-volume": ("多面体 · 八叉树或背景网格裁切", "cut.json"),
    "dual-poly": ("多面体 · 分域重心对偶", "dual.json"),
    "cartesian-core": ("笛卡尔核心 · 六面体与金字塔过渡", "fill.json"),
    "fit-tet": ("背景网格 · 贴体四面体填充", "fill.json"),
    "improve-tet": ("四面体 · 锁定界面优化", "improvement.json"),
    "subdivide-tet": ("四面体 · 共形细分", "refinement.json"),
    "gap-audit": ("四面体 · 跨缝测量与定向细化", "gaps.json"),
    "adaptive-tet10": ("曲边管壁 · 自适应升阶与误差检查", "order.json"),
}
ORDER_FIELDS = {
    "管壁 · 径向误差上界 (µm)": "ErrorUpperBound_um",
    "管壁 · 已测最大误差 (µm)": "WitnessError_um",
    "管壁 · 原采样低估量 (µm)": "SamplingMiss_um",
    "管壁 · 几何阶次": "TraceOrder",
    "体网格 · 几何阶次": "GeometryOrder",
    "体网格 · 缩放行列式下界": "ScaledDetLowerBound",
    "体网格 · 材料分区": "RegionID",
}
FE_TRIALS = {"tet10-fe-matching": "按几何阶次插值", "tet10-fe-linear": "全域一阶插值"}
FE_FIELDS = {
    "体网格 · 试验解均方根误差": "PoissonValueRMS",
    "体网格 · 缩放梯度均方根误差": "ScaledGradientRMS",
    "体网格 · 积分阶数": "QuadratureOrder",
    "体网格 · 刚度积分相对变化": "RelativeStiffnessChange",
}
FIELDS = {
    "GapError": "跨缝 · 标记区间占比",
    "Channel": "跨缝 · 流体腔编号",
    "SurfaceNodes": "壁面单元类型",
    "CornerQuality": "四边形角点质量",
    "WarpDeg": "四边形翘曲角 (°)",
    "ElementNodes": "体单元类型",
    "Layer": "距壁面层号",
    "Component": "流体连通区与固体",
    "RegionID": "材料分区",
    "Convex": "凸性",
    "MeanRatio": "形状质量",
    "Volume_m3": "单元体积 (m³)",
    "JacobianBound_m3": "雅可比下界 (m³)",
    "QuadratureOrder": "积分阶数",
    "RelativeStiffnessChange": "刚度相对变化",
}
SPACING = {
    "MinFirstHeightFraction": "壁面 · 最小首层高度比",
    "MaxFirstHeightFraction": "壁面 · 最大首层高度比",
    "MaxColumnAngle_deg": "壁面 · 最大法向夹角 (°)",
    "MaxRelativeGrowthError": "壁面 · 最大增长率相对误差",
    "MinNormalThickness_mm": "壁面 · 最小法向总厚度 (mm)",
    "SpacingPass": "壁面 · 间距验收",
    "MinLayerCount": "壁面 · 最少推进层数",
    "MaxLayerCount": "壁面 · 最多推进层数",
}


def options(data):
    """Only list tools whose input contract matches this bundle."""
    with ZipFile(io.BytesIO(data["zip"])) as z:
        files = set(z.namelist())
    actions = ["cad-sweep", "mixed-fe"] if data.get("cad_file") else ["mixed-fe"]
    mesh = data["mesh"]
    if "AnatomyID" in mesh.cell_data or any(b.type != "tetra" for b in mesh.cells):
        return actions
    if not (files & {"hybrid.json", "prisms.json"}):
        actions.extend(
            k for k in ACTIONS if k not in ("cad-sweep", "mixed-fe", "recombine", "adaptive-tet10")
        )
        geom = data["recipe"]["geometry"]
        if geom.get("type") == "tube" and "algorithm" not in geom:
            actions.append("adaptive-tet10")
    if "prisms.json" in files:
        actions.append("recombine")
    return actions


def recovery(layer, scale):
    if not isinstance(layer["thickness"], (int, float)):
        raise ValueError("自动重组需要统一的层厚，请改用单独推进或输入标量厚度")
    count = layer["layers"]
    growth = layer.get("growth", 1.0)
    first = layer["thickness"] * scale * fractions(count, growth)[1]
    row = load_json(EXAMPLES / "recombine.json")
    row.update(layers=count, growth=growth, first_m=float(first))
    return row


def defaults(data, cmd):
    """The processing CLI uses SI even when the build geometry used millimetres."""
    if cmd == "cad-sweep":
        recipe = data["recipe"]
        geo = recipe["geometry"]
        return dict(
            units=recipe["units"],
            volumes=geo["volumes"],
            surfaces=geo["surfaces"],
            size=geo["size"],
            axial_size=geo["size"],
            style="auto",
            tet_companion=True,
        )
    if cmd == "mixed-fe":
        return load_json(EXAMPLES / "mixed-fe.json")
    if cmd == "adaptive-tet10":
        source = data["recipe"]
        if (
            source["units"] == "mm"
            and source["geometry"] == load_json(EXAMPLES / "wcn-fsi.json")["geometry"]
        ):
            return load_json(EXAMPLES / "adaptive-wall-bound.json")
        return load_json(EXAMPLES / "adaptive-order.json")
    if cmd == "quad-surface":
        return load_json(EXAMPLES / "quad-surface.json")
    if cmd == "recombine":
        cfg = data["recipe"]
        layer = cfg["geometry"].get("boundary_layer", {})
        if isinstance(layer.get("thickness"), (int, float)) and "layers" in layer:
            return recovery(layer, SCALES[cfg["units"]])
        return load_json(EXAMPLES / "recombine.json")
    if cmd == "dual-poly":
        return {"split_nonconvex": False}
    if cmd == "gap-audit":
        if data["recipe"]["geometry"].get("path") == "narrow-channel.obj":
            return load_json(EXAMPLES / "narrow-refine.json")
        mesh = data["mesh"]
        cells = mesh.cells[0].data
        fluid = cells[mesh.cell_data["RegionID"][0] == 10]
        xyz = mesh.points[np.unique(fluid)]
        center = (xyz.max(axis=0) + xyz.min(axis=0)) / 2
        size = np.ptp(xyz, axis=0)
        direction = np.eye(3)[np.argmin(size)] * size.min()
        return dict(
            method="gap",
            measurement=dict(
                min_spans=3,
                max_span_fraction=0.5,
                segments_m=[[(center - direction).tolist(), (center + direction).tolist()]],
            ),
        )
    if cmd == "subdivide-tet":
        return {"method": "all_edges", "levels": 1, "regions": [10, 20]}
    if cmd == "improve-tet":
        return {
            "target": 0.45,
            "passes": 2,
            "max_edits": 12,
            "operations": ["flip", "smooth", "ring", "cavity"],
        }
    xyz = data["mesh"].points
    lo, span = xyz.min(axis=0), np.ptp(xyz, axis=0)
    if cmd in ("advance-tet", "quad-layers"):
        cfg = load_json(
            EXAMPLES / ("quad-layers.json" if cmd == "quad-layers" else "insert-layers.json")
        )
        cfg["boundary_layer"]["thickness"] = float(span.min() / 60)
        return cfg
    if cmd == "cut-volume":
        size = float(1.2 * span.max())
        return dict(
            method="octree",
            simplify_traces=True,
            octree=dict(
                origin_m=(lo + (span - size) / 2).tolist(),
                size_m=size,
                min_depth=1,
                max_depth=3,
                boundary_depth=3,
            ),
        )
    step = float(span.min() / 7)
    return dict(
        method="cartesian",
        simplify_traces=True,
        spacing_m=step,
        origin_m=(lo - 0.2 * step).tolist(),
        fit=dict(improve_below=0.10),
    )


def _unpack(blob, dest):
    """Restore only the regular files written by viewer.run, never follow paths."""
    dest.mkdir()
    with ZipFile(io.BytesIO(blob)) as z:
        for info in z.infolist():
            name = info.filename
            if (
                not name
                or any(p in ("", ".", "..") for p in name.split("/"))
                or "\\" in name
                or ":" in name
                or stat.S_ISLNK(info.external_attr >> 16)
            ):
                raise ValueError("源网格包包含非法路径")
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(z.read(info))


def _run(*args):
    try:
        job = subprocess.run(
            [sys.executable, "-m", "eonmesh", *args],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=960,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("处理超时，请降低分辨率或先使用短管示例") from exc
    if job.returncode:
        raise ValueError((job.stderr or job.stdout or f"进程退出 {job.returncode}")[-1400:])


def _stage(root, cmd, source, setting, *, folder=None):
    target = root / (folder or cmd)
    args = [setting] if cmd == "gap-audit" else ["--settings", setting]
    if cmd == "dual-poly":
        cfg = load_json(setting)
        keys(cfg, ("split_nonconvex",), ("optimization", "max_cells"))
        if type(cfg["split_nonconvex"]) is not bool:
            raise ValueError("split_nonconvex 需要布尔值")
    _run(cmd, source, *args, "-o", target)
    _run(cmd + "-check", source, target)
    return load_json(target / ACTIONS[cmd][1])


def process(data, cmd, raw, chain=False, *, wall_refinement=None):
    if cmd not in options(data) or (
        chain and cmd not in ("advance-tet", "quad-layers", "gap-audit", "adaptive-tet10")
    ):
        raise ValueError("操作与当前网格不兼容")
    with TemporaryDirectory(prefix="eonmesh-tools-") as tmp:
        src, root = Path(tmp) / "source", Path(tmp) / "result"
        root.mkdir()
        setting = root / (cmd + ".json")
        setting.write_text(raw, encoding="utf-8")
        cfg = load_json(setting)
        if cmd == "cad-sweep":
            suffix = Path(data["recipe"]["geometry"]["path"]).suffix.lower()
            if suffix not in (".stp", ".step", ".brep"):
                raise ValueError("请选择 STEP 或 BREP 实体")
            src = src.with_suffix(suffix)
            src.write_bytes(data["cad_file"])
        else:
            _unpack(data["zip"], src)
        if cmd == "mixed-fe":
            src = src / ("layered.vtu" if (src / "layered.vtu").is_file() else "volume.vtu")
        reports = {}
        if wall_refinement is not None:
            if (
                cmd != "quad-layers"
                or not isinstance(cfg, dict)
                or "refill" not in cfg
                or not isinstance(wall_refinement, dict)
                or wall_refinement.get("method") != "wall_crease"
            ):
                raise ValueError("同步细化需要分区推进和 wall_crease 参数")
            pre = root / "subdivide-tet.json"
            pre.write_text(json.dumps(wall_refinement, indent=2, allow_nan=False), encoding="utf-8")
            reports["subdivide-tet"] = _stage(root, "subdivide-tet", src, pre)
            src = root / "subdivide-tet" / "mesh"
        reports[cmd] = _stage(root, cmd, src, setting)
        if chain and cmd == "adaptive-tet10":
            for trial in FE_TRIALS:
                path = root / (trial + ".json")
                path.write_text(json.dumps({"field_order": trial.split("-")[-1]}), encoding="utf8")
                _run("tet10-fe", src, root / cmd, "--settings", path, "-o", root / trial)
                _run("tet10-fe-check", src, root / cmd, root / trial)
                reports[trial] = load_json(root / trial / "elements.json")
        elif chain and cmd == "gap-audit":
            if not isinstance(cfg, dict) or cfg.get("method") != "gap":
                raise ValueError("按测线细化需要 method=gap 的完整设置")
            reports["subdivide-tet"] = _stage(root, "subdivide-tet", src, setting)
            reports["gap-after"] = _stage(
                root, cmd, root / "subdivide-tet" / "mesh", setting, folder="gap-after"
            )
        elif chain:
            steps = []
            mixed = root / cmd / "mixed" / "volume.vtu"
            if cmd == "advance-tet":
                steps.append(
                    ("recombine", root / cmd / "mesh", recovery(cfg["boundary_layer"], 1.0))
                )
                mixed = root / "recombine" / "volume.vtu"
            integration = (
                load_json(EXAMPLES / "mixed-fe-ridge.json")
                if cmd == "quad-layers" and "refill" in cfg
                else defaults(data, "mixed-fe")
            )
            steps.append(("mixed-fe", mixed, integration))
            for name, source, controls in steps:
                path = root / (name + ".json")
                path.write_text(json.dumps(controls, indent=2, allow_nan=False), encoding="utf-8")
                reports[name] = _stage(root, name, source, path)
        dest = root / (cmd if cmd == "adaptive-tet10" else next(reversed(reports)))
        result = dict(reports=reports, line=None)
        if (dest / "polyhedra.npz").is_file():
            with np.load(dest / "polyhedra.npz", allow_pickle=False) as z:
                result["polyhedra"] = dict(z)
        else:
            file = next(
                k
                for k in (
                    "patch.vtu",
                    "volume.vtu",
                    "mixed/volume.vtu",
                    "mesh/volume.vtu",
                    "wall.vtu",
                    "cells.vtu",
                )
                if (dest / k).is_file()
            )
            view = meshio.read(dest / file)
            if cmd == "adaptive-tet10":
                from .order_report import write_verified

                result["order_boundary"] = meshio.read(dest / "boundaries.vtu")
                write_verified(src, result["order_boundary"], reports[cmd], root / "wall-report")
                if chain:
                    result["fe_mesh"] = {
                        name: meshio.read(root / name / "patch.vtu") for name in FE_TRIALS
                    }
            if cmd == "gap-audit":
                result["gap_lines"] = meshio.read(dest / "spans.vtu")
                if chain:
                    result["gap_before"] = meshio.read(root / "gap-audit" / "cells.vtu")
                    result["gap_before_lines"] = meshio.read(root / "gap-audit" / "spans.vtu")
            if cmd == "quad-layers":
                result["footprints"] = meshio.read(root / cmd / "mixed" / "footprints.vtu")
                if "adaptive_front" in reports[cmd]:
                    result["tet_quality"] = meshio.read(root / cmd / "mixed" / "tet_quality.vtu")
                if chain:
                    volume = meshio.read(root / cmd / "mixed" / "volume.vtu")
                    if not np.array_equal(view.points, volume.points) or any(
                        a.type != b.type or not np.array_equal(a.data, b.data)
                        for a, b in zip(view.cells, volume.cells, strict=True)
                    ):
                        raise ValueError("检验结果与分层网格的节点或单元顺序不一致")
                    for field in ("Layer", "Component"):
                        view.cell_data[field] = volume.cell_data[field]
                view.cell_data["ElementNodes"] = [
                    np.full(len(b.data), b.data.shape[1]) for b in view.cells
                ]
            result["mesh"] = view
        archive = io.BytesIO()
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
            for f in sorted(root.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(root))
        result["zip"] = archive.getvalue()
        return result


def _show_gaps(plot, lines):
    """Overlay the measured intervals without joining disjoint chords."""
    import plotly.graph_objects as go

    plot.update_traces(opacity=0.38, selector={"type": "mesh3d"})
    line = lines.cells[0].data
    for marked, color, name in ((0, "#087a66", "未标记"), (1, "#ea5c16", "超限标记")):
        ids = np.flatnonzero(lines.cell_data["Marked"][0] == marked)
        if not len(ids):
            continue
        xyz = np.full((len(ids), 3, 3), np.nan)
        xyz[:, :2] = lines.points[line[ids]] * 1000
        x, y, z = xyz.reshape(-1, 3).T
        labels = [
            f"测线 {lines.cell_data['Probe'][0][i]} · 腔 {lines.cell_data['Channel'][0][i]} · "
            f"区间 {i} · {lines.cell_data['SpanFraction'][0][i]:.2%}"
            for i in ids
        ]
        plot.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="lines",
                name=name,
                line=dict(width=7, color=color),
                text=np.repeat(labels, 3),
                hovertemplate="%{text}<extra></extra>",
                connectgaps=False,
            )
        )


def _preview(st, result, key):
    mode = None
    if "gap_before" in result:
        mode = st.radio("测线结果", ["细化后", "细化前"], horizontal=True, key="gap-view-" + key)
        if mode == "细化前":
            result = dict(result, mesh=result["gap_before"], gap_lines=result["gap_before_lines"])
    panels = []
    if "mesh" in result:
        mesh = result["mesh"]
        panels = [
            ("结果节点", f"{len(mesh.points):,}"),
            ("结果单元", f"{sum(len(c.data) for c in mesh.cells):,}"),
        ]
        available = mesh.cell_data.keys()
    else:
        poly = result["polyhedra"]
        panels = [
            ("多面体", f"{len(poly['regions']):,}"),
            ("凹单元", f"{np.sum(~poly['convex'].astype(bool)):,}"),
        ]
        available = ("RegionID", "Volume_m3", "Convex")
    reports = result["reports"]
    if "adaptive-tet10" in reports:
        row = reports["adaptive-tet10"]
        b = row["surface_bound"]
        panels = [
            ("Tet4", f"{row['tet4']:,}"),
            ("Tet10", f"{row['tet10']:,}"),
            ("最大测点误差 (µm)", f"{b['max_witness_m'] * 1e6:.6g}"),
            ("管壁上界 (µm)", f"{b['max_upper_bound_m'] * 1e6:.6g}"),
        ]
        st.caption(
            f"最大测点在源面 {b['witness_face']}，最高上界在源面 {b['upper_bound_face']}。"
            f"共补升阶 {len(b['promotion_history'])} 轮，保留 {row['transition_constraints']:,} 条线性约束。"
        )
        if b["precision_unresolved"]:
            st.warning(f"{b['precision_unresolved']} 个面达到细分深度上限，请按误差上界判读。")
        st.caption("下载包中的 wall-report/index.html 可按面号查看管壁展开图、局部误差及测点坐标。")
    if "gap-audit" in reports:
        after = mode == "细化后"
        g = reports["gap-after" if after else "gap-audit"]
        panels.extend(
            [
                ("未达标壁间段", g["failed_chords"]),
                ("最长区间占比", f"{g['max_span_fraction']:.2%}"),
            ]
        )
        if g["failed_chords"]:
            st.warning(f"有 {g['marked_cells']} 个四面体涉及超限区间。橙色线段表示选中的区间。")
        else:
            st.caption("指定测线均达标。绿色线段只覆盖已测位置。")
        st.caption("下载结果包中的 index.html 可查看各测线长度与单元编号。")
    if "wall" in reports.get("subdivide-tet", {}):
        wall = reports["subdivide-tet"]["wall"]
        st.caption(
            f"壁面由 {wall['source_triangles']:,} 增至 {wall['target_triangles']:,} 面 · "
            f"新增 {wall['added_nodes']:,} 个节点 · 选区最长边 {wall['selected_max_m'] * 1000:.5g} mm"
        )
    if "cad-sweep" in reports:
        rep = reports["cad-sweep"]
        panels.extend(
            [
                ("六面体", f"{rep['hex8']:,}"),
                ("三棱柱", f"{rep['wedge6']:,}"),
                ("最大体积偏差", f"{rep['max_volume_error']:.3%}"),
            ]
        )
    if "lloyd" in reports.get("cut-volume", {}):
        info = reports["cut-volume"]["lloyd"]
        panels.extend(
            [
                ("种子", f"{info['site_count']:,}"),
                ("加权均方距离降幅", f"{info['relative_energy_reduction']:.2%}"),
            ]
        )
        if not info["converged"]:
            st.warning("种子调整达到迭代上限，最大重心偏差仍高于容差。")
    if "optimization" in reports.get("dual-poly", {}):
        step = reports["dual-poly"]["optimization"]
        cosine = step["after"]["orthogonality_cosine"]
        panels.extend(
            [("合并短边", f"{step['collapsed_edges']:,}"), ("最低正交余弦", f"{cosine['min']:.4f}")]
        )
        if cosine["nonpositive"]:
            st.warning(
                f"仍有 {cosine['nonpositive']} 个内部面正交余弦非正，可选择切分凹单元后重算。"
            )
    if "recombine" in reports:
        rep = reports["recombine"]
        panels.append(("完整棱柱层覆盖率", f"{rep['full_face_coverage']:.2%}"))
    if "quad-surface" in reports or "quad-layers" in reports:
        split = reports.get("quad-layers", {}).get("subdivision")
        if split:
            panels.extend(
                [
                    ("每层四边形", f"{split['quads_per_front']:,}"),
                    ("最低过渡单元平均比", f"{split['min_transition_ratio']:.4f}"),
                ]
            )
        else:
            paired = reports.get("quad-surface") or reports["quad-layers"]["pairing"]
            panels.extend(
                [
                    ("四边形配对", f"{paired['quad4']:,}"),
                    ("配对壁面占比", f"{paired['paired_area_fraction']:.2%}"),
                ]
            )
        if "quad-layers" in reports:
            layer = reports["quad-layers"]
            counts = layer["cells"]
            st.caption(
                f"六面体 {counts.get('hexahedron', 0):,} · 三棱柱 {counts.get('wedge', 0):,} · "
                f"金字塔 {counts.get('pyramid', 0):,} · 四面体 {counts['tetra']:,}"
            )
            if "adaptive_front" in layer:
                front = layer["adaptive_front"]
                tip = front.get("selected_tip_angle_deg")
                st.caption(
                    f"完整层数覆盖率 {front['full_layer_coverage']:.2%} · "
                    f"混合网格四面体最低平均比 {layer['min_mixed_tet_ratio']:.5g} · "
                    f"参考四面体最低平均比 {layer['min_companion_ratio']:.5g}"
                    + (f" · 选定端点角 {tip:g}°" if tip is not None else "")
                )
                if split:
                    st.caption(
                        f"过渡带 {split['collar_stacks']:,} 列 · "
                        f"原样保留 {split['residual_stacks']:,} 列"
                    )
    if "mixed-fe" in reports:
        rep = reports["mixed-fe"]
        panels.extend(
            [
                ("通量相对误差", f"{rep['flux_error']:.2e}"),
                ("积分未收敛", f"{rep['unresolved_quadrature']:,}"),
            ]
        )
        if rep["unresolved_quadrature"]:
            st.warning("部分单元的积分尚未收敛，详见检验报告。")
    if "improve-tet" in reports and not reports["improve-tet"]["target_reached"]:
        st.warning("已完成本轮网格优化，仍有单元低于目标值。")
    for col, (title, value) in zip(st.columns(len(panels)), panels, strict=True):
        col.metric(title, value)
    view = {v: k for k, v in FIELDS.items() if k in available}
    if "order_boundary" in result:
        view = ORDER_FIELDS.copy()
    if "fe_mesh" in result:
        summary = []
        for name, label in FE_TRIALS.items():
            study = reports[name]
            solved = study["solve"]
            summary.append(
                {
                    "试验场": label,
                    "独立自由度": study["independent_dofs"],
                    "数值均方根误差": f"{solved['poisson_value_rms']:.6g}",
                    "缩放梯度均方根误差": f"{solved['poisson_scaled_gradient_rms']:.6g}",
                    "仿射场相对误差": f"{solved['relative_affine_error']:.3g}",
                    "通量相对误差": f"{study['relative_geometry_flux_error']:.3g}",
                }
            )
        st.table(summary)
        st.caption(
            "同一曲边几何上的泊松试验解。全域一阶场在曲边单元中通常无法精确表示物理仿射函数。"
        )
        view.update(FE_FIELDS)
    if "tet_quality" in result:
        view["混合网格 · 四面体平均比"] = "TetQuality"
    if "footprints" in result:
        spacing = reports["quad-layers"]["spacing"]
        limited = set(spacing["limits"]) - {"min_coverage"}
        view.update(
            {
                v: k
                for k, v in SPACING.items()
                if k in result["footprints"].cell_data and (k != "SpacingPass" or limited)
            }
        )
        st.caption(
            f"首层法向高度 {spacing['min_first_normal_m'] * 1e3:.4g} 至 "
            f"{spacing['max_first_normal_m'] * 1e3:.4g} mm · "
            f"最大法向夹角 {spacing['max_angle_deg']:.2f}°"
        )
        if limited:
            failed = spacing["wall_faces"] - spacing["passing_faces"]
            msg = f"间距超限 {failed} 面，达标面积占 {spacing['area_coverage']:.2%}。"
            if failed:
                st.warning(msg + "可切换到「壁面 · 间距验收」查看位置。")
            else:
                st.caption(msg)
    cols = st.columns([1.6, 0.85, 1.8, 1])
    field = view[cols[0].selectbox("结果着色", list(view), key="processed-field-" + key)]
    axis = cols[1].selectbox("结果剖切轴", ["Z", "Y", "X"], key="processed-axis")
    cut = cols[2].slider("结果保留比例 (%)", 5, 100, 50, 5, key="processed-fraction")
    edges = cols[3].toggle("结果网格线", value=True)
    shown = dict(result, mesh=result["footprints"]) if field in SPACING else result
    if "fe_mesh" in result and field in FE_FIELDS.values():
        labels = {v: k for k, v in FE_TRIALS.items()}
        label = st.radio("试验场插值", list(labels), horizontal=True, key="fe-view-" + key)
        shown = dict(result, mesh=result["fe_mesh"][labels[label]])
    if "order_boundary" in result and field in WALL_FIELDS:
        tags = np.concatenate(result["order_boundary"].cell_data["BoundaryID"])
        if EXTERIOR in tags:
            choices = {"内外壁": None, "流固界面": WALL, "固体外壁": EXTERIOR}
            layer = st.radio("壁面范围", list(choices), horizontal=True, key="order-wall-" + key)
            shown = dict(result, wall_tag=choices[layer])
    if field == "TetQuality":
        source = result["tet_quality"]
        cutoff = st.number_input(
            "仅显示平均比不高于此值的四面体",
            min_value=0.0,
            max_value=1.0,
            value=1.0,
            format="%.5f",
            step=0.005,
            key="tet-cutoff-" + key,
        )
        keep = source.cell_data["MeanRatio"][0] <= cutoff
        worst = reports["quad-layers"]["worst_mixed_tet"]
        position = "、".join(f"{x * 1000:.5g}" for x in worst["centroid_m"])
        st.caption(
            f"筛选出 {keep.sum():,} 个四面体。全网格最低平均比位于单元 {worst['cell']}，"
            f"层号 {worst['layer']}，重心坐标为 ({position}) mm。"
        )
        if not keep.any():
            return
        data = meshio.Mesh(
            source.points,
            [("tetra", source.cells[0].data[keep])],
            cell_data={"MeanRatio": [source.cell_data["MeanRatio"][0][keep]]},
        )
        shown, field = dict(result, mesh=data), "MeanRatio"
    plot = figure(shown, field, "XYZ".index(axis), cut / 100, edges)
    if "gap_lines" in result:
        _show_gaps(plot, result["gap_lines"])
    if plot.data:
        st.plotly_chart(
            plot,
            theme=None,
            width="stretch",
            key="derived-chart",
            config={"displaylogo": False, "scrollZoom": True},
        )
        if "order_boundary" in result:
            st.caption(
                "按面或单元的映射中心筛选。曲面按形函数绘制，网格线只描原始边。坐标单位为 mm。"
            )
            if field in WALL_FIELDS:
                st.caption(
                    "橙点标出当前选区的最大误差测点。色块按整面统计，端口不参与径向误差检查。"
                )
        else:
            st.caption("按单元中心筛选，坐标单位为 mm。网格线显示单元实际边界。")
    else:
        st.info("所选范围没有单元，请调高保留比例。")
    with st.expander("查看处理与检验报告"):
        for name, row in reports.items():
            if name in FE_TRIALS:
                st.write("曲边有限元 · " + FE_TRIALS[name])
            else:
                st.write("跨缝细化后复查" if name == "gap-after" else ACTIONS[name][0])
            st.json(row, expanded=1)


def draw(data, identity, sample):
    import streamlit as st

    actions = {ACTIONS[k][0]: k for k in options(data)}
    label = st.selectbox("处理方式", list(actions), key="mesh-tool-" + sample)
    cmd = actions[label]
    if cmd == "cad-sweep":
        st.caption(
            "从当前 CAD 实体提取公共截面。长度沿用原始 CAD 单位，可设置 axis 指定直线扫掠方向。"
        )
    else:
        st.caption("使用已生成的网格，长度参数以米计。每个阶段都会重新计算并核对输出文件。")
    if cmd == "mixed-fe":
        st.caption("优先读取分层混合网格，检验质量矩阵、扩散矩阵和线性场。此步骤不启动 FSI 求解。")
    if cmd == "adaptive-tet10":
        st.caption(
            "按管壁径向误差选择 Tet4 与 Tet10，检查曲面接触和全单元雅可比。求解变量阶次保持不变。"
        )
    if cmd in ("fit-tet", "cartesian-core", "cut-volume", "dual-poly"):
        st.caption("建议先用「短管 · 网格处理示例」预览。大网格会产生较多裁切片段或对偶单元。")
    if cmd == "cut-volume" and st.checkbox("自动布置 Voronoi 种子", value=False):
        count = min(12, sum(len(b.data) for b in data["mesh"].cells))
        cmd_options = dict(
            method="voronoi",
            site_count=count,
            simplify_traces=True,
            lloyd=dict(iterations=5, relative_tolerance=0.0005),
        )
        identity += b"-lloyd"
    elif cmd == "dual-poly":
        opt = st.checkbox("合并内部短边并优化正交性", value=False)
        if opt:
            cmd_options = {
                "split_nonconvex": False,
                "optimization": {
                    "passes": 2,
                    "collapse_below": 0.55,
                    "max_moves": 200,
                    "cosine_target": 0.1,
                },
            }
            identity += b"-opt"
        else:
            cmd_options = defaults(data, cmd)
    else:
        cmd_options = defaults(data, cmd)
    if cmd == "recombine":
        st.caption(
            "依据四面体连接、首层高度和法向夹角搜索完整棱柱。阶梯减层和尖角过渡可降低完整覆盖率。"
        )
    if cmd == "quad-surface":
        st.caption("仅导出配对壁面和原三角形对应关系。保护边按原网格零基全局节点号填写。")
    if cmd == "subdivide-tet" and st.checkbox("按壁面折角同步细化", key="crease-only"):
        cmd_options = load_json(EXAMPLES / "crease-refine.json")
        st.caption(
            "沿所选折角二分整圈四面体，原节点不动。端口边保持完整。按流体侧选凹棱、凸棱或两者。"
        )
        identity += b"-crease-only"
    wall_refinement = None
    chain = False
    if cmd == "adaptive-tet10":
        if find_spec("scipy") is None:
            st.caption("安装 SciPy 后可比较两种插值的有限元检验结果。")
        else:
            chain = st.checkbox("比较同阶与全域一阶试验场", key="order-fe")
            if chain:
                st.caption(
                    "在同一网格上装配两套质量与刚度矩阵，求解仿射场和二次泊松试验。该步骤不启动 FSI 求解。"
                )
    if cmd == "gap-audit":
        st.caption("测线端点以米计。请核对示例或包围盒生成的默认测线，使其穿过两侧管壁且避开端口。")
        chain = st.checkbox("锁定边界，细化未达标区间并复测", key="gap-chain")
    if cmd == "quad-layers":
        st.caption("从当前四面体网格生成。流固界面保留三角形和首层三棱柱，至少需要四层。")
        subdivide = st.checkbox("将可用三角面细分为三个四边形", value=False, key="subdivide-front")
        if subdivide:
            st.caption("分叉和折角处可沿原边细分，单元数会增加。保留流固界面时仅细分内部层面。")
            thickness = cmd_options["boundary_layer"]["thickness"]
            cmd_options = load_json(EXAMPLES / "quad-branch.json")
            cmd_options["boundary_layer"]["thickness"] = thickness
            identity += b"-subdivide-front"
        if st.checkbox("沿凹棱分区推进并重新填充流体核心", key="refill-front"):
            st.caption(
                "保留原壁面和固体网格。用 TetGen 逐腔重建流体核心，原流体内部节点和解场不随之迁移。"
                "层厚以米计，核心单元体积上限以立方米计。"
            )
            thickness = cmd_options["boundary_layer"]["thickness"]
            name = "quad-ridge-subdivide.json" if subdivide else "quad-ridge.json"
            cmd_options = load_json(EXAMPLES / name)
            if sample != "branch-fsi":
                cmd_options["boundary_layer"]["thickness"] = thickness
                cmd_options["refill"].pop("max_volume_m3")
            identity += b"-refill-front"
            if st.checkbox("铺层前同步细化流固界面", key="crease-refine"):
                st.caption("流固两侧共用新节点，细化后以新三角面为锁定界面。保留原网格用于对照。")
                wall_refinement = load_json(EXAMPLES / "crease-refine.json")
                cols = st.columns(3)
                side = cols[0].selectbox(
                    "细化位置", ["凹棱", "凸棱", "全部折角"], key="crease-side"
                )
                limit = cols[1].number_input(
                    "选区边长上限 (mm)",
                    min_value=0.000001,
                    value=0.23,
                    step=0.01,
                    format="%.6g",
                    key="crease-edge",
                )
                angle = cols[2].number_input(
                    "最小折角 (°)",
                    min_value=0.1,
                    max_value=179.9,
                    value=70.0,
                    key="crease-angle",
                )
                wall_refinement.update(
                    max_edge_m=limit * 0.001,
                    angle_deg=angle,
                    side={"凹棱": "concave", "凸棱": "convex", "全部折角": "both"}[side],
                )
                cmd_options["refill"]["min_layer_quality"] = 0.02
                cmd_options["refill"]["min_mixed_tet_ratio"] = 0.02
                identity += b"-crease-refine"
        chain = st.checkbox("继续检验混合有限元", value=True)
    if cmd == "advance-tet" and st.checkbox("继续重组并检验混合有限元", value=True):
        chain = True
        st.caption("重组首层高度按当前厚度、层数和增长率计算。结果包包含推进、重组、检验三个阶段。")
    token = hashlib.sha256(
        identity + hashlib.sha256(data["zip"]).digest() + cmd.encode()
    ).hexdigest()
    raw = st.text_area(
        "处理参数 · JSON",
        value=json.dumps(cmd_options, ensure_ascii=False, indent=2),
        height=185,
        key="mesh-settings-" + token,
    )
    request = (token, raw, chain, wall_refinement)
    if st.button("处理并复核", type="primary", key="process-mesh"):
        st.session_state.pop("processed", None)
        try:
            with st.spinner("正在处理网格并复核几何和报告…"):
                result = process(data, cmd, raw, chain, wall_refinement=wall_refinement)
            st.session_state["processed"] = request, result
        except (ValueError, TypeError, KeyError, OverflowError, OSError) as exc:
            st.error(str(exc))
            return
    cached = st.session_state.get("processed")
    if cached is None or cached[0] != request:
        return
    st.success("处理完成，所有阶段已通过文件回读与重算核验。")
    _preview(st, cached[1], token)
    st.download_button(
        "下载处理结果与报告",
        cached[1]["zip"],
        file_name=sample + "-" + cmd + ".zip",
        mime="application/zip",
        key="processed-archive",
    )
