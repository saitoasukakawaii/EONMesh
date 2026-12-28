"""Verified, local processing of the current workbench mesh, isolated from the source."""

import hashlib
import io
import json
import stat
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import meshio
import numpy as np

from .layers import fractions
from .schema import SCALES, keys, load_json
from .viewer import EXAMPLES, figure

ACTIONS = {
    "cad-sweep": ("CAD · 自动分区与共形扫掠", "mixed/sweep.json"),
    "mixed-fe": ("混合有限元 · 积分与线性场检验", "elements.json"),
    "recombine": ("近壁层 · 四面体重组成棱柱和金字塔", "recombine.json"),
    "advance-tet": ("近壁层 · 各向异性四面体推进", "march.json"),
    "cut-volume": ("多面体 · 八叉树或背景网格裁切", "cut.json"),
    "dual-poly": ("多面体 · 分域重心对偶", "dual.json"),
    "cartesian-core": ("笛卡尔核心 · 六面体与金字塔过渡", "fill.json"),
    "fit-tet": ("背景网格 · 贴体四面体填充", "fill.json"),
    "improve-tet": ("四面体 · 锁定界面优化", "improvement.json"),
    "subdivide-tet": ("四面体 · 共形细分", "refinement.json"),
}
FIELDS = {
    "RegionID": "材料分区",
    "Convex": "凸性",
    "MeanRatio": "形状质量",
    "Volume_m3": "单元体积 (m³)",
    "JacobianBound_m3": "雅可比下界 (m³)",
    "QuadratureOrder": "积分阶数",
    "RelativeStiffnessChange": "刚度相对变化",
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
        actions.extend(k for k in ACTIONS if k not in ("cad-sweep", "mixed-fe", "recombine"))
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
    if cmd == "recombine":
        cfg = data["recipe"]
        layer = cfg["geometry"].get("boundary_layer", {})
        if isinstance(layer.get("thickness"), (int, float)) and "layers" in layer:
            return recovery(layer, SCALES[cfg["units"]])
        return load_json(EXAMPLES / "recombine.json")
    if cmd == "dual-poly":
        return {"split_nonconvex": False}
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
    if cmd == "advance-tet":
        cfg = load_json(EXAMPLES / "insert-layers.json")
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


def _stage(root, cmd, source, setting):
    target = root / cmd
    args = ["--settings", setting]
    if cmd == "dual-poly":
        cfg = load_json(setting)
        keys(cfg, ("split_nonconvex",), ("optimization", "max_cells"))
        if type(cfg["split_nonconvex"]) is not bool:
            raise ValueError("split_nonconvex 需要布尔值")
    _run(cmd, source, *args, "-o", target)
    _run(cmd + "-check", source, target)
    return load_json(target / ACTIONS[cmd][1])


def process(data, cmd, raw, chain=False):
    if cmd not in options(data) or (chain and cmd != "advance-tet"):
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
        reports = {cmd: _stage(root, cmd, src, setting)}
        if chain:
            for name, source, controls in (
                ("recombine", root / cmd / "mesh", recovery(cfg["boundary_layer"], 1.0)),
                ("mixed-fe", root / "recombine" / "volume.vtu", defaults(data, "mixed-fe")),
            ):
                path = root / (name + ".json")
                path.write_text(json.dumps(controls, indent=2, allow_nan=False), encoding="utf-8")
                reports[name] = _stage(root, name, source, path)
        dest = root / next(reversed(reports))
        result = dict(reports=reports, line=None)
        if (dest / "polyhedra.npz").is_file():
            with np.load(dest / "polyhedra.npz", allow_pickle=False) as z:
                result["polyhedra"] = dict(z)
        else:
            file = next(
                k
                for k in ("patch.vtu", "volume.vtu", "mixed/volume.vtu", "mesh/volume.vtu")
                if (dest / k).is_file()
            )
            result["mesh"] = meshio.read(dest / file)
        archive = io.BytesIO()
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
            for f in sorted(root.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(root))
        result["zip"] = archive.getvalue()
        return result


def _preview(st, result, key):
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
    cols = st.columns([1.6, 0.85, 1.8, 1])
    field = view[cols[0].selectbox("结果着色", list(view), key="processed-field-" + key)]
    axis = cols[1].selectbox("结果剖切轴", ["Z", "Y", "X"], key="processed-axis")
    cut = cols[2].slider("结果保留比例 (%)", 5, 100, 50, 5, key="processed-fraction")
    edges = cols[3].toggle("结果网格线", value=True)
    plot = figure(result, field, "XYZ".index(axis), cut / 100, edges)
    if plot.data:
        st.plotly_chart(
            plot,
            theme=None,
            width="stretch",
            key="derived-chart",
            config={"displaylogo": False, "scrollZoom": True},
        )
        st.caption("按单元中心筛选，坐标单位为 mm。网格线显示单元实际边界。")
    else:
        st.info("所选范围没有单元，请调高保留比例。")
    with st.expander("查看处理与检验报告"):
        for name, row in reports.items():
            st.write(ACTIONS[name][0])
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
    chain = cmd == "advance-tet" and st.checkbox("继续重组并检验混合有限元", value=True)
    if chain:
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
    request = (token, raw, chain)
    if st.button("处理并复核", type="primary", key="process-mesh"):
        st.session_state.pop("processed", None)
        try:
            with st.spinner("正在处理网格并复核几何和报告…"):
                result = process(data, cmd, raw, chain)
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
