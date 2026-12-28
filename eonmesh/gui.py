"""Streamlit entry point for the local EONMesh workbench."""

import hashlib
import json
from importlib.util import find_spec

import streamlit as st

from eonmesh import __version__
from eonmesh.viewer import EXAMPLES, PRESETS, figure, run

st.set_page_config(
    page_title="EONMesh · 网格工作台", layout="wide", initial_sidebar_state="expanded"
)
st.markdown(
    """<style>
.block-container{padding-top:2rem;max-width:1440px}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{background:#102b3e}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] h2,[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:#c4dfef}
[data-testid="stSidebar"] textarea{font:13px/1.5 monospace;color:#12304a;-webkit-text-fill-color:#12304a}
[data-testid="stSidebar"] button[kind="secondary"]{color:#153d59}
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button{color:#d7edf8}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button{color:#153d59}
[data-testid="stHeader"]{background:transparent}
[data-testid="stMetricValue"]{font-size:1.65rem;font-weight:600}
[data-testid="stMetric"]{padding:10px 14px;border-radius:8px;background:#eef5f9;color:#143044}
</style>""",
    unsafe_allow_html=True,
)
with st.sidebar:
    st.markdown(f"## EONMesh　·　{__version__}")
    st.caption("CFD  /  FSI　网格工作台")
    reverse_mode = st.toggle("STL 逆向建模", key="reverse-mode")
if reverse_mode:
    from eonmesh.reverse_gui import workbench

    try:
        workbench()
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        st.error(str(exc))
    st.stop()
with st.sidebar:
    image_mode = st.toggle("影像标签建网", key="image-mode")
if image_mode:
    from eonmesh.image_gui import draw

    draw()
    st.stop()
with st.sidebar:
    default = "direct-fsi" if find_spec("gmsh") and find_spec("scipy") else "tube-fsi"
    if all(find_spec(name) for name in ("gmsh", "tetgen", "scipy", "igl")):
        default = "gmsh-tetgen-fsi"
    title = st.selectbox("几何模板", list(PRESETS), index=list(PRESETS.values()).index(default))
    sample = PRESETS[title]
    path = EXAMPLES / (sample + ".json")
    if st.button("恢复模板", width="stretch"):
        st.session_state.pop("recipe-" + sample, None)
        st.session_state.pop("optimizer-" + sample, None)
    raw = st.text_area(
        "网格参数 · JSON",
        value=path.read_text(encoding="utf-8"),
        height=330,
        key="recipe-" + sample,
    )
    if sample in ("gmsh-tetgen-fsi", "direct-fsi", "direct-cad-fsi", "cad-fsi", "cad-near-wall-fsi",
                  "layered-cad-fsi", "local-cad-fsi", "planned-cad-fsi"):
        algorithms = {"使用配方设置": None, "Delaunay": "delaunay",
                      "并行 Delaunay · Gmsh 5": "pdel3d"}
        if sample in ("gmsh-tetgen-fsi", "layered-cad-fsi", "local-cad-fsi", "planned-cad-fsi"):
            algorithms["Gmsh 5 + TetGen"] = "tetgen"
        if sample in ("direct-fsi", "direct-cad-fsi", "cad-fsi"):
            algorithms["Frontal"] = "frontal"
        choice = st.selectbox("三维划分算法", list(algorithms),
                              key="algorithm-" + sample)
        if choice != "使用配方设置":
            try:
                override = json.loads(raw)
                override["geometry"]["algorithm"] = algorithms[choice]
                if algorithms[choice] in ("pdel3d", "tetgen"):
                    override["geometry"]["threads"] = st.number_input(
                        "Gmsh 线程数", min_value=1, max_value=1024, value=8,
                        key="threads-" + sample,
                    )
                raw = json.dumps(override, ensure_ascii=False, indent=2)
            except (ValueError, TypeError, KeyError):
                st.error("请先检查几何配方的 JSON 格式。")
                st.stop()
    if sample in ("branch-fsi", "vmtk-branch-fsi", "surface-fsi", "resolution-fsi", "branch-resolution-fsi",
                   "stair-fsi", "branch-front-fsi", "branch-tips-fsi", "remesh-fsi", "branch-remesh-fsi", "wrapped-lumen"):
        fill = st.selectbox("内部体填充", ["使用配方设置", "TetGen", "并行 Delaunay · Gmsh 5"],
                            key="fill-" + sample)
        if fill != "使用配方设置":
            try:
                override = json.loads(raw)
                g = override["geometry"]
                if fill == "TetGen":
                    g.pop("threads", None)
                    g.pop("size", None)
                    g.update(backend="tetgen", max_volume=st.number_input(
                        "核心目标体积上限（配方单位³）", value=float(g.get("max_volume", 0.05)),
                        min_value=1e-12, format="%.6g", key="volume-" + sample))
                else:
                    g.pop("max_volume", None)
                    g.pop("min_ratio", None)
                    g.update(backend="pdel3d", size=st.number_input(
                        "核心目标边长（配方单位）", value=float(g.get("size", 0.24 if sample in ("vmtk-branch-fsi", "branch-resolution-fsi", "branch-front-fsi", "branch-tips-fsi", "branch-remesh-fsi") else 0.5)),
                        min_value=1e-12, format="%.6g", key="size-" + sample),
                        threads=st.number_input("Gmsh 线程数", min_value=1, max_value=1024,
                                                value=4, key="threads-" + sample))
                raw = json.dumps(override, ensure_ascii=False, indent=2)
            except (ValueError, TypeError, KeyError, AttributeError):
                st.error("请先检查几何配方的 JSON 格式。")
                st.stop()
    if sample in ("spr-fsi", "column-fsi"):
        backend = st.selectbox("网格优化后端", ["使用配方设置", "C++20", "Python"],
                               key="optimizer-" + sample)
        if backend != "使用配方设置":
            try:
                override = json.loads(raw)
                for stage in ("spr", "layer_opt"):
                    if stage in override:
                        override[stage]["backend"] = "native" if backend == "C++20" else "python"
                raw = json.dumps(override, ensure_ascii=False, indent=2)
            except (ValueError, TypeError):
                st.error("请先检查 SPR 和层柱优化配方的 JSON 格式。")
                st.stop()
            if backend == "C++20" and find_spec("_eonmesh_spr") is None:
                st.warning("当前环境缺少 _eonmesh_spr 扩展。请先安装 C++20 优化模块。")
    file = st.file_uploader(
        "替换几何文件（可选）",
        type=["stl", "obj", "ply", "vtp", "vtk", "vtu", "brep", "step", "stp"],
        key="file-" + sample,
    )
    uploaded = (file.name, file.getvalue()) if file is not None else None
    launch = st.button("生成并校验网格", type="primary", width="stretch")
    st.download_button(
        "下载当前配方",
        raw,
        file_name=sample + ".json",
        mime="application/json",
        width="stretch",
    )
st.subheader(title)
identity = hashlib.sha256(
    raw.encode() + ((uploaded[0].encode() + uploaded[1]) if uploaded else b"")
).digest()
if launch or "initial" not in st.session_state:
    st.session_state.initial = True
    try:
        with st.spinner("正在生成网格并回读校验…"):
            result = run(raw, uploaded)
        st.session_state.done = (identity, result)
    except (ValueError, OSError, KeyError, TypeError, OverflowError) as exc:
        st.error(str(exc))
        st.stop()
if "done" not in st.session_state or st.session_state.done[0] != identity:
    st.info("模板或参数已改变，请点击左侧的「生成并校验网格」。")
    st.stop()
data = st.session_state.done[1]
report = data["summary"]
if data.get("gmsh_meshing"):
    fills = data["gmsh_meshing"]["fills"]
    if any(row["serial_fallback"] for row in fills):
        st.warning("Gmsh 在部分体域回退到串行 Delaunay，详情见 manifest.json。")
    elif fills and all(row["parallel_exports"] for row in fills):
        st.caption(f"Gmsh 5 · 并行 Delaunay · 设置 {data['gmsh_meshing']['threads']} 线程")
    else:
        st.warning("未从 Gmsh 日志确认并行体剖分。")
metrics = [
    ("节点", f"{report['points']:,}"),
    ("四面体", f"{report['tetrahedra']:,}"),
    ("界面三角形", f"{report['interface_faces']:,}"),
    ("最低四面体质量", f"{report['mean_ratio']['min']:.4f}"),
]
if "wedges" in report:
    metrics.insert(2, ("棱柱", f"{report['wedges']:,}"))
for col, (name, value) in zip(st.columns(len(metrics)), metrics):
    col.metric(name, value)
mesh_tab, report_tab, tools_tab = st.tabs(["三维网格", "质量报告", "网格处理"])
with mesh_tab:
    views = {"分域剖视": "RegionID", "边界标签": "BoundaryID"}
    if "LayerID" in data["mesh"].cell_data:
        views["流体核心与分层"] = "LayerID"
    if "LayerPatchID" in data["mesh"].cell_data:
        views["界面加密选区"] = "InterfacePatch"
        views["局部分层剖视"] = "LayerPatchID"
    if "anatomy" in report:
        views = {"解剖分区": "AnatomyID", **views}
    if "wedges" in report:
        views["最小雅可比"] = "MinJacobian_m3"
    else:
        views["四面体质量"] = "MeanRatio"
        if "MetricMeanRatio" in data["mesh"].cell_data:
            views["各向异性质量"] = "MetricMeanRatio"
    cols = st.columns([1.65, 0.85, 1.8, 1, 1])
    field = views[cols[0].selectbox("着色", list(views), key="view-" + sample)]
    surface = field in ("BoundaryID", "InterfacePatch")
    axis = cols[1].selectbox("剖切轴", ["Z", "Y", "X"], disabled=surface)
    fraction = cols[2].slider("保留比例 (%)", 5, 100, 50, 5, disabled=surface)
    edges = cols[3].toggle("网格线", value=True)
    vtk = find_spec("vtkmodules") is not None
    exact = cols[4].toggle("精确剖切", value=vtk, disabled=surface or not vtk)
    plot = figure(data, field, "XYZ".index(axis), fraction / 100, edges, exact)
    st.plotly_chart(
        plot,
        theme=None,
        width="stretch",
        config={"displaylogo": False, "scrollZoom": True},
    )
    mode = "表面视图" if surface else ("平面剖切" if exact else "按单元中心筛选")
    st.caption(f"{mode}　·　拖动旋转，滚轮缩放。显示坐标单位为 mm。")
with report_tab:
    if "cad_plan" in data.get("operations", {}):
        plan = data["operations"]["cad_plan"]
        st.write("CAD 表面与体网格总量")
        st.json({k:v for k,v in plan.items() if k not in ("virtual_fans", "recipe_sha256")}, expanded=2)
    for key, name in (("direct", "直接四面体划分"), ("cad_slip", "指定面优化"), ("repair", "体网格优化"),
                      ("spr", "Growing SPR 与各向异性优化"),
                      ("layer_opt", "切向质量与层柱重构")):
        if key in data.get("operations", {}):
            st.write(name)
            if key == "repair":
                receipt = data["operations"][key]
                left, right = st.columns(2)
                left.metric("固定节点", f"{receipt['locked_nodes']:,}")
                right.metric("移动节点", f"{receipt['moved_nodes']:,}")
            st.json(data["operations"][key], expanded=1)
    st.write("四面体角度质量 · 分域与解剖分区")
    if any(block.type != "tetra" for block in data["mesh"].cells):
        st.caption("混合网格请使用纯 Tet4 配套包执行 eonmesh angle-check。")
    else:
        threshold = st.slider("角度裕量阈值 (°)", 1, 60, 15, key="angle-threshold")
        if st.button("计算角度质量", key="angle-audit"):
            from eonmesh.angular_quality import mesh_report

            try:
                with st.spinner("正在计算四面体二面角…"):
                    detail = mesh_report(data["mesh"], threshold_deg=float(threshold))
                st.session_state["angular-details"] = (identity, threshold, detail)
            except (ValueError, OSError, KeyError) as exc:
                st.error(str(exc))
        cached = st.session_state.get("angular-details")
        if cached is not None and cached[:2] == (identity, threshold):
            detail = cached[2]
            total = detail["total"]
            left, right = st.columns(2)
            left.metric("最小角度裕量", f"{total['min_margin_deg']:.3f}°")
            right.metric("低于阈值的四面体", f"{total['below_threshold']:,}")
            st.json(detail, expanded=1)
            st.download_button("下载角度质量报告", json.dumps(detail, indent=2, allow_nan=False),
                               file_name="angular-quality.json", mime="application/json")
        st.caption("角度裕量为 min(最小二面角, 180° − 最大二面角)，只反映网格几何质量。")
    if data.get("surface_stages"):
        st.write("表面和核心网格 · 尺寸采用配方单位")
        st.json(data["surface_stages"], expanded=2)
    if data.get("prisms"):
        st.write("棱柱层质量与修复记录")
        spacing = data["prisms"].get("wall_spacing")
        if spacing:
            first = spacing["layers"][0]
            left, center, right = st.columns(3)
            left.metric("达标壁面占比", f"{spacing['face_coverage']:.2%}")
            center.metric("最小法向首层高度", f"{first['normal_height_mm']['min']:.5g} mm")
            right.metric("首层最大偏斜角", f"{first['angle_deg']['max']:.2f}°")
            st.caption("按壁面角点法向测量。达标比例按壁面片数量计算。")
        st.json(data["prisms"], expanded=2)
    if data["adapt"]:
        st.write("MMG3D 适配前后")
        st.json(data["adapt"], expanded=2)
    if data.get("meshopt"):
        pde = data["meshopt"]
        st.write("PDE 优化前后 · 独立质量核验")
        a, b = pde["before"]["mean_ratio"], pde["after"]["mean_ratio"]
        left, right = st.columns(2)
        left.metric("最小 Mean Ratio", f"{b['min']:.5f}", f"{b['min']-a['min']:+.5f}")
        right.metric("平均 Mean Ratio", f"{b['mean']:.5f}", f"{b['mean']-a['mean']:+.5f}")
        st.json(pde, expanded=2)
    st.json(report, expanded=2)
with tools_tab:
    from eonmesh.workbench_tools import draw

    draw(data, identity, sample)
st.download_button(
    "下载已校验的网格包",
    data["zip"],
    file_name=sample + ".zip",
    mime="application/zip",
    type="primary",
)
