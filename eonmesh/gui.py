"""Streamlit entry point for the local EONMesh workbench."""

import hashlib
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
    title = st.selectbox("几何模板", list(PRESETS))
    sample = PRESETS[title]
    path = EXAMPLES / (sample + ".json")
    if st.button("恢复模板", width="stretch"):
        st.session_state.pop("recipe-" + sample, None)
    raw = st.text_area(
        "网格参数 · JSON",
        value=path.read_text(encoding="utf-8"),
        height=330,
        key="recipe-" + sample,
    )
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
mesh_tab, report_tab = st.tabs(["三维网格", "质量报告"])
with mesh_tab:
    views = {"分域剖视": "RegionID", "边界标签": "BoundaryID"}
    if "anatomy" in report:
        views = {"解剖分区": "AnatomyID", **views}
    if "wedges" in report:
        views["最小雅可比"] = "MinJacobian_m3"
    else:
        views["四面体质量"] = "MeanRatio"
    cols = st.columns([1.65, 0.85, 1.8, 1, 1])
    field = views[cols[0].selectbox("着色", list(views), key="view-" + sample)]
    axis = cols[1].selectbox("剖切轴", ["Z", "Y", "X"], disabled=field == "BoundaryID")
    fraction = cols[2].slider("保留比例 (%)", 5, 100, 50, 5, disabled=field == "BoundaryID")
    edges = cols[3].toggle("网格线", value=True)
    vtk = find_spec("vtkmodules") is not None
    exact = cols[4].toggle("精确剖切", value=vtk, disabled=field == "BoundaryID" or not vtk)
    plot = figure(data, field, "XYZ".index(axis), fraction / 100, edges, exact)
    st.plotly_chart(
        plot,
        theme=None,
        width="stretch",
        config={"displaylogo": False, "scrollZoom": True},
    )
    mode = "外表面及界面" if field == "BoundaryID" else ("平面剖切" if exact else "按单元中心筛选")
    st.caption(f"{mode}　·　拖动旋转，滚轮缩放。显示坐标单位为 mm。")
with report_tab:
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
st.download_button(
    "下载已校验的网格包",
    data["zip"],
    file_name=sample + ".zip",
    mime="application/zip",
    type="primary",
)
