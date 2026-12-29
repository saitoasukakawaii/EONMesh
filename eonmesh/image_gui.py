"""Label slice and fitted Tet4 workbench. Uploaded archives never supply paths."""

import hashlib
import io
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import meshio
import numpy as np

from . import image_samples
from .schema import load_json
from .viewer import ANATOMY, COLORS, EXAMPLES, figure
from .workbench_tools import _run

SAMPLES = {
    "旋转管段 · 界面加密": ("image-fsi", image_samples.tube),
    "旋转管段 · 平面简化与重填": ("image-free", image_samples.tube),
    "独立双腔 · 连续隔膜": ("image-dual", image_samples.dual_lumen),
    "五标签夹层 · 两处破口": ("image-dissection", image_samples.dissection),
    "本地标签影像 · NPZ": (None, None),
}


def _inputs(blob):
    """Check little image files before allocating label arrays for interactive preview."""
    expected = {"labels_zyx.npy", "direction.npy", "spacing_mm.npy", "origin_mm.npy"}
    with ZipFile(io.BytesIO(blob)) as z:
        if set(z.namelist()) != expected or len(z.infolist()) != 4:
            raise ValueError("影像包应仅含 labels_zyx、spacing_mm、origin_mm、direction")
        for info in z.infolist():
            if info.file_size > 128 * 1024**2:
                raise ValueError("交互预览支持单个数组解压后不超过 128 MiB")
            with z.open(info) as f:
                version = np.lib.format.read_magic(f)
                if version not in ((1, 0), (2, 0)):
                    raise ValueError("不支持的 NumPy 数组版本")
                header = (
                    np.lib.format.read_array_header_1_0
                    if version == (1, 0)
                    else np.lib.format.read_array_header_2_0
                )
                shape, _, dtype = header(f)

                if (
                    dtype.kind not in "iuf"
                    or len(shape) > 3
                    or any(k <= 0 for k in shape)
                    or math.prod(shape) * dtype.itemsize != info.file_size - f.tell()
                ):
                    raise ValueError("影像参数必须为有效实数数组")
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        image, spacing = z["labels_zyx"], z["spacing_mm"]
        if (
            image.ndim != 3
            or image.dtype.kind not in "iu"
            or image.min() < 0
            or image.max() > 2147483647
            or not image.any()
            or spacing.shape != (3,)
            or not np.isfinite(spacing).all()
            or np.any(spacing <= 0)
            or z["origin_mm"].shape != (3,)
            or z["direction"].shape != (3, 3)
        ):
            raise ValueError("请检查标签、方向矩阵、原点与体素间距")
    return image, spacing


def run(blob, raw):
    _inputs(blob)
    with TemporaryDirectory(prefix="eonmesh-image-") as tmp:
        path = Path(tmp)
        source, setting, dest = path / "image.npz", path / "settings.json", path / "result"
        source.write_bytes(blob)
        setting.write_text(raw, encoding="utf-8")
        load_json(setting)
        _run("image-tet", source, "--settings", setting, "-o", dest)
        _run("image-tet-check", source, dest)
        files = dest / "materials"
        row = load_json(files / "image.json")
        names = {
            int(k): ANATOMY[int(k)] if "anatomy" in row else "材料" for k in row["image"]["regions"]
        }
        summary = []
        with np.load(files / "mapping.npz", allow_pickle=False) as z:
            idx = np.unique(z["source_component"], return_index=True)[1]
            for i, (n, v, w) in enumerate(
                zip(
                    z["voxel_labels"][idx],
                    z["components_mm3"],
                    z["output_components_mm3"],
                    strict=True,
                )
            ):
                summary.append(
                    {
                        "材料标签": int(n),
                        "连通区": i,
                        "原体积 (mm³)": float(v),
                        "输出体积 (mm³)": float(w),
                        "相对误差": f"{abs(w / v - 1):.3e}",
                    }
                )
        archive = io.BytesIO()
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
            for f in sorted(dest.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(dest))
        return dict(
            line=None,
            mesh=meshio.read(files / "volume.vtu"),
            material_names=names,
            report=row,
            components=summary,
            zip=archive.getvalue(),
        )


def _slice(image, spacing, axis, k):
    import plotly.graph_objects as go

    s = np.take(image, k, axis=axis)
    j, i = np.delete(np.arange(3), axis)
    ids = np.union1d([0], np.unique(image))
    colors = ["#eef4f8"] + [COLORS[k % len(COLORS)] for k in range(len(ids) - 1)]
    palette = [(float(i + j) / len(ids), c) for i, c in enumerate(colors) for j in (0, 1)]
    layer = go.Heatmap(
        z=np.searchsorted(ids, s),
        zmin=-0.5,
        zmax=len(ids) - 0.5,
        customdata=s,
        colorscale=palette,
        showscale=False,
        hovertemplate="材料 %{customdata}<extra></extra>",
        dx=spacing[2 - i],
        dy=spacing[2 - j],
    )
    fig = go.Figure(layer)
    fig.update_layout(
        height=360,
        margin={"l": 15, "r": 12, "t": 15, "b": 18},
        paper_bgcolor="#f3f7fa",
        xaxis=dict(visible=False, constrain="domain"),
        yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
        plot_bgcolor="#f3f7fa",
    )
    return fig


def draw():
    import streamlit as st

    st.subheader("影像标签与共形四面体")
    with st.sidebar:
        title = st.selectbox("影像来源", list(SAMPLES), key="image-select")
        name, sample = SAMPLES[title]
        if sample:
            stream = io.BytesIO()
            np.savez_compressed(stream, **sample())
            blob = stream.getvalue()
            st.download_button("下载示例影像", blob, file_name=name + ".npz")
        else:
            name = "image-local"
            item = st.file_uploader("选择已分割的标签包", type=["npz"], key="image-input")
            if item is None:
                st.info("上传含 labels_zyx、spacing_mm、origin_mm、direction 的 NPZ 文件。")
                return
            blob = item.getvalue()
        raw = st.text_area(
            "影像建网参数 · JSON",
            value=(EXAMPLES / (name + ".json")).read_text()
            if sample
            else '{\n  "iterations": 5,\n  "max_shift_vox": 0.4\n}',
            height=265,
            key="image-raw-" + name,
        )
        start = st.button("生成并复核影像网格", type="primary", width="stretch", key="image-submit")
        st.download_button("下载影像设置", raw, file_name=name + ".json")
    try:
        image, spacing = _inputs(blob)
    except (ValueError, OSError, EOFError, BadZipFile, RuntimeError) as exc:
        st.error(str(exc))
        return
    digest = hashlib.sha256(blob + raw.encode()).digest()
    if start:
        st.session_state.pop("image-product", None)
        try:
            with st.spinner("正在验证材料接触、共享界面与连通区体积…"):
                st.session_state["image-product"] = digest, run(blob, raw)
        except (ValueError, OSError, TypeError, OverflowError) as exc:
            st.error(str(exc))
    cached = st.session_state.get("image-product")
    output = cached[1] if cached and cached[0] == digest else None
    if output:
        row = output["report"]
        for col, title, v in zip(
            st.columns(4),
            ["四面体", "材料界面三角形", "最大位移", "最大体积相对误差"],
            [
                f"{row['tet4']:,}",
                f"{row['interface_faces']:,}",
                f"{row['max_displacement_mm']:.4g} mm",
                f"{row['max_component_volume_error']:.2e}",
            ],
            strict=True,
        ):
            col.metric(title, v)
    left, right = st.columns([1, 1.65])
    with left:
        st.write("原始标签切片")
        axis = "ZYX".index(st.selectbox("影像坐标轴", ["X", "Y", "Z"], key="image-slice"))
        n = image.shape[axis]
        k = 0 if n == 1 else st.slider("切片索引", 0, n - 1, n // 2, key=f"slice-{axis}-{n}")
        st.plotly_chart(
            _slice(image, spacing, axis, k), theme=None, width="stretch", key="image-slice-plot"
        )
        st.caption("体素间距 XYZ (mm)　" + " × ".join(f"{n:g}" for n in spacing))
    with right:
        if not output:
            st.info("可先浏览影像切片。设置材料归属和端面后，点击左侧生成网格。")
            st.caption("示例使用合成标签。省略 flow 时仅导出分材料网格。")
            return
        cols = st.columns(3)
        field = cols[0].selectbox("着色", ["RegionID", "MeanRatio", "Volume_m3"], key="image-field")
        cut_axis = cols[1].selectbox("物理坐标轴", ["Z", "X", "Y"], key="image-axis")
        fraction = cols[2].slider("保留比例 (%)", 5, 100, 50, 5, key="image-cut")
        plot = figure(output, field, "XYZ".index(cut_axis), fraction / 100)
        st.plotly_chart(plot, theme=None, width="stretch", key="image-mesh-plot")
        st.caption("物理坐标单位为 mm。影像有旋转时，三维剖切方向可能与切片方向不同。")
    st.dataframe(output["components"], hide_index=True, width="stretch")
    if "flow" in row:
        if "channels" in row["flow"]:
            st.write("独立流道验收")
            st.dataframe(
                [
                    {
                        "流道": i,
                        "四面体": channel["cells"],
                        "体积 (mm³)": channel["volume_m3"] * 1e9,
                        "入口 (mm²)": channel["patches"]["1"]["area_m2"] * 1e6,
                        "出口 (mm²)": channel["patches"]["2"]["area_m2"] * 1e6,
                        "流固界面 (mm²)": channel["patches"]["3"]["area_m2"] * 1e6,
                        "最小 Mean Ratio": channel["min_mean_ratio"],
                    }
                    for i, channel in enumerate(row["flow"]["channels"], 1)
                ],
                hide_index=True,
                width="stretch",
            )
            st.caption("按入口重心坐标排序。两条流道沿用相同的物理标签。")
        st.success("分材料网格和 EONSim 求解器包均已通过回读核验。")
    with st.expander("影像建网报告"):
        st.json(row, expanded=2)
    st.download_button(
        "下载已核验的影像网格", output["zip"], file_name=name + ".zip", mime="application/zip"
    )
