"""Local STL reconstruction workflow. Run CAD dependencies outside Streamlit."""

import hashlib
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .config import load_json


def _run(data, units, args=None, layer=None):
    with TemporaryDirectory(prefix="eonmesh-reverse-") as tmp:
        folder = Path(tmp)
        src = folder / "input.stl"
        src.write_bytes(data)
        output = folder / "result"
        command = "wall-ports" if args is None else "reverse"
        cmd = [sys.executable, "-m", "eonmesh", command, str(src), "--units", units]
        if args is not None:
            cmd.extend([*args, "-o", str(output)])
            if layer is not None:
                path = folder / "layers.json"
                path.write_text(json.dumps(layer), encoding="utf-8")
                cmd.extend(["--layer-config", str(path)])
        try:
            job = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf8", errors="replace", timeout=3600
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("计算超时，请调整分片尺度或使用命令行。") from exc
        if job.returncode:
            raise ValueError(job.stderr[-1400:] or f"构建进程退出 {job.returncode}")
        if args is None:
            return json.loads(job.stdout)
        report = load_json(output / "reverse.json")
        buf = BytesIO()
        with ZipFile(buf, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            for path in sorted(output.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(output))
        return report, buf.getvalue()


def _patch_controls(st):
    """Collect independent patch recipes in the fitted CAD's millimetres."""
    count = st.number_input("局部加密区域数", min_value=1, value=1, step=1)
    specs = []
    for index in range(count):
        with st.expander(f"界面选区 {index + 1}", expanded=True):
            prefix = f"layer-patch-{index}-"
            mode = st.radio(
                "选区方式",
                ["球形范围", "沿壁测地距离", "CAD 公共面编号"],
                horizontal=True,
                key=prefix + "mode",
            )
            if mode != "CAD 公共面编号":
                cols = st.columns(4)
                center = [
                    col.number_input(axis + " (mm)", value=0.0, format="%.3f", key=prefix + axis)
                    for axis, col in zip("XYZ", cols)
                ]
                r = cols[3].number_input(
                    "半径 (mm)", min_value=0.001, value=5.0, format="%.3f", key=prefix + "r"
                )
                key = "geodesic" if mode == "沿壁测地距离" else "ball"
                spec = {key: dict(center=center, radius=r)}
                if key == "geodesic":
                    st.caption("以最近的界面三角形中心为起点，半径沿壁面测量。")
            else:
                raw = st.text_input("共享 BREP 分割后的面编号，用空格分隔", key=prefix + "ids")
                spec = {"surfaces": [int(v) for v in raw.replace(",", " ").split()]}
            a, b, c, d = st.columns(4)
            spec["first_height"] = a.number_input(
                "首层 (mm)", min_value=0.001, value=0.16, format="%.3f", key=prefix + "h"
            )
            spec["layers"] = b.number_input(
                "层数", min_value=1, max_value=1000, value=2, key=prefix + "n"
            )
            spec["growth"] = c.number_input(
                "增长率", min_value=1.0, max_value=10.0, value=1.25, key=prefix + "g"
            )
            size = d.number_input(
                "面尺寸 (mm)，0 沿用全局值",
                min_value=0.0,
                value=0.0,
                format="%.3f",
                key=prefix + "s",
            )
            if size:
                spec["size"] = size
            specs.append(spec)
    layer = {"patches": specs}
    budget = st.number_input("近壁四面体数上限，0 表示不限", min_value=0, value=0, step=1000)
    if budget:
        layer["max_layer_tetrahedra"] = budget
    st.caption("仅在选区和相邻过渡三角形生成流体层。球形范围按界面三角形中心判定。")
    return layer


def workbench():
    import streamlit as st

    st.header("从管壁 STL 重建流固实体")
    st.caption(
        "适用于带平面环形端口的闭合管壁。重建依赖 MMGS 和 FreeCAD Python。输入单位可选，结果和下方尺寸均用 mm。"
    )
    cols = st.columns([3, 1])
    file = cols[0].file_uploader("管壁 STL", type=["stl"], key="reverse-stl")
    units = cols[1].selectbox("原始坐标单位", ["mm", "cm", "m", "um"])
    if file is None:
        return
    data = file.getvalue()
    key = (hashlib.sha256(data).hexdigest(), units)
    if st.session_state.get("wall_info", (None,))[0] != key:
        with st.spinner("检查闭合性、曲面相交与端口…"):
            st.session_state.wall_info = (key, _run(data, units))
    info = st.session_state.wall_info[1]
    st.subheader("端口分配")
    st.table(
        [
            dict(
                编号=p["id"],
                X=p["center_mm"][0],
                Y=p["center_mm"][1],
                Z=p["center_mm"][2],
                开口面积=p["lumen_area_mm2"],
            )
            for p in info["ports"]
        ]
    )
    raw = st.text_input(
        "端口编号顺序",
        value=" ".join(map(str, info["default_port_order"])),
        key="port-order-" + str(key),
        help="首个为入口，其余依次为出口。默认入口取面积最大者。",
    )
    order = [int(x) for x in raw.replace(",", " ").split()]
    if sorted(order) != list(range(1, len(info["ports"]) + 1)):
        raise ValueError("请逐一填写全部端口编号，每个编号只用一次。")
    st.caption("入口标签为 1，出口标签依次为 2、100、101 等。请按模型核对顺序。")
    a, b, c = st.columns(3)
    scale = a.number_input("内壁分片尺度", min_value=0.001, value=6.0, format="%.3f")
    outer = b.number_input("外壁分片尺度", min_value=0.001, value=5.2, format="%.3f")
    limit = c.number_input("双向采样偏差上限", min_value=0.001, value=0.4, format="%.3f")
    args = [
        "--port-order",
        *map(str, order),
        "--patch-size",
        str(scale),
        "--outer-patch-size",
        str(outer),
        "--max-error",
        str(limit),
    ]
    with st.expander("局部曲面加密"):
        raw = st.text_area("每行填写球心 X Y Z、半径和局部尺寸，空格分隔", key="reverse-balls")
        for row in raw.splitlines():
            if not row.strip():
                continue
            values = list(map(float, row.split()))
            if len(values) != 5:
                raise ValueError("每个球形区域应填写五个数。")
            args.extend(["--patch-ball", *map(str, values)])
    layer = None
    if st.checkbox("同时生成并校验 Delaunay 四面体网格", value=True):
        args.extend(
            [
                "--mesh",
                "--size",
                str(st.number_input("体网格目标尺寸", min_value=0.001, value=2.35, format="%.3f")),
            ]
        )
        with st.expander("虚拟拓扑、自动尺寸与总量"):
            if st.checkbox("释放平滑 CAD 接缝", key="reverse-virtual"):
                dev = st.number_input(
                    "局部投影厚度上限 (mm)", min_value=0.001, value=0.15, format="%.3f"
                )
                args.extend(["--virtual-topology", str(dev)])
            if st.checkbox("根据曲率与壁间距控制面尺寸", key="reverse-auto"):
                lo = st.number_input("最小面尺寸 (mm)", min_value=0.001, value=1.0, format="%.3f")
                args.extend(["--auto-size", str(lo)])
            if st.checkbox("指定流固总单元数"):
                total = st.number_input("目标 Tet4 总量", min_value=1, value=110000, step=1000)
                tol = st.number_input("允许相对偏差 (%)", min_value=0.0, max_value=99.0, value=8.0)
                args.extend(
                    ["--target-tetrahedra", str(total), "--target-tolerance", str(tol / 100)]
                )
                st.caption("体网格目标尺寸作为上限。超出容差时报告实际数量并停止发布。")
        if st.checkbox("局部流固界面分层", key="reverse-patches"):
            layer = _patch_controls(st)
        elif st.checkbox("指定流体侧四面体层高", key="reverse-layered"):
            a, b, c = st.columns(3)
            first = a.number_input("首层高度 (mm)", min_value=0.001, value=0.16, format="%.3f")
            layers = b.number_input("层数", min_value=1, max_value=1000, value=2)
            growth = c.number_input("向流体核心的增长率", min_value=1.0, max_value=10.0, value=1.25)
            st.caption("沿平滑后的内向节点方向测量层高。偏移面相交或单元翻转时会停止生成。")
            args.extend(["--boundary-layer", str(first), str(layers), str(growth)])
        elif st.checkbox("流体侧近壁加密"):
            cols = st.columns(3)
            sizes = [
                col.number_input(name, min_value=0.001, value=value, format="%.3f")
                for col, name, value in zip(
                    cols, ["近壁尺寸", "加密厚度", "过渡宽度"], [1.24, 1.7, 3.3]
                )
            ]
            args.extend(["--near-wall", *map(str, sizes)])
    token = (key, tuple(args), json.dumps(layer))
    if st.button("拟合并导出 STEP", type="primary"):
        st.session_state.pop("wall_result", None)
        with st.spinner("正在拟合并回读验证，复杂模型可能需要数分钟…"):
            st.session_state.wall_result = (token, *_run(data, units, args, layer))
    result = st.session_state.get("wall_result")
    if not result or result[0] != token:
        return
    _, report, archive = result
    st.subheader("结果")
    st.table(
        [
            {
                "曲面": label,
                "样条片数": row["patches"],
                "STL 至样条 P95": row["stl_to_fit_mm"]["p95"],
                "最大双向采样距离": max(row["stl_to_fit_mm"]["max"], row["fit_to_stl_mm"]["max"]),
            }
            for label, row in zip(
                ("内壁", "外壁"), [report["fit"]["lumen"], report["fit"]["exterior"]]
            )
        ]
    )
    st.download_button(
        "下载 CAD、修复版 STL 和校验结果", archive, "eonmesh-reverse.zip", "application/zip"
    )
    if "mesh" in report:
        import meshio

        from .viewer import figure

        st.write(
            f"四面体 {report['mesh']['tetrahedra']:,} 个，界面共节点 {report['mesh']['interface_nodes']:,} 个"
        )
        with ZipFile(BytesIO(archive)) as z, TemporaryDirectory() as tmp:
            file = Path(tmp) / "boundaries.vtu"
            file.write_bytes(z.read("mesh/boundaries.vtu"))
            boundary = meshio.read(file)
            if "mesh/cad_plan.json" in z.namelist():
                plan = json.loads(z.read("mesh/cad_plan.json"))
                st.write(f"释放接缝节点 {plan['released_nodes']:,} 个")
                if "budget" in plan:
                    st.table(plan["budget"]["attempts"])
            if "mesh/direct.json" in z.namelist():
                layers = json.loads(z.read("mesh/direct.json"))
                st.table(
                    [
                        {
                            "选区": row.get("patch_id", "全界面"),
                            "流体层": row["layer_id"],
                            "最小列高 (mm)": 1000 * row["min_height_m"],
                            "最大列高 (mm)": 1000 * row["max_height_m"],
                            "四面体": row["tetrahedra"],
                            "最低 Mean Ratio": row["min_mean_ratio"],
                        }
                        for row in layers["measurements"]
                    ]
                )
        st.plotly_chart(
            figure(
                {"boundary": boundary, "line": None},
                "InterfacePatch" if layer else "BoundaryID",
                edges=st.checkbox("网格线", value=True),
            ),
            width="stretch",
        )
