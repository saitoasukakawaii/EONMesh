# EONMesh 血管网格与 VMTK 流程对照

## 在 EONMesh 运行四项改进

EONMesh 0.3.0 的[分叉算例](../examples/vmtk-branch-fsi.json)直接读取仓库中的 `branch.obj`，无需安装 VMTK。该算例使用表面输入，默认由 TetGen 填充流体核心。对于 STEP 和 BREP，默认流程见 [Gmsh 5 + TetGen](gmsh5.md)。

```sh
python -m pip install ".[reverse,centerline]"
python -m eonmesh build examples/vmtk-branch-fsi.json -o out/branch-layers
python -m eonmesh check out/branch-layers
python -m eonmesh topology out/branch-layers --strict
```

1. [中心线尺寸场](vmtk-sizing.md)在建体网格前提取每条分支的中心线，也能读取用户给出的折线。`radius` 使用局部半径，`distance` 使用壁面到中心线的距离。设定的是目标边长。壁面沿原始三角形细分，无法补回输入几何缺失的细节。
2. [端口重划](port-sizing.md)在保留边环的情况下独立调整端面内部尺寸。本例入口 1 和出口 101、102 分别指定 0.35、0.25、0.30 mm。`manifest.json` 的 `surface_stages.ports` 记录内缩之前的尺寸和面积，`quality.json` 的 `patches` 包含最终端口环带。
3. [分叉修复](branch-repair.md)按入射面法向约束层柱方向，检查各层相交、棱柱雅可比和拆分后的方向，按需缩短局部层柱。`prisms.json` 和 `fluid_prisms.npz` 供离线回放。实际层高应结合近壁分辨率需求验收。检查覆盖离散层面，无法穷尽连续扫掠体的所有相交情形。本例使用原始表面法向向外生成 0.18 mm 的固体壁。
4. 表面、层和体填充可以分开执行。以下代码复用同一内表面，两次组装都会核对真实 Tet4 外表面、三角面标签、节点坐标和层柱。完整流固输出由上面的 `build` 命令生成。

```python
from pathlib import Path
from eonmesh import surface, surface_layers
from eonmesh.schema import load_json

g = load_json("examples/vmtk-branch-fsi.json")["geometry"]
s = surface.prepare_surface(g, Path("examples") / g["path"])
front = surface_layers.prepare_layers(s.points, s.faces, s.tags, g, scale=0.001)
for opt in [dict(backend="tetgen", max_volume=0.05),
            dict(backend="pdel3d", size=0.24, threads=4)]:
    core = surface.fill_core(front.inner, front.faces, front.tags, opt)
    fluid = surface_layers.assemble(front, core)
    print(opt["backend"], len(core[1]), len(fluid[-1]["wedges"]))
```

在 JSON 配方里切换表面后端时，将 `"backend": "tetgen", "max_volume": 0.05` 替换为 `"backend": "pdel3d", "size": 0.24, "threads": 4`，同时移除可选的 `min_ratio`。前者采用体积目标，后者采用边长目标，锁定三角面可能限制可达尺寸。Netgen 会继续细分表面，因此不支持这些锁定操作。工作台的「内部体填充」也提供上述切换。

## 固定 Y 形分叉内表面的实测

Windows、i9-12900K、Python 3.11.2、TetGen Python 包 0.8.4、Gmsh 5.0.0。本例原始封口后有 402 个三角面，按中心线细分至 3,802 个。端面重划后保留 3,334 个壁面三角形，三个端面分别有 118、104、72 个三角形。两层生成 6,668 个 Wedge6。1,698 根层柱中有 10 根从 0.12 mm 减为 0.084 mm，最小棱柱雅可比为 3.19 × 10⁻¹³ m³。加入端口环带后，三个端面的三角形数为 182、200、168，面积保持不变。

| 核心填充 | 耗时中位数 | 核心 Tet4 | 最低 Mean ratio | P05 | 平均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TetGen | 59.70 ms | 8,063 | 0.0686 | 0.3736 | 0.7123 |
| 并行 Delaunay，4 线程 | 50.98 ms | 8,161 | 0.1978 | 0.4022 | 0.6826 |

运行 `python -m tests.benchmark_surface_core`。两种算法各预热一次，再交替执行五次。各列取独立中位数。只计 `fill_core` 调用，包括后端初始化与网格提取，不含表面、层、独立校验及写盘。每次都核对边界、体积和层柱，Gmsh 日志确认四线程且未回退。核心数量相近，网格拓扑不同。该小算例不能预测大模型加速比。[逐次记录](benchmarks/branch-core.json) · [对照脚本](../tests/benchmark_surface_core.py)

本文对照 [VMTK 7efa98c](https://github.com/vmtk/vmtk/tree/7efa98cc8e6253dd2c566beffff81f36056edf64) 与 [EONMesh 升级前的 be97cef](https://github.com/saitoasukakawaii/EONMesh/tree/be97cefd07c0e62535c22056aec52a9e7ace29c1)。以下依据源码和教程，未运行 VMTK 性能测试。

## 两种工作方式

[vmtkmeshgenerator](https://github.com/vmtk/vmtk/blob/7efa98cc8e6253dd2c566beffff81f36056edf64/vmtkScripts/vmtkmeshgenerator.py#L98-L149) 以血管表面为输入，用 VTK 处理表面和边界层，调用 TetGen 填充内部。[VMTK 与 Gmsh 联用教程](https://vmtk.github.io/tutorials/CenterlinesGmsh.html) 则先由 VMTK 提取中心线，再由 Gmsh 读取中心线并完成划分。教程里的旧版算法编号不宜照搬。[Gmsh 5 手册](https://gmsh.info/doc/texinfo/gmsh.html#Choosing-the-right-unstructured-algorithm) 中，`Mesh.Algorithm3D=11` 对应并行 Delaunay，`1` 对应串行 Delaunay。并行路径失败后可能回退，测速时需保留日志。

## vmtkmeshgenerator 的关键步骤

1. **封口并标记边界。** 默认采用 `simple`。对没有标签的开口表面，[封口器](https://github.com/vmtk/vmtk/blob/7efa98cc8e6253dd2c566beffff81f36056edf64/vtkVmtk/Misc/vtkvmtkSimpleCapPolyData.cxx#L103-L164) 将原壁面标为 1，按边界提取顺序给端面分配 2、3 等编号。跨工具传递时应按端口位置、方向和面积校对，避免直接把序号当作入口、出口或流固界面。
2. **按尺寸重划三角面。** 可给统一边长，也可输入逐点数组。[官方示例](https://vmtk.github.io/tutorials/MeshGeneration.html) 将表面到中心线的距离乘以 0.3 作为目标边长。这个系数是示例值。[脚本](https://github.com/vmtk/vmtk/blob/7efa98cc8e6253dd2c566beffff81f36056edf64/vmtkScripts/vmtksurfaceremeshing.py#L102-L146) 将边长换算为等边三角形面积 `√3 h² / 4`，[C++ 实现](https://github.com/vmtk/vmtk/blob/7efa98cc8e6253dd2c566beffff81f36056edf64/vtkVmtk/DifferentialGeometry/vtkvmtkPolyDataSurfaceRemeshing.cxx#L321-L361) 反复收缩、翻边、拆边和移动节点。
3. **按需要生成边界层。** [默认关闭](https://github.com/vmtk/vmtk/blob/7efa98cc8e6253dd2c566beffff81f36056edf64/vmtkScripts/vmtkmeshgenerator.py#L31-L59)。启用后沿反法向向管腔内偏移，[局部修正缠结并连接相邻层](https://github.com/vmtk/vmtk/blob/7efa98cc8e6253dd2c566beffff81f36056edf64/vtkVmtk/Misc/vtkvmtkBoundaryLayerGenerator.cxx#L249-L343)。每个三角形每层产生一个 Wedge6。默认端面也铺层。若指定 `BoundaryLayerOnCaps=0`，则先从开口壁面铺层，再[封闭内表面并单独重划端面](https://github.com/vmtk/vmtk/blob/7efa98cc8e6253dd2c566beffff81f36056edf64/vmtkScripts/vmtkmeshgenerator.py#L185-L221)，并在组装时[向端口环带传递标签](https://github.com/vmtk/vmtk/blob/7efa98cc8e6253dd2c566beffff81f36056edf64/vmtkScripts/vmtkmeshgenerator.py#L258-L317)。
4. **约束体填充。** [无层时](https://github.com/vmtk/vmtk/blob/7efa98cc8e6253dd2c566beffff81f36056edf64/vmtkScripts/vmtkmeshgenerator.py#L319-L361) 直接取重划表面，[有层时](https://github.com/vmtk/vmtk/blob/7efa98cc8e6253dd2c566beffff81f36056edf64/vmtkScripts/vmtkmeshgenerator.py#L223-L265) 取最内层闭合表面。两者都请求 TetGen 按输入面约束填充 Tet4，设置 `NoBoundarySplit=1` 保护边界。铺层后组合外表面、层和核心，默认保留混合单元。可选 `Tetrahedralize=1` 对结果再拆分。

### 两个容易误解的参数

- 默认两层，目标总厚度为统一目标边长的 0.25 倍，`SubLayerRatio=0.5`。[实际层厚权重](https://github.com/vmtk/vmtk/blob/7efa98cc8e6253dd2c566beffff81f36056edf64/vtkVmtk/Misc/vtkvmtkBoundaryLayerGenerator.cxx#L804-L839) 从壁面向内依次为 `q^(n-1), …, q, 1`，因此贴壁层占总厚的三分之一，第二层占三分之二。按 [EONMesh 的增长率定义](https://github.com/saitoasukakawaii/EONMesh/blob/be97cefd07c0e62535c22056aec52a9e7ace29c1/eonmesh/layers.py#L7-L21)，相同名义层距对应 `growth=2`。例如边长 0.6 mm 时，目标层厚依次为 0.05 和 0.10 mm。应复核实际偏移后的层厚与单元质量。
- [体尺寸函数](https://github.com/vmtk/vmtk/blob/7efa98cc8e6253dd2c566beffff81f36056edf64/vtkVmtk/Misc/vtkvmtkPolyDataSizingFunction.cxx#L86-L116) 默认取每个点相邻三角形平均面积的平方根乘以 0.8，量纲为长度。**这版源码存在调用限制**。两条 Python 路径均启用 `UseSizingFunction`，而 [TetGen 包装器](https://github.com/vmtk/vmtk/blob/7efa98cc8e6253dd2c566beffff81f36056edf64/vtkVmtk/Misc/vtkvmtkTetGenWrapper.cxx#L221-L245) 在检测到该数组时会因可重复性问题提前返回错误。上层可能只输出表面或表面加边界层。验证时必须单独统计核心体单元并核对体积，仅凭文件存在或拆层后出现 Tet4 无法证明核心已填满。

## 对照升级前版本的验证方法

| 优先级 | 建议试验 | 比较依据 |
| --- | --- | --- |
| 1 | 固定同一组 [CAD 分层约束三角面](https://github.com/saitoasukakawaii/EONMesh/blob/be97cefd07c0e62535c22056aec52a9e7ace29c1/eonmesh/cad_layers.py#L89-L126)，对比旧版串行、新版串行和新版并行。 | 分别记录体填充耗时、全流程耗时、各域 Tet4 数和吞吐量。核对核心体积、界面配对、反转单元数、最小二面角及质量低分位。 |
| 2 | 在狭窄管和 Y 形分叉上，比对统一边长与按中心线距离设定的局部边长。复用 [中心线尺寸场](https://github.com/saitoasukakawaii/EONMesh/blob/be97cefd07c0e62535c22056aec52a9e7ace29c1/eonmesh/centerline_sizing.py#L106-L135) 的上下限和渐变约束，与[现有表面尺寸](https://github.com/saitoasukakawaii/EONMesh/blob/be97cefd07c0e62535c22056aec52a9e7ace29c1/eonmesh/surface_size.py#L20-L75)联合取较小值。 | 在相近单元预算下核对最窄截面分辨率、截面积误差、分叉处最差质量和表面偏差。 |
| 3 | 只加密端面内部，锁定端口环、流固共用面和层间三角面。[升级前的分层流程](https://github.com/saitoasukakawaii/EONMesh/blob/be97cefd07c0e62535c22056aec52a9e7ace29c1/eonmesh/surface_layers.py#L50-L166)固定调用 TetGen。 | 核对每个端口的标签、面积、法向和环带连续性，检查各层厚度、最小雅可比和自交。当前版本可以在同一内表面上切换核心剖分器。 |
