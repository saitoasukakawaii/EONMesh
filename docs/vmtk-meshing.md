# VMTK 如何划分血管网格，EONMesh 可以借鉴什么

建议优先试验**按局部管径控制壁面尺寸，独立控制端面分辨率**。把表面和层间界面固定下来，再测 Gmsh 5 的并行体填充速度，可以区分网格密度变化和算法本身的影响。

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

## 在 EONMesh 上怎样验证

| 优先级 | 建议试验 | 比较依据 |
| --- | --- | --- |
| 1 | 固定同一组 [CAD 分层约束三角面](https://github.com/saitoasukakawaii/EONMesh/blob/be97cefd07c0e62535c22056aec52a9e7ace29c1/eonmesh/cad_layers.py#L89-L126)，对比旧版串行、新版串行和新版并行。 | 分别记录体填充耗时、全流程耗时、各域 Tet4 数和吞吐量。核对核心体积、界面配对、反转单元数、最小二面角及质量低分位。 |
| 2 | 在狭窄管和 Y 形分叉上，比对统一边长与按中心线距离设定的局部边长。复用 [中心线尺寸场](https://github.com/saitoasukakawaii/EONMesh/blob/be97cefd07c0e62535c22056aec52a9e7ace29c1/eonmesh/centerline_sizing.py#L106-L135) 的上下限和渐变约束，与[现有表面尺寸](https://github.com/saitoasukakawaii/EONMesh/blob/be97cefd07c0e62535c22056aec52a9e7ace29c1/eonmesh/surface_size.py#L20-L75)联合取较小值。 | 在相近单元预算下核对最窄截面分辨率、截面积误差、分叉处最差质量和表面偏差。 |
| 3 | 只加密端面内部，锁定端口环、流固共用面和层间三角面。先在[已有表面分层流程](https://github.com/saitoasukakawaii/EONMesh/blob/be97cefd07c0e62535c22056aec52a9e7ace29c1/eonmesh/surface_layers.py#L50-L166)上验证，再考虑替换核心剖分器。 | 核对每个端口的标签、面积、法向和环带连续性，检查各层厚度、最小雅可比和自交。此路径的核心仍调用 TetGen，不能用它衡量 Gmsh 升级速度。 |
