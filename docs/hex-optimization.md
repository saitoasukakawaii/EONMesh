# Hex8 节点优化、分层与全量验收

常规 FSI、高精度血流动力学 FSI 的尺寸区间及拓扑交换、奇异边网络、变分优化和多重网格命令见 [Hex8 分块与高级优化](hex-advanced.md)。

本模块处理 EONMesh 分层流体网格包。底层几何计算用 mm，Gmsh 与 VTU 坐标用 m。先安装 `eonmesh[hex]` 和支持 C++17 的 g++。多线程编译要求 OpenMP。

## 对已有网格移动节点

```powershell
eonmesh optimize-hex mesh -o improved --threads 8 --iterations 80 --sweeps 3
eonmesh centerline-hex-check improved
eonmesh hex-quality improved --strict-fsi
```

输入目录含 `fluid.msh`、`fluid.vtu`、`boundaries.vtu` 和 `quality.json`。读入时校验摘要，重新核对单元连通关系、面方向、层号和体积。导出要求目标目录尚不存在。写出后重新读取两种格式，再核对坐标、连接表、标记、体积及单元雅可比。

默认锁定壁面，保留现有各层沿列长度。优化器移动核心节点，旋转整列近壁节点，端面内的运动受平面约束。可用 `--sweeps` 做局部最差角点修复。同色节点的关联单元互不重叠，每次接受移动前还会复查受影响单元的雅可比下界。

### 保留已经达标的单元

```powershell
eonmesh optimize-hex mesh -o guarded --threads 6 --iterations 0 --sweeps 6 --guard-fsi
```

`--guard-fsi` 要求 `--sweeps` 大于 0。上面的命令跳过全局重定位，沿用原始连接关系、单元编号和管壁。在每个节点及其整列的相邻单元内，搜索能减小多项质量偏差的移动。已通过全部适用 FSI 指标的单元受到保护。对仍有指标未达标的单元，某一项的数值可以略有退化，另有各项最差值约束。搜索保持初始全局最小雅可比下界，不允许原先达到 90% 沿列厚度的首层法向投影降到此比例以下。

如需同时保护两套标准的每一项，可在最后一轮使用以下命令。

```powershell
eonmesh optimize-hex mesh -o guarded_each --threads 6 --iterations 0 --sweeps 8 --guard-each
```

`--guard-each` 包含 `--guard-fsi` 的保护。即使某个单元已有其他指标超限，在通用或 FSI 标准下原先合格的每一项也必须保持合格。两套标准独立判断，边界层仅在 FSI 标准中豁免四个各向异性指标。保护合格状态不保证各项原始数值单调改善。

如需改善靠壁方向，建议在逐项保护优化后单独做一轮整列转向。

```powershell
eonmesh optimize-hex guarded_each -o aligned --threads 6 --iterations 0 --sweeps 6 --align-columns 0.5
```

`--align-columns` 的参数为目标切向尺寸（mm）。局部优化将直列绕管壁锚点转向相邻四边形的平均内法线。列内各层边长和端点距离保持不变，开口上的列固定。方向以外法向一致的首层 Hex8 面为准。该模式启用逐项保护，另按给定切向尺寸除以首层四条沿列边的平均长度计算目标长宽比，保护相对偏差已在 10% 以内的单元。目标切向尺寸 0.5 mm、首层边长 0.05 mm 时，对应长宽比区间为 9–11。面心法向投影与实际沿列厚度分别检查。狭窄部位可能无法完全对齐，应在 `boundaries.vtu` 查看 `FirstNormal_mm` 和 `DepthNormal_mm`。

优化结束后，`hex_bundle.improve` 对发生改变的单元重新执行独立的双精度判定。保护范围内出现退步时，程序报错并停止导出。输出报告的 `metadata.optimization` 中，`guarded_nodes_moved` 是改变的节点数，`guarded_cells_checked` 是复核的单元数，`newly_passing_cells` 是新增的 FSI 达标单元数，`individual_criteria_guarded` 记录是否启用了逐项保护。与全局优化或重新分层组合时，保护范围从局部优化开始时算起。最终是否通过整网验收仍由 `--strict-fsi` 判定。

对于壁面切向边长，可以单独调用 `hex_optimize.polish(..., guard_pitch_mm=0.5, wall_motion_mm=0.1, pinned=mask)`。这是局部调整步骤，仅处理关联体单元已经全部达标的壁点，候选位置限于原始邻接三角面。它联合检查首层实际长宽比和壁面棱长，以测得的四条沿列棱长均值估算目标长宽比。若某条壁面边已经在切向目标的 ±10% 范围内，本步不会将其移出该范围。端面约束由 `hex_bundle.normals` 生成，可再用标记数组 `pinned` 锁定需要保持几何的特征区。这个步骤不能改变环周分段数和拓扑，也不能保证每处都达到目标尺寸。

## 同时控制层厚与切向尺寸

```powershell
eonmesh optimize-hex mesh -o respaced --threads 8 --iterations 160 --first-mm 0.05 --growth 1.2 --layers 10 --tangent-mm 0.5 --wall-motion-mm 0.12 --strict-layers --strict-fsi
```

- `--wall-motion-mm` 默认 0。开启后，端口边缘固定，整列随壁点在局部切平面内平移，壁点投影回原始相邻的三角面。这样可避免跨越薄夹层。原壁面有尖角时请检查几何偏差和破口面积。Python 接口的 `pinned_wall` 可锁定指定特征点。
- `--tangent-mm` 为壁面边长目标。固定壁面时仅用于报告。改变分段数或连接关系需重新分块扫掠。
- `--first-mm`、`--growth` 和 `--layers` 同时指定。首层邻接管壁，最后一层接核心区。10 个沿列长度为 `0.05 * 1.2**arange(10)`，总和为 1.2979341056 mm。0.5 ÷ 0.05 给出名义长宽比 10。实际长宽比取 12 边最大值除以最小值。
- `--strict-layers` 要求每列满足首层、各相邻层增长率和总厚度，检查容差为 1e-7，长度单位为 mm。若核心界面无法到位就报错。关闭此项时，局部受限的节点列可保持首层并调整后续层厚。请核对 `sizing` 中的各项计数和分布。
- `--strict-fsi` 对照下表判定。任一适用指标不满足时返回 1。已经完成几何和读回检查的网格可继续用于诊断。该开关只管 13 项，切向边长另列分布。
- 沿列首层厚度取对应节点间的距离。法向首层厚度取内外两个面中心之差在壁面法向的投影。两者在斜交处有差异。

## 直接重画纯六面体

Python 接口 `eonmesh.hex_sections.Section(width, height, layers)` 创建矩形核心与外围 O 形环。这里的 `layers` 表示核心区的拓扑环数，流体边界层单独用 `hex_layers.stack` 加入。由解剖分区确定各截面的朝向及环周起点，`interpolate` 从边界调和填充节点，`partition` 在三向连接处产生共享面组。`connect(a,b)` 输出两截面之间的 Hex8、侧壁 Quad4 及过渡点索引对。相邻截面一次改变一个方向的偶数个分段，所有公共面保持配对。

```python
from eonmesh.hex_sections import Section, connect
from eonmesh.hex_layers import LayerDesign

start, end = Section(32, 28, 3), Section(34, 28, 3)
hex8, wall_quad4, midpoint_pairs = connect(start, end)
design = LayerDesign(first_mm=.05, tangent_mm=.5, growth=1.2, layers=10)
```

`hex_surface.redistribute` 用投影回调在参考几何上调整四边形壁面。低层接口 `hex_optimize.relocate` 支持平面、固定节点、定长列和受限壁面滑移，返回优化后的坐标和迭代记录。`certificate` 指定相对于参考边长立方的裕量。起始单元已取得正下界时，可设 `det_barrier` 启用内点保护。`core_edge_range_mm` 与 `edge_weight` 用于限制极长边和极短边。对压缩成一层的近壁列，`include_wall_edges=True` 同时约束壁面四边。若核心区和壁面的尺寸范围不同，传入独立的 `wall_edge_range_mm` 及正的 `wall_edge_weight`，此时壁面仅使用独立的尺寸范围。两个区间均为软约束。`target_relaxation` 用于分阶段优化。最终验收阈值始终按下表。

`focus` 会降低强畸变单元对整体拟合的影响。若需同时改善这些单元，可以用 `defect_weight` 叠加第二组不衰减的惩罚项，并用 `defect_target` 指定这一组的角点缩放雅可比目标，范围为 0.235 到 0.535。当 `focus > 0` 时，`bounded_focus=True` 可将主目标切换为有界函数 `s / (1 + s / focus²)`，其中 `s` 为单元原始惩罚值。接近收敛时可搭配畸变项使用，减少少量离群单元的影响。两组目标仅用于节点迭代。复核时要检查实际的各层单元，尤其是接近锐角和分叉的区域。

### 多管段拼接与复现

`hex_sweep.Sweep` 存储一个管段的截面序列和各次过渡的插入位置。`hex_sweep.assemble` 只生成连通关系，可对没有公共坐标的管段操作。每个三通由三个按环向排序的 `End` 指定，三个端面各自的左半区与下一端面的右半区逐点对应。各管段共用整片四边形，避免用几何距离合并内膜片两侧的节点。

```python
from eonmesh.hex_sections import Section
from eonmesh.hex_sweep import Sweep, End, assemble

a = Section(4, 4, 2)
b = Section(6, 4, 2)
tubes = {"P": Sweep((b, a)), "L": Sweep((a, a)), "R": Sweep((a, b))}
junction = [End("P", 1, 2), End("L", 0, 2), End("R", 0, 2)]
topology = assemble(tubes, [junction], {("P", 0): 1, ("L", 1): 2, ("R", 1): 100})
```

`End(管段名, 端号, 分割列, 旋转次数)` 中，端号 0 为起点、1 为终点，旋转单位为四分之一圈。局部编号先按截面排列，再追加过渡点。`local_to_global` 提供共享节点的全局索引。给定通过拟合得到的核心坐标及按全局核心壁点索引升序排列的外壁坐标，调用 `topology.stack(core_mm, wall_mm, design)` 重建完整网格和分区号。分区按管段插入顺序从 1 开始。坐标和几何方向仍需通过 `native_check`、表面自交检查及 `hex_bundle.analyse` 验证。

多分支、多破口的切分、截面环周相位和过渡位置由具体算例给出。上面的 Python 接口与原有 `centerline-hex` 入口可独立使用。

## 壁面与质量字段

在 `boundaries.vtu` 里按 `BoundaryID = 3` 提取壁面。`FirstCellID` 是对应的首层体单元在 `fluid.vtu` 中的零基编号。端口处该编号为 −1，壁面专用的其余字段记为 0。面编号和单元编号通过四个节点一一匹配，允许边界顺序变化。

| 字段 | 含义 |
|---|---|
| `WallTangentMin_mm`、`WallTangentMean_mm`、`WallTangentMax_mm` | 该面四条外边的最小、平均和最大长度 |
| `FirstEdgeMean_mm` | 四个角点沿列首层边长的平均值 |
| `FirstNormal_mm`、`DepthNormal_mm` | 首层和全部边界层的面中心位移在局部壁面法向上的投影 |
| `FirstEdgeRatio` | 首层六面体 12 条边的最大值除以最小值 |

优化中的条件数惩罚使用角点雅可比矩阵 Frobenius 条件数的倒数，即 `3 det(J)/(‖J‖F ‖cof(J)‖F)`。这样在接近退化的试探位置也能计算梯度。最终条件数由 VTK/Verdict 独立计算。

`fluid.vtu` 每个体单元含 `LayerID`、`Volume_mm3`、`CornerScaledJacobian`、下表的 13 个字段及两组无符号 16 位失败标志。第 k 位为 1 表示该项未通过。整值 0 表示所有适用项通过。编号按 VTU 顺序从 0 开始。汇总见 `quality_13.csv` 和 `quality.json`。标志按双精度原值计算，VTU 浮点字段存单精度供显示。边界值以标志和报告为准。

| 位 | 字段 | 通用 | FSI | FSI 范围 |
|---:|---|---:|---:|---|
| 0 | JacobianLowerBound_mm3 | >0 | >0 | 全域 |
| 1 | ScaledJacobian | ≥0.5 | ≥0.7 | 全域 |
| 2 | EdgeRatio | ≤4 | ≤3 | 核心 |
| 3 | Skew | ≤0.5 | ≤0.3 | 全域 |
| 4 | Taper | ≤0.4 | ≤0.2 | 全域 |
| 5 | Diagonal | ≥0.65 | ≥0.8 | 全域 |
| 6 | Stretch | ≥0.25 | ≥0.5 | 核心 |
| 7 | Condition | ≤8 | ≤4 | 核心 |
| 8 | Shape | ≥0.3 | ≥0.6 | 核心 |
| 9 | Shear | ≥0.3 | ≥0.7 | 全域 |
| 10 | Warpage | ≥0.9 | ≥0.95 | 全域 |
| 11 | MinAngle | ≥45° | ≥60° | 全域 |
| 12 | MaxAngle | ≤135° | ≤120° | 全域 |

`GeneralFailMask` 覆盖全域，包含高长宽比的有意分层。`FSIFailMask` 按最后一列排除四项边界层形状指标。单元的多项失败可重叠，总未达标数按单元去重。

Q1 六面体参考域为 [0,1]³。雅可比行列式对各变量最高二次，在 3×3×3 张量网格上求值后变换为 Bernstein 系数。最小系数为保守下界。下界为正可证整单元为正。下界非正时本流程拒绝发布，是否真的翻转需进一步检查。缩放雅可比取 8 个角点和中心的最小值，与 VTK/Verdict 交叉核验。面翘曲和角度覆盖每个单元的六个面，包括内部共享面。

