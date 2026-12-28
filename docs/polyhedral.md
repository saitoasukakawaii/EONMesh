# 多面体、裁切与规则核心

以下示例从一个已分域、边界已标记的共形 Tet4 包出发，坐标和所有裁切尺寸都用米。新建输出目录，程序写完回读后才发布。每个检查命令会用原始输入和归档参数重新计算，核对连接、数值和文件清单。

```sh
python -m pip install '.[surface]' scipy
python -m eonmesh build examples/regrid-tube.json -o out/source
python -m eonmesh dual-poly out/source --split-nonconvex -o out/dual
python -m eonmesh dual-poly-check out/source out/dual
python -m eonmesh cut-volume out/source --settings examples/cut-grid.json -o out/grid
python -m eonmesh cut-volume-check out/source out/grid
python -m eonmesh cut-volume out/source --settings examples/cut-voronoi.json -o out/sites
python -m eonmesh cut-volume-check out/source out/sites
python -m eonmesh cut-volume out/source --settings examples/octree.json -o out/tree
python -m eonmesh cut-volume-check out/source out/tree
```

## 选用哪条路线

| 路线 | 构造和限制 | 定位数据 |
|---|---|---|
| `dual-poly` | 连接原顶点、边中点、面重心和体重心。每个原顶点在不同材料中各有独立对偶体。可选 `--split-nonconvex` 把凹单元拆成角部小块，按共面面积尝试合并，只接受仍满足全部支撑半空间的组合 | `mapping.npz` 中的 `tet_corner_to_dual`、`source_node` |
| `cartesian` | 按 `origin_m`、标量或三分量 `spacing_m` 裁切。可给 `merge_below_fraction` 合并小体积分数单元，限制在同材料和共面邻居，最终仍达不到门槛则停止 | `GridIJK`、`VolumeFraction`、`RegularCore`，跨格合并另有 `BoxCount` 和 `fragment_grid_ijk` |
| `octree` | 由根立方体按需递归切分，删除空子格，按占用叶格之间的面邻接补到 2∶1 平衡。粗侧共享面跟随细侧的切分，相关边传播同一断点。支持多级球形加密区 | 以各自 `Depth` 解读 `GridIJK`，查看 `octree.by_depth`、`balance_passes` 和最大层级差 |
| `voronoi` | 以 `sites_m` 中的种子建立三维最近点分区，用等距平面裁切每个源四面体。报告无占用单元的种子 | `SiteID` 从 0 开始，连通分量或材料不同可产生相同种子编号 |

八叉树用 `octree.origin_m` 和 `size_m` 指定包住全部节点的根立方体。全域至少达到 `min_depth`。与指定 `tags` 的面相交的片段加密到 `boundary_depth`，空列表涵盖全部外表面和材料界面。`zones` 中每个球给出 `center_m`、`radius_m` 和 `depth`。多个要求取较深者，`max_depth` 上限为 12。单个叶格可含多个材料或同材料多个独立分量。

裁切默认只合并同分区、同材料、面连通的片段。出现带孔等不适合作为单个拓扑球的组合时保留片段，见 `rejected_merges`。设置 `combine: false` 可在均匀网格或 Voronoi 下保留全部原始裁切片段。`simplify_traces: true` 尝试合并同标签、同邻居的共面凸面片，保留相邻多边形需要的边断点。它可能改变边界面编号和三角形划分。要求原面逐片匹配时应保留原网格并另行核对界面传递。可设 `max_fragments`、`max_plane_tests`、`max_cells` 和 `min_volume_m3` 限制开销及极小单元。

## 场量和几何验收

`dual-poly`、`cut-volume` 及对应检查命令均可加相同的 `--fields fields.npz`。按源包全局节点或单元顺序给出 `nodal` 或 `cell_density`，也可两者同时提供。每个数组可以是标量向量或二维多列。按片段体积和一阶矩积分，输出单元均值 `MaterialP1` 和 `DensityP0`。查看报告中的 `regional_integral_error`。裁切另存 `fragments.npz`，其中 `original`、`cell`、`fragment_volumes`、`fragment_centroids` 给出了源到目标的交叠关系。

用 ParaView 打开 `polyhedra.vtu` 和 `boundaries.vtu`。体文件按顶点数分块，读回时按 `PolyID` 对齐。边界显示三角面以 `FaceID` 对应真实多边形。含共线断点时优先选择最小三角形质量最高的扇形剖分，必要时给显示面添加中心点。

`polyhedra.npz` 保存精确的面环。`face_offsets[i]:face_offsets[i+1]` 索引 `face_nodes`，朝向由 `owner` 指向 `neighbor`，外表面的邻居为 -1。检查包括边成对闭合、邻面反向、分域体积和一阶矩、边界标签面积和方向、裁切双向覆盖。允许凹多面体，检查 `nonconvex`。多面体文件供几何分析和有限体积接口开发使用，未接入 EONSim 多面体求解。

## 保留核心或生成求解用四面体

```sh
python -m eonmesh cartesian-core out/source --settings examples/fitted-grid.json -o out/core
python -m eonmesh cartesian-core-check out/source out/core
python -m eonmesh fit-tet out/source --settings examples/octree.json -o out/fitted
python -m eonmesh fit-tet-check out/source out/fitted
python -m eonmesh check out/fitted/mesh
```

`cartesian-core` 保留均匀网格或八叉树中具有六个完整四边形面且不触及物理标签的内部规则盒。用 Pyramid5 对接规则核心的完整四边面，其余空间以 Tet4 填充。没有可保留核心时会停止。输出 `volume.vtu`、`boundaries.vtu` 和 `fill.json`。`fit-tet` 在整个裁切域生成共享三角面的 Tet4，另写标准 `mesh/` 包。两种填充均要求单元有可见整个边界的内点。先试体积重心，必要时求最大内切裕量。每个共享面只剖分一次，按原裁切单元核对体积。

可选的 `fit.improve_below` 触发内部扇形中心的局部最差 Mean Ratio 优化，锁定共享面和金字塔顶点。对每个中心只接受最差值提高的试移，均值可能下降。查看 `improvement` 中的前后均值和 `min_tet_mean_ratio`。`fit.min_mean_ratio` 是发布前的硬门槛。以上两个参数只用于填充命令。

## 固定空间背景上的运动边界

在上述 `out/source` 示例上创建两帧往复运动。位移相对初始坐标，边界节点编号取自同一源包。

```sh
python - <<'PY'
import numpy as np
from eonmesh.partition import _load
p,t,r,a,_,_ = _load("out/source")
ids = np.unique(a.faces)
u = np.zeros((2, len(ids), 3))
u[0] = p[ids] * [-0.15, 0.09, 0.09]
np.savez("out/motion.npz", node_ids=ids, displacement_m=u, time_s=[0.1,0.2],
         nodal=p, cell_density=r)
PY
python -m eonmesh moving-cut out/source out/motion.npz --settings examples/moving-cut.json -o out/recut
python -m eonmesh moving-cut-check out/source out/motion.npz out/recut
```

`background` 使用裁切配置。每帧先检查给定位移延拓的扫掠雅可比，再重切该时刻的共形源网格。`cell_density` 按体积变化修正后积分，逐材料核对相对初始帧的总量，`nodal` 随材料点移动。用 `recut.pvd` 浏览各帧，`recut.json` 查看小单元合并计数和质量误差。该过程只处理给定运动和场映射，不计算流体通量或流固反馈。

## 在对偶多面体上处理短边与正交性

```sh
python -m eonmesh dual-poly out/source --settings examples/dual-improve.json -o out/improved
python -m eonmesh dual-poly-check out/source out/improved
```

`optimization` 在初始对偶体积、形心和标签核对通过后执行。按边长与两端邻边均长中较大值的比值筛选实际多边形边。锁定外表面与材料面所有顶点。用每个多面体内部的固定核点和面三角形形成四面体扇。合并前检查单纯复形的链接条件、剩余锥体正体积、单次流出比例和累计体积变化。改变形状的内部四边形改用共形三角面，未涉及的多边形维持原连接。优化要求每个单元都有正的可见核，必要时先启用 `split_nonconvex`。默认保留既有凸单元的凸性。显式切分凹单元时强制开启此检查。

`cosine_target` 用于优化面法向与相邻单元形心连线的夹角。`required_min_cosine` 是最终验收阈值。每步使用扫过四面体的一阶矩更新形心，同时检查所有受影响单元的其他面。单元体积和形心由最后的多面体重新积分。短管示例合并了 80 条短边，314 个物理边界和界面节点锁定，正交余弦非正的面从 24 个降至 0，最小值从 −0.07950 增至 0.07585。四面体扇最小 Mean Ratio 从 0.02828 增至 0.04039。面三角形质量第 5 百分位从 0.34395 下降到 0.29377。保留 74 个星形凹单元，需凸单元时使用 `--split-nonconvex` 并重新检查质量。

加 `--fields` 后，先按原始对偶分区积分。每个事件使用 `adjustment.npz` 中记录的有向扫掠体积和形心转移场量。分片常量使用上游平均值。线性节点场先按源 Tet4 梯度作体积加权，再用扫过区域形心重构，按材料范围限制高阶修正。保持分域总量、常数和全局仿射场。一般分片线性场经过多次重构后存在近似误差。与原始四面体角点的对应仅描述初始对偶，见 `mapping.npz` 的 `initial_tet_corner_to_dual`。

## 自动 Voronoi 布点

```sh
python -m eonmesh cut-volume out/source --settings examples/cut-lloyd.json -o out/lloyd
python -m eonmesh cut-volume-check out/source out/lloyd
```

`site_count` 和 `sites_m` 二选一。给出数量时，在源四面体重心上按加权最远点依次选择种子。可用 `lloyd.locked` 固定从零开始的种子下标。对裁切片段按体积和一阶矩积分，迭代移向加权重心。`region_weights` 可按材料设置正权重。还可在 `--fields` 中按源单元顺序提供正的一维 `site_weight`，与材料权重相乘。权重只影响布点，场量积分仍按几何体积计算。

每轮复查所有源单元的体积覆盖与加权均方距离，平面测试次数按所有轮次累计。`relative_tolerance` 相对于源包围盒最长边，检查所有活动种子与加权重心间的最大距离。`require_convergence` 开启时未达到容差会拒绝发布。短管示例的 12 个种子在第 34 轮达标，加权均方距离下降 24.19%。得到 24 个材料多面体。最终种子、加权重心和几何体积保存在 `fragments.npz`。凹域中重心可能位于材料外部，空的活动种子会触发错误。
