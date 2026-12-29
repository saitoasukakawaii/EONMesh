# 网格生成、分区优化与动网格验收

在 EONMesh 目录执行命令。所有输出目录必须是新路径。默认配方继续沿用原有策略。以下示例使用合成几何，阈值用于演示，不代表特定物理算例的精度要求。

```sh
python -m pip install ".[surface,centerline,hex]"
python -m eonmesh build examples/resolution-fsi.json -o out/resolution
python -m eonmesh check out/resolution
python -m eonmesh build examples/branch-resolution-fsi.json -o out/branch
python -m eonmesh topology out/branch --strict
python -m eonmesh build examples/smooth-fsi.json -o out/smooth
```

安装 `.[gui]` 后可在工作台选择「FSI · 狭缝加密与近壁层验收」「分叉 FSI · 层柱方向与覆盖率」「FSI · 锁定界面与条件数平滑」。在质量报告查看固定节点数、移动节点数和分层统计。使用 Tet4 求解器时读取流固 MSH 文件，棱柱和高阶几何请单独核实求解器能力。

## 生成顺序与界面约束

1. 在流固两侧共同使用的原始三角面上分配尺寸，完成细分和可选的共面换边。检查闭合及自交。
2. 向流体内部生成 Wedge6 层并检查碰撞，再用 TetGen 或 Gmsh 5 填充。固定内层公共面和端口轮廓。每个棱柱对应三个 Tet4，保留可核对的索引。
3. 仅对可动节点试移。表面分层配方现在可以使用 `repair`，其全部棱柱节点被固定，包括内层与四面体核心的公共面。用 `regions: [10]` 限定在流体。材料分界、外边界和流固界面坐标及面连接保持不变。
4. 输出前独立重建棱柱、核对物理标签、体积、界面和层厚。失败时不发布该候选目录。

已有的[换连与各向异性优化](spr.md)、[边星细化](parallel-adapt.md)、[分域 MMG](fluid-only-adaptation.md)、[网格间守恒映射](conservative-projection.md)有各自的适用条件。不能将任意改变连接的操作串接到有固定柱索引的网格上。

### 表面尺寸与换边

`geometry.surface_size.proximity.samples_per_gap` 指定希望在对壁距离内分配多少个目标间距，至少为 1。对每个壁面三角形从面心沿内法向发射射线，用 libigl AABB 查询首个非自身交点。端口会遮挡射线。只对不共享顶点、法向大致相对的首个壁面命中生效，`min_cosine` 默认 0.5。两端同时取距离除以目标间距数，与曲率、中心线、最小及最大尺寸合并，再沿边传播增长约束。细分后重新取样。启用该选项后端口接缝本身不触发最小尺寸。

`flip_passes` 可设 0 至 20。每轮仅处理同标签、共面且凸的相邻三角形，按最差三角形质量增益选择互不冲突的换边。新边须满足端点目标尺寸和尺寸增长限制。检查新对角线未被其他面使用。没有移动顶点。统计在 `manifest.json → surface_stages → coplanar_flips`，三角形质量定义为 4√3 × 面积 / 三条边长平方和。配置这些受约束的表面操作时使用 TetGen 或 Gmsh 5。

若狭缝只占面片的一小部分，可选 [`proximity.method=overlap`](surface-gap.md)。在面心射线之外，按两面的法向平分线计算投影重叠区，并检查重叠区内的视线。网格细分与共面换边后重新采样。

有限采样仍可能漏掉亚三角形小孔、受遮挡的细通道和非对向表面。它只控制面网格分辨率，无法保证破口连通、体网格横跨间隙的实际单元数或层间无碰撞。

## 分层验收

表面配方写入 `geometry.boundary_layer.wall_spacing`，中心线 Hex8 配方写入顶层 `wall_spacing`。空对象仅测量。新中心线 Hex8 默认测量，旧版没有分层字段的文件仍可检查。

```json
{
  "min_first_fraction": 0.75,
  "max_first_fraction": 1.1,
  "max_angle_deg": 40,
  "max_growth_error": 0.01,
  "min_coverage": 0.98
}
```

按照有向面环和节点编号从壁面逐层追踪。每个壁面角点由两条相邻边确定单位外法向。用从内层指向外层的步长向量在该法向上的投影计算各层高度，始终以原始壁面为参照。折角两边分别计算。发生分叉、缺层、面环错配、非正投影时直接拒绝。

| 字段 | 口径 |
|---|---|
| `min_first_fraction`、`max_first_fraction` | 法向首层高度与原设计首层高度之比。Wedge6 按减薄前局部目标总厚度及增长率换算 |
| `max_angle_deg` | 各步长相对于该壁面法向的最大夹角 |
| `max_growth_error` | 各相邻层法向高度比除以设计增长率后与 1 的最大绝对差 |
| `min_coverage` | 满足全部已设条件的壁面片数占比下限，默认 1。设为 0 可仅标记超限位置 |

`prisms.json` 或 `quality.json` 中的 `wall_spacing` 同时报告按面数统计的 `face_coverage` 和按面积统计的 `area_coverage`。四边形按 0–2 对角线拆分计面积。用 ParaView 打开 `layered_boundaries.vtu` 或 Hex8 的 `boundaries.vtu`，筛选 `SpacingPass = 0` 查看超限面，1 表示通过，−1 表示非壁面。可按 `MinFirstHeightFraction`、`MaxFirstHeightFraction`、`MaxColumnAngle_deg`、`MaxRelativeGrowthError` 和 `MinNormalThickness_mm` 着色。

[分叉示例](../examples/branch-resolution-fsi.json) 还配置了 `branch_repair.balance_above_deg`。仅当某节点最差入射夹角超过阈值时，才在允许的端口平面或三维空间内优化方向。通过最多 32 步 Frank–Wolfe 迭代求投影法向凸包的近零点，只采用实测最小余弦改善的方向，再执行原有[折叠、减薄和接触检查](branch-repair.md)。设为 0 会尝试所有非正交节点，省略则沿用原方向策略。

## Tet4 解缠和固定连接平滑

显式 Tet4 NPZ 导入可在 `geometry.type = "tet_mesh"` 下配置 `"untangle": {"passes": 5}`。需要 SciPy。保持单元编号和有向连接，锁定边界和材料交界，对无效单元的每个可动顶点求解线性规划，最大化到所有对面的最小有向距离。只有整个邻接星域恢复有效时才移动。没有可行单点移动时失败。原始输入须有一致的面绕向，不能靠顶点换序掩盖错误。结果见 `manifest.json → untangle`。后续可接 `repair`。

[平滑配方](../examples/smooth-fsi.json) 在顶层 `repair` 中选择候选方法和目标。新增选项使用 Python 后端。

| 参数 | 取值 |
|---|---|
| `methods` | 候选列表。邻点均值 `laplacian`、低质量加权对面中心 `quality_weighted`、体积加权单元中心 `volume`、体积加权外接球心 `circumcenter`、Mean Ratio 梯度 `gradient` |
| `objective` | `mean_ratio`、`condition` 或 `skewness`。均以高分为优，正四面体为 1 |
| `target` | 优先尝试低于此分数的单元，不保证全部达到 |
| `max_edge_fraction` | 净位移不超过原始最短邻边的指定倍数，范围 (0, 1] |
| `freeze_edge_ratio` | 最长与最短边之比达到此值时冻结整个单元的节点，下限为 1 |

条件数评分为正四面体到物理单元映射的 3 / Frobenius 条件数。偏斜度评分以正四面体内二面角 θ 为基准，取所有角 α 的 min(α/θ, (180°−α)/(180°−θ))。每个候选均回溯试移，检查原体积下限、最差若干个单元质量的累积和及可选的角度裕量。保留优化前快照和 `repair.json`，可用 `eonmesh check` 复核。固定节点附近的全局最差值可能不变。

### Tet10 几何

```sh
python -m eonmesh quadratic-tet out/smooth -o out/quadratic
python -m eonmesh quadratic-tet-check out/smooth out/quadratic
```

每条边共享一个中间节点。可选 `--prescription targets.npz`，含零基全局端点对 `edges[N,2]` 和目标坐标 `targets_m[N,3]`。在整个单元上检查三次行列式的 Bernstein 下界，必要时细分参考域。设置 `--max-relaxation-m` 后允许失败单元的内部中间节点分步向直边中点回退，默认 0。外表面和材料界面中间节点始终保持用户指定的位置。最终几何还须通过[连续曲面相交检查](curved-contact.md)。输出 `quadratic.vtu` 和 `quadratic.json`。复核时须提供同一份目标文件。该操作保持求解变量阶次不变。

## Hex8 的生成与核心优化

```sh
python -m eonmesh sweep-hex examples/sweep-hex.json -o out/sweep
python -m eonmesh centerline-hex-check out/sweep
```

[扫掠输入](../examples/sweep-hex.json) 在各截面给出四条离散边界曲线，单位 mm。`bottom` 和 `top` 同向从左到右，`left` 和 `right` 同向从下到上。相对边的分段数相同，端点精确重合，各截面网格一一对应。先做 Coons 超限插值，再按 `divisions` 在对应点之间线性扫掠。轴向次序须保证正向体积。单块两端为入口 1、出口 2，侧面为壁面 3。没有额外的近壁层，LayerID 全为 0。检查外表面三角化后的自交、内部面配对及全单元行列式下界，回读时根据配置重建网格。

[中心线生成](centerline-hex.md) 可用 `min_offset_fraction` 在内部偏移面和整列校正时限制法向厚度损失。另可增加 `core_smoothing`。在固定边界和层柱的前提下，先尝试恢复正行列式下界，再全局尝试邻点及体积加权移点，最后重点处理低于 `target` 的星域。对有效星域，仅接受最差角点缩放雅可比与最差归一化条件数评分均不下降且合计评分提高的候选。若目标不可达，最终仍按 `min_scaled_jacobian` 和全域正下界验收。需要支持 C++17 的编译器。

### 多标签体素

```sh
python -m eonmesh voxel-hex image.npz -o out/voxels
```

NPZ 包含整数三维数组 `labels_zyx`、XYZ 顺序的 `spacing_mm`、首个体素中心 `origin_mm` 和以各轴方向为列的右手正交矩阵 `direction[3,3]`。0 为背景，正标签原样写入 `RegionID`。每个非背景体素生成一个直边 Hex8。材料共享节点及四边形面，界面只存一次，法向由小标签指向大标签，外表面的 `OtherRegion` 为 0。检查每个角点相邻非空和空八分体的面连通性，并逐材料排查非流形接触。不会平滑阶梯边界，不能自动指定血管入口和出口。

## 给定位移的动网格

需要 SciPy。以下例子让共形流固界面沿 z 方向移动 10 μm 后回到初始位置。未指定的外表面和界面节点保持固定。输入 `node_ids` 对应参考 `volume.vtu` 零基点号，`displacement_m[帧,节点,3]` 为相对参考坐标的绝对位移。

```sh
python - <<'PY'
import meshio
import numpy as np
s = meshio.read("out/smooth/boundaries.vtu")
wall = s.cells[0].data[s.cell_data["BoundaryID"][0] == 3]
ids = s.point_data["VolumeNodeID"][np.unique(wall)] - 1
d = np.zeros((2, len(ids), 3))
d[0, :, 2] = 1e-5
np.savez("out/motion.npz", node_ids=ids, displacement_m=d)
PY
python -m eonmesh move-tet out/smooth out/motion.npz --method elasticity -o out/motion
python -m eonmesh move-tet-check out/smooth out/motion.npz out/motion
```

`spring` 使用边长倒数加权，`diffusion` 为默认 P1 调和延拓，`elasticity` 为各向同性小应变线弹性延拓，`rbf` 为带仿射项的三次径向基插值，按材料和面连通区分别计算，每个有内部自由节点的区域控制点上限 3000。相邻帧间按节点直线运动，包含从参考位置到第一帧的区间。求每个 Tet4 体积比三次多项式的端点及内部驻点最小值。低于 `--min-jacobian`（默认 0.01）时整批不发布。`--min-mean-ratio` 仅对各帧终点评估。输出逐帧 VTU 与 `motion.json`。每个区间还要通过[连续表面分离与体积守恒检查](swept-motion.md)。未进行物理解算、变拓扑重划或状态传递。

## 分方向离散误差比较

```sh
python -m eonmesh mesh-study examples/directional-study.json --strict
```

[比较输入](../examples/directional-study.json) 是合成数据，只示范格式。可提供 `tangential`、`normal`、`core` 中任一或多个网格族，每族至少三档，细化时只改变对应方向的间距并增加单元数。使用相同几何标识、边界条件标识、时间步、求解容差及同一种周期最低质量口径。程序检查声明的一致性，无法从标识验证求解过程。

每个量的允许差为绝对容差加相对容差乘以该族最细观测值的绝对值。参考值为零时相对误差输出 null。至少一个非最细档和其后的各档都满足所有阈值，才判该方向通过。启用 `--strict` 时不满足要求返回非零退出码。压降、各分支流量、TAWSS、OSI 和壁位移可分别设容差。`eonmesh.mesh_study.shear_cycle` 用含起止点的非等间距时间序列做梯形积分，零剪切时用有效性掩码标记 OSI 未定义。最细计算结果不能当作解析解。

## 初始版本的范围

后续版本已加入[小缺口包裹、曲面重构、棱柱定向自适应、动网格重划、综合四面体优化与求解试验](cae-workflows.md)和[分叉凹棱、阶梯减层与加权条件数优化](adaptive-front.md)。

初始版本选取审查文档中适用于血管连续有限元、界面交接与网格质量控制的公开方法。没有复刻全部商业软件后端，没有实现任意 CAD 自动分块、通用包裹、裁切多面体核心或商业产品的专有算法。未涉及六面体局部拓扑重构、Hex8 TMOP 优化器、六面体奇异边网络优化、自适应 O-grid 分块重构、非线性超弹性优化、Winslow 椭圆网格优化、Hex8 多重网格优化。
