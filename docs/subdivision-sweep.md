# 四面体细分、截面生成和混合扫掠

在 EONMesh 目录运行以下命令。共形四面体细分输入为原始 Tet4 的 EONMesh 求解包。带有专用棱柱、解剖标签的包须使用对应的专用流程。所有新输出目录都应事先不存在。

## 体单元局部加密与悬挂节点

```sh
python -m eonmesh build examples/regrid-tube.json -o out/base
python - <<'PY'
from eonmesh.partition import _load
import numpy as np
p, t, r, a, labels, _ = _load("out/base")
np.savez("out/tet-errors.npz", error=np.where(np.arange(len(t)) % 16 == 0, 2., 0.),
         nodal=p, cell_density=r)
PY
python -m eonmesh subdivide-tet out/base --fields out/tet-errors.npz -o out/all-edges
python -m eonmesh subdivide-tet-check out/base --fields out/tet-errors.npz out/all-edges
python -m eonmesh subdivide-tet out/base --settings examples/longest-edge.json -o out/longest
python -m eonmesh subdivide-tet-check out/base out/longest
python -m eonmesh hanging-tet out/base --fields out/tet-errors.npz -o out/hanging
python -m eonmesh hanging-tet-check out/base --fields out/tet-errors.npz out/hanging
```

`error` 是按源单元顺序提供的非负指标，例子按编号人为赋值。超过 `refine_above`（默认 1）并属于 `regions`（默认 10 和 20）才标记。可选的 `nodal` 与 `cell_density` 分别是按源节点或单元排列的标量或多列场。前者按父节点线性插值，后者按父单元常值继承。原物理边界和材料界面允许共形二分，只在原三角面上插点，无曲面回投。

| 命令及设置 | 加密和交界处理 | 输出 |
| --- | --- | --- |
| `subdivide-tet` 默认 `method=all_edges` | 六条边同时二分，形成 8 个子单元。中央八面体取最小 Mean Ratio 最优的对角线。只有一条边被二分的邻居直接分为两个单元，其余部分加密的邻居从重心连接按共同规则细分的面 | 共形 `mesh/`，`lineage.npz` 和 `refinement.json` |
| `subdivide-tet` 选择 `method=longest` | 按长度和全局边编号打破平局。沿邻接单元追到对整个关联边星都是最长边的位置，再同步二分。递归传播可能超出最初标记的区域 | 同上，额外检查每轮的传播批次 |
| `hanging-tet` | 只细化标记单元和需要同步的材料界面邻居。每个粗面可邻接 4 个细面，未细化一侧关联的边中点由两端点约束。限单代 | `hanging.vtu`、`boundaries.vtu`、`constraints.npz`、`operators.npz`、`hanging.json`。不发布常规求解包 |

共形命令可省略 `--fields` 以选择全部单元。通过 `--settings` 指定 `levels`（最多 16 代）、`max_edge_m`、`max_batches`、`min_mean_ratio`、`max_cells` 等。原误差标记由子单元继承，边长阈值每代重新计算。检查 `remaining_above_target` 判断代数上限内是否达到边长目标。逐一核对父子体积、细分前后的有向边界和材料标签。报告逐材料积分误差。`node_parents` 每行是一个新增节点的四个等权来源，端点重复表示取中点。`cell_parent` 指向原始单元。所有编号从零开始。

悬挂节点命令须提供 `--fields` 和 `error`。支持 `refine_above`、`regions`、`min_mean_ratio` 和 `max_cells`。从约束文件读取 `masters`、`slaves`、`weights`、`free` 与粗细面对应。算子文件存储 CSR 格式的展开矩阵 P 和单位扩散系数下的约束刚度矩阵 K，后者已经按 Pᵀ K_full P 消元。校验参考线性场的离散扩散通量与物理外表面积分。仅适用于明确支持这些约束的离散流程。

对于已知狭窄通道，可用 [`method=gap` 的测线细化](gap-resolution.md)在锁定流固界面和端口的前提下选择内部边，并逐轮复测。

## 沿折角同步细化流固界面

凹棱两端的长边和很薄的首层相交时，填缝的四面体可能很扁。若允许更新流固两侧的接口，可在铺层之前使用 `subdivide-tet` 的 `wall_crease` 模式。输入是纯 Tet4 网格。只在原始分片平面上插入中点，保留全部原节点坐标。对于必须保留原三角形连接的耦合任务，请直接使用[分区推进](quad-layers.md#凹棱分区与核心重填)。

在仓库根目录安装 `python -m pip install -e ".[surface]" scipy` 后执行以下示例。合成数据只用于检查参考构形上的传递。无需解场时可以省略生成 NPZ 的命令和两处 `--fields`。

```sh
python -m eonmesh build examples/branch-fsi.json -o out/y
python examples/crease_loads.py out/y out/crease-loads.npz
python -m eonmesh subdivide-tet out/y --settings examples/crease-refine.json --fields out/crease-loads.npz -o out/crease-refined
python -m eonmesh subdivide-tet-check out/y out/crease-refined --fields out/crease-loads.npz
python -m eonmesh topology out/crease-refined/mesh --strict
python -m eonmesh quad-layers out/crease-refined/mesh --settings examples/quad-crease.json -o out/crease-layers
python -m eonmesh quad-layers-check out/crease-refined/mesh out/crease-layers
python -m eonmesh mixed-fe out/crease-layers/mixed/volume.vtu --settings examples/mixed-fe-ridge.json -o out/crease-fe
python -m eonmesh mixed-fe-check out/crease-layers/mixed/volume.vtu out/crease-fe
```

工作台选择「血管分叉 · Y 型」，在近壁层工具中先勾选「沿凹棱分区推进并重新填充流体核心」，再勾选「铺层前同步细化流固界面」。工作台初始近壁和混合四面体质量下限为 0.02，命令行示例使用 0.025。如需只做第一阶段，在体网格细分工具中勾选「按壁面折角同步细化」。结果包保留独立的中间网格、节点关系和复核报告。

| 参数 | 含义 |
|---|---|
| `angle_deg`、`side` | 选两面法向夹角大于指定值的内部壁面边。相对于流体侧外法向，`concave` 选择凹棱，`convex` 选择凸棱，`both` 选择两者 |
| `rings` | 0 只细化棱线，1 加入棱线端点的所有壁面邻边，最多扩展 8 圈。每批重新识别折角和邻接关系 |
| `max_edge_m` | 选区中可细化边的长度上限。端口和其他非壁面边界的边始终受保护。报告分别记录受保护边数和选区最长可细化边 |
| `max_batches`、`max_cells`、`min_mean_ratio` | 限制批次、总四面体数和每批最低质量。超限或找不到匹配的折角时停止发布 |

每批按边长降序、全局节点号字典序选取互不占用同一四面体的边。沿每条选中边二分所有相邻单元，流体和固体共用同一个中点。按源单元复核体积，按源三角面复核有向面积，检查所有材料界面及其他边界的朝向和标签。细化后以新的界面为铺层和核心重填的锁定面。

### 位移和载荷

`--fields` 可携带原有的 `nodal` 和 `cell_density`。几何选边时不接收逐单元 `error`。如需界面传递，同时提供下列两个浮点数组。单帧可以省略首维，两者的帧数应相同。

| 数组 | 形状和约定 |
|---|---|
| `wall_displacement_m` | 帧数 × 原壁面节点数 × 3。节点按源网格全局编号升序排列，单位 m |
| `wall_traction_Pa` | 帧数 × 原壁面三角形数 × 3。按源分析结果中标签 3 的面序排列，指作用于流体的笛卡尔面力密度，单位 Pa，每个三角形上取常量 |

在 `lineage.npz` 中，`wall_nodes`、`source_wall_nodes` 为两套壁面的全局节点编号。`wall_boundary_ids`、`source_wall_boundary_ids` 为体网格分析中的面号。`wall_parent` 将每个细面指向其原始面号。`wall_indices` 是原壁面节点表的局部下标，配合 `wall_weights` 表示每行至多三项的 P1 插值矩阵 P。载荷方向采用相反号的转置来维持两侧虚功平衡。

- 输出 `wall_displacement_m` 为细壁面位移 P u。细面继承原三角形面力密度，按面积的三分之一分给各顶点，得到 `wall_force_N`。
- 输出 `source_reaction_N` 为原壁面节点上的反力 −Pᵀ f。逐帧逐腔核对合力、力矩、虚功和直接在粗面上积分得到的节点力，结果存入 `refinement.json` 的 `wall_transfer`。
- 该算子适用于这一嵌套细化关系。独立离散的两套界面可使用 [Mortar](cae-workflows.md#非匹配界面位移与载荷)。后续核心重填会改变流体内部自由度，此处的体场传递只覆盖细化步骤。

### 合成 Y 形分叉结果

在上述示例的一次运行中，6 批二分增加 87 个共用节点，原始 6,200 个四面体变为 6,664 个，壁面三角形从 704 个增至 878 个。选区最长边为 0.22574 mm 以下，逐面有向面积最大相对偏差约 8.0 × 10⁻¹⁶。三帧界面传递中，逐腔检查最大相对残差约 1.2 × 10⁻¹⁶。

在相同的五层和 0.08 mm 总厚度下，878 面全部通过间距验收。38° 候选未通过间距要求，40° 候选低于 0.025 的近壁质量门槛，41.6° 候选通过。配对网格的最低四面体 Mean Ratio 从原分区方案的 0.00469 提高至 0.03098。14,466 个混合单元通过[混合有限元复核](mixed-elements.md)，最难积分的金字塔用到底面 11 阶，通量相对误差约 1.0 × 10⁻¹³。上述门槛是本算例的复现条件。继续将选区边长上限减到 0.21 mm 时，41.6° 候选无法保持全部五层。实际应用应同时核对间距、薄单元、积分和目标物理量。

## 平面截面和三维扫掠

```sh
python -m eonmesh profile-sweep examples/paved-section.json -o out/paved
python -m eonmesh profile-sweep-check out/paved
python -m eonmesh profile-sweep examples/thin-section.json -o out/strip
python -m eonmesh profile-tet examples/paved-section.json -o out/paved-cfd
python -m eonmesh profile-tet-check out/paved-cfd
python -m eonmesh check out/paved-cfd/mesh
```

截面使用毫米，输出坐标使用米。省略 `sweep` 可单独生成 `profile.vtu`。

- 对单个逆时针简单环，`profile.boundary_mm` 指定 3 至 96 个二维角点，末点不要重复首点。可用 `pave_mm` 按顺序指定向内偏置的各圈宽度，要求内层无自交和翻转。此方法保留每圈的角点对应关系，遇到窄颈或前沿相撞时拒绝。
- `method=recursive` 在可见对角线上递归分区，最大化最差角点质量。要求偶数边且存在正向凸四边形分区。`triangles` 用同样方法三角剖分。默认 `pair` 先三角剖分，再在对偶树上选取最多的可合并面，在数量相同时优先总质量更高的方案。用 `pair_min_quality` 筛选合并。残留三角面可保留。`subdivide` 给原来的三角面和四边形增加共享边中点和面心，得到全四边形。质量为每个角两条相邻边的叉积乘 2 除以两边长度平方和，再取最小值。
- 狭长薄面用 `profile.strip` 指定同向的 `lower_mm`、`upper_mm`，按弧长重采样为 `along` 段，然后沿横向插值 `across` 段。`growth` 控制横向分布，`orthogonal=true` 要求最少三段，按离散切向的垂线布置两侧首行。输入折线在重采样点之间的折角可能被平滑，应确保分辨率足够。
- `sweep.stations` 按 `z_mm` 严格递增，可对截面施加正的统一 `scale`、绕原点的 `rotation_deg` 和平面内的 `translate_mm`。`divisions` 指定各段层数。相邻层转角必须小于 180°。三角面形成 Wedge6，四边形形成 Hex8。利用截面相似变换在层间的线性插值，解析检查所有参考坐标处的最小雅可比行列式，积分体积并验证混合面配对。入口、出口和侧壁标签为 1、2 和 3。
- `profile-tet` 从同一输入截面独立生成 CFD 求解包。扭转时双线性侧面通常翘曲。默认 `tet_sides=diagonal` 用单条对角线三角化，并报告体积差。示例用 `center` 在侧面中心增加节点，将体积误差限制在浮点容差内。通过检查仍只表示体积与边界关联满足要求，三角片与双线性侧面的逐点位置可能存在差异。
