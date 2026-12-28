# 四面体细分、截面生成和混合扫掠

在 EONMesh 目录运行以下命令。共形四面体细分输入为原始 Tet4 的 EONMesh 求解包。带有专用棱柱、解剖标签的包须使用对应的专用流程。所有新输出目录都应事先不存在。

## 三种局部加密方式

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
