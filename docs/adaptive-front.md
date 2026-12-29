# 分叉凹棱、局部减层与四面体优化

在 EONMesh 根目录安装 `python -m pip install ".[surface,centerline]"`。示例使用合成几何和毫米输入，网格包坐标用米。每次生成选择新目录。

```sh
python -m eonmesh build examples/branch-front-fsi.json -o out/branch-front
python -m eonmesh check out/branch-front
python -m eonmesh topology out/branch-front --strict
python -m eonmesh build examples/branch-tips-fsi.json -o out/tips
python -m eonmesh build examples/branch-advanced-fsi.json -o out/advanced
python -m eonmesh check out/advanced
python -m eonmesh topology out/advanced --strict
python -m eonmesh build examples/stair-fsi.json -o out/stair
python -m eonmesh build examples/wcn-fsi.json -o out/wcn
```

## 近壁层

在 `geometry.type = surface` 的 `boundary_layer` 中加入 `adaptive_front` 对象即可启用。该模式与 `feedback_guard`、`clearance_guard`、`branch_repair` 互斥，旧配方行为不变。

| 参数 | 默认 | 含义 |
|---|---:|---|
| min_layers | 1 | 每根层柱必须保留的最少层数 |
| max_retries | 16 | 发生碰撞或折叠后，最多重新推进的轮数 |
| min_full_coverage | 0 | 仍有全部指定层数的壁面三角形比例下限。单独检查 `wall_spacing.min_coverage` |
| split_above_deg | 180 | 两面法向夹角超过此值的凹棱允许分开推进。180 关闭 |
| tip_angle_deg | 关闭 | 对凹棱端点尝试三个扇区的联合推进，须启用 split_above_deg，角度小于 90° |
| balance_above_deg | 30 | 最大入射偏角超过此值时尝试改善最差角 |
| local_limits | [] | 局部层数上限列表。每项给出 `center` 三坐标、`radius` 和 `layers` |

原始壁面与端口轮廓保持不动，尖锐凹棱内部的节点可以在两侧使用独立方向，棱端默认共享方向。中间空间使用金字塔与四面体填充。尖棱需构成单链或闭环，交叉和端口处无法构造的分裂会被拒绝。端点周围的面仍可能有较大偏角。首层尖端过渡处使用三角面消除共切的退化金字塔，部分原始柱体被转换为混合过渡单元。

启用 `tip_angle_deg` 时，先检查是否有同一个单位方向满足端点全部面法向的角度限制。三个或更多面即使逐对相容也可能无法同时达标。若未找到共同方向，在不接触端口的凹棱端点枚举三个连续扇区。联合计算三根新层柱和两根相邻层柱的单位方向，检查各面入射角、张开方向、整段高度和端点过渡体积。通过额外的角度余量扩大过窄的缝隙。共用壁面顶点，分离的是离开壁面之后的点。封闭扇区中心与收尾段时优先寻找已有可见角点，再考虑插入内部点。找不到合适分区时保留共用方向，最终由 `wall_spacing` 判断能否发布。

碰撞检查使用确定性面序选择相交对，局部逐次减少受影响节点的最深一层。相邻节点层数最多相差 1，分开的凹棱两侧保持同步。已有层的实际推进距离不重新分配。三角面三个角同时推进产生 Wedge6，两个角推进产生 Pyramid5，一个角推进产生 Tet4。每个四边形侧面在配套 Tet4 网格中使用统一对角线。若预算、最少层数、覆盖率、正雅可比或几何约束不能满足，终止该候选。

`prisms.json` 的 `adaptive_front` 记录重试原因、减层节点、完整层覆盖率和各层数的节点数。启用 `wall_spacing` 时，`layered_boundaries.vtu` 可按 `MinLayerCount`、`MaxLayerCount`、`MinFirstHeightFraction`、`MaxColumnAngle_deg` 和 `SpacingPass` 筛选。厚度和增长率只统计实际存在的角点区段，完整层覆盖率单独计算。`layered.vtu` 的 Pyramid5 雅可比字段给出扣除锥尖因子的行列式下界。Tet4 求解器读取常规流固 MSH。读取混合网格前核对求解器单元支持。

`check` 从 `fluid_prisms.npz` 中的带标签源表面重建所有层、过渡和公共面，验证核心面方向、体积、层节点坐标及混合单元分解。它无需再次调用体网格生成器。离散层面接触检查不等同于任意连续曲面全局相交证明。

如需从已有纯四面体包出发，比较多个端点角、保留固体并构造四边形内部层面，参见[凹棱分区与核心重填](quad-layers.md#凹棱分区与核心重填)。

## 前沿布点与核心优化

在 TetGen 表面配方的 `geometry.front_points` 下配置。由锁定的三角面心沿内法向分轮放置内部点，有棱柱时从最内侧表面开始。每一轮用以推进段为直径的球检查与原表面的净距，排除过近点，优先保留局部小尺寸点。向 TetGen 提交合并点集后，核对每个新增点都进入实际四面体，并检查源面坐标、连接与标签。随后启用的核心优化仍可能调整内部点。

- `tags` 选定起始面，默认所有面。局部尺度取三条边的平均长度，可用 `min_size`、`max_size` 按配方长度单位限幅。
- `layers` 是布点轮数，`growth` 控制每轮尺度增长。默认步长、最小点间距、表面净距分别为局部尺度的 0.7、0.65、0.4 倍，对应 `height_fraction`、`spacing_fraction`、`clearance_fraction`。种子按轮次实际筛选，生成的核心单元均为四面体。
- `min_points`、`max_points` 控制下限和预算。查看 `manifest.json` 的 `surface_stages.front_points` 中每轮候选、净距、间隔及采用数量。

`geometry.core_improve` 和 `improve-tet` 的 `operations` 可组合以下操作。默认顺序保留 `collapse`、`flip`、`smooth`、`insert`。可显式加入下列方法。

| 操作 | 方法 |
|---|---|
| `front` | 从差单元的受保护面向内生成候选点，逐面扩展到候选点可见的同材料空腔，结合外接球筛选邻居，再用新点连接空腔外表面 |
| `ring` | 处理 4–12 个四面体围成的内部边环。检查单周绕向，动态规划选择最差 Mean Ratio 高且均值不降低的环多边形剖分 |
| `cavity` | 从差单元附近的内部边和共面邻居扩展，按有向三角面逐步匹配替代四面体。每次空腔最多 9 个顶点、10 个原始四面体，搜索受预算限制 |

局部候选核对有向外壳、正体积、最差质量及均值。每个阶段再次核对各材料体积、最低值、第五百分位和平均值，以及逐面标签和原始边界点身份。`target` 默认为停止搜索的目标，`require_target: true` 将其变为发布门槛。核心约束只作用于层内侧，不能由核心最小值推断近壁或固体区质量。

### 合成分叉示例

下表是同一分叉表面在本机的复现实测。三版有相同的 3,334 个流固界面三角形，坐标和连接逐面相同。近壁验收均按最大偏角 40°、法向首层不低于设计值的 75%、相对增长率误差不超过 1% 计算。高分辨率版还要求整个核心区达到 0.18。

| 配方 | Tet4 总数 | 达标壁面 | 最大偏角 | 核心最低 Mean Ratio | 全网最低 Mean Ratio |
|---|---:|---:|---:|---:|---:|
| branch-front-fsi | 48,357 | 3,322 | 54.22° | 未单列 | 0.07186 |
| branch-tips-fsi | 48,492 | 3,334 | 39.84° | 0.16948 | 0.07458 |
| branch-advanced-fsi | 66,777 | 3,334 | 39.84° | 0.18370 | 0.07458 |

核心区采用多种构造时，先按求解目标决定是否需要较细的版本。质量阈值通过和[混合单元仿射场检验](mixed-elements.md)都不能替代网格收敛研究。

## 加权条件数与组合平滑

`repair.objective = "wcn"` 使用指定正定矩阵 M 的 Cholesky 分解 M = LLᵀ。把四面体局部坐标按行右乘 L，去质心得到 Y。归一化条件数 κ = ‖Y‖F ‖Y⁺‖F / 3。形状评分为 1/κ，数值越高越好。局部目标是降低 κ 的 p 次幂平均值的 p 次方根。该实现使用公开的几何目标和解析梯度，未假定与某商业产品的内部算法一致。

- `wcn.metric` 默认为单位矩阵，可指定一个全局 3×3 对称正定矩阵。沿轴向希望边长为横向的两倍时，可取轴向权重 0.25。
- `wcn.power` 在 1–32 之间，默认 4。数值越大越强调较差单元。
- `wcn.min_dihedral_deg`、`wcn.max_dihedral_deg` 默认 0 和 180，均为默认值时选取全部单元。另有指定时仅考虑输入网格二面角越界单元所涉及的节点。材料、边界、长宽比、已有层柱和移动半径限制继续有效。
- `methods` 新增 `wcn` 的下降方向以及 `equipotential` 的局部离散调和解。后者固定锁定节点及第二圈外缘，解第一圈自由节点与中心的单位电导图方程，只试移中心。超过 128 个局部未知节点或缺少固定边界时跳过。
- `blend_weights` 与 `methods` 一一对应，指定正权重后试移组合目标。若有分量不可用则跳过此次组合。省略时分别试移，选择改善最大的一项。

`repair.json` 中的 `wcn` 记录入选单元数、优化前后的幂平均值。接受的节点移动仍须满足逐材料体积、原始平均比质量分布及可选角度约束。
