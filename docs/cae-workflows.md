# 曲面、棱柱层、四面体、动网格和 FSI 收敛试验

在 EONMesh 目录安装 `python -m pip install ".[surface,centerline]"`。下文的相对路径从该目录开始。新建目录发布输出，已存在的目录不会被覆盖。几何配方使用声明的单位，求解器、场文件和位移输入使用 SI。

## 曲面重构和小缺口包裹

```sh
python -m eonmesh build examples/wrapped-lumen.json -o out/wrapped
python -m eonmesh build examples/remesh-fsi.json -o out/remeshed
python -m eonmesh build examples/branch-remesh-fsi.json -o out/remeshed-branch
python -m eonmesh topology out/remeshed-branch --strict
```

- 在 `geometry.wrapper` 指定 `seed`、`spacing`、`max_gap`、`max_deviation`。输入须为可定向、边和点邻域流形、单连通分量的三角面。每个开口必须明确列在物理端口 `ports` 或允许闭合的小孔 `seal_openings`。示例的开口 2 是人为破损。开口包围盒对角线超出 `max_gap` 时拒绝。可用标记面输入已有的平面端口。
- 沿端口向外临时延长，使用到三角面的距离构造笛卡尔阻隔带，宽度取 0.875 倍格距和半个最大缺口的较大者。从内部种子六邻域填充，遇到外框则拒绝。由距离场提取封闭等值面，按原端口平面裁剪，回投壁面，端口边缘只允许平面内回投。经检查后才接受。默认最多 300 万个栅格点，适用于小型模型，狭窄区域应按最细尺度选择格距。
- `channels` 中每一项给出一条必须保留的 `points` 折线和 `radius`。用采样最小净距减去半个最大采样步长给出沿线净距下界，并检查连通性和内部位置。禁止穿过原有壁面来开辟通道。用 `outside` 标出必须位于外部的探针。默认 `max_port_area_change` 为 0.15。在包裹壁面和原始含孔壁面之间双向检查几何偏差。报告保存在 `manifest.json → surface_stages → wrapper`。无法根据影像自动判定某个破口的物理意义。
- `geometry.surface_size.remesh` 在共形细分后试行短边折叠、同标签换边和切向松弛回投。必须给出 `max_deviation`。可调 `passes`、`collapse_below`（边长与目标长度之比）、`flip`、`relaxation`、`feature_angle_deg`、`max_normal_deg`、`max_volume_change` 和 `min_operations`。用 `protect` 数组指定中心 `center` 和半径 `radius`，额外固定原有节点。端口和特征线自动锁定。折叠遵守三角面链接条件。每批检查双向最大距离上界、面心法向角、体积变化和尺寸限制，执行闭合、绕向及自交检查。失败时减小批量或回退。
- 若同时启用包裹和曲面重构，重构的参考面为已经通过包裹检查的表面。要直接核查原始输入到最终求解器网格的偏差，可用 [`geometry.surface_fidelity`](surface-fidelity.md) 逐标签限制距离和面积变化。

### 核查整片三角面的距离

包裹与重构均自动在两张壁面之间检查连续距离，开口边缘计入，端口盖面另行检查。每次尝试将源三角形的三个角点映射到同一张目标三角形内。对任意内部点，沿用它在源面上的重心权重就能在目标面构造对应点。由三角不等式，三对角点距离的最大值给出整片的距离上界。若上界过大，沿投影边切开或四等分，再检查各子片。所有已接受子片的最大上界覆盖整个方向。任一方向发现超差或耗尽预算仍无法通过，当前候选就会被拒绝。

在 `wrapper` 或 `remesh` 中可增设 `"distance_bound": {"max_uncertainty": 0.001, "max_depth": 20, "max_patches": 3000000}`。长度沿用配方单位。默认只核对 `max_deviation`，指定 `max_uncertainty` 后还约束每个方向的上界与实测最大值之差。每方向单独计数，深度默认 20，允许 0 到 36，含根面在内默认最多 300 万片。使用浮点数和局部坐标，允许的舍入余量为两张壁面联合包围盒最长边的 10⁻¹²。极细面和接近限值的模型可能需要更高预算。

在 `surface_stages` 的相应阶段中，`to_input` 从新壁面指向参考壁面，`from_input` 反向。两方向分别取最大实测值和最大上界，可得到对称 Hausdorff 距离的数值区间。各字段的含义如下。

| 字段 | 用法 |
| --- | --- |
| `distance` | 原始三角形的顶点、三边中点和面心共七点的最大采样距离，便于和旧结果对照 |
| `witness` | 加入子片测点之后找到的最大距离、两端坐标和两侧从零起算的壁面三角形序号 |
| `distance_upper_bound` | 全方向距离上界，用于接受或拒绝变更 |
| `roundoff_allowance` | 允许的浮点余量，结果不包含严格区间算术证明 |
| `normal_angle_deg` | 源面心与目标最近三角形的最大法向夹角采样值，单位为度 |
| `patches`、`deepest_subdivision` | 本方向访问的总片数与最深层数，根面为第 0 层 |

例如 `remesh-fsi.json` 允许 0.02 mm 偏差，要求区间宽度不超过 0.0001 mm。一次直管重构从原壁面指向新壁面的七点采样接近零。进一步细分测得约 0.004204 mm，上界约 0.004264 mm。这个例子说明单看原始采样可能低估局部变形。

## 棱柱方向自适应

```sh
python -m eonmesh build examples/resolution-fsi.json -o out/base
python - <<'PY'
import meshio
import numpy as np
b = meshio.read("out/base/boundaries.vtu")
wall = b.cells_dict["triangle"][b.cell_data_dict["BoundaryID"]["triangle"] == 3]
centers = b.points[wall].mean(axis=1) * 1000
normal = np.select([centers[:, 0] < 1.5, centers[:, 0] > 3.5], [2., 0.], default=.5)
tangential = np.where(centers[:, 1] > .7, 2., 0.)
np.savez("out/errors.npz", normal=normal, tangential=tangential)
PY
python -m eonmesh adapt-prisms out/base out/errors.npz -o out/graded
python -m eonmesh check out/graded/mesh
```

示例指标按位置人为指定。实际使用时提供每个原始壁面三角形的非负误差指标，以 `boundaries.vtu` 内 `BoundaryID=3` 的顺序排列。两列任选其一。默认大于 1 请求加密，小于 0.25 请求粗化。通过 `--settings` 指定 `refine_above`、`coarsen_below`、`min_layers`、`max_layers`、`max_operations`、`max_edge_length` 和 `min_design_coverage`。

切向优先选择高误差长边，对两侧同步二分。低误差区只折叠满足拓扑、平面和质量约束的短边。法向以节点相邻面中的最大误差决定增减，传播分层约束使相邻层数相差至多 1。通过 `adaptive_front.counts` 按壁面顶点 XYZ 字典序指定层数，`redistribute=true` 把名义总厚度重新分配到目标层数。碰撞引起的额外减层会缩小总厚度，默认要求 100% 设计覆盖率。见[局部减层与过渡](adaptive-front.md)。

支持 `type=surface` 的已有棱柱包。操作从已验证的壁面重新生成分层、端口网格、核心和可选固体壁。重新计算层柱方向。使用离散减层策略重新评估碰撞，原有固定层数压缩操作不复用。检查 `adaptation.json` 和新网格的 `prisms.json`。新旧体节点编号不保证对应，未自动迁移求解变量。

## 四面体综合优化

```sh
python -m eonmesh build examples/wcn-fsi.json -o out/wcn
python -m eonmesh improve-tet out/wcn -o out/improved
python -m eonmesh improve-tet-check out/wcn out/improved
python -m eonmesh build examples/core-improve-fsi.json -o out/optimized-core
```

独立命令接受纯 Tet4 包，输出 `mesh/`、`improvement.json` 和可重建的 NPZ。已有专用棱柱元数据时，在原表面配方的 `geometry.core_improve` 配置同样的选项，先改善核心再附着分层。命令的 `--settings` 接受 JSON 文件。默认循环 `collapse`、`flip`、`smooth`、`insert`，可用 `operations` 改顺序。默认目标 0.45，最多 2 轮、每阶段 12 个操作。通过 `target`、`passes`、`max_edits`、`floor` 和 `search` 调节。折叠长度上限为低质量单元边长中位数乘 `collapse_fraction`，默认 0.5。折叠为 5 万单元以下的参考实现。翻转包括 2↔3 和凸腔 4↔4。插点二分完整的内部边星。可在 `smoothing` 中指定[加权条件数和组合平滑](adaptive-front.md)。

每阶段复查定向边界、材料体积和各区域 Mean Ratio 最小值、第 5 百分位与均值。不满足要求就放弃该阶段。没有可接受的操作时停止，检查 `target_reached` 判断是否达到期望质量。

## 给定位移下的自动重划

```sh
python -m eonmesh build examples/regrid-tube.json -o out/moving
python - <<'PY'
from eonmesh.partition import _load
import numpy as np
p, _, r, a, _, _ = _load("out/moving")
ids = np.unique(a.faces)
d = np.zeros((2, len(ids), 3))
d[0, :, 0] = -.6 * p[ids, 0]
np.savez("out/move.npz", node_ids=ids, displacement_m=d, nodal=p, cell_density=np.where(r == 10, 1., 2.))
PY
python -m eonmesh regrid-tet out/moving out/move.npz --settings examples/regrid-controls.json -o out/moved
python -m eonmesh regrid-tet-check out/moving out/move.npz out/moved
```

`node_ids` 为输入包中属于边界或材料界面的零基全局节点号。`displacement_m` 形状为 (帧数, 指定节点数, 3)，相对本次输入坐标，其他边界点固定。整步失败则缩短步长，在有效构形尝试局部四面体翻转或分材料 TetGen 重划，再继续剩余运动。每次重划后用新单元体积作为下一段雅可比基准。逐段解析检查体积比极小值，并核对[连续表面分离与体积守恒](swept-motion.md)。Mean Ratio 在子步终点验收。默认 `remesher=auto` 先尝试局部重划。也可选 `local` 或 `tetgen`。超出 `max_halvings`、`max_remeshes`、`max_cells` 或 `max_pairs` 时拒绝发布。

双腔网格会逐腔重划、锁定受控面并核对积分，见[独立双腔与续算](dual-lumen.md)。

可选 `nodal` 代表连续节点材料量，随节点移动。可选 `cell_density` 表示单位当前体积的材料量，运动时按新旧体积比更新。均可用多列表示多个分量或历史层。重划时按同一当前构形求交，节点场做固定边界与分材料积分约束的 P1 投影，单元场按重叠体积保守转移。输出 `state.npz`、每帧 VTU、末帧求解网格 `mesh/` 和 `motion.json`。继续给定位移时可以上次输出目录为源，使用末帧新编号，自动读取保留的两种场。该流程未执行耦合物理方程或生成原生求解器检查点。已有原生检查点的非嵌套转移另见[求解器导入说明](nonnested-native-import.md)。

## 实际求解与方向收敛比较

研究完成后可用 [`--extend-from` 追加更细的层级并生成收敛趋势图](study-trends.md)。对单个算例可另做[逐腔几何守恒与网格误差复查](ale-balance.md)。

```sh
python -m eonmesh mesh-study-run examples/fsi-study.json --solver /path/to/eonsim -o out/study
python -m eonmesh mesh-study-check out/study
python -m eonmesh mesh-study out/study/observations.json --strict
```

使用本地单进程 EONSim 可执行文件。按每个配方创建分区，执行固定步长 FSI，要求每步输出完整的流固 VTU。对最后一个周期含首尾的所有时间点，按减去位移后的参考坐标匹配单元连接与界面迹。压降为入口和全部出口的面积加权压力差，逐出口积分当前速度法向通量，再沿时间用梯形积分求平均。壁面位移取周期最大值，质量取时间帧的流固最差 Mean Ratio。另记录线性插值路径最小体积比及最大质量守恒残差。可用 `max_stage_mass_residual` 拒绝超限结果。

使用当前构形 P1 速度梯度求牛顿黏性切向应力，在随壁面首条边和法向转动的正交基内计算 TAWSS 和 OSI，再按参考面面积加权。零剪切时 OSI 未定义，记录有效面积占比。逐面结果在每个网格的 `wall_cycle.vtu`。保留原始求解结果、逐帧指标和哈希，复核不需要重跑求解器。严格比较失败表示指定物理量的差异尚未满足所给容差。

- `tube` 配方用 `wall_band.fraction` 划出近壁区域。`families.tangential` 只改变轴向目标步长，周向扇区数保持不变。`normal` 和 `core` 分别给出近壁和核心径向分段数。厚度和半径保持不变。
- `surface` 配方支持均匀表面目标尺寸、固定厚度等距分层、TetGen 核心最大体积三个参数。给出与配方一致的单位。记录的是名义尺度，实际单元数也必须递增。
- 相同配方只计算一次。算例是短周期、粗网格的合成软件验证，末周期未做周期稳态认证，不能用于患者判断或作为网格无关性已满足的证据。

## 非匹配界面位移与载荷

```sh
python -m eonmesh build examples/branch-front-fsi.json -o out/branch
python -m eonmesh interface-example out/branch -o out/traces.npz
python -m eonmesh transfer-interface out/traces.npz -o out/transfer
python -m eonmesh transfer-interface-check out/traces.npz out/transfer
```

示例按面心细分固体侧，保留原来每个流体三角形的几何平面，施加两帧合成压力和非仿射位移。它验证离散传递算子，尚未接入求解器的在线耦合迭代。

实际 NPZ 需要 `fluid_points_m`、`solid_points_m`（各自的 N×3 参考构形坐标）、`fluid_triangles`、`solid_triangles`（各自的 M×3 零基局部节点号）和 `solid_displacement_m`。另需给定作用在流体上的节点力 `fluid_force_N` 或每个流体三角形上的常值面力密度 `fluid_traction_Pa`，二选一。向量场单帧为节点数或面数 × 3，多帧在前面增加时间维。各侧三角形按自身外法向排列，物理界面须重合，允许网格线交叉和节点数不等。拒绝孤立点、重复面、接触、自交、同向法线和覆盖不足，不外推有间隙的表面。

- 在共同细分上精确积分两侧 P1 形函数乘积，得到一致质量矩阵 M 和交叉矩阵 C。位移满足 M u_f = C u_s，固体反力为 −Cᵀ M⁻ᵀ f_f。面力输入按参考面积均分给三个流体节点。
- 按面检查双向面积覆盖，测试仿射场复现，按帧核对参考构形中的合力、力矩、虚功和位移方程残差。报告在 `interface.json`。末帧可视化为 `fluid.vtu` 和 `solid.vtu`。所有帧的流体位移、两侧节点力和两套 CSR 矩阵保存在 `transfer.npz`。对相同参考几何重复应用时可复用 `eonmesh.mortar.assemble` 返回的算子及分解。

## 向已有四面体核心插入棱柱层

```sh
python -m eonmesh build examples/wcn-fsi.json -o out/existing
python -m eonmesh insert-layers out/existing examples/insert-layers.json -o out/inserted
python -m eonmesh check out/inserted
```

输入为未分层的纯 Tet4 CFD 或共形 FSI 包，须有壁面与平面端口。独立命令的设置文件使用米。也可直接在 `type=tet_mesh` 的几何配方中指定 `boundary_layer` 和 `insertion`，按配方单位指定长度。支持固定层数、几何增长、采样厚度、净距限制和近壁间距验收。需要先在原网格完成解缠。插层不使用体网格生成器，也不接受需要分裂壁面法向或局部减层的配置。

1. 先按夹角加权求法向，约束端口边缘在端口平面内移动。超过 `insertion.balance_above_deg` 的位置尝试改善最差法向夹角，默认阈值 25°。端口内部用调和延拓。
2. `method` 可取 `diffusion`、`spring`、`elasticity`、`rbf`。选 `best` 时在前三种中选择合格且核心最差质量最好的方案。检查沿直线变形路径的解析最小体积比 `min_jacobian`、末态核心最小 `min_core_quality` 以及 `max_cells`。端点做接触检查。
3. 原固体、壁面与界面节点编号、坐标和连接保持不变，原核心单元保持顺序，原壁面顶点在核心的对应点改用新增编号。按壁面全局编号升序，内层对应点编号从 `insertion.json` 的 `core_offset` 开始。额外的层单元附在原有单元之后。验证端口面积、材料体积与原壁面三角形。归档中保留 `core_before.npz`，复核时重新计算变形与分层并核对导出数据。

## 动态增层、减层与场量传递

```sh
python -m eonmesh build examples/regrid-tube.json -o out/coarse
python -m eonmesh insert-layers out/coarse examples/insert-layers.json -o out/start
python - <<'PY'
import numpy as np
from eonmesh.partition import _load
x, _, r, a, tags, _ = _load("out/start")
ids = np.unique(a.faces[tags == 3])
d = np.zeros((3, len(ids), 3))
d[0, :, 1:] = .04 * x[ids, 1:]
d[1, :, 1:] = .035 * x[ids, 1:]
np.savez("out/dynamic.npz", thickness_m=[.00015, .00014, .0001],
         node_ids=ids, displacement_m=d, nodal=x, cell_density=np.where(r == 10, 1., 2.))
PY
python -m eonmesh dynamic-layers out/start out/dynamic.npz --settings examples/dynamic-layers.json -o out/cycle
python -m eonmesh dynamic-layers-check out/start out/dynamic.npz out/cycle
```

- 以已有插层包为输入。每帧给出一个全壁名义总厚度 `thickness_m`。可选 `node_ids` 和 `displacement_m` 在插层前的原始边界或共形界面给定位移，相对本次起始位置，单位米。其余边界不动。需要保持平面端口。法向堆栈根据原配方和本帧总厚度重建。目前适用于全壁统一层数，不能与厚度采样、额外净距缩放组合。
- 将原有层数的网格先移动到新构形，核对线性节点路径的最小体积比和末态层柱。按 `target_first_m` 比较名义第一层长度，大于 `split_above` 或小于 `merge_below` 时按几何级数增减层数，保留更接近目标的相邻整数方案。受 `min_layers`、`max_layers` 限制，检查 `within_band`。近壁法向投影高度和偏角仍由原来的 `wall_spacing` 验收。
- `nodal` 与 `cell_density` 可选，分别按初始插层包的节点及 Tet4 顺序提供，可包含多列。运动期间节点场随节点移动，密度按体积比更新。只在层数改变时对发生变化的区域做同构形重叠积分。约束 P1 投影锁定壁面和层与核心交界的节点值并约束积分，P0 密度按交叠体积转移。如果可用自由度不足或误差超限则失败。核心及固体在换层瞬间保持原场。检查 `cycle.json` 的逐帧残差、雅可比、分层事件和[运动表面与体积记录](swept-motion.md)。
- 输出逐帧 Tet4 VTU、末帧的完整插层包 `mesh/` 和 `state.npz`。续算可将上轮结果目录直接用作输入，保留已有场，以这次起始构形为位移参考。与动网格重划一样，这里没有执行流固方程的时间积分。

## 自适应 Tet4 / Tet10 曲边几何

```sh
python -m eonmesh build examples/wcn-fsi.json -o out/straight
python -m eonmesh adaptive-tet10 out/straight --settings examples/adaptive-order.json -o out/curved
python -m eonmesh adaptive-tet10-check out/straight out/curved
```

对标准 `tube` 的分段圆锥管壁，按轴向位置和物理面标签求解析边中点。沿固体厚度分别插值半径和角度。其他几何用 `--prescription geometry.npz` 指定零基边节点对 `edges` 和对应目标坐标 `targets_m`，复核时也提供该文件。两种输入都以米为单位。无解析壁面时去掉示例中的 `max_surface_error_m`。

按初始直边中点与目标的距离是否超出 `max_chord_error_m` 选取整个边星，并同步材料界面两侧的阶次。通过 `transition_rings` 扩展邻域。超出 `max_elevated_cells` 拒绝。二阶单元共享中间节点，只要一条边仍邻接一次单元就须保持直边。指定点中偏差不超容差的边可以保留直线。对解析管壁保留重心坐标间距 1/6 的采样结果。`max_surface_error_m` 约束整块面的径向误差上界。超差时补齐相关边的二阶单元，并复查过渡区的雅可比。详见[误差上界、补升阶过程与对照算例](tube-error.md)。

`iterations` 非零时在 15 个位置采样加权条件数，`wcn.metric` 指定全局正定度量，`power` 控制幂平均。对共享内部边中点累积解析梯度，限制总移动量不超过原边长乘 `max_step_fraction`。固定全部指定边、外表面、材料界面和过渡边。试移时要求目标下降，最大采样条件数不恶化，并通过全单元递归 Bernstein 行列式下界检查。最终几何还须通过[外表面与材料界面的连续相交检查](curved-contact.md)，包括共享顶点和共享曲边附近。两项检查都使用浮点运算。

`volume.vtu` 和 `boundaries.vtu` 按阶次分组，保留 `SourceCellID` 和 `SourceFaceID`。若后续求解器需要连续 P1/P2 变量，`constraints.npz` 中每个 `slaves` 节点的值等于两个 `masters` 的等权平均。调用 `eonmesh.adaptive_tet10.prolongation(n, records)` 获取独立节点号和稀疏矩阵 P。用 P 展开节点值，用 Pᵀ 汇总节点力。几何升阶不改变原求解包或 EONSim 的解空间。
