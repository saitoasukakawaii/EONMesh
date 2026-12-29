# 四边形壁面与混合近壁层

从已有 Tet4 网格出发，先检查三角形能否配对，再选铺层方式。流固耦合默认锁定原三角面、节点、首层三棱柱和实体域。分支折角较多时，可以在内部把每个三角形划成三个四边形。默认沿用变形后的四面体核心，分区推进可选择重填流体核心，输入中已有的混合单元、棱柱层或解剖单元标签不支持直接插层。

## 复现直管和分叉

在仓库目录运行，输出路径需要尚未存在。操作参数的长度统一用米，原始建网配方仍按各自的 `units` 解释。

```sh
python -m pip install ".[surface,gui]" scipy
python -m eonmesh build examples/regrid-tube.json -o out/short
python -m eonmesh quad-surface out/short --settings examples/quad-surface.json -o out/wall
python -m eonmesh quad-surface-check out/short out/wall
python -m eonmesh quad-layers out/short --settings examples/quad-layers.json -o out/short-layer
python -m eonmesh quad-layers-check out/short out/short-layer

python -m eonmesh build examples/branch-fsi.json -o out/y
python -m eonmesh quad-layers out/y --settings examples/quad-branch.json -o out/y-layer
python -m eonmesh quad-layers-check out/y out/y-layer
python -m eonmesh mixed-fe out/y-layer/mixed/volume.vtu --settings examples/mixed-fe.json -o out/y-fe
python -m eonmesh mixed-fe-check out/y-layer/mixed/volume.vtu out/y-fe
python -m eonmesh topology out/y-layer/mesh --strict
```

工作台可用「短管 · 网格处理示例」。生成后，在「处理方式」中选择三角形配对或四边形铺层。选择铺层后可勾选「将可用三角面细分为三个四边形」，也可接着检验混合有限元。结果着色可以切换体单元类型、距壁面层号、流体连通区、首层高度比和法向夹角。界面按当前模型尺度给出总厚度初值，运行前应按实际目标核对。

## 两种铺层方式

| 选项 | 适用情况 | 约束和代价 |
|---|---|---|
| `front_style="pair"`，默认 | 壁面大部分三角形能配成平整、凸的四边形 | 在所有层面检查候选，未配对处保留 Wedge6。满足几何约束后仍可能达不到指定覆盖率 |
| `front_style="subdivide"` | 分叉、尖棱或需要全四边形内部层面 | 每个原边只生成一个共享中点，每个三角形增加一个重心，沿原折线生成三个四边形。需要更多节点和过渡单元 |

- `quad-surface` 只导出壁面预览 `wall.vtu` 和 `pairs.npz`。四边形的角点质量为相邻两条边在平均法向上的有向叉积投影的两倍除以边长平方和，再取四角最小值。正方形为 1。翘曲角取两种对角线切分的最大法向夹角。允许翘曲的预览面有可能偏离原分片平面。
- 配对设置位于 `quad-layers` 的 `pairing` 下。可指定 `min_quality`、`max_warp_deg`、`protected_edges`、`max_pairs`、`matching`、`min_coverage`。保护边按原体网格零基全局节点号成对填写，禁止移除这条共享边。`min_coverage` 按参与配对的原三角面数量计算，报告另列原面面积占比。默认 `augment` 先选高质量候选再尝试长度为 3 的增广路径，不保证全局最大匹配。可选 `optimal` 用 SciPy 整数规划先最大化配对数，再最大化总质量，最多 20,000 个有效候选。无法确认最优解时会报错。
- 细分方式单独使用 `min_subquad_quality`，不接受 `pairing`。共形过渡每个三角形每端用 3 个 Pyramid5 和 10 个 Tet4。仅搜索过渡区新顶点的位置，改善其相邻 Tet4 的最低 Mean Ratio，同时保护三个金字塔的最差角点四面体质量。报告保留质心初值与最终值。配对方式每对每端用 5 个 Pyramid5 和 2 个 Tet4。两者都可以设 `min_transition_ratio`。配对分支会排除不合格的候选，细分分支遇到超限则拒绝输出。
- 有固体时必须 `preserve_wall=true`，至少四层，保留首层 Wedge6，第二层和最内层负责过渡。纯流体可以从两层起步，默认允许改变壁面划分。外壁只合并同标签、共面的三角形，或在每个原面内细分。端口需要独立平面。对所有边界进行方向、标签和覆盖检查。
- 采用 `insertion` 时 `boundary_layer` 设定固定层数，可使用给定增长率、空间采样厚度和间隙保护。核心变形沿用 `insertion` 的扩散、弹簧、线弹性或候选择优。若 `max_cells` 预算不够，生成停止。输出混合网格默认上限 20 万个单元。Tet4 参考划分另外受 `insertion.max_cells` 限制。

## 凹棱分区与核心重填

若同一顶点的几个相邻面无法共用一个满足间距要求的方向，可以保持原壁面，在流体内部按扇区分别推进。工作台选择「血管分叉 · Y 型」，建网后勾选「沿凹棱分区推进并重新填充流体核心」。可同时勾选内部细分。在仓库目录也可接着前面的 `out/y` 执行以下命令。

```sh
python -m eonmesh quad-layers out/y --settings examples/quad-ridge.json -o out/ridge-pair
python -m eonmesh quad-layers-check out/y out/ridge-pair
python -m eonmesh quad-layers out/y --settings examples/quad-ridge-subdivide.json -o out/ridge-sub
python -m eonmesh quad-layers-check out/y out/ridge-sub
python -m eonmesh topology out/ridge-sub/mesh --strict
python -m eonmesh mixed-fe out/ridge-sub/mixed/volume.vtu --settings examples/mixed-fe.json -o out/ridge-fe
python -m eonmesh mixed-fe-check out/ridge-sub/mixed/volume.vtu out/ridge-fe
```

在处理参数中用 `refill` 启用 TetGen 重填，与 `insertion` 互斥。需要 [`boundary_layer.adaptive_front`](adaptive-front.md)、至少四层设计层数和锁定的三角壁面。保留源壁面的三角形、坐标和全部固体单元。流体端口内部节点可以在端面内移动。每个流道按独立的封闭前沿重新剖分并核对标签、连通性和体积。流体内部节点会改变，当前流程不迁移解场。复核会重新调用 TetGen，请保留生成时的依赖环境。

- 配对要求共享边两端在所有层使用同一组柱线，且相邻两列均有完整的三棱柱。减层和尖端处的过渡单元按实际几何保留。
- 细分在分裂或不完整的柱列旁预留一排完整列。过渡带与细分侧共享边中点，与另一侧保留未分割的侧面。若没有可供细分的完整列，操作会停止。此时可改用配对并明确设置可接受的配对比例。
- `refill.tip_angles_deg` 接受 1 至 8 个不同的候选角度。它需要启用凹棱分裂，与单值 `adaptive_front.tip_angle_deg` 互斥。逐一构建并检查满足间距条件的候选，先比较达标面数、再比较完整层覆盖率，最后取参考与混合两套网格中四面体最差平均比较高的方案。并列时取先列出的角度。`adaptive_front.tip_trials` 记录每个候选的结果。全部失败时不发布。
- `refill.max_volume_m3` 是重填流体核心的单元体积上限。若 TetGen 固定表面后仍留下过大四面体，在重心插入内部点，每次分为四个子单元并检查实际体积、方向和质量。未指定上限时以该腔原有最大单元体积作为建网目标，记录超过目标的个数。`refill.max_cells` 限制整个参考四面体网格，含固体。顶层 `max_cells` 单独限制混合网格。
- `refill.min_core_quality` 检查重填核心，`refill.min_layer_quality` 检查包含尖端填缝的参考近壁层，`min_transition_ratio` 检查四边形柱列过渡和细分过渡带。三者的范围不同。双腔分别验收壁面间距、完整层数和配对比例。

`mixed/columns.npz` 中 `source_to_output` 将原始节点号映射到输出，丢弃的原流体内部节点记作 −1。`prism_indices` 按核心向壁面查找真实三棱柱，−1 表示该位置没有完整棱柱。`rings` 按壁面向核心排列。`wall_columns` 区分同一壁面节点引出的各条扇区柱线。细分模式另存 `subdivided`、`collar`、`retained` 三组原三角形编号及过渡带共享节点 `collar_edge_nodes`。

工作台的「混合网格 · 四面体平均比」支持按质量上限筛选。可打开 `mixed/tet_quality.vtu` 查看混合网格实际使用的四面体，`MixedCellID` 和 `GlobalNodeID` 对应 `mixed/volume.vtu` 中的零基编号。`layers.json` 的 `worst_mixed_tet` 给出最差四面体重心、层号和所属区域。层号 0 指核心和固体，填缝单元按所在层段编号。

### Y 形分叉算例

在同一份 704 面流固界面上，设置五层、总厚度 0.08 mm、增长率 1.15。首层法向高度比下限为 0.75，法向偏角上限为 45°，增长率相对误差上限为 1%。一次实测中 38° 方案仅有 699 个面达标，40° 和 41.6° 均有 704 个面达标。最终取 41.6°，最小首层法向高度比约 0.7514，最大夹角约 41.29°。14 个核心单元经内部细分后，最大核心单元体积约 0.04989 mm³，低于 0.05 mm³ 上限。

| 重填后方案 | 铺层情况 | 混合单元数 | 仿射解通量相对误差 |
|---|---|---:|---:|
| 配对 | 191 对，覆盖壁面面积 64.85% | 11,813 | 1.12 × 10⁻¹³ |
| 内部细分 | 673 列细分，23 列过渡，8 列保留 | 30,193 | 1.12 × 10⁻¹³ |

两种方案均通过逐面间距和有限元积分复核。细分过渡带最低 Mean Ratio 约 0.0241，凹棱尖端填缝的最差四面体仍只有约 0.00469。可用 `refill.min_mixed_tet_ratio` 验收混合网格中实际存在的全部四面体，含固体、核心和过渡。若能同步更新流固两侧的三角面，可先[沿折角同步细化](subdivision-sweep.md#沿折角同步细化流固界面)再锁定新界面。间距达标不能代替单元质量或实际求解收敛检查。

## 验收和证据

在 `boundary_layer.wall_spacing` 下可指定 `min_first_fraction`、`max_first_fraction`、`max_angle_deg`、`max_growth_error` 和 `min_coverage`。以每个原始壁面三角形的法向分别投影三个角点的层间位移，沿原角点的柱线逐层追踪。折角处保留两侧各自的法向。该测量不涵盖新增过渡顶点的每条边。首层目标由指定总厚度、层数和增长率计算，间隙保护导致的减薄也计入。每个面须所有角点都通过。覆盖率下限按面数计算，独立双腔逐腔执行。未给出间距限制时只记录观测值，不据此判断设计达标。

| 文件 | 用途 |
|---|---|
| `mixed/volume.vtu` | 分材料、分层、分流道查看单元。层号从壁面 1 向核心增加，0 指核心和固体。Component 为 0 表示固体，1 和 2 表示按入口重心排序的流道 |
| `mixed/boundaries.vtu` | 真实边界与界面标签、零基 Owner 和 Neighbor。外部邻居为 −1，共形流固界面由流体一侧持有 |
| `mixed/footprints.vtu` | 按原三角形定位超限位置。按 SpacingPass 筛选，配合 MinFirstHeightFraction、MaxColumnAngle_deg 和 MinNormalThickness_mm 检查 |
| `mixed/columns.npz` | 原三角面、各层参考棱柱、参考四面体索引和四边形节点。数组由核心向外排列。配对时负列号 −2−i 指未配对三角形 i，−1 表示未归入柱列。细分时列号为原三角形序号 |
| `mixed/layers.json` | 配方、源清单摘要、连通区体积、各单元族雅可比下界、间距与文件摘要。复核会重新生成网格并比对拓扑、几何、字段和数组 |
| `mesh/` | 可选的独立 Tet4 求解包。默认生成，设 `tet_companion=false` 可以关闭。该包使用相同的柱线与原三角面，内部剖分和自由度可能与混合网格不同 |

一次分叉实测中，配对候选沿层深检查后仅覆盖 54.8% 的三角面，未达到配对示例的 75% 下限。显式改用细分配方后保留 704 个原界面面片，每个内部层面有 2,112 个四边形，混合网格共 29,432 个单元。设置首层高度比下限 0.75、夹角上限 45°、增长率相对误差上限 1% 时，681 个面通过，达标面积约 95.83%。其余 23 个面仍须结合分支几何检查。最小过渡 Mean Ratio 约 0.0281，薄单元仍需评估。示例门槛仅用于复现。提高覆盖率至 100% 会拒绝这个算例。

混合网格使用[基函数与积分复核](mixed-elements.md)检查迹相容、质量矩阵、扩散矩阵及仿射解。分叉示例使用最高 10 阶积分，在相对变化容差 1e-5 下全部达到要求。由此不能推出具体 CFD 或 FSI 物理量已网格收敛。做求解对照时应另查[方向收敛报告](study-trends.md)。
