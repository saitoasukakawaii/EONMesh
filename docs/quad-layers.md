# 四边形壁面与混合近壁层

从已有 Tet4 网格出发，先检查三角形能否配对，再选铺层方式。流固耦合默认锁定原三角面、节点、首层三棱柱和实体域。分支折角较多时，可以在内部把每个三角形划成三个四边形。两条路径都从四面体核心向外生成新单元，输入中已有的混合单元、棱柱层或解剖单元标签不支持直接插层。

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

工作台可用「短管 · 网格处理示例」。生成后，在「处理方式」中选择三角形配对或四边形铺层。选择铺层后可勾选「将每个三角面细分为三个四边形」，也可接着检验混合有限元。结果着色可以切换体单元类型、距壁面层号、流体连通区、首层高度比和法向夹角。界面按当前模型尺度给出总厚度初值，运行前应按实际目标核对。

## 两种铺层方式

| 选项 | 适用情况 | 约束和代价 |
|---|---|---|
| `front_style="pair"`，默认 | 壁面大部分三角形能配成平整、凸的四边形 | 在所有层面检查候选，未配对处保留 Wedge6。满足几何约束后仍可能达不到指定覆盖率 |
| `front_style="subdivide"` | 分叉、尖棱或需要全四边形内部层面 | 每个原边只生成一个共享中点，每个三角形增加一个重心，沿原折线生成三个四边形。需要更多节点和过渡单元 |

- `quad-surface` 只导出壁面预览 `wall.vtu` 和 `pairs.npz`。四边形的角点质量为相邻两条边在平均法向上的有向叉积投影的两倍除以边长平方和，再取四角最小值。正方形为 1。翘曲角取两种对角线切分的最大法向夹角。允许翘曲的预览面有可能偏离原分片平面。
- 配对设置位于 `quad-layers` 的 `pairing` 下。可指定 `min_quality`、`max_warp_deg`、`protected_edges`、`max_pairs`、`matching`、`min_coverage`。保护边按原体网格零基全局节点号成对填写，禁止移除这条共享边。`min_coverage` 按参与配对的原三角面数量计算，报告另列原面面积占比。默认 `augment` 先选高质量候选再尝试长度为 3 的增广路径，不保证全局最大匹配。可选 `optimal` 用 SciPy 整数规划先最大化配对数，再最大化总质量，最多 20,000 个有效候选。无法确认最优解时会报错。
- 细分方式单独使用 `min_subquad_quality`，不接受 `pairing`。共形过渡每个三角形每端用 3 个 Pyramid5 和 10 个 Tet4。仅搜索过渡区新顶点的位置，改善其相邻 Tet4 的最低 Mean Ratio，同时保护三个金字塔的最差角点四面体质量。报告保留质心初值与最终值。配对方式每对每端用 5 个 Pyramid5 和 2 个 Tet4。两者都可以设 `min_transition_ratio`。配对分支会排除不合格的候选，细分分支遇到超限则拒绝输出。
- 有固体时必须 `preserve_wall=true`，至少四层，保留首层 Wedge6，第二层和最内层负责过渡。纯流体可以从两层起步，默认允许改变壁面划分。外壁只合并同标签、共面的三角形，或在每个原面内细分。端口需要独立平面。对所有边界进行方向、标签和覆盖检查。
- 配方 `boundary_layer` 采用固定层数，可使用给定增长率、空间采样厚度和间隙保护。核心变形沿用 `insertion` 的扩散、弹簧、线弹性或候选择优。若 `max_cells` 预算不够，生成停止。输出混合网格默认上限 20 万个单元。Tet4 参考划分另外受 `insertion.max_cells` 限制。

## 验收和证据

在 `boundary_layer.wall_spacing` 下可指定 `min_first_fraction`、`max_first_fraction`、`max_angle_deg`、`max_growth_error` 和 `min_coverage`。以每个原始壁面三角形的法向分别投影三个角点的层间位移，沿原角点的柱线逐层追踪。折角处保留两侧各自的法向。该测量不涵盖新增过渡顶点的每条边。首层目标由指定总厚度、层数和增长率计算，间隙保护导致的减薄也计入。每个面须所有角点都通过。覆盖率下限按面数计算，独立双腔逐腔执行。未给出间距限制时只记录观测值，不据此判断设计达标。

| 文件 | 用途 |
|---|---|
| `mixed/volume.vtu` | 分材料、分层、分流道查看单元。层号从壁面 1 向核心增加，0 指原网格。Component 为 0 表示固体，1 和 2 表示按入口重心排序的流道 |
| `mixed/boundaries.vtu` | 真实边界与界面标签、零基 Owner 和 Neighbor。外部邻居为 −1，共形流固界面由流体一侧持有 |
| `mixed/footprints.vtu` | 按原三角形定位超限位置。按 SpacingPass 筛选，配合 MinFirstHeightFraction、MaxColumnAngle_deg 和 MinNormalThickness_mm 检查 |
| `mixed/columns.npz` | 原三角面、各层参考棱柱、参考四面体索引和四边形节点。数组由核心向外排列。配对时负列号 −2−i 指未配对三角形 i，−1 指原网格。细分时列号为原三角形序号 |
| `mixed/layers.json` | 配方、源清单摘要、连通区体积、各单元族雅可比下界、间距与文件摘要。复核会重新生成网格并比对拓扑、几何、字段和数组 |
| `mesh/` | 可选的独立 Tet4 求解包。默认生成，设 `tet_companion=false` 可以关闭。该包使用相同的柱线与原三角面，内部剖分和自由度可能与混合网格不同 |

一次分叉实测中，配对候选沿层深检查后仅覆盖 54.8% 的三角面，未达到配对示例的 75% 下限。显式改用细分配方后保留 704 个原界面面片，每个内部层面有 2,112 个四边形，混合网格共 29,432 个单元。设置首层高度比下限 0.75、夹角上限 45°、增长率相对误差上限 1% 时，681 个面通过，达标面积约 95.83%。其余 23 个面仍须结合分支几何检查。最小过渡 Mean Ratio 约 0.0281，薄单元仍需评估。示例门槛仅用于复现。提高覆盖率至 100% 会拒绝这个算例。

混合网格使用[基函数与积分复核](mixed-elements.md)检查迹相容、质量矩阵、扩散矩阵及仿射解。分叉示例使用最高 10 阶积分，在相对变化容差 1e-5 下全部达到要求。由此不能推出具体 CFD 或 FSI 物理量已网格收敛。做求解对照时应另查[方向收敛报告](study-trends.md)。
