# 从输入曲面到求解器边界的几何偏差

对于以三角面为输入的 CFD 或 FSI 模型，`geometry.surface_fidelity` 可在发布网格前直接比较原始输入和最终流体边界。它在包裹、重构、端口重划、体网格填充、可选的适应与修复完成后执行。FSI 取流体侧的 3 号界面。所有端口、含分支的出口和管壁按物理标签分别匹配。缺少同名标签、超差或在预算内无法确定上界，都会拒绝发布。

## 运行与复核

在 EONMesh 根目录安装 `python -m pip install ".[surface,centerline]"` 后运行以下示例。每个输出目录须为新目录。

```sh
python -m eonmesh build examples/wrapped-lumen.json -o out/wrapped
python -m eonmesh check out/wrapped --reference-surface examples/lumen-leak.obj
python -m eonmesh build examples/branch-remesh-fsi.json -o out/branch
python -m eonmesh surface-fidelity-check out/branch --reference-surface examples/branch.obj
```

- `check` 复核整个网格包，包括适用的分层、修复和转换记录。自适应棱柱层的生成重放可能还需要 libigl 和 SciPy。
- `surface-fidelity-check` 只读取几何与偏差相关的记录。它核对文件摘要，由 `volume.vtu` 重建 Tet4 边界，核对 `boundaries.vtu` 的坐标、连接、两侧标记与所有者，再逐项核对 `fluid.msh` 的坐标、单元与物理标签，最后重建距离和面积。仅重放归档时只需 EONMesh 的基础依赖。该命令不重放分层、求解或其他优化过程。
- 两个命令都接受 `--reference-surface`。提供时，读取指定的原始文件，核对 SHA-256，重新识别标签与封口，检查归档参考面的坐标和连接。特殊输入沿用相应的读取依赖，例如 VTP 需要 VTK。省略时只验证包内参考面与最终流体网格之间的关系。需要验证原始输入身份时，请使用独立保留的文件。

## 配置

以下片段位于 `geometry`，只适用于 `type` 为 `surface` 的配方。这里示例使用 mm。

```json
{
  "surface_fidelity": {
    "max_deviation": 0.065,
    "tag_limits": {"3": 0.07},
    "max_area_change": 0.02,
    "tag_area_limits": {"1": 0.001, "2": 0.001},
    "distance_bound": {"max_uncertainty": 0.0001, "max_depth": 20, "max_patches": 3000000}
  }
}
```

`max_deviation` 必填，其他选项可省略。示例允许每个端口偏差 65 µm，管壁 70 µm。面积分别最多改变 0.1% 和 2%。面积变化按每个标签的最终三角形面积之和除以原面积再减一，按绝对值判定，保留符号用于区分扩大与缩小。省略面积限值仍会报告变化。`tag_limits` 和 `tag_area_limits` 只覆盖所列标签。不同标签之间的面积变化无法相互抵消。

每个标签分别从输入向最终边界、从最终边界向输入计算距离。每个方向最多访问默认 300 万个子片，由该方向所有标签合用。可选的 `max_uncertainty` 约束每个标签每个方向的最大实测距离与上界之差。几何余量取该标签联合包围盒最长边的 10⁻¹²，面积变化的无量纲余量为 10⁻¹²。预算不足会被拒绝。极小限值和过细的曲面可能需要更多子片。

## 避免在狭缝两侧匹配到反向三角面

可在 `surface_fidelity.distance_bound`、`surface_size.remesh.distance_bound` 和 `wrapper.distance_bound` 单独设置 `max_match_angle_deg`。省略时按距离匹配。设置后，每个源三角形只能匹配法向夹角不超过此值的目标面。两张间距 0.03 mm 的反向平行面若分别翻转朝向，几何并集的距离为零。设置 25° 后，两侧都要跨过间隙才能匹配，其距离为 0.03 mm。角度由有向单位法向的点积和叉积计算，允许 10⁻⁹ 度的数值余量。

先求普通最近点。若该面朝向不符，再用空间包围盒和法向分量范围筛选候选，检查其内部和边段。默认每方向每个标签最多访问 5,000 万个补充检索节点，可用 `max_search_nodes` 调整。没有合适目标或耗尽预算时拒绝当前候选。后续切分、整个子片的上界和复核时的最近点计算都遵守这一条件。每个源面在棱边上也按自身法向独立检查。

重构中的 `max_normal_deg` 仍检查局部改动和最近面心法向角。可用 `local_retries` 限制每批根据超差点重新尝试的次数，范围为 0 至 16。设置匹配角度时默认 6 次，其余情况默认 0 次。新壁面越界时追溯被修改的面，参考壁面失去对应面时查找改动前最近的受影响面。先试缩短平滑步长并回投原壁面，未能改善局部质量就移除对应提案。每次重试都对整张候选面重新验收。其余失败仍按原流程缩小批量。

```sh
python -m eonmesh build examples/branch-aligned-fsi.json -o out/aligned
python -m eonmesh surface-fidelity-check out/aligned --reference-surface examples/branch.obj
```

该分叉示例在重构和最终复核中都限制匹配角度为 25°，壁面偏差上限为 15 µm，执行四轮重构。一次运行得到 42,775 个 Tet4，最大偏差在 14.60 至 14.62 µm 之间。壁面三角形质量最小值由 0.397 增至 0.544，中位数由 0.778 增至 0.936。2,978 片壁面中有 2,966 片达到配方的近壁间距要求。匹配角与边界层推进偏角分别检查。

启用方向限制后，VTU 的 `MaxAssignedAngle_deg` 给出每片采用的目标面最大法向夹角。若由祖先子片提供更小的上界，沿用相应目标面的角度。匹配目标可能比无约束最近面更远，距离也可能增大。同向的邻近曲面仍可能混淆，结果只约束指定标签与方向。

## 查看结果

| 文件 | 用途 |
| --- | --- |
| `surface_fidelity.json` | 汇总与逐标签结果，距离以 m 计，面积以 m² 计。每个方向含上界、构成最大实测值的点对及对应面号 |
| `surface_reference.vtu` | 包裹及重构前的输入面，物理端口已按配方封口，待封的小孔保留 |
| `surface_final.vtu` | 与求解器流体网格一致的最终曲面，面顺序对应 `fluid.msh` 的三角形段 |
| `surface_certificate.npz` | 重放所需的目标三角形序号、各次切分方式、切点参数和实测点对 |

在 ParaView 打开两份 VTU，按 `BoundaryID` 选择标签。用 `DistanceUpperBound_m` 着色可查看每片的保守上界，与 `Limit_m` 对照。面号是各标签内从零起算的 `PatchFaceIndex`。`from_input` 的源面位于参考文件，`to_input` 的源面位于最终文件。局部上界可以偏宽，不能当作局部实测值。

复核器从原始三角形开始，按保存的比例在两条边上取点并分成三片，或用边中点四等分。每片都要重新构造同一目标三角形内的三个对应点，按[凸组合得到距离上界](cae-workflows.md#核查整片三角面的距离)。子片可继承父片更紧的上界。复核器还会独立计算测点到所有目标面的最近距离。缺片、无效切点、未消耗的记录、错误点对、与重放不一致的报告或色图都会被拒绝。

## 示例结果

| 算例 | Tet4 | 标签 | 最大实测距离至上界（µm） |
| --- | ---: | --- | ---: |
| `remesh-fsi.json` | 9,150 | 壁面 3 | 4.203 至 4.265 |
| `branch-remesh-fsi.json` | 48,499 | 壁面 3 | 15.980 至 16.079 |
| `wrapped-lumen.json` | 9,967 | 入口 1 | 60.811 至 60.812 |
| `wrapped-lumen.json` | 9,967 | 出口 2 | 60.811 至 60.890 |
| `wrapped-lumen.json` | 9,967 | 壁面 3 | 66.615 至 66.682 |

这些数值来自一次示例运行。网格细节可能随依赖版本变化。偏差针对同一坐标系中同名标签下三角形并集的双向距离，采用浮点计算。同一标签内有多块邻近曲面时，最近点可能落在另一块上。测量不提供材料点对应、连续法向角上界或物理量收敛结论。
