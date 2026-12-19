# Growing SPR 与各向异性 Tet4 质量优化

运行共享 CAD 样例需要 Python 3.10 及以上版本和 reverse 依赖。

```sh
python -m pip install ".[reverse]"
python -m eonmesh build examples/spr-fsi.json -o out/spr-demo
python -m eonmesh check out/spr-demo
python -m eonmesh topology out/spr-demo --strict
```

工作台可选「Growing SPR · 各向异性优化」，切换「四面体质量」和「各向异性质量」查看剖面。命令行和工作台共用相同的配方。省略顶层 `spr` 时保留原流程。

如需继续优化近壁层，可在同一 CAD 分层配方中启用 [切向优化和层柱协同重构](layer-opt.md)。该阶段在 SPR 完成后执行，SPR 的输出快照保存在 `layer_before.vtu`。

## 控制项

[完整示例](../examples/spr-fsi.json)中，`geometry.target_tetrahedra` 控制初始剖分的数量。SPR 在这一预算内换连，禁止增删节点和单元。以下为可添加到现有 CAD 流固配方的顶层字段。

```json
{
  "spr": {
    "regions": [10, 20],
    "ratio": 1.5,
    "decay": 3.0,
    "target": 0.76,
    "passes": 2,
    "max_seeds": 20000,
    "max_vertices": 10,
    "max_states": 256,
    "reconnect": true,
    "smooth": true
  }
}
```

| 字段 | 默认值 | 作用 |
| --- | --- | --- |
| backend | python | 使用 `native` 将每轮重构交给 [C++20 Tet4 内核](native-spr.md)，需要 `reconnect=true`。节点平滑和验收流程保持一致 |
| regions | [10, 20] | 10 为流体，20 为固体。只给一个编号可单域优化 |
| ratio | 1.5 | 界面法向的度量伸缩比，取值 1 到 10。设为 1 时用欧氏度量 |
| decay | 1 | 法向伸缩的指数衰减长度，单位沿用配方，必须大于 0 |
| target | 0.65 | 各向异性质量低于此值时进入候选集，取值大于 0 且不超过 1。无法保证每个单元都达到此值 |
| passes | 1 | 执行 1 到 10 轮，没有可接受的修改时提前停止 |
| max_seeds | 1000 | 每轮最多尝试的低质量种子单元数，范围为 1 到 100000。节点移动另按目标质量筛选 |
| max_vertices | 8 | 每个空腔允许 6 到 10 个顶点。候选组合数随顶点数快速增加 |
| max_states | 256 | 每次扩张后的搜索状态上限，范围为 1 到 10000 |
| reconnect / smooth | true / true | 分别启用拓扑重构和节点移动，至少启用一项 |

支持 `cad` 和显式 `tet_mesh` NPZ。使用界面法向时需要共形流固界面和 SciPy。单流体输入请用 `ratio=1`。显式 NPZ 仅含域及外表面信息，无法从中恢复 CAD 边界层标签。需要锁定整层时请直接使用带 `boundary_layer` 的 CAD 配方。当前阶段不能与 `surface_slip`、`repair`、`adapt`、`meshopt`、`centerline` 同时启用。

## 重构和移动的约束

- 参考 [Marot 与 Remacle 的 Growing SPR 算法 1](https://arxiv.org/pdf/2008.08508#page=6)。从低质量单元开始，按共面邻居数选择扩张顶点，平局时优先质量和更低的一组，补入顶点已全部在集合内的面连通单元。
- 每次扩张后，用空腔内的四点组合构造正向候选四面体。分支定界搜索从候选数少的有向三角形起步，逐步封闭剩余边界，最大化空腔内最小度量质量。本实现只接受等单元数的解。搜索受顶点数和状态数限制，不保证全局最优。
- 空腔不得跨域或进入正 `LayerID` 的流体边界层。锁定外表面、流固界面、全部边界层单元的顶点和未选域的顶点。内部节点按相邻单元的度量质量对数梯度选择方向，用预条件和回溯步长尝试移动。
- 每次修改要求局部各向异性最低质量提高，同时保住常规质量最低值、两种质量均值和最小二面角裕量。控制两类质量低于 0.2、0.3、0.4 的单元数及角度裕量低于 10° 的单元数。个别单元、分位值和平均角度裕量仍可能下降。裕量为六个二面角到 0° 或 180° 的最小距离。

## 如何比较

取初始界面节点处的面积加权单位法向 n。各点使用最近界面节点的法向和距离 d。令 r = 1 + (ratio − 1) exp(−d / decay)，节点张量 M = I + (r² − 1) nnᵀ。单元使用四个节点张量的算术平均。节点上的张量在所有轮次中保持不变。

对体积 V 和六条边向量 e，常规 MeanRatio 为 12 (3V)^(2/3) / Σ‖e‖²。MetricMeanRatio 将分子乘以 det(M)^(1/3)，分母改为 Σ eᵀMe。两者越接近 1 越好。比较不同方案时应保持初始网格及度量参数一致。该场刻画指定的界面法向偏好，未使用流场、应力或离散误差估计。

- 单独运行 SPR 时，`spr_before.vtu` 与 `volume.vtu` 分别包含优化前后的两种质量、区域及适用的分层标签。换连后，单元行号未必对应同一空间位置。
- `spr.json` 按全场、流体、流体核心、近壁层和固体给出优化前后统计。每轮的 `cavities` 为成功重构数，`over_four` 为替换超过四个单元的次数，`limited` 为达到状态上限的次数。累计移动或替换量可包含重复操作，最终差异见 `moved_nodes` 和 `changed_cells`。
- `check` 从初始快照重建度量，复核保护节点、层单元连接、区域体积、面方向和标签、质量场及统计。搜索计数检查上下限，不重放搜索。另用 `topology --strict` 检查导出的分域网格。质量检查无法替代网格无关性或流固求解收敛验证。
