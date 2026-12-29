# 测量狭缝内的实际单元区间

目标面边长不能直接说明流体网格有多少单元横跨狭窄通道。`gap-audit` 在已核验的 Tet4 包中，按固定空间测线逐段计算流体内的交长。支持单腔、声明为双腔的共形流固模型以及有 Tet4 分解的分层包。每条测线沿输入的端点顺序编号，两端应位于壁面上或管腔之外。

## 复现缩颈算例

先按[对壁投影采样](surface-gap.md)安装表面网格依赖。在仓库根目录运行下列命令。

```sh
python -m eonmesh build examples/narrow-channel.json -o out/neck
python -m eonmesh gap-audit out/neck examples/narrow-refine.json -o out/before
python -m eonmesh gap-audit-check out/neck out/before
python -m eonmesh subdivide-tet out/neck --settings examples/narrow-refine.json -o out/finer
python -m eonmesh subdivide-tet-check out/neck out/finer
python -m eonmesh gap-audit out/finer/mesh examples/narrow-refine.json -o out/after --strict
python -m eonmesh gap-audit-check out/finer/mesh out/after --strict
```

打开 `out/before/index.html` 和 `out/after/index.html`。展开色带查看每段长度、占比和所属四面体。页面最多展示 200 个壁间段，优先选未达标项。完整数据见 `gaps.json`。运行和复查默认均允许保留超限报告，`--strict` 在有壁间段未达标时返回 1。几何和文件核对失败始终报错。

工作台中选择“缩颈管 · 对壁加密与跨缝复查”，生成网格后选择“四面体 · 跨缝测量与定向细化”。勾选“锁定边界，细化未达标区间并复测”，点击“处理并复核”。可切换细化前后状态，按标记区间占比或流体腔编号着色，下载结果包。使用其他几何时应先修改默认测线，避免经过端口。

## 测量设置

`gap-audit` 接受下列测量 JSON，也接受 `examples/narrow-refine.json` 中带 `measurement` 的完整细化设置。端点坐标统一为米。

```json
{
  "segments_m": [[[0, -0.00015, -0.0002], [0, -0.00015, 0.0002]]],
  "expected_chords": 1,
  "min_spans": 3,
  "max_span_fraction": 0.5,
  "max_pairs": 2000000
}
```

- `expected_chords` 是每条测线预期穿过的独立流体区段数，默认为 1。一条测线穿过两个由隔膜分开的流体腔时设置为 2。不能将中间的固体厚度并入流体宽度。流体腔按原包中的拓扑声明识别。
- 在每个连续的壁间段内，要求独立正长度区间数至少达到 `min_spans`。最长单区间占比不得超过 `max_span_fraction`，其默认值为 1。建议同时指定两项，以免很短的相交区间抬高数量。另报有效区间数 $1/\sum_i f_i^2$，其中 $f_i$ 是第 $i$ 个区间的长度占比。等长时该值等于区间数。
- 按输入浮点值精确表示节点和测线坐标，以有理数裁剪半空间。落在内部公共面或公共边上的同一段只计一次，保留所有所属单元。孤立点接触不贡献长度。端口、沿壁、擦过外壁、壁间段数不符或测线在流体内截断都会报错。每次测量最多检查 `max_pairs` 个测线与四面体候选对。
- `spans.vtu` 按物理坐标存储区间。第 $i$ 个区间在 `owners.npz` 中对应 `cells[offsets[i]:offsets[i+1]]`，使用源体网格的零基编号。`cells.vtu` 标出腔号和超限位置。`indicators.npz` 的 `error` 记录选中区间在所属壁间段中的最大占比。区间不足时标记该段所有涉入单元，只有最长占比超限时标记超长区间。

## 按测线细化

`subdivide-tet` 的 `method=gap` 只接受纯 Tet4 共形网格。带有独立棱柱、混合单元或解剖标签的包不直接修改。测线已给定选区，不再传入 `error`。仍支持 `nodal` 和 `cell_density`，按原单元和新增节点的父子关系传递，复核各材料积分。双腔分别核对。

二分边 $ij$ 后，分割平面由重心坐标 $\lambda_i=\lambda_j$ 确定。只考虑实际穿过未达标区间内部的切分。将各区间占比平方和的预期下降量除以新增单元数，优先采用收益较大、满足最低 Mean Ratio 的候选。同一轮只选择互不占用相同四面体的完整边星。所有物理面及材料界面的边均锁定。每轮重新测量，所有条件达标才发布。超出 `max_cells`、`max_batches`，或无法找到满足 `min_mean_ratio` 的可用内边时，不发布不完整网格。

本例使用 17 条固定测线横穿 0.12 mm 的喉部。每段至少 3 个区间，最长区间不超过 50%。同一原始网格另用 `indicators.npz` 和 `refine_above=0` 试算全边与递归最长边细化，每轮都重新测量并更新指标。三种方式使用相同的 10,000 个单元预算、每次调用最多 256 个批次，先统一设置最低 Mean Ratio 为 0.02。

| 方案 | 轮数 | Tet4 | 未达标测线 | 最长区间占比 | 最低 Mean Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 初始网格 | 0 | 4,116 | 6 | 58.82% | 0.11369 |
| 全边细化 | 1 | 4,451 | 0 | 43.26% | 0.04965 |
| 递归最长边 | 2 | 4,671 | 0 | 48.30% | 0.09414 |
| 按测线切分 | 1 | 4,138 | 0 | 48.30% | 0.09414 |

再统一提高最低 Mean Ratio 至 0.1。全边与递归最长边候选在首轮因质量不足被拒绝。按测线切分选择了 5 条内部边，生成 4,140 个四面体，最低 Mean Ratio 为 0.11369，17 条测线达标，最长区间占比 48.30%。示例配方将批次上限收紧为 12，同样只需 1 个批次。

此样例仅测指定位置的参考构形，不能证明全部狭缝、近壁法向间距或流体解都已充分分辨。
