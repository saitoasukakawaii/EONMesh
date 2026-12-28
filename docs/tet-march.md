# 各向异性四面体推进、棱柱重组与工作台

在 EONMesh 根目录安装 `python -m pip install ".[surface,centerline,gui]"`。用 `python -m streamlit run eonmesh/gui.py` 打开工作台。选择「短管 · 网格处理示例」并生成，打开「网格处理」，选择「近壁层 · 各向异性四面体推进」，勾选「继续重组并检验混合有限元」，点击「处理并复核」。查看单元体积、雅可比下界、积分阶数和刚度变化，下载结果包。原始网格仍可单独下载。每次改变源网格、操作或设置后都需重新处理。

工作台只列出适用的输入类型。带 `prisms.json` 的四面体包可以独立重组，有限元检验优先使用 `layered.vtu`。纯 Tet4 包还支持锁定界面优化、共形细分、对偶、裁切、笛卡尔核心和贴体填充。结果剖视按单元中心筛选。四边形及多边形只画实际边，不显示渲染用的三角扇。工作台把每一步的设置 JSON 和结果目录一起打包。命令行复核时用原始网格包作第一步的输入。

## 从已有 Tet4 网格开始

```sh
python -m eonmesh build examples/wcn-fsi.json -o out/base
python -m eonmesh advance-tet out/base --settings examples/insert-layers.json -o out/advanced
python -m eonmesh advance-tet-check out/base out/advanced
python -m eonmesh recombine out/advanced/mesh --settings examples/recombine.json -o out/recovered
python -m eonmesh recombine-check out/advanced/mesh out/recovered
python -m eonmesh mixed-fe out/recovered/volume.vtu --settings examples/mixed-fe.json -o out/patch
python -m eonmesh mixed-fe-check out/recovered/volume.vtu out/patch
```

- `advance-tet` 读取纯 Tet4 流体或共形 FSI 网格。保持原始壁面、固体及核心连接。先把核心变形到预留层厚的内表面，检验连续位移路径和末态质量。推进时每个活动三角形有六种顶点先后次序，共享边两端使用同一全局优先级。调整优先级时复查关联四面体。默认两轮、每轮最多检查 128 个候选，可用 `priority_passes`、`search` 和 `min_mean_ratio` 控制。用 `march.json` 检查层距、推进单元数和核心变形。求解器包位于 `mesh/`。
- `recombine` 从三角形壁面开始，只根据四面体连接、材料和几何识别三单元层组。相邻层组共面时配对四边形，必要时用两个 Tet4 形成 Pyramid5 过渡。无法闭合的组合退回四面体。核验单元有效性、材料体积、端面和来源一一对应。查看 `recombine.json` 和 `mapping.npz`。几何长度用米，`first_m` 是设计首层长度，完整覆盖率由 `min_full_coverage` 控制。
- `mixed-fe` 独立检查共形过渡和线性场，详见[混合单元](mixed-elements.md)。工作台的连续流程使用设计层厚推导首层长度，适合统一层厚。局部厚度和阶梯减层需要单独评估。

该变径管例中，1,296 个推进四面体可重组为 432 个 Wedge6，保留原有 1,944 个 Tet4。三层全部恢复。完整棱柱覆盖率与首层间距达标率分别统计。

## 复核分叉过渡

```sh
python -m eonmesh build examples/branch-advanced-fsi.json -o out/branch
python -m eonmesh recombine out/branch --settings examples/recombine-branch.json -o out/branch-recovered
python -m eonmesh recombine-check out/branch out/branch-recovered
```

该算例使用[分叉前沿](adaptive-front.md)直接构造带过渡的边界层。独立重组得到 6,652 个 Wedge6、64 个 Pyramid5 和 46,693 个 Tet4。3,334 个壁面三角形的层距全部达标，3,326 个三角形有两层完整棱柱。曲翘四边形按双线性面插值后，分域总体积保持，局部组合的体积相对差最大约 19.6%。按 `max_group_volume_error` 选择接受限值。不能直接把原 Tet4 的单元平均场按索引复制到混合单元。

推进当前要求逐点对应的固定层数，分叉局部减层使用直接生成路径。重组输出是独立混合网格。有限元检验覆盖几何、单位扩散算子和线性解，不能据此判断物理量已网格收敛。
