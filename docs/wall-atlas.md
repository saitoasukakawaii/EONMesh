# 管壁共形图谱

三维管壁的背侧、弓部分支开口和夹层内表面会互相遮挡。`wall-atlas` 为每个解剖区生成一张或多张二维图，保留每个三角面与原始网格的对应关系。图谱读取 EONSim 已经计算好的逐面结果，不改变求解器、参考网格或物理量。

## 生成与查看

在 EONMesh 源码目录安装 `python -m pip install ".[atlas]"`。展开算法依赖 NumPy 和 SciPy。以下示例在算例目录运行，输出目录必须尚不存在。

```bash
eonmesh wall-atlas fluid.msh \
  --wall elastic_wall_rank*.csv --label 弹性壁 \
  --compare fixed_wall_rank*.csv --compare-label 固定壁 \
  --anatomy anatomy.json --wall-tag 6 --vtu -o atlas-arch

eonmesh wall-atlas mesh/fluid.msh \
  --wall tbad_wall_rank*.csv --label 夹层 \
  --anatomy dissection.json --wall-tag 3 --vtu -o atlas-tbad
```

- `index.html` 可单独复制到离线电脑。拖动旋转三维管壁，点击任一视图中的三角面，另一侧会标出对应面。虚线圈表示该面中心被遮挡或三角面太小。点击图名放大图块，勾选“只看选区”可单独查看该块的三维表面。
- `atlas.json` 包含 `eonmesh.wall-atlas.v1` 数据和分区统计。`triangles` 的每行是 `xyz_m` 的三个零基下标，`node_ids` 给出对应的 Gmsh 全局编号。`uv_m[i][j]` 对应三维节点 `xyz_m[triangles[i][j]]`。用同一组三角形重心权重即可在二维和三维之间插值定位。不同图块拥有独立的二维原点，定位时必须同时保留 `chart`。
- `faces.csv` 每个原始三角面一行，包含图块、全局节点号、逐角点 UV、参考面积、失真指标、两组原值和差值。`face` 是图谱内的零基行号。跨文件匹配采用区域和无序节点三元组。
- `--vtu` 生成 Mac 版 EONStudio 或 ParaView 可读的 `atlas.vtu`。在工作台打开此文件，选择 `A_TAWSS_Pa`、`B_TAWSS_Pa`、`delta_TAWSS_Pa` 等场。图块经刚体旋转、平移后排在 XZ 平面。每个三角面独占三个顶点，三个顶点写入相同的面值，避免在接缝或相邻面间平均。`mesh_node_id`、单元数据 `face` 和 `area0_m2` 保留原始身份与权重。该文件只用于展示，不可作为求解网格。
- 某指标若仅部分面有效，`--vtu` 会在相同布局中单独写出 `valid_OSI.vtu`、`valid_RRT_Pa_inv.vtu` 等文件。双模型时只保留两组都有效的面。没有有效面时省略该指标文件。完整掩码和未配对原值保存在 JSON 和 CSV 中。

## 输入与统计约定

参考网格须为以米计的 ASCII Gmsh 2.2，管壁由一个完整的 Tri3 物理标签组成。可显式指定 `--wall-tag`，缺省由逐面记录推断。按 Gmsh 全局编号读取坐标，允许非连续编号和乱序。使用所有 MPI 分片，程序拒绝重复面、缺面、未知面、参考面积不一致和非流形壁面。每个输入组只能包含同一时刻、同一累计时间窗。拼接过多个时间步时用 `--step` 选择。`--anatomy` 可省略，此时仅显示数字区域号。

双模型要求采用相同的参考网格、全局节点号、分区、物理时间和累计窗口。程序按无序节点三元组对齐，再比较区域及参考面积。CSV 不含第二套参考坐标，无法仅凭这些检查证明两次计算使用了完全相同的网格。不同病人、不同分辨率或重网格后的结果需要另行配准和保守传递。

| 字段 | 约定 |
| --- | --- |
| `WSS_Pa` | 当前时刻三维剪切应力向量的模，单位 Pa。差值为两个模相减 |
| `TAWSS_Pa` | 求解器给出的窗口平均值，窗口为零时留空 |
| `OSI` | 仅使用 `OSI_defined=1` 的面，范围 0 至 0.5 |
| `RRT_Pa_inv` | 单位 Pa⁻¹。仅 `RRT_finite=1` 参与均值，`RRT_divergent=1` 单列发散面积比例 |
| `K` | 从三维切平面到二维的雅可比矩阵最大奇异值除以最小奇异值，1 表示局部相似 |
| `area_ratio` | 图块归一化后的二维面积除以三维参考面积 |

对有效面集合 $V$，均值为 $\sum_{i\in V} A_i^0 f_i/\sum_{i\in V} A_i^0$，有效面积占比为 $\sum_{i\in V} A_i^0/\sum_i A_i^0$。权重始终取 `area0_m2`。切缝只复制顶点，每个原始面计一次。统计中的 `mean` 和 `valid_fraction` 按各组单独计算，`common_mean` 和 `delta` 仅用两组有效面的交集，差值方向为 A 减 B。没有有效面时均值为 `null`，CSV 留空。

页面顶部与当前区域、图块和显示模式同步。双模型分区表使用共同有效面积。灰色面缺少有效值，品红色面表示 RRT 发散。“对数压缩”仅改变颜色，通过反双曲正弦映射保留零点和差值符号。

## 算法与边界

1. 统一三角面朝向，检查退化面、非流形边及顶点。按分区和共享边的连通分量建图。
2. 对有多个开口的零亏格区域，用边长加权的最短路径连接边界环，复制切缝两侧的顶点。核对单边界和欧拉示性数。
3. 选择测地距离相隔较远的两个边界点作为锚点。用稀疏最小二乘共形映射（LSCM）最小化按面积加权的柯西–黎曼残差。每个图块统一缩放，使其总面积等于三维参考总面积。
4. 若出现翻折、退化、边界自交、带柄拓扑或失真超限，沿三角面对偶图二分后重新求解。默认 `--max-k 2.5` 是工程质量限制，可按需要降低，代价是产生更多图块。
5. 每个图块通过有向面积和边界相交检查后才导出。各图块之间不能直接用二维距离、像素面积或局部方向比较。保角误差小也可能伴随很大的面积变化。图块的朝向、切缝和编号不具备跨算例的解剖语义。

算法参考 [Lévy 等的 LSCM 论文](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Levy02.pdf#page=4)。多分支血管展开的应用背景见 [Flattening Maps for the Visualization of Multibranched Vessels](https://pmc.ncbi.nlm.nih.gov/articles/PMC3640433/)。本实现采用分区、切缝和失真检查，未实现跨个体配准。

## 回归

在仓库根目录运行 `python -m unittest tests.test_conformal tests.test_wall_atlas`。覆盖可展圆柱、多个开口、闭合曲面分图、翻折与交叉防护、切缝去重、两组有效面交集、MPI 分片、时间窗、参考面积、离线文件和 VTU 回读。
