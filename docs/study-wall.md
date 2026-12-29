# 同一壁面的跨网格对照和局部加密

使用已完成的 `mesh-study-run` 目录和 SciPy、libigl。生成与复查都会重新读取真实求解场、复核网格、时间步和末周期。已有观测汇总表缺少空间分布，不能单独作为输入。命令不重复求解。

```sh
python -m pip install ".[surface,dissection]"
python -m eonmesh mesh-study-run examples/fsi-study-extended.json --solver ../build/sim/eonsim -o out/study
python -m eonmesh mesh-study-wall out/study -o out/wall
python -m eonmesh mesh-study-wall-check out/study out/wall
```

打开 `out/wall/index.html`。选择方向、间距和物理量后，可拖动旋转、显示三角形、点击查面或定位峰值。勾选加密标记会降低未标记区域的亮度。每对网格独立定标，请按图例和各级数值比较。报告不依赖外部网络。

## 统计约定

- 两级网格必须具有重合的分片平面参考壁面，朝向一致，采样时刻完全相同。程序将两套三角形裁剪成共同三角形，保存两侧父面编号和参考面积。两侧每个父面都要通过面积误差上限 `1e-9`，并复查实际导出坐标的面积。裁剪产生的微小扇形碎片按原求交分辨率过滤，记录数量和总面积。面不重合时停止，不做跨曲面的最近点匹配。
- TAWSS 和 OSI 使用粗网格值减细网格值。按共同有效面积计算有符号均值、平均绝对差、均方根差和最大绝对差。OSI 仅在两侧都定义时参与。没有共同有效区域时统计值为 `null`。VTU 在无效区存储零占位值，读取时须同时检查两个 `OSI_defined` 掩码。
- 壁位移取固体侧矢量，采用矢量差的模。相对压力为流体壁面节点压力减去该网格同一时刻所有出口按当前面积加权的平均压力。它反映壁面压力分布，与原研究的进出口压降分开统计。
- 对位移和相对压力，在共同三角形顶点做 P1 插值，假定相邻采样间分段线性。空间均方为 $(\sum_i |d_i|^2+|\sum_i d_i|^2)/12$。时间段两端的差场 $a,b$ 的均方为 $(|a|^2+|a+b|^2+|b|^2)/6$。按时长与参考面积积分后开方。最大值在所有采样时刻和三角形顶点上求取。网页用 μm 显示位移，文件用 m。
- `same_wall_partition` 表示双向覆盖合格且父面一一对应。切向尺寸参数减小但壁面保持相同剖分时需要重新选级。核心区或近壁法向的独立加密通常会保留同一壁面。表面网格的间距参数是请求值，同时检查实际面数和平均面面积。

每对网格导出一份含父面编号、差场和面积的 VTU。编号从零开始，对应两份 `wall_cycle.vtu` 的面顺序。共同三角形逐片存点，仅供可视化和积分。求解使用原网格包。复查模式会从输入重建各项结果，包括 HTML、VTU、指标和 JSON 摘要。

## 在两侧同步标记

可选 `--settings` 接受 JSON 文件。默认设置如下。

```json
{"quantity":"TAWSS_Pa","theta":0.5,"comparison":"adjacent","max_pairs":2000000}
```

`comparison` 为相邻两级 `adjacent` 或分别对本方向最细级 `finest`。`max_pairs` 限制每次表面搜索的候选数。可选标记量为 `TAWSS_Pa`、`OSI`、`displacement_m` 和 `outlet_relative_pressure_Pa`。

将差值平方或时空均方乘以共同三角形面积，再按粗面求和。按贡献从大到小选择累计占比达到 `theta` 的最少粗面，平局按编号排序。仅有舍入噪声或所选 OSI 支持不完整时不生成指标。每个标记文件只适用于对应的 `coarse_run`。

```sh
coarse=$(python -c 'import json; print(json.load(open("out/wall/wall-comparison.json"))["families"]["tangential"]["pairs"][-1]["coarse_run"])')
python -m eonmesh subdivide-tet "out/study/$coarse/mesh" --fields out/wall/tangential-6-7.npz -o out/wall-refined
python -m eonmesh subdivide-tet-check "out/study/$coarse/mesh" --fields out/wall/tangential-6-7.npz out/wall-refined
```

纯四面体管段把粗面流体侧和固体侧的相邻单元都标为 2，其他单元为 0，适用于默认阈值 1。上面的命令使用默认全边细分。可另设 `{"method":"longest"}` 比较最长边细分。两种细分都需复查体积质量、其他物理量和求解代价。

## 带棱柱层的矩形管

```sh
python -m eonmesh mesh-study-run examples/fsi-study-square.json --solver ../build/sim/eonsim -o out/square
python -m eonmesh mesh-study-wall out/square -o out/square-wall
python -m eonmesh mesh-study-wall-check out/square out/square-wall
coarse=$(python -c 'import json; print(json.load(open("out/square-wall/wall-comparison.json"))["families"]["normal"]["pairs"][-1]["coarse_run"])')
python -m eonmesh adapt-prisms "out/square/$coarse/mesh" out/square-wall/normal-2-3.npz -o out/square-adapted
python -m eonmesh check out/square-adapted/mesh
```

矩形管边长 4 mm，长度 5 mm，入口剖面在四条边上都为零。总层厚 0.10 mm。直角处的角平分线与相邻两面法向各成 45°，法向投影约为推进量的 0.707。示例为这种几何设置 46° 和 0.70 的限制。切向三档实测壁面分别为 96、256、384 面，法向研究固定为 256 面。

带专用棱柱的表面包按壁面顺序产生 `normal` 或 `tangential`。标记面为 2，其他面为 1，使用默认阈值时未标记面不主动请求粗化。层间平衡和碰撞检查仍会影响实际层数。此类包的核心方向只作差异诊断。四组实测标记均通过重新建层和网格复查，仍需重算评估新网格上的解。

## 一个加密反例

在扩展管段示例的 1.6 mm 和 1 mm 两级中，OSI 有符号平均差为 $-4.44\times10^{-6}$，均方根差为 $2.16\times10^{-4}$。TAWSS 的 50.4% 平方差集中在 400 个粗面中的 54 个，涉及 108 个单元。沿用同一 EONSim、相同条件和 16 个时间步，每次都与原 1 mm 网格比较。

| 网格 | Tet4 数 | TAWSS 均方根差 Pa | 位移均方根差 μm | 相对压力均方根差 Pa |
| --- | ---: | ---: | ---: | ---: |
| 原 1.6 mm | 4200 | 0.001695 | 0.184 | 1.77 |
| 标记后最长边细分 | 4906 | 0.001611 | 0.767 | 7.12 |
| 标记后全边细分 | 9400 | 0.003631 | 0.703 | 6.16 |

单个指标引导的细化可能使其他观测量偏离参考网格。这里的细网格也有离散误差。局部差异用于诊断，不能证明物理解已收敛或周期已稳定。
