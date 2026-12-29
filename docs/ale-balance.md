# 固定拓扑 ALE 的逐腔守恒与局部细化

当两个流道的体积偏差大小相同、符号相反时，总和为零。这里按每个面连通的流体域分别保留偏差，在单元上记录最大局部偏差。适用于已验收的单腔或[明确声明的双腔](dual-lumen.md) Tet4 求解包。依赖 SciPy。软件不会把面通量修正写回动量方程。

## 从影像到局部细化

在仓库根目录运行。各步骤要求新的输出路径。`examples/ale-dual.py` 生成沿轴向流动、刚体平移、局部速度反向的合成时序。壁面速度与网格一致，内点故意保留局部散度误差。该算例只检验算法和数据传递。

```sh
python -m pip install ".[image]"
python examples/image-dual.py out/dual.npz
python -m eonmesh image-tet out/dual.npz --settings examples/image-dual.json -o out/dual
python examples/ale-dual.py out/dual/mesh out/history.npz
python -m eonmesh ale-balance out/dual/mesh out/history.npz --settings examples/ale-audit.json -o out/balance
python -m eonmesh ale-balance-check out/dual/mesh out/history.npz out/balance
python -m eonmesh subdivide-tet out/dual/mesh --fields out/balance/indicators.npz --settings examples/ale-refine.json -o out/finer
python -m eonmesh subdivide-tet-check out/dual/mesh out/finer --fields out/balance/indicators.npz
python -m eonmesh topology out/finer/mesh --strict
```

本例有 5 个时刻、4 个不等长区间。单腔整体相对不平衡低于 1e-14，但仍有 78 个单元的单步局部偏差超过平均体积的 3%。最长边细分和共形闭包将 3,168 个 Tet4 增至 3,396 个，最小 Mean Ratio 约 0.510。指标用于筛选复查位置，受时间采样间隔影响。判断改进需要在相同条件下重新求解，比较流量、压降、壁面量和动态网格质量。

## 输入约定

第一项输入是包括 `manifest.json` 的求解网格目录，第二项可以是下列两种输入之一。

| 来源 | 约定 |
|---|---|
| NPZ | `time_s` 形状 (T,)，有限、严格递增，至少两个时刻。`velocity_m_s` 形状 (T,N,3)。可选 `displacement_m` 同形状，为相对于参考网格的绝对位移，忽略时网格固定。可选 `pressure_pa` 形状 (T,N) |
| EONSim FSI 输出目录 | 读取 `result.csv` 及每个记录步的 `result_stepK.vtu`。检查连续步号、时刻与 `accepted_dt`，从变形坐标减去 `mesh_displacement` 恢复参考位置，再核对全部流体四面体和节点映射。仅分析已保存样本之间的区间，不补算第一条记录前的区间 |

NPZ 省略 `global_ids` 时，N 为整个共节点网格节点数，按 `volume.vtu` 的全局顺序排列。可显式提供长度 N 的零基全局编号，恰好覆盖流体节点，允许任意次序。数组必须为有限实数。既有 EONSim 研究可直接对其中一个算例目录运行下列命令。

```sh
case_dir=out/study/3dc54f7d4b426b27
python -m eonmesh ale-balance "$case_dir/mesh" "$case_dir" -o out/solver-balance
python -m eonmesh ale-balance-check "$case_dir/mesh" "$case_dir" out/solver-balance
```

这里的算例目录来自 `examples/fsi-study.json`，具体名称以 `runs.json` 中的计划为准。求解器使用的时间积分格式可以不同。逐帧流量审查独立于求解器阶段残差。

## 计算和拒绝条件

完整流体边界逐时间区间执行[连续表面分离检查](swept-motion.md)，包括不同流道之间。记录在 `balance.json` 的 `swept_contact` 中。

1. 节点沿直线运动，速度在首尾时刻线性插值。面面积向量是时间二次式。相对通量在有向三角面上采用 P1 平均值，沿时间用 Simpson 公式积分，对这个三次多项式精确。按面扫过体积独立核对每个单元的几何守恒。沿时间检查三次体积多项式的全部内部极值，发生退化或反转就停止。表面远距离自碰撞需要另行核验。
2. 令单元偏差为末体积减初体积加所有面相对流出体积。通量以向外为正，入口通常为负。逐腔偏差是本腔单元偏差之和。`relative_imbalance` 取其绝对值除以该腔首尾体积的较大值。`wall_leakage_m3_s` 对各壁面三角形的区间相对交换量分别取绝对值，求和后除以时间间隔。该值依赖采样和插值。
3. 仅修正内部面，同时最小化修正量平方除以权重的和。每个独立流道固定一个势值，各单元按本腔参考体积分配不可消除的整体偏差。权重 `weights` 默认 `area_over_distance`，可选 `uniform`。进出口与壁面通量保持原值。
4. `--settings` 可以指定 `min_swept_jacobian`、`min_mean_ratio`、`max_relative_imbalance`、`max_wall_leakage_m3_s`。任意单元或流道超限都不发布结果。Mean Ratio 在采样时刻检查，运动雅可比以原始求解网格为参考。示例容差只适用于该合成运动。
5. 提供压力时，按区间末端当前面积计算入口均压与所有出口均压之差。提供正的 `viscosity_pa_s` 及至少三帧时，以 P1 速度梯度计算牛顿流体剪切，在随壁面三角形运动的正交基上进行梯形积分。TAWSS 和 OSI 覆盖所有给定时刻，按参考壁面面积加权。零剪切处 OSI 未定义，读取 VTU 时使用 `OSI_defined` 掩码。未覆盖完整周期的数据只描述给定时间窗。

## 结果

- `balance.json` 保存输入摘要、每腔每区间的面积、相对流量、体积、误差、最差单元和时刻。
- `fluid.vtu` 和 `patches.vtu` 在参考位置显示各单元、各面诊断值和 `ChannelID`。使用 `GlobalNodeID`、`GlobalCellID` 对回原求解包。
- `indicators.npz` 的 `error` 是每个流体单元在所有区间中的最大绝对偏差除以相应区间首尾平均体积。实体单元为零。传给 `subdivide-tet` 时必须沿用本次输入网格并选择合适的 `refine_above`。
- `exchanges.npz` 以零基全局节点和单元编号记录有向面、所有者、邻居、最大绝对交换率与修正率、末区间修正前后的面交换体积。边界面邻居为 -1。复核命令重新读取源场，重算并逐项核对报告、网格、数组数值和数组类型。
