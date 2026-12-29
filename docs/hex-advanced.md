# Hex8 分块、拓扑重构与变分优化

从已有 EONMesh Hex8 流体网格开始时，输入目录应含 `fluid.msh`、`fluid.vtu`、`boundaries.vtu` 和 `quality.json`。计算中的几何量用 mm，写入 MSH 和 VTU 的点坐标用 m。命令均要求新的输出目录。需要 Python 环境中的 NumPy、SciPy、VTK、meshio、libigl 和支持 C++17 的 g++。多线程需要 OpenMP。

## 常规 FSI 尺寸与独立验收

```sh
eonmesh hex-quality mesh --profile regular
eonmesh hex-quality mesh --profile regular --strict-size --strict-fsi
eonmesh optimize-hex mesh -o polished --iterations 0 --sweeps 3 --guard-size regular --size-weight 1.72
```

| 配置 | 主体等体积边长 | 壁面边长 | 首层面心法向投影 | 层数 | 沿柱增长率 |
|---|---|---|---|---|---|
| `regular` | 0.8–1.0 | 0.5–0.8 | 0.15–0.20 | 3–4 | 1.2–1.3 |
| `high-resolution` | 0.5–0.8 | 0.4–0.6 | 0.08–0.10 | 5–6 | 1.2 |

主体标量尺寸定义为体积的立方根。报告另列每个 Hex8 的 12 棱均长、去重后各条实际棱长，以及首层柱边长度。首层法向间距是同一面四条首层柱边矢量的平均值在壁面面心法线上的投影。倾斜网格的投影会小于柱边长度。增长率由每条相邻柱边长度之比得到。

`--strict-size` 要求表内五项全部满足，且必须选择 `--profile`。其余棱长字段是独立诊断。仅对界限附近不超过 1e-11 的浮点误差做容差处理。`--strict-fsi` 单独检查 [13 个单元指标](hex-optimization.md)，两类开关可并用。检查失败返回 1。几何有效、尺寸达标、单元质量达标需要分别判断。

第三条命令对已铺设的网格逐个节点及整柱优化。局部搜索优先保留原已达标的每条核心棱、每个核心单元的等体积边长与棱均长、首层面心法向间距以及每条通用和 FSI 质量规则。壁面固定，柱向各层厚度不变。`--size-weight` 为正的尺寸评分权重。保护从局部搜索开始时生效，使用 `--iterations 0` 并省略重新分层参数可以直接保护原网格。独立复查发现新增超限会中止发布。

### 可行方向投影与壁面滑移

以下两步分别处理壁面切向间距和固定壁面后的内部尺寸。

```sh
eonmesh optimize-hex mesh -o slid --iterations 0 --sweeps 6 --guard-size regular --projected --wall-motion-mm 0.04
eonmesh optimize-hex slid -o fitted --iterations 0 --sweeps 5 --guard-size regular --projected
```

投影模式在每个可动节点的邻接单元上计算约束的一阶近似，将候选方向投影到可行半空间，随后用完整非线性指标、尺寸及雅可比下界决定是否接受。该模式需要显式的尺寸区间和零次全局迭代。可在局部搜索前单独完成分层。

指定正的 `--wall-motion-mm` 时，整个阶段只处理壁面边长超限的邻域。壁面点在初始切平面内移动，搜索交替尝试改变整根直柱的倾角和整柱平移。保持各段柱边长度，固定端口，逐边保护已达标的壁面尺寸。Python 接口 `hex_bundle.improve` 的 `pinned_wall` 可锁定破口、几何特征或共用界面，布尔掩码按核心端点编号升序排列。法向投影随柱方向变化，每次接受移动时单独检查。未指定壁面移动量时，所有外壁点固定，允许核心节点和柱方向变化。

导出前复核所有分层界面的自身相交、单元质量以及新出现的超限。命令行输入中没有原始 STL，无法自动限定相对原表面的形状误差。壁面滑移后还要比较原几何、截面积及外部固体网格配对关系。在相同拓扑上，保护现有合格项会限制进一步可用的移动方向。

## 直接生成 O-grid

```sh
eonmesh rebuild-ogrid tube.json -o tube_mesh --iterations 16 --mg-levels 3 --threads 4
```

`tube.json` 中每个截面为按周向排列的壁面坐标，截面序列按流向排列。下面的 Python 示例可生成等半径输入。

```python
import json
from pathlib import Path
import numpy as np

a = np.arange(64) * (2 * np.pi / 64)
loops = [np.column_stack((4*np.cos(a), 4*np.sin(a), np.full_like(a, z))).tolist()
         for z in np.arange(13)*0.79]
spec = dict(contours_mm=loops, profile="regular", rings=2)
Path("tube.json").write_text(json.dumps(spec), encoding="utf8")
```

常规配置取目标核心尺寸 0.9、壁面切向 0.65、首层柱边 0.18、增长率 1.25、三层总厚 0.68625 mm。高精度配置分别取 0.65、0.50、0.09、1.2 和五层。允许用 `core_mm`、`tangent_mm`、`first_mm`、`growth`、`layers` 覆盖默认值。变更设计目标不会更改验收区间。

截面间距由输入控制。程序按弧长采样、运输周向接缝、结合长宽与周长动态规划核心分段。可指定逐截面的 `pitch_mm`，用 `anchors` 固定某截面的核心宽高，例如 `{"0":[10,10]}`。相邻截面分段变化由共形过渡连接。`rings` 是核心 O 形环的数量，`layers` 是流体近壁层数。若无法得到正雅可比下界，生成会停止。应修正输入间距、突变或过窄的轮廓。

此命令处理单段管道。已知 Y 分叉、破口映射的网络通过 Python 接口 `hex_resweep.Network`、`locks`、`resample` 处理。指定每个三向连接面及其朝向，重采样时共享连接节点。近邻的两层壁面不会按距离合并。`hex_strips.strips` 从相对边构造连续条带，`refine` 在外圈作 1 到 3 的共形加密并同步处理端面。仅接受不交叉的条带。也可使用 `hex_resweep.refine_rims` 重构轴向过渡。中间几何必须经过解缠、拟合和完整验收后才可导出。

## 六面体优化器

```sh
eonmesh adapt-hex mesh -o tmop_mesh --method tmop --target-mm 0.9 --threads 4
eonmesh adapt-hex mesh -o elastic_mesh --method hyperelastic --weight 1.5
eonmesh adapt-hex mesh -o winslow_mesh --method winslow --mg-levels 3
eonmesh adapt-hex mesh -o mg_mesh --method multigrid --mg-levels 4
eonmesh adapt-hex mesh -o reconnected --method topology --budget 250
eonmesh adapt-hex mesh -o smoothed --method singular --budget 250
```

默认锁定所有壁面、开口、完整近壁层及不同 `ZoneID` 的共享节点。可用 `--zone 9` 或 `--cells 31 32` 选择核心子域。只移动选区关联的自由节点，验证范围包含相邻未选中的受影响单元。点移动的 `--guard each` 保护此前通过的各项通用及 FSI 指标，`fsi` 保护此前通过全部适用 FSI 指标的单元，`positive` 仅保护雅可比。程序对受影响单元独立复查，对冲突节点回溯。没有可接受的变化时可能原样输出。

### 能量、目标矩阵与多重网格

在参考立方体 [0,1]³ 上用 2×2×2 高斯积分累加 det(W) 加权的能量，解析计算梯度。令 F = J W⁻¹，d = det(F)，I₁ = ‖F‖²，I₂ = ‖cof F‖²，w 为 `--weight`。

| 方法 | 积分密度 | 默认 w |
|---|---|---|
| `tmop` | I₁/(3 d^(2/3)) − 1 + w(d−1)²/(2d) | 0.5 |
| `hyperelastic` | (I₁−3)/2 − log d + w(log d)²/2 | 1.5 |
| `winslow` | (I₂/d − 3 − w log d)/2 | 1.0 |

TMOP 使用 [303 形状项与 316 尺寸项](https://docs.mfem.org/4.10/tmop_8hpp_source.html)。超弹性采用可压缩 neo-Hookean 网格能量，w 为 λ/μ，与组织的材料参数无关。Winslow 采用三维逆映射的 Dirichlet 能量，设 w 为 0 可去除附加的对数体积势垒。

默认目标为与单元初始体积相同的立方体。可传入 `--target-mm` 或 `--target-matrix W.npy`，矩阵形状为 (3,3) 或 (单元数,3,3)，按 VTU 体单元顺序，要求有限且正定向。L-BFGS 搜索使用 Armijo 回溯，并在 27 个 Bernstein 系数上检查整个单元的正性。可用 `--mg-levels` 为三种能量启用基于边图聚合的 Galerkin V 循环预条件。粗层足够小时直接分解，否则继续阻尼 Jacobi 平滑。`--method multigrid` 默认使用 TMOP 和至多四级。实际层数和接受前后的能量写入报告。

### 拓扑与奇异边

局部重构使用[四维立方体边界的互补单元交换](https://arxiv.org/abs/cs/0108020)中的一族模板。显式 `--method topology --flip 4` 把第 4 号核心单元替换为 7 个单元，索引从零开始。可选 1↔7、2↔6、3↔5、4↔4 的匹配腔体。须具有对应的面连接、单一分区、相同的外边界和可认证的几何。显式操作允许增加单元数，不承诺改善质量。自动模式检查候选星形腔体的 4↔4 以及反向粗化，拒绝增加分项超限数或损害受保护雅可比的替换。不支持任意多面体重铺。

`singular` 提取内部价数不等于 4 的边，按端点和分叉拆分成路径或闭环。自动交换须降低内部边价数偏差平方和，再沿可移动的路径最小化加权弯曲能。检查报告中的候选数、拒绝原因、采用数及移动节点数。几何平滑本身不改变边价数。

`SourceCellID=-1` 和 `TopologyChanged=1` 标识替换单元。只继承拓扑标签，物理场不会随腔体交换自动迁移。

### 可移动近壁节点的约束拟合

`hex_optimize.relocate(..., fit=hex_fit.Fit(...))` 的输入由核心单元和每个壁面四边形对应的一个全厚度柱单元组成，柱顶为壁面。可分别给体积等效尺寸、平均棱长、真实棱长、切向边、面心投影、双向几何对应点赋权。选择 `soft_mm` 作伪 Huber 损失，或用 `focus_mm` 作 Cauchy 损失。使用 `feasibility` 时同时约束柱单元与核心的定向。完成后通过 `Topology.stack` 还原各层，对每层分别验收。常规 `adapt-hex` 固定已有近壁层。

`Fit` 的 `guard_weight` 将低于 `min_scaled`、`min_warpage` 以及面角超出 `[min_angle_deg, 180−min_angle_deg]` 的情况加入独立的非饱和惩罚。只靠角度目标无法排除极短棱，可用 `edge_barrier` 和 `guard_edges_mm` 对区间外的真实棱长实施对数惩罚。这些是软约束。最终须在展开的网格上重算各项指标。

回归测试可运行 `python -m unittest discover -s tests -p "test*hex*.py"`。测试覆盖解析梯度、拓扑交换与逆操作、分区和边界保护、奇异网络、分块过渡、多重网格、尺寸测量和文件往返。
