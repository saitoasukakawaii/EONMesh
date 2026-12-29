# 运动过程中的表面接触与几何守恒

给定位移时，单元的体积比和不同表面之间的间隙需要分别检查。两个分离的四面体可以各自平移，在起点、中点、终点都有正间隙，所有时刻的雅可比也都为 1，仍可能在这一步的三分之一处互相穿过。

## 复现两腔压缩和回程

在仓库根目录执行。以下命令使用合成影像，两段运动都以初始坐标为位移参考。请使用新的输出目录。

```sh
python -m pip install ".[image]"
python examples/dual_regrid.py out/dual-input
python - <<'PY'
import numpy as np
with np.load('out/dual-input/motion.npz') as src:
    d = src['displacement_m']
    np.savez('out/cycle.npz', node_ids=src['node_ids'],
             displacement_m=np.concatenate([d, np.zeros_like(d)]))
PY
mesh=out/dual-input/initial/mesh
python -m eonmesh move-tet "$mesh" out/cycle.npz --method rbf -o out/fixed
python -m eonmesh move-tet-check "$mesh" out/cycle.npz out/fixed
python -m eonmesh regrid-tet "$mesh" out/dual-input/motion.npz --settings examples/dual-regrid.json -o out/regrid
python -m eonmesh regrid-tet-check "$mesh" out/dual-input/motion.npz out/regrid
```

`move-tet-check` 会从输入包与 NPZ 重新计算各帧，核对坐标、连接、位移、单元 ID、三个质量场、文件集合和摘要。旧版运动报告回放时也要通过新增检查，既有文件保持原样。

| 运动 | 逐腔体积（mm³） | 核对位置 |
|---|---|---|
| 固定连接压缩、回程 | 1.80 → 1.26 → 1.80 | `out/fixed/motion.json` 的 `frames[]` |
| 压缩中重划一次 | 1.80 → 1.53 → 1.26 | `out/regrid/motion.json` 的 `frames[].segments[]` |
| 即时重划 | 每腔保持 1.53 | 同一子步的 `remesh.volume_jump_m3` |

重划位置由本例的雅可比下限 0.8 决定。更换运动、控制文件或输入网格后，应以实际子步为准。每个有效子步记录 `swept_contact` 和 `volume_balance`。在一帧起点立即重划时，该事件只有重划记录。

## 连续检查怎样判定

1. 相邻帧之间每个节点沿直线运动。首个区间从参考位置起算。每个 Tet4 的体积比是三次多项式，检查端点和内部驻点。Mean Ratio 仍在各接受构形评估。
2. 对外表面和每个材料界面的三角形建立按 Morton 顺序排列的包围盒树。若两个端点在同一坐标轴上保持严格一致的分离次序，整个区间都可以排除这一对。
3. 对不相邻的三角形，寻找方向使九组顶点差在两个端点的投影全部严格为正。每组差随时间线性变化。共享顶点时，检验过该点的分离平面。共享边时，检验围绕该边的两个顶点方向能否严格分离。共享部分允许正常连接。
4. 单个三角形的面积向量和共享边的叉积随时间二次变化。使用三个 Bernstein 系数在同一方向上的投影作界。方向选择可以使用中点信息，接受条件必须覆盖整个区间。
5. 无法判定的区间继续二分。遇到退化、可能接触、浮点间隙过小或用尽预算时拒绝发布。报错中的三角形编号从零开始，对应当前检查的表面数组。区间是相对该段的时间分数，可能有多个风险区间，首个报错未必是最早碰撞。

这些检查针对给定的 Tri3 表面和分段线性轨迹，要求初始体网格已正确嵌入。未覆盖初始体积嵌套、真实运动曲线偏离线性插值、曲边高阶面或求解器未保存的步内状态。使用双精度和舍入余量，极小间隙可能需要人工复核。

## 体积核对

对每个有向三角形，取三个节点的平均位移与时间平均面积向量的点积。沿线性轨迹对二次面积向量解析积分。外向扫过为正，单位 m³。逐个 Tet4 求四个面的和，再独立对每个守恒分组的物理边界积分。两次都应等于终点体积减起点体积。

- `volume_balance.max_cell_error_m3` 是最大的绝对单元差。归一化以两端体积与各面平均位移一范数乘平均面积向量无穷范数之和的最大值为尺度，允许刚体平移产生相互抵消的大扫掠量。单元与分组的归一化误差上限为 `5e-12`。
- `volume_balance.groups` 的键在单腔使用材料号 10、20。双腔使用 1、2 表示两条流道，0 表示共用固体。每组的 `patches_m3` 按边界标签汇总，其中流体壁 3 与固体内壁 13 对同一运动贡献符号相反。
- 重划换层在同一物理构形完成，`volume_jump_m3` 为新旧网格的体积差，每组独立要求相对误差不超过 `1e-11`。密度积分、节点场投影和几何守恒分别核对。判断流量平衡还需要速度场，见[逐腔 ALE 审计](ale-balance.md)。

## 使用范围和预算

| 工作流 | 检查对象 |
|---|---|
| `move-tet` | 每一帧与前一帧之间的完整边界和材料界面 |
| `regrid-tet` | 每个接受子步的当前面连接，重划前后核对受控面和体积 |
| `dynamic-layers` | 每帧分别检查插层前核心和换层前完整 Tet4 网格的运动。体积核对使用实际插层包，换层差记录在 `transfer.volume_jump_m3` |
| `ale-balance` | 历史样本间的全部流体边界，`balance.json` 的 `swept_contact[]` 含时间范围。固体外表面需要另行检查 |
| `mesh-study-run` 及回放 | 实测周期内的共形流固表面。两侧轨迹在允许误差内仍有差异时，分别使用两侧位移重建共享面并核查 |

`move-tet --swept-contact limits.json` 可读取以下 JSON。重划、换层和 ALE 审计可把同一对象放在设置文件的 `swept_contact` 键中。各字段可省略，下面给出默认值。

```json
{"max_depth": 24, "max_pairs": 3000000, "max_tests": 8000000}
```

限制按每次表面调用计，分别控制时间二分深度、包围盒筛选后的三角面对数、全部三角形与三角面对的区间检查总次数。区间深度允许 0 至 36，三角面对数上限一亿，区间测试数上限三亿。重叠积分使用独立的顶层 `max_pairs`。增加预算无法消除真实的几何接触。
