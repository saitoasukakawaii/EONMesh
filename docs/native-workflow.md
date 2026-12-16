# CPP-21～35 · 混合网格、自适应与场映射

在仓库根目录按[原生内核说明](native-core.md)安装编译器和 GMP。
本阶段需要 eonmesh-native 0.2.0，已有环境需同步更新原生扩展。

```bash
CXX=g++ python -m pip install . ./native
python -c "import _eonmesh"
python -m unittest -v tests.test_cpp
python -m tests.verify_cpp_fsi
```

现有入口保持 Python 默认值。对支持双实现的函数传入
`backend="native"`，其余新增入口在 `eonmesh.native` 中。
C++ 头文件位于 native/include/eonmesh。坐标、位移和厚度使用同一长度单位，
度量为该单位的逆平方。EONSim 交接统一采用米。除 interface_pairs 的输出外，编号从 0 开始。

## 几何与单元

| 编号 | 入口 | 适用范围 |
|---|---|---|
| CPP-21 | native.extrude | 外法向三角形、每点指向内核的总位移、层数和壁面至内核方向的增长比 |
| CPP-22 | mixed_transition.audit_transition | Wedge6 沿三条柱线求二次行列式极小值并积分体积 |
| CPP-23 | mixed_transition.audit_transition | Pyramid5 消去锥顶因子，检查四角约化行列式并积分 |
| CPP-24 | mixed_transition.audit_transition | 混合三角面和四边面循环方向、拆面冲突、闭合外边界及面连通性 |
| CPP-25 | native.elevate、tet10_quality.jacobian_audit | Tet4 全局共边升阶、Tet10 三次 Bernstein 系数界与采样 |

挤出输入为单个面连通壁面片，所有节点均须使用。位移由调用者提供。
节点逐层从壁面到内核追加，棱柱的下三角指向内核，上三角指向壁面。
检查正雅可比和组合拓扑，远距离柱列相交仍需独立的表面碰撞检查。
当前接口不会代替原有完整网格工作流的碰撞保护。

混合单元顺序为 Tet4、Wedge6、Pyramid5。Tet10 角点后按 01、12、20、03、13、23
排列中点，升阶时保留原材料顺序。雅可比由四个顶点处的导数矩阵直接组合，
与 Python 的 20 点插值实现分开。状态 1 表示下界通过，0 表示未判定，-1 表示发现非正采样。
`tet10_subdivision.audit_recursive(..., backend="native")` 在 C++ 做初筛，
未判定部分继续使用 Python 有预算的细分检查。浮点界不构成精确算术证明。

## 度量和网格优化

| 编号 | 入口 | 约束 |
|---|---|---|
| CPP-26 | native.metric_lengths | 两端 SPD 张量算术平均定义的边长，保持输入边序 |
| CPP-27 | metric_gradation.smooth | C++ 同步迭代约束对数度量差，NumPy 做谱分解和结果复核 |
| CPP-28 | native.refine_metric | 标记单元按度量长度筛边，同长按节点编号排序，单次选择互不共享单元的完整边星 |
| CPP-29 | native.refine_metric | 可选内部边、流固界面边或两者，固定外表面，按源单元顺序返回父编号 |
| CPP-30 | repair.relocate | 邻点均值和加权对面中心试探，检查平均比质量、可选二面角、相对体积及分区保护 |

`edge_policy` 可选 interior、interface、both，默认 interior。
`marked` 是候选单元编号。拆分完整边星时可能涉及邻接的未标记单元。
`threshold` 是无量纲长度下限，`max_edges` 限制成功拆分数。
返回 edges 中第 i 条边的中点编号为原节点数加 i。无合格候选时返回原网格和空边表。
本次不修改旧壁面、分叉路径或外部 MMG 的控制参数。

## 场与流固界面

| 编号 | 入口 | 约束 |
|---|---|---|
| CPP-31 | native.nested_p1 | 以父四面体重心坐标插值连续节点场，逐父单元检查四个一次矩 |
| CPP-32 | conservative_transfer.prolong、restrict | 嵌套 P0 延拓和体积加权限制。先用 nested_geometry 核对材料、包含及体积 |
| CPP-33 | conservative_remap.build_map、OverlapMap.apply | 非嵌套 Tet4 的分材料 P0 投影，建图与应用分别显式选后端 |
| CPP-34 | domains.interface_pairs | 以相同坐标双射，检查容差内歧义和反向面序，按流体编号返回 1 基配对 |
| CPP-35 | native.interface_loads | 给出每个流体界面三角形上作用于流体的常向量面力密度，返回两侧节点力、配对、合力与力矩残差 |

嵌套输入假定为共形、不重叠的网格。跨材料不连续的 P1 场须先分域。
非嵌套映射使用 Python AABB 搜索候选，C++ 对 binary64 输入用 GMP 有理数裁剪，
将体积转回 double 后检查源和目标覆盖。不能用重归一化弥补缺失体积。
这条路径不依赖 SciPy。精确裁剪有额外成本，应按实际数据测算。
面力密度按标签 3 的流体三角面顺序排列，在每个顶点累加三分之一面积权重，
再依配对反号传递到标签 13 的固体界面。物理守恒方程和重启动资格由 EONSim 检验。

## 可复现的交接算例

[验证脚本](../tests/verify_cpp_fsi.py) 读取 [变壁厚狭窄管](../examples/tube-fsi.json)，
用原始外表面标签重建双域，核对共享节点、仿射场、含正负值的单元场及界面力。
本地 Linux 验证中，64 条流固界面边细化后，49,920 个 Tet4 增至 50,176 个，
配对节点从 1,312 对增至 1,376 对。验收按容差进行，末位数会随浮点库而变化。
这是合成几何上的网格与场传递检查，不包含求解器时间推进。
