# 曲边四面体的连续有限元检验

这个检验把几何阶次和场插值阶次分开。输入是已复核的 Tet4 源网格包，以及 `adaptive-tet10` 或 `quadratic-tet` 的升阶结果目录。高阶单元使用实际曲边映射。装配范围包含原始包的所有材料，测试方程是单位扩散系数的标量问题。其误差衡量离散实现与试验解之间的差异，不能代表血流或流固耦合解的误差。

## 复现

```sh
python -m pip install ".[fe]"
python -m eonmesh build examples/wcn-fsi.json -o out/straight
python -m eonmesh adaptive-tet10 out/straight --settings examples/adaptive-order.json -o out/tight
python -m eonmesh tet10-fe out/straight out/tight -o out/matching
python -m eonmesh tet10-fe-check out/straight out/tight out/matching
python -m eonmesh tet10-fe out/straight out/tight --settings examples/tet10-fe-linear.json -o out/linear
python -m eonmesh tet10-fe-check out/straight out/tight out/linear
```

如果升阶时传入了 `--prescription targets.npz`，有限元检验和复核命令也要传入原文件。在[工作台的自适应升阶](tube-error.md)中，可勾选「比较同阶与全域一阶试验场」。选择试验解误差或梯度误差后，可以在同一个视角切换两种插值。下载包会包含 `tet10-fe-matching` 和 `tet10-fe-linear` 两份结果。

## 怎样比较结果

下表复用同一份狭窄管源包。第一组用 `examples/adaptive-wall-bound.json`，第二组用 `examples/adaptive-order.json`，第三组用未指定边中点的 `quadratic-tet`。同一组中两行的节点坐标和单元连接完全相同。

| 几何 | 场插值 | 独立自由度 | 数值均方根误差 | 缩放梯度均方根误差 |
|---|---|---:|---:|---:|
| 管壁限值 100 µm | 全域 P1 | 427 | 0.00394592 | 0.0743462 |
| 管壁限值 100 µm | P1/P2 | 1,051 | 0.00368684 | 0.0737471 |
| 管壁限值 5 µm | 全域 P1 | 427 | 0.00308571 | 0.0661476 |
| 管壁限值 5 µm | P1/P2 | 1,663 | 0.00239732 | 0.0596747 |
| 整网直边 Tet10 | 全域 P1 | 427 | 0.00573536 | 0.0729718 |
| 整网直边 Tet10 | 全域 P2 | 2,977 | 9.2×10⁻¹⁷ | 3.8×10⁻¹⁵ |

第三组使用直边几何，参考坐标上的二次函数可以精确表示这里的物理二次试验解。曲边映射会把该试验解拉回为至多四次的函数。比较插值阶次时应在组内对照。不同组的物理域也发生了变化，不能直接据此排列管壁几何的保真度。

### 约束与装配

- `field_order="matching"` 为默认值。Tet4 使用 P1，Tet10 使用 P2。只要高阶边还邻接一次单元，中点值就取两个端点值的等权平均。程序从实际边关联关系重建约束，再比对升阶记录。共用边的端点和中点决定整条二次边，三角面上的六个节点决定整个二次迹。共形材料界面两侧的几何阶次必须一致。
- `field_order="linear"` 将全部中点的场值约束为端点平均，保留原始曲边坐标和雅可比。用 P 展开独立自由度。装配一致质量矩阵 PᵀMP 和刚度矩阵 PᵀKP，节点力通过 Pᵀ 汇总。
- Tet10 的质量被积函数在参考单元上至多七次。使用每轴四点的 Gauss–Jacobi 乘积公式，检查局部一致质量矩阵的正定性，并固定常数模态检查刚度矩阵。二次四面体的基函数积分可以为负，直边单元的角点为 −V/20，边中点为 V/5。输出保留原符号，不能直接把这些行和当成正定的对角质量矩阵。
- 曲边刚度通常为有理函数。每个二阶单元从每轴三点开始，比较相邻积分阶次所得刚度矩阵的相对 Frobenius 差。超过 `tolerance` 的单元继续提高阶次。默认容差 1e-6，`max_order` 默认 12，允许 4 至 20。差值是收敛指示量。达到上限时，默认 `require_convergence=true` 会拒绝发布。关闭后须查看 `unresolved_quadrature`，未收敛的结果只用于诊断。
- 对每个材料独立积分 Tri3 和 Tri6 上的形函数与有向面积向量的乘积。材料界面在两侧取相反符号。通过散度定理反算体积，再与体单元积分对照。同时核对常数场和三个物理坐标的弱通量平衡。全域 P1 在曲边几何上一般不能精确重现物理仿射场，故单独报告 `relative_field_flux_defect`，并用完整几何的 `relative_geometry_flux_error` 检查通量。

### 求解与复核

令 c 为原四面体角点包围盒中心，L 为其最大边长。把 u(x) = |x−c|²/(2L²) 作为二次试验解，求解 −Δu = −3/L²，并在全部外部独立节点施加精确狄利克雷值。材料界面是内部面。按体积计算数值误差均方根，把物理梯度误差乘 L 后计算均方根。另求解三组仿射场。可用 `solve=false` 跳过求解，保留矩阵和通量检查。直接求解限于 60,000 个内部自由度。

- `elements.json` 记录独立自由度、分材料体积与通量、积分阶次、未达标数和试验解误差。
- `patch.vtu` 保存原始几何与材料编号、单元积分统计。启用求解时还包含各单元的 `PoissonValueRMS` 和 `ScaledGradientRMS` 以及节点数值解和误差。
- `operators.npz` 中 `mass` 和 `stiffness` 作用于按 `independent` 排序的独立节点。`dirichlet` 是该缩减空间内的行号。P 的数组名前缀为 `prolongation`。三者均用 CSR 格式。矩阵未消去外部边值。以下代码检查内部方程。

```python
import numpy as np
from scipy.sparse import csr_matrix

with np.load("out/matching/operators.npz", allow_pickle=False) as z:
    K = csr_matrix((z["stiffness_data"], z["stiffness_indices"], z["stiffness_indptr"]),
                   shape=tuple(z["stiffness_shape"]))
    interior = np.setdiff1d(np.arange(K.shape[0]), z["dirichlet"])
    print(np.linalg.norm((K @ z["poisson_solution"] - z["poisson_rhs"])[interior]))
```
