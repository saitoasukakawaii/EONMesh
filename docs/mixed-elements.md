# 共形混合单元的插值、积分与线性场检验

包含 Tet10 或 Tet4/Tet10 过渡的升阶包请使用[曲边有限元检验](tet10-fe.md)，它会从升阶记录核对约束关系。

用共用节点的 Tet4、Wedge6、Pyramid5 和 Hex8 实际组装一致质量矩阵与单位扩散系数的刚度矩阵，检查常数场、仿射场、分材料通量和相邻单元面上的插值。坐标用米。输入为单一体网格 VTU 文件，不能混入边界块。

```sh
python -m pip install ".[surface,centerline]"
python -m eonmesh build examples/branch-advanced-fsi.json -o out/branch
python -m eonmesh check out/branch
python -m eonmesh topology out/branch --strict
python -m eonmesh mixed-fe out/branch/layered.vtu --settings examples/mixed-fe.json -o out/patch
python -m eonmesh mixed-fe-check out/branch/layered.vtu out/patch
```

也可使用 [截面扫掠](subdivision-sweep.md) 或 [规则核心](polyhedral.md) 输出的 `volume.vtu`。在棱柱分层网格包中请选 `layered.vtu`，同目录下的 `volume.vtu` 是四面体版本。若输入提供 `RegionID`，逐材料独立计算外法向通量贡献，共形界面在相邻区域中取反向。省略时作为单材料处理。若输入有 `Volume_m3`，逐单元与形函数映射体积比较。

## 检查内容

| 单元 | 参考插值和积分 | 几何条件 |
|---|---|---|
| Tet4 | 重心线性插值，四点二次精确积分 | 正体积 |
| Wedge6 | 三角形线性函数与轴向线性函数相乘，三角形积分使用变量代换 | 解析检查三条轴向棱上的二次行列式极小值 |
| Pyramid5 | 双线性底面乘以 1−t，顶点函数为 t。在折叠立方体上积分，侧面退化为线性三角形 | 去除锥尖的 (1−t)² 因子，检查底面四角的约化行列式 |
| Hex8 | 三线性插值与张量积高斯积分 | 将三方向二次的行列式转为 Bernstein 系数，必要时递归细分参考域。无法确定为正时拒绝 |

三角形面和四边形面分别与 Tri3 和 Quad4 基函数逐面比对。相邻单元必须共享完整的反向面环。每个物理方向用线性函数 x、y、z 检查刚度矩阵乘积与外表面积分的法向通量是否相符。双线性四边面按真实的双线性映射积分。另将这三个线性函数设为狄利克雷边值，求解内部节点并检查重现误差。若没有内部节点，报告中该误差为 null。

对非四面体，刚度矩阵从每轴 3 点高斯积分开始，仅对相邻阶次矩阵相对 Frobenius 差超过 `tolerance` 的单元增加积分点。默认容差 1e-5，`max_order` 默认 6，允许 4 至 20。该差值是积分收敛指示量，不是严格误差上界。`require_convergence: true` 可在仍有未达标单元时停止发布。直接求解限于 6 万个内部节点，可用 `solve: false` 跳过求解，保留矩阵和通量检验。

对 Pyramid5，可选择 `pyramid_rule="axial_exact"`，见 `examples/mixed-fe-ridge.json`。两个切向导数都带有 1−t 因子，因此物理形函数梯度与高度参数 t 无关。保留底面二维高斯积分，高度方向对刚度乘 1/3，对质量矩阵的底面相互项、底面与顶点交叉项和顶点自身项分别乘 1/5、1/20 和 1/30。这些系数已经包含体积因子 (1−t)²。此时 Pyramid5 的 `QuadratureOrder` 指底面每轴的积分点数。默认 `tensor` 沿用原三维积分规则，旧结果可以原样复核。细化后的分叉算例中有一个金字塔在 10 阶的相对变化仍为 1.27 × 10⁻⁵，11 阶降至 5.03 × 10⁻⁶。

## 结果

- `elements.json` 给出区域通量误差、界面类型计数、质量积分与几何体积差、常数残差、解误差及未收敛积分数。
- `patch.vtu` 的 `RelativeStiffnessChange`、`QuadratureOrder` 和 `JacobianBound_m3` 可定位单元。节点上有集中质量、通量残差和实际求解时的仿射场误差。
- `operators.npz` 存储两个 CSR 矩阵，行列顺序与原始 VTU 节点一致。

```python
import numpy as np
from scipy.sparse import csr_matrix
with np.load("out/patch/operators.npz") as data:
    def operator(key):
        entries = tuple(data[key + "_" + k] for k in ("data", "indices", "indptr"))
        return csr_matrix(entries, shape=tuple(data["shape"]))
    M = operator("mass")
    K = operator("stiffness")
```

这些是连续标量有限元的局部和整体检验。结果不验证流固本构、压力稳定性、时间推进或任意几何的全局无交叠。单层悬挂约束另用 `hanging-tet` 验证。导入 EONSim 前仍应确认目标后端提供所用单元和物理方程。
