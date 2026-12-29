# 多标签影像到共形 Tet4

从已分割的整数标签体开始。示例只用于验证网格和材料标签的传递。安装 `python -m pip install ".[image,gui]"`，用 `python -m streamlit run eonmesh/gui.py` 打开「影像标签建网」。左侧可选旋转管段、平面简化、连续隔膜双腔、五标签夹层或上传本地 NPZ。切片沿影像轴显示，网格沿物理坐标轴剖切。每个连通区域都有独立的体积误差记录。

## 可重现示例

在 EONMesh 根目录运行，使用新输出路径。

```sh
python examples/image-tube.py out/tube.npz
python -m eonmesh image-tet out/tube.npz --settings examples/image-fsi.json -o out/tube-fine
python -m eonmesh image-tet-check out/tube.npz out/tube-fine
python -m eonmesh check out/tube-fine/mesh
python -m eonmesh image-tet out/tube.npz --settings examples/image-free.json -o out/tube-free
python -m eonmesh image-tet-check out/tube.npz out/tube-free

python examples/image-dual.py out/dual.npz
python -m eonmesh image-tet out/dual.npz --settings examples/image-dual.json -o out/dual
python -m eonmesh image-tet-check out/dual.npz out/dual
python -m eonmesh topology out/dual/mesh --strict

python examples/image-dissection.py out/labels.npz
python -m eonmesh image-tet out/labels.npz --settings examples/image-dissection.json -o out/labelled
python -m eonmesh image-tet-check out/labels.npz out/labelled
python -m eonmesh anatomy-check out/labelled/mesh
```

| 合成影像 | 操作 | 实测结果 |
|---|---|---|
| 旋转管段，1,010 个占用体素 | 平滑 6 次，流体侧界面单元全边细分 | 23,416 个 Tet4，2,240 个同节点流固界面三角形，最大位移 0.06361 mm 以内 |
| 同一管段 | 保持原体素外形，删除共面内部点，再由 TetGen 重填 | 6,060 个 Tet4 减至 2,327 个，端口保持，最大分区体积相对误差小于 1e-13 |
| 连续隔膜双腔 | 显式声明两个流体连通域 | 3,168 个 Tet4，两条流道各 19.2 mm³，四个端口面积各 4 mm² |
| 双破口夹层 | 平滑并按标签 5 加密 | 7,000 个 Tet4，五个标签共六个连通区。两个破口分别与两腔接触 |

上表为本次运行记录，具体重填数量依赖 TetGen 版本。表面积下降和体积保持衡量几何变化，不证明影像分割或物理计算的准确度。

## 输入约定

NPZ 恰好包含四个数值数组。工作台预览要求各数组解压后不超过 128 MiB。

| 字段 | 含义 |
|---|---|
| `labels_zyx` | 三维整数数组，0 是背景，正整数是材料号。与标签方位无关的边接触或点接触导致局部非流形时拒绝生成 |
| `spacing_mm` | 三个正间距，按 X、Y、Z 顺序 |
| `origin_mm` | 体素 [0,0,0] 的中心位置 |
| `direction` | 3×3 右手正交矩阵，列分别为三个影像轴的物理方向 |

`image-tet` 的设置可省略。省略 `flow` 时保存通用材料网格，不推断边界角色。原始共节点体素网格仍可用 `voxel-hex` 导出。

有连续隔膜时可用 [`flow.fluid_components=2`](dual-lumen.md) 声明两条独立流道。影像分区、平滑、细化和求解包回读都应保留这一拓扑。如果隔膜有破口使两腔连通，使用默认的单个流体连通域。

## 控制与检查

1. 对每个体素沿相同的体对角线分成六个 Tet4。验证这些单元与原始材料界面及外表面的对应关系。保留材料交线，`lock_planes` 可以指定 `x-`、`x+`、`y-`、`y+`、`z-` 或 `z+`。面名指占用区域沿影像轴的最小或最大坐标。
2. 用四边形的真实边计算表面邻点平均，避免三角形对角线造成的方向偏置。对每个面连通材料区施加单独的体积约束，用有向面面积向量计算体积梯度。每步回退直至物理表面积下降、所有体积恢复且质量通过。共用界面面积只计一次。设 `iterations` 为 0 可以保持阶梯边界。
3. `max_shift_vox` 限制以体素间距归一化后的位移范数，必须小于 0.5。未占用点位移延拓为零，固定单纯形切分上的三个轴向差分给出位移梯度范数的上界，接受阈值为 0.98。另对每个源 Tet4 的完整直线运动取行列式三次多项式的极小值，检查 `min_jacobian`。输出还检查 `min_mean_ratio`、表面自交和体积。源运动检查发生在简化和细分之前。
4. 可选 `simplify` 只在材料对及标签一致的共面三角盘上删点，保留边界轮廓。用 TetGen 一次恢复全体材料面，在未约束面间搜索连通区域，按约束面两侧的方向分配材料并剔除内部空腔。若约束面未恢复，减少删点轮次重试。要求的最小减少比例由 `min_reduction` 指定。弯曲面上可能没有可删除的节点。重填可改变所有内部连接。
5. 可选 `refine` 按 `labels` 选材，`interface_only` 只标记接触材料界面的单元。支持全边与最长边细分，邻侧同步补齐过渡，子单元继承所属材料。目标长度 `max_edge_m` 使用米，`simplify.max_volume_mm3` 使用立方毫米。
6. `flow` 必须明确分配全部非零材料，配置入口影像面和各出口影像面到物理标签的映射。端面原有节点锁定。要求端口落在占用范围的外平面上。流固模型的其他流体表面必须被固体包围。五标签模式 `anatomy` 还会核验真假腔、内膜片、外壁和破口之间的接触关系。一般斜切端口需要显式标界的网格导入。

## 输出

- `materials/volume.vtu` 和 `materials/boundaries.vtu` 给出原材料 ID、共享面两侧 ID、物理体积与边界位移。`ImagePlaneID` 的 1 至 6 对应上述六个影像面，0 表示其他面。
- `materials/image.json` 记录设置、输入摘要、连通性、位移上界和阶段指标。`materials/mapping.npz` 保存格点、拟合前后坐标、体素索引、方向和分量体积。无重填时 `source_cell` 可追溯到原始四面体。重填后使用 `refill_parent` 和 `refill_cells`，仅保留曲面对应关系，不宣称存在原体素单元间的一一对应。
- 配置 `flow` 后，`mesh/` 含独立可核验的 EONSim 包，`recipe.json` 与 `mesh.npz` 可复建。求解器物理域号为流体 10、固体 20。核验时同时提供原影像和结果目录。
