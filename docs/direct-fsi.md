# 直接生成流固共形 Tet4

## 快速开始

在源码根目录执行以下命令。输出路径应为新目录。在 Linux 上 Gmsh 可能还需要系统库 libGLU。

```bash
python -m pip install ".[direct]"
python -m eonmesh build examples/direct-fsi.json -o out/direct
python -m eonmesh check out/direct
python -m eonmesh topology out/direct --strict
python -m eonmesh build examples/direct-cad-fsi.json -o out/cad-frontal
python -m eonmesh build examples/cad-near-wall-fsi.json -o out/cad-wall
```

使用工作台可安装 `python -m pip install ".[direct,gui]"` 后运行 `python -m eonmesh gui`。界面提供算法选择、分层着色、剖切和两阶段优化报告。已有的参数管配方仍可按原方式执行。

## 直接划分管道

以 [direct-fsi.json](../examples/direct-fsi.json) 为例。以下各项属于 `geometry`。

| 配置 | 作用 |
| --- | --- |
| `type` 为 `tube`，`algorithm` 为 `delaunay` 或 `frontal` | 分别选择 Gmsh 三维算法 1 或 4。Frontal 使用 Netgen，内部也可能用到 Delaunay 步骤 |
| `stations` | 沿 X 轴给出半径与壁厚。全部省略 thickness 可生成单流体 CFD |
| `size` | 非结构体网格和端面中央的目标尺寸。没有固定单元数或最大边长保证 |
| `axial_size`、`sectors` | 沿轴向的最大站距和每圈的周向分段 |
| `boundary_layer` | 可选。指定 layers 及 first_height 或总厚度 thickness，两者选一。growth 为从流固界面向流体核心的相邻层宽比 |
| `wall_layers` | 固体壁厚的等分层数，默认为 1 |
| `surface_slip.surfaces` | 可选。选择 1、2、11、12 中的一个或多个端面，锁定各层交线。没有可移动节点时报告 0 次移动 |

`boundary_layer` 使用管道截面的径向距离。示例中首层为 0.15 mm，第二层为 0.195 mm。斜壁的法向距离与径向距离可能不同。所有长度使用配方单位。此路径不使用旧管道的 radial_layers 或顶层 growth。没有固体时不能指定 wall_layers。

程序只预先构建端面和侧面三角形。相邻体域对同一曲面采用相反方向引用。Gmsh 一次生成三维 Tet4，并在该次划分中优化单元。不会预划整个密集体网格，也不读取参考体网格做删减。端面中央采用二维 Delaunay。层内允许非结构节点，因此层宽描述两张相邻约束面之间的距离，不保证每个四面体都跨越一整层。

在 `volume.vtu` 中，RegionID 为 10 或 20，LayerID 为 0 表示流体核心，正数表示从壁面向内的第几层流体，负数表示从界面向外的第几层固体。`direct.json` 记录算法、以米为单位的层宽、各层单元数。`check` 从单元邻接重建各层交界，核对节点位置、三角面连接、标签和体域。检查已导出的结果无需再运行 Gmsh。直接管道暂不串联改变分层边界的全域 MMG 或 PDE 操作。

## CAD 实体

先用 `python -m eonmesh inspect examples/two-solids.brep --units mm` 获取 OCC 共同分割后的实体和面编号。CAD 使用 `volumes` 映射流体 10、固体 20。实体的公共面由拓扑推导。指定面滑移时使用 **CAD 外表面编号**，例如 [阵面推进配方](../examples/direct-cad-fsi.json) 选择的 CAD 面 4 对应物理外壁 14。CAD 曲线、角点和材料界面均锁定。

[近壁加密配方](../examples/cad-near-wall-fsi.json) 使用 Delaunay 的距离尺寸场。可通过 `near_wall.surfaces` 指定一组流固公共 CAD 面，省略则使用所有流固公共面。厚度 thickness 内采用局部目标 size，再经 transition 宽度过渡到全局尺寸。距离来自 Gmsh 的曲面采样，场仅作用于流体体积内部。此方式不承诺等距层数、精确首层高度或固体重新生成后逐字节相同。Frontal 不使用该选项。

## 指定面和物理体域优化

可先通过 `geometry.surface_slip` 移动指定面上的内部节点，再通过配方顶层的 `repair` 优化体域。后者使用物理标签，适用于标准固定拓扑 Tet4。

```json
"repair": {
  "regions": [10],
  "boundaries": [1],
  "rings": 4,
  "target": 0.9,
  "passes": 2,
  "max_moves": 400
}
```

- 仅设置 `regions` 为 `[20]` 时，仅优化固体内部。设为 `[10]` 时，仅优化流体内部。
- 指定 `boundaries` 时，以对应物理面的顶点为起点，沿所选域内的单元边扩展 rings 步，默认 1 步。物理面 3 对应流体侧，13 对应固体侧。面与域不匹配会报错。
- 体域优化锁定外边界、材料界面和直接管道的所有分层面。选区内的 Python 优化器除邻点均值和加权目标外，还尝试沿最差单元组的累计质量梯度移动。仅接受满足正体积、相对体积下限和质量守卫的移动。target 为候选筛选阈值，最终质量下限由 quality.min_mean_ratio 决定。
- 可查看 `cad_slip.json` 和 `repair.json` 中的移动次数和质量变化。回读时分别核验两个阶段，任何未授权的位置变化均导致失败。未选中的体域与优化前的同一次生成结果比较。重新生成的两次非结构网格可能存在编号或连接差异。

`fluid.msh` 与 `solid.msh` 按域使用局部编号，`interface.csv` 映射同一位置的节点。两侧界面三角形必须匹配且反向。网格验收不涵盖 FSI 物理求解、近壁 y+ 或网格无关性验证。
