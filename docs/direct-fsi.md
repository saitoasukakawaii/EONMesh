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
| `type` 为 `tube`，`algorithm` 为 `delaunay`、`pdel3d` 或 `frontal` | 分别选择 Gmsh 三维算法 1、11 或 4。Frontal 使用 Netgen，内部也可能用到 Delaunay 步骤 |
| `threads` | Gmsh 线程数。并行算法和现有配方的默认值见 [Gmsh 5 使用说明](gmsh5.md) |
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

## CAD 指定层高

对已有的共享拓扑 CAD，可安装 `python -m pip install ".[reverse]"` 并直接运行下列命令。默认配方使用 Gmsh 5、TetGen、SciPy 和 libigl，已有 BREP 或 STEP 无需 MMGS 或 FreeCAD。指定算法和兼容性详见[算法选择](gmsh5.md)。

```bash
python -m eonmesh build examples/layered-cad-fsi.json -o out/cad-layers
python -m eonmesh check out/cad-layers
python -m eonmesh topology out/cad-layers --strict
```

[示例配方](../examples/layered-cad-fsi.json) 在 `geometry` 中设置以下字段，使用配方长度单位。

```json
"boundary_layer": {
  "first_height": 0.06,
  "layers": 2,
  "growth": 1.25,
  "smoothing_iterations": 4
}
```

首层从流固界面向流体生长，每层高度乘以增长率。示例两层分别为 0.06 和 0.075 mm。层高沿内向节点列测量，方向来自角度加权的界面法向，平滑步数默认为 4，端口边缘方向投影到端口平面。曲面处单个四面体的面法向高度和壁面第一单元中心距离可能不同。

先对 CAD 做一次二维剖分。保持固体侧和共享界面不动，将端口边缘的位移调和延拓至端口内部。每个界面三角形每层直接连接出三个 Tet4，相邻列使用一致的对角线。验证偏移、相交和有向体积后，对流体核心与固体域一起调用一次三维 Delaunay。全程不生成六面体背景网格。全界面统一分层时，若界面三角形数为 F，流体层数为 N，近壁区固定生成 3 × F × N 个四面体，核心和固体的单元数另计。可用 `refinement_balls` 同时控制局部表面与体内尺寸。

- 适用于一块连通流体和一块连通固体，端口须平面且边缘互不相交。每个流体端口使用独立标签。默认覆盖整个流固界面，也可通过下面的选区分别设置层高。
- 使用 Python 内核和 Delaunay。偏移过厚造成翻折、相交或非正体积时停止生成，可减小首层高度、层数或增长率。不会自动压缩层厚。
- `boundary_layer` 与 `near_wall`、`surface_slip`、全域 MMG 或 PDE 优化互斥。可用 `repair` 限定物理体域及物理面邻域，保持各层连接和层高。选区内只有未锁定的体内节点可动。
- `volume.vtu` 的 `LayerID` 中 −1 表示整个固体，0 表示流体核心，1 到 N 对应各流体层。`direct.json` 中的 `measurements` 按层列出实测列高范围（米）、最大偏移误差、单元数和最低 Mean Ratio。`check` 用导出的节点重新计算位移并核对连接、端口条带和分域，保留原始节点编号以便回读。

## 流固界面局部分层

运行 `python -m eonmesh build examples/local-cad-fsi.json -o out/local`，再运行 `python -m eonmesh check out/local`。工作台中打开「Delaunay · 流固界面局部分层」，切换到「界面加密选区」查看选择结果，或用「局部分层剖视」检查体网格。

下面的对象可直接用作 `geometry.boundary_layer` 或逆向建模的 `--layer-config` 文件。坐标、半径、面尺寸和高度使用配方单位，逆向建模时使用 mm。

```json
{
  "max_layer_tetrahedra": 2500,
  "patches": [
    {
      "surfaces": [1],
      "ball": {"center": [2, 1.8, 0], "radius": 1.15},
      "size": 0.34, "first_height": 0.065, "layers": 2, "growth": 1.25
    },
    {
      "ball": {"center": [6, 0, -1.8], "radius": 1},
      "first_height": 0.085, "layers": 1
    }
  ]
}
```

- 每个选区至少提供 `surfaces`、`ball` 或 `geodesic` 之一。沿壁半径、虚拟拓扑和总量设置见 [CAD 网格控制](cad-planning.md)。面编号来自 `eonmesh inspect` 的分割后 CAD 公共面，不能填写物理界面标签 3 或 13 来代替编号。选择球心到界面三角形中心距离不超过半径的三角形。同时提供面和球时取交集。单个选区也可直接在 `boundary_layer` 内填写上述选择条件和层参数。
- 每区独立设置首层高度、层数、增长率（默认 1）。可选的 `size` 是小于全局尺寸的切向目标尺寸，只施加到选中范围的界面及其边缘，实际三角形尺寸受 CAD 和邻接约束影响。流固两侧共用该剖分。仅需法向加密时省略 `size` 可以减少面片。
- 默认在选中三角形的顶点上生长节点列。两区选中同一个三角形会报错，仅共享边或点时共用节点按列表顺序归属第一个选区。空选区会报错。要给其余区域保留基础层，可在 `patches` 同级另设 `first_height`、`layers` 和可选的 `growth`，未分配的节点使用最后一个编号。
- 每个界面三角形的近壁 Tet4 数恰好是三个顶点各自层数之和。某列到达目标层数后保持末端不动。相邻三角形按统一对角线形成过渡，未触及的三角形直接由核心和固体共用。设置 `max_layer_tetrahedra` 时，程序在二维剖分后精确计数，超过上限会在三维剖分前停止并给出所需数量，保留原有参数。上限只计近壁和过渡单元，核心和固体由 Delaunay 单独决定。
- `boundaries.vtu` 的 `CADFaceID` 指明共享 CAD 面，`LayerPatchID` 指明选中的三角形。编号从 1 开始，0 表示未选中。`volume.vtu` 的 `LayerPatchID` 按产生该四面体的节点列标记，核心与固体为 0。过渡区可有未选中的三角形邻接已标记的四面体。物理边界与材料标签独立保留。
- `direct.json` 的 `patches` 与 `measurements` 按选区和层号记录实际数量、层高及质量。`layer_tetrahedra` 为实际近壁单元数，`full_coverage_tetrahedra` 为同一界面按最大层数全覆盖时的近壁单元估算，两者均不含流体核心和固体。比较网格总量请用 `quality.json` 中的 `tetrahedra`。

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
- 体域优化锁定外边界、材料界面和管道或 CAD 的所有分层面。选区内的 Python 优化器除邻点均值和加权目标外，还尝试沿最差单元组的累计质量梯度移动。仅接受满足正体积、相对体积下限和质量守卫的移动。target 为候选筛选阈值，最终质量下限由 quality.min_mean_ratio 决定。
- 可查看 `cad_slip.json` 和 `repair.json` 中的移动次数和质量变化。回读时分别核验两个阶段，任何未授权的位置变化均导致失败。未选中的体域与优化前的同一次生成结果比较。重新生成的两次非结构网格可能存在编号或连接差异。

`fluid.msh` 与 `solid.msh` 按域使用局部编号，`interface.csv` 映射同一位置的节点。两侧界面三角形必须匹配且反向。网格验收不涵盖 FSI 物理求解、近壁 y+ 或网格无关性验证。
