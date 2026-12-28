# STEP 与 BREP 共形扫掠

`cad-sweep` 适用于沿同一直线平移的一个或多个实体。端面需为垂直于轴线的平面，侧面沿轴线延伸。允许孔、台阶、内部端面和共享拓扑的材料界面。弯管、扭转和连续变截面需要其他划分方法，可以使用[非结构四面体](direct-fsi.md)。

## 从台阶流道开始

在源码目录运行以下命令。每次生成时选一个尚不存在的输出目录。

```sh
python -m pip install ".[cad,surface]"
python -m eonmesh cad-sweep examples/stepped.brep --settings examples/stepped-sweep.json -o out/step
python -m eonmesh cad-sweep-check examples/stepped.brep out/step
python -m eonmesh check out/step/mesh
```

该算例长 6 mm，在 3 mm 处收窄。程序把端面投影到公共截面上，用 OpenCASCADE 切分投影重叠区，再逐段判断哪些区域有实体。宽侧的一组网格柱在台阶处终止，其余网格柱贯通。两个轴向区间各分 12 层，得到 864 个 Hex8，总体积为 13.5 mm³。单独的求解器网格包含 5,184 个 Tet4。

也可在工作台载入 `examples/stepped-cfd.json` 和同目录的 `stepped.brep`，生成后在「网格处理」选择「CAD · 自动分区与共形扫掠」。

## 流固双域

```sh
python -m eonmesh cad-sweep examples/two-solids.brep --settings examples/cad-sweep.json -o out/pair
python -m eonmesh cad-sweep-check examples/two-solids.brep out/pair
python -m eonmesh mixed-fe out/pair/mixed/volume.vtu -o out/pair-fe
python -m eonmesh mixed-fe-check out/pair/mixed/volume.vtu out/pair-fe
```

在[双域配置](../examples/cad-sweep.json)中，`volumes` 和 `surfaces` 把物理标签映射到 CAD 实体与面编号。流体和固体共享的面自动取得标签 3。导入其他几何时应先核对实际编号。相邻投影块共享边和节点，配套 Tet4 网格沿同一全局顺序三角化公共面。

| 参数 | 含义 |
| --- | --- |
| `units`、`size`、`axial_size` | 几何单位、截面目标尺寸、轴向最大分层间距 |
| `axis` | 可选的非零三维向量。省略时优先选连接入口和出口的可行轴，再比较跨度 |
| `style` | `auto` 允许四边形和三角形混排，`triangles` 生成棱柱，`quads` 要求截面全四边形 |
| `max_cells` | 混合体单元预算，默认 500,000。配套的 Tet4 数量可更大 |
| `max_volume_error`、`max_face_area_error` | 每个实体体积和每张面面积的相对误差上限，默认分别为 3% 和 5% |
| `max_chord` | 可选的侧面采样距离上限，按输入单位计。采样点为角点、边中点和面中心，未给出连续曲面的全局误差界 |
| `tet_companion`、`min_tet_quality` | 默认生成配套求解器网格，可设为 `false` 关闭。最低质量按 Tet4 的 mean ratio 验收 |

## 复核结果

- 在 ParaView 中打开 `mixed/volume.vtu` 查看材料、CAD 实体、截面分块、轴向层、体积及雅可比下界。用 `mixed/boundaries.vtu` 核对边界标签、CAD 面编号、两侧单元及采样偏差。VTU 中长度以米计。
- `mixed/profile.vtu` 保存参考截面，`mixed/layout.npz` 保存分层和节点对应关系。核对 `mixed/sweep.json` 中的轴向断点、各区间实体编号、体积和面面积偏差。
- 默认生成的 `mesh/` 可交给 Tet4 求解器。`cad-sweep-check` 需要原始 CAD 文件，会重新生成几何并核对文件集合、数据、摘要和求解器网格。更换 Gmsh 或 OpenCASCADE 版本可能导致截面划分变化，建议使用生成时的环境复核。
