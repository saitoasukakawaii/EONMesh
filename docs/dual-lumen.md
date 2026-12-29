# Two flow channels in one elastic wall

An axial dual-lumen reconstruction can contain two open fluid paths enclosed by one wall and a continuous septum. A meshing defect can also split a fluid mesh. Declare the expected fluid count in the import recipe before building. Never infer an exemption from the number found by the audit.

```json
{
  "version": 1,
  "geometry": {"type": "tet_mesh", "path": "fsi.npz", "fluid_components": 2},
  "units": "mm",
  "quality": {"min_mean_ratio": 0.005}
}
```

Use the default of one when a reviewed opening connects the lumens. Two requires region 10 for fluid, region 20 for a common solid, two face-connected fluid components with disjoint node sets, and a single connected solid. Each channel must have one connected inlet patch (1), one connected outlet patch (2) and an interface (3). Continue to check boundary orientation, closedness, nonmanifold edges, element quality and the pairing of the split domains. The saved recipe drives both build and re-import audits.

The example threshold is a rejection floor for exploratory geometry. Check low-quality tails, local thickness resolution and time and space refinement before using results quantitatively. Separate physical conditions per opening or different material laws for flap and wall require additional modeling.

Run `tests/test_topology.py` and `tests/test_dual_lumen.py` for connected, separated and invalid imports. EONMedImage's `tests/test_labelled_tet_integration.py` also exercises five-label imports when EONMesh is importable. Keep patient volumes, cropped geometry, local study paths and solver output outside the repository.

## 独立双腔的生成、派生和复查

用下面的合成影像复现。流体材料 1 和 2 之间有一层连续的材料 3，材料 4 构成外壁。端口按影像轴选取，所有测量使用物理坐标。工作台的「影像标签建网」提供同一组输入，可查看两条流道的体积、进出口面积、界面面积和最差单元。

```sh
python -m pip install ".[image]"
python examples/image-dual.py out/dual.npz
python -m eonmesh image-tet out/dual.npz --settings examples/image-dual.json -o out/dual
python -m eonmesh image-tet-check out/dual.npz out/dual
python -m eonmesh topology out/dual/mesh --strict
```

- `flow.fluid_components=2` 需要共同实体和出口标签 2。每腔的入口、出口分别只允许一个边连通片。两腔不能共享节点。严格模式检查闭合面的边方向以及每个节点周围的三角形是否组成单个连续扇区。通过边配对仍可能存在只在一个点相接的两片表面。
- 从已核验的求解包读取流道声明。细分、翻转、粗化、局部优化、边界层插入、四面体推进、对偶多面体和移动网格重划会继续核验该声明。端口标签可以共用，各个不连通的平面端口独立约束。重建后的 Tet4 包应同时检查外部配方、求解包内配方和原始 NPZ。
- `domains.fluid.channels` 以入口面积重心的位置排序，按 X、Y、Z 比较，重心相同时按面积排序。排序用于展示，不能充当解剖标签或持久的流道标识。入口都用 1，出口都用 2，界面都用 3。为两条流道施加不同载荷需要另外设置边界模型。
- 示例产生 3,168 个 Tet4。两腔分别有 768 个流体 Tet4，体积各 19.2 mm³，每个入口和出口面积为 4 mm²。移除一段隔膜使两腔连通后，原双腔配方会被拒绝。具有真实连通破口的五标签模型按[影像夹层示例](image-tet.md)核验。

使用[动网格守恒与定向复查](ale-balance.md)可逐腔读取流量和运动网格误差，避免两腔的反向偏差在总和中抵消。
