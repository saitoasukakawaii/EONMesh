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
- `domains.fluid.channels` 以入口面积重心的位置排序，按 X、Y、Z 比较，重心相同时按面积排序。排序用于展示，不能充当解剖标签或持久的流道标识。入口都用 1，出口都用 2，界面都用 3。固定平面入口可用[逐腔节点速度表](inlet-profile.md)分别指定流量。
- 示例产生 3,168 个 Tet4。两腔分别有 768 个流体 Tet4，体积各 19.2 mm³，每个入口和出口面积为 4 mm²。移除一段隔膜使两腔连通后，原双腔配方会被拒绝。具有真实连通破口的五标签模型按[影像夹层示例](image-tet.md)核验。

使用[动网格守恒与定向复查](ale-balance.md)可逐腔读取流量和运动网格误差，避免两腔的反向偏差在总和中抵消。

## 重划和增减层时按腔守恒

以下样例生成一段有连续隔膜的合成双腔，初始 504 个四面体。两条流道各有 1.8 mm³。压缩长度 30% 并施加轻微剪切，使两个入口按 X 坐标排序时的先后关系发生变化。最小雅可比比值要求设为 0.8，完整一步无法通过，示例会在半程重划一次。

```sh
python -m pip install ".[image]"
python examples/dual_regrid.py out/dual-input
python -m eonmesh regrid-tet out/dual-input/initial/mesh out/dual-input/motion.npz --settings examples/dual-regrid.json -o out/dual-moved
python -m eonmesh regrid-tet-check out/dual-input/initial/mesh out/dual-input/motion.npz out/dual-moved
python -m eonmesh topology out/dual-moved/mesh --strict
```

1. `rbf` 延拓以材料界面和面连通分量为边界，分别构造带仿射项的三次径向基函数。每块有内部自由节点的区域最多使用 3,000 个控制点。给第一腔整片流体边界增加 20 μm 平移，第二腔边界固定时，其内部位移仍应为零。共同固体接受两侧界面的给定位移。
2. `regrid-tet` 分别重填每个流道和共同固体。初始时按入口几何给流道编号，随后通过受控边界节点的对应关系跟踪，避免单元重排或入口相对移动导致换号。每帧 VTU 的 `RegionID` 仍为流体 10 和固体 20。`Component` 取固体 0、流道 1 和 2。针对整个网格的积分约束行号为 1、2 和 20。只重建近壁层时，固体和核心不参与局部插值。
3. 可在 `motion.json` 查看 `frames[].segments[].remesh.components`。分别检查每腔的 `before` 和 `after`。按分量记录 P1 节点场及 P0 单元密度积分，用旧场绝对值的加权积分作为误差尺度，支持正负混合和多列输入。运动阶段节点值随节点移动，P1 积分随体积变化，只在同一构形重划前后要求一致。密度按新旧体积比更新，运动和重划全过程都要逐腔守恒。
4. 这组输入的 P1 积分在重划点应分别为 +2.55e-10 和 −2.55e-10，最后一帧约为 +2.10e-10 和 −2.10e-10。P0 积分应始终分别为 1.80e-9 和 5.40e-9。区域总积分可能掩盖相反方向的误差。示例场是数值验证数据，未对应特定物理单位。
5. 续算时传入上一段的完整输出目录。位移和节点号相对上一段末态提供。重划由 `state.npz` 中的 `boundary_nodes` 与 `boundary_channels` 记录边界身份。动态增减层用插层前核心的有序边界编号。两者都会核对上一段末帧 VTU、终态网格、场值和通道标识。缺少这些信息的旧双腔归档需要从原始网格和位移重算。使用新目录内单独的 `mesh/` 会重新按几何编号，不能延续历史场。

[非嵌套 P0](nonnested-remap.md) 与 [P1](p1-conservative-projection.md) 的整包投影在源网格和目标网格上分别识别流道，限制每个正交叠块的归属，保留物理材料标签及流道编号。静态投影要求覆盖相同的物理区域。两份输入的双腔声明必须一致。入口排序相同本身不足以证明对应，重叠体积和一阶矩还需通过校验。

`project-field --domain fluid` 与独立的 `python -m eonmesh.projection_audit` 按每腔和每个场分量计算尺度与残差。对于单个流道内很小的场值，即使与另一个流道相差多个数量级，也会单独检验弱方程。相关输出用于网格间传递和数值检查。它们没有代替不可压约束、动量方程或完整的流固求解器重启动。
