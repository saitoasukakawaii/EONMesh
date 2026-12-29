# EONMesh

面向血管 CFD 与流固耦合的网格工具。通过本地网页或命令行生成网格，检查几何、单元质量和界面配对，导出 EONSim 所需的米制 MSH、边界标签和 ParaView 文件。

[几何与边界](docs/workflow.md) · [中心线及重网格](docs/adaptation.md) · [示例输入](examples) · [验证记录](docs/verification.md) · [自动测试](https://github.com/saitoasukakawaii/EONMesh/actions/workflows/test.yml)

![EONMesh 0.2.0 在浏览器中对双破口夹层做纵向剖切](docs/workbench.png)

## 网格生成、分区优化与动网格

从工作台选择「FSI · 狭缝加密与近壁层验收」，或在 EONMesh 目录运行以下示例。

```sh
python -m pip install ".[surface]"
python -m eonmesh build examples/resolution-fsi.json -o out/resolution
python -m eonmesh check out/resolution
```

该示例按对壁距离加密，改善共面三角形，生成棱柱层和四面体核心，锁定层柱与共形界面后优化内部节点。用 `prisms.json` 查看法向首层高度、偏斜角、增长率和达标面积，用 `layered_boundaries.vtu` 定位超限面。

[曲面包裹、动态分层、非匹配界面、曲边四面体和 FSI 网格研究](docs/cae-workflows.md)

[从原始曲面到求解器边界的逐标签距离与面积复核](docs/surface-fidelity.md)

[Tet10 外表面与材料界面的连续相交检查及复核](docs/curved-contact.md)

[管壁误差上界、自适应升阶、三维剖切和逐面离线报告](docs/tube-error.md)

[连续 Tet4/Tet10 有限元、材料通量与两种场插值的泊松检验](docs/tet10-fe.md)

[局部细分、折角界面细化与载荷传递、悬挂节点约束及混合扫掠](docs/subdivision-sweep.md)

[多面体对偶、八叉树、运动边界裁切、笛卡尔核心与贴体四面体](docs/polyhedral.md)

[共形混合单元的基函数、积分、矩阵组装与仿射场求解检验](docs/mixed-elements.md)

[分叉凹棱端点、阶梯减层、前沿布点与核心重划](docs/adaptive-front.md)

[工作台网格处理、各向异性四面体推进与棱柱重组](docs/tet-march.md)

[缩颈与狭缝的对壁投影采样](docs/surface-gap.md) · [实测跨缝分辨率与锁定边界的定向细化](docs/gap-resolution.md)

[四边形壁面、分叉混合层、凹棱分区、逐腔核心重填与间距验收](docs/quad-layers.md)

[多标签影像、分区体积约束、共形细化与简化](docs/image-tet.md)

[动网格连续接触检查与几何守恒](docs/swept-motion.md) · [双腔流固网格的生成与派生](docs/dual-lumen.md) · [逐腔 ALE 守恒、壁面剪切与误差驱动细化](docs/ale-balance.md)

[方向收敛图、追加加密级别与实算结果复核](docs/study-trends.md) · [跨网格壁面对照、三维分布和局部加密标记](docs/study-wall.md)

[平面多边形入口、双腔独立流量和串并行结果复查](docs/inlet-profile.md) · [固定网格的周期与时间步对照](docs/study-time.md)

[STEP 与 BREP 自动分区、台阶截面和多材料共形扫掠](docs/cad-sweep.md)

[方法、输入和验证示例](docs/cae-meshing.md) 包括四边曲线扫掠、标签体素 Hex8、固定连接的核心平滑、Tet4 解缠与多目标平滑、Tet10 升阶、给定位移的 ALE 延拓和分方向网格收敛比较。

## 展开 EONSim 管壁结果

安装 `python -m pip install ".[atlas]"` 后运行 `eonmesh wall-atlas fluid.msh --wall elastic_wall_rank*.csv --vtu -o out/wall`。打开 `index.html` 可在三维管壁和二维展开图之间选面，查看 WSS、TAWSS、OSI、RRT 和局部失真。Mac 版 EONStudio 可直接打开生成的 `atlas.vtu`。加入 `--compare fixed_wall_rank*.csv` 后，两组结果仅在共同有效面上计算差值。参见[管壁共形图谱、数值约定与测试](docs/wall-atlas.md)。

## 默认使用 Gmsh 5 + TetGen

安装 `python -m pip install ".[reverse]"`，运行 `python -m eonmesh build examples/gmsh-tetgen-fsi.json -o out/default`。普通 CAD 默认用 Gmsh 5 划分共用表面、TetGen 分域填充。工作台也可选择「并行 Delaunay · Gmsh 5」并设置线程数。显式指定算法的旧配方沿用原有选择。

[算法选择、实测速度与质量](docs/gmsh5.md) · [分层流固示例](examples/parallel-cad-fsi.json) · [VMTK 血管网格流程对照](docs/vmtk-meshing.md)

## 血管分叉网格

从工作台打开「分叉 FSI · 中心线加密与棱柱层」，或运行[完整 Y 形分叉算例](examples/vmtk-branch-fsi.json)。

```sh
python -m pip install ".[reverse,centerline]"
python -m eonmesh build examples/vmtk-branch-fsi.json -o out/branch-layers
python -m eonmesh topology out/branch-layers --strict
```

[中心线和局部管径](docs/vmtk-sizing.md)控制壁面尺寸，[端面尺寸](docs/port-sizing.md)按入口、出口标签指定。[分叉层修复](docs/branch-repair.md)会在折叠或发生碰撞的局部减薄，实际厚度写在 `prisms.json`。这些控制项按需启用。可复用同一内表面，切换 [TetGen 与并行 Delaunay](docs/vmtk-meshing.md)。

## 中心线引导的全六面体流体网格

使用 `eonmesh centerline-hex recipe.json -o mesh` 生成全 Hex8 流体域和分层近壁网格，使用 `eonmesh centerline-hex-check mesh` 复核连通性及雅可比。输入为闭合 STL、中心线和端口表，详见[输入格式、分层和质量检查](docs/centerline-hex.md)。

使用 `eonmesh optimize-hex mesh -o improved` 移动节点和优化完整的近壁网格列，用 `eonmesh hex-quality improved --strict-fsi` 逐单元检查 13 项指标。可选切向滑移、固定端口边缘、严格等比分层及直接扫掠分块的 Python 接口见[六面体优化与验收](docs/hex-optimization.md)。

用 `eonmesh hex-quality mesh --profile regular` 同时核查常规 FSI 尺寸。自适应 O-grid、局部拓扑重构、奇异边网络、TMOP、超弹性、Winslow 和多重网格的命令与适用范围见 [Hex8 分块与高级优化](docs/hex-advanced.md)。

## 从管壁 STL 重建流固模型

[逆向建模与误差验收](docs/reverse.md) 支持从闭合管壁 STL 识别环形端口，拟合双三次 B 样条，导出分域 STEP、共享拓扑 BREP 和修复后的 STL。用 `eonmesh wall-ports wall.stl` 核对端口，运行 `eonmesh reverse wall.stl --mesh -o out/reconstruction` 完成划分。需要 reverse 依赖、MMGS 和 FreeCAD Python。工作台左侧提供「STL 逆向建模」入口。

## 直接生成非结构 Tet4

安装 `python -m pip install ".[direct]"`，运行 `python -m eonmesh build examples/direct-fsi.json -o out/direct`。
安装完整依赖后，工作台默认打开 [Gmsh 5 + TetGen 分层 FSI](examples/gmsh-tetgen-fsi.json)。管道支持独立的流体径向层、固体层、选定端面优化与物理域内部优化。

对于分叉血管等共享拓扑 CAD，可用 [指定层高的纯四面体配方](examples/layered-cad-fsi.json) 从流固界面向流体内分层。安装 `.[reverse]` 后，运行 `eonmesh build examples/layered-cad-fsi.json -o out/cad-layers`。逆向建模时可加 `--boundary-layer 0.16 2 1.25`。参见 [层高定义、单元数与使用条件](docs/direct-fsi.md#cad-指定层高)。

[虚拟拓扑、测地选区、自动尺寸和总量控制](docs/cad-planning.md) 可在体剖分前处理 CAD 人工接缝、按壁面距离选区并按曲率及间距布置表面网格。试跑 `eonmesh build examples/planned-cad-fsi.json -o out/planned`，检查 `cad_plan.json` 的实际单元数和试算记录。

[Growing SPR 与各向异性质量优化](docs/spr.md) 可在流体核心、固体或两域内进行等数量局部换连和节点移动。界面和 CAD 边界层保持锁定。运行 `eonmesh build examples/spr-fsi.json -o out/spr-demo`，打开 `spr.json` 比较优化前后的常规质量、度量质量与二面角。

[流固界面局部分层](docs/direct-fsi.md#流固界面局部分层) 支持按公共 CAD 面编号、球形范围或两者交集分别设置首层高度、层数、增长率与面尺寸。默认只在选区及其边缘过渡区生成近壁 Tet4。用 `eonmesh build examples/local-cad-fsi.json -o out/local` 试跑[双选区示例](examples/local-cad-fsi.json)。

[用法与限制](docs/direct-fsi.md) · [分层管道](examples/direct-fsi.json) · [CAD 阵面推进](examples/direct-cad-fsi.json) · [CAD 流体侧近壁加密](examples/cad-near-wall-fsi.json)

## 可选 C++20 网格内核

[CPP-01～20 构建、示例及适用范围](docs/native-core.md) · Tet4 质量与邻接、批量壁面投影、精确几何谓词、内部边拆分和收缩、2↔3 / 4↔4 翻转及撤销。安装原生扩展后可显式选择 `backend="native"`。默认 Python 路径和安装依赖保持不变。

[CPP-21～35 混合网格、自适应和场映射](docs/native-workflow.md) · 原生扩展 0.2.0 支持 Wedge6 分层、Pyramid5、Tet10、度量细化、节点优化、守恒映射和共形流固界面传力。安装后运行 `python -m tests.verify_cpp_fsi` 验证狭窄管交接流程。

[CPP-36～45 并行与 SDK](docs/native-parallel.md) · 原生扩展 0.3.0 新增 OpenMP、MPI 跨分区细化和负载迁移，以及 EONSim、EONMedImage 和 EONStudio 接口。

[CPP-46～60 分布式编辑与几何构建](docs/native-construction.md) · Native 0.4.0 增加跨区收缩、翻转、平滑、图划分、CAD 与曲面处理、流体边界层及 EONStudio 网格检查。

## 从本地工作台开始

在 Linux 或 WSL 的仓库根目录安装。完整环境已在 Linux x86-64、Python 3.12 上验证。Gmsh 可能需要先安装系统库 `libglu1-mesa`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[all]"
eonmesh gui
```

打开 [本地工作台](http://127.0.0.1:8501)。左侧选择模板，修改 JSON 后点击“生成并校验网格”。可切换解剖分区、区域、边界和质量着色，沿 X、Y、Z 轴剖切，旋转缩放并下载结果。网页只监听本机地址。需要换端口时可运行 `eonmesh gui --port 8510`。

上传自己的几何时，选表面或 CAD 模板，把 `geometry.path` 改成文件名。先用 `eonmesh inspect` 确认开口或几何面编号。工作台使用临时目录，离开页面前请下载网格包和配方。原始几何文件需另行保留。适合本机使用可信几何和配方，浏览器展示大型网格时内存占用会增加。

## 根据输入选模板

| 能力 | 可直接运行的配方 | 说明 |
| --- | --- | --- |
| 直管、渐缩管和狭窄管 | [单流体](examples/tube-cfd.json)、[变壁厚 FSI](examples/tube-fsi.json) | 轴向半径曲线，近壁加密，流固共形 |
| 三角表面剖分 | [TetGen](examples/surface-fsi.json)、[Netgen](examples/netgen-fsi.json) | STL、OBJ、PLY、VTK、VTU、VTP，开口封盖与标签映射 |
| CAD 实体剖分 | [双实体](examples/cad-fsi.json) | Gmsh/OCC 共同分割 STEP、BREP，局部球形加密 |
| MESH-01 中心线 | [狭窄管自适应](examples/adaptive.json) | [分支路径、半径和目标尺寸](docs/adaptation.md) |
| MESH-02 分叉管壁 | [Y 型分叉](examples/branch-fsi.json) | [法向平滑与 libigl/CGAL 自交检查](docs/collision.md) |
| MESH-03 棱柱层 | [Wedge6 + Tet4](examples/hybrid.json) | [变径直管径向分层、最小雅可比与纯四面体配套包](docs/hybrid.md) |
| MESH-04 MMG3D | [固定流固界面](examples/mmg-fsi.json) | [中心线尺寸、均匀尺寸和优化模式](docs/adaptation.md) |
| MESH-05 主动脉夹层 | [双破口模型](examples/dissection.json) | [真腔、假腔、内膜片、外壁和破口](docs/dissection.md) |
| MESH-06 本地工作台 | `eonmesh gui` | Streamlit、Plotly 和 VTK 平面剖切 |

## 可选 CAD 曲面约束滑移

[CAD Surface Slip](docs/cad-surface-slip.md) 支持指定 OCC 外表面内部节点的切向移动与投影，保留特征边、角点及流固界面，并保存可独立检查的 Tet4 质量证据。

## 可选 PDE 网格优化

安装 EONSim-new 的 `eonsim-meshopt` 后，可启用 [固定拓扑 PDE 优化](docs/pdeopt.md)。
`examples/pde-fsi.json` 是 CLI 与 GUI 共用示例；原有后端无须 PETSc。
该候选功能的数值资格以真实双仓库验证为准。

## 命令行

```bash
eonmesh inspect examples/branch.obj
eonmesh build examples/branch-fsi.json -o out/branch
eonmesh build examples/dissection.json -o out/dissection
eonmesh build examples/hybrid.json -o out/hybrid
eonmesh build examples/adaptive.json -o out/adaptive
eonmesh check out/dissection
```

输出目录必须是新路径。构建先写临时目录，文件回读和校验通过后才发布。输入长度支持 m、cm、mm、um，STEP 统一采用 mm，所有导出的坐标为 m。CAD 和三角表面路径相对配方解析。

只用参数化直管和混合层时，Python 3.10 以上可安装 `python -m pip install .`。按需安装的扩展有 `surface`、`netgen`、`cad`、`vtp`、`centerline`、`mmg`、`dissection`、`gui`，例如 `python -m pip install ".[netgen,gui]"`。工作台模板依赖各自的生成后端，VTK 可用时支持精确剖切。MMG3D 在 Linux x86-64 使用 pymmg 提供的程序，其他平台需要自行在 PATH 提供 `mmg3d` 或 `mmg3d_O3`。

## 导出文件

| 文件 | 内容 |
| --- | --- |
| `fluid.msh` | 区域 10，入口 1，出口 2 或 100 以上，壁面或流体侧界面 3 |
| `solid.msh` | 区域 20，近端 11，远端 12，固体侧界面 13，外壁 14 |
| `interface.csv` | 流固节点的一一对应关系，两侧均从 1 编号 |
| `volume.vtu`、`boundaries.vtu` | 体网格、质量、区域和边界。界面只存一份，另一侧标签见 OtherSideID |
| `centerline.vtu`、`adaptation.json` | 启用对应选项后输出的半径、分支、尺寸和重网格前后报告 |
| `eonsim.json` | 供合入完整算例的配置片段，物性、流量、时间积分和求解设置需由算例提供 |
| `quality.json`、`recipe.json`、`manifest.json` | 分域统计、输入快照、版本和 SHA-256 摘要 |

**EONSim 的 Tet4 接口请读取混合网格目录下的 `tet4/` 配套包。** 根目录的 `hybrid.msh` 含 Wedge6，需要混合单元求解器。当前夹层模型为直管、平面内膜片和矩形破口的参数化模型。功能验证覆盖网格生成和读取，完整 FSI 求解需要独立验证。

## 测试

在根目录执行 `python -m unittest discover -v`。基础安装会跳过需要额外依赖的测试。持续集成分别验证基础环境、完整环境以及从仓库目录外执行已安装命令。

## 医学标签 Tet4 导入（研究接口）

`geometry.type: "labelled_tet"` 接收 EONMedImage 生成的同节点五解剖分区 Tet4 NPZ：标量整数 `format=1`、`points`（配方单位）、零基 `cells`、逐单元 `anatomy`（1 TL、2 FL、3 flap、4 wall、5 tears）、完整外表面 `exterior_faces` 和 `exterior_tags`。所有数组禁止 pickle；不接受未标记流体外表面、重复面或任意非五标签模型。流固界面由单元邻接关系推导，严格检查域连通性、边界边和相反法向。此导入不会平滑、修复或保证患者几何全局无自交；暂不支持该类型的中心线、MMG 与 PDE 优化。

## 网格质量与工作流（后续开发）

- [EONMesh / EONSim 职责边界](docs/architecture-boundary.md)：网格、几何与守恒传递，不重复开发物理求解器。
- [四面体 4→4 局部换边](docs/octahedral-flips.md)：可选严格凸八面体质量优化。

- [MMG 分域质量约束及回退](docs/quality-guard.md)
- [分叉参数扫描、批处理与 EONMedImage v1 导入](docs/batch-medical.md)
- [Tet4 网格拓扑审查](docs/topology.md) 与 [分区、幽灵单元](docs/partition.md)

### Cross-repository mesh qualification (MESH-18)

The pinned EONSim integration workflow also builds a narrow native reader against EONSim::mesh. It checks small CFD, conforming FSI and PDE-optimized FSI bundles against the independent EONMesh quality report, prepares native METIS/HDF5 partitions for 1, 2 and 4 ranks and reads every rank back to verify ownership, geometry, connectivity and physical tags. This gate validates mesh ingestion and partitioning, not fluid/solid equations, transient stability or physical FSI convergence. The standalone EONMesh RCB export remains a separate diagnostic format. See the CI artifacts for observed results.

### 几何验收、固定界面修复与物理交接

- [MESH-07/08/13：夹层解剖独立检查及局部 Tet4 质量修复](docs/closure-quality.md)
- `eonmesh batch examples/branch-closure.json -o out/branch-closure`：对同一分叉几何进行实际质量筛选。
- `python tests/benchmark_large_mesh.py --grid 56 --parts 8`：独立 Linux 进程内 1,053,696 个 Tet4 的生成、质量、拓扑与分区布局耗时和峰值内存；不包含求解或磁盘 I/O。
- Mesh closure evidence CI 在固定 EONMedImage 提交上检查实际共形五标签输出、空间壁厚和 MMG 度量；在固定 EONSim-new main 提交上运行制造解 CFD 和短时非零弹性 FSI（1/2 rank）。生成实际验收报告，不以 CI 配置本身作为验证结果。合成几何，不涉及真实患者数据。

### 质量诊断与已验证网格复用

- [固定边界质量热点、角度加权壁面法向及度量空间诊断](docs/quality-diagnostics.md)
- [仅流体域 MMG 自适应与固体网格不可变验收](docs/fluid-only-adaptation.md)
- [本地批处理断点恢复、逐算例缓存与校验](docs/cache.md)

```bash
eonmesh batch examples/branch-normal-sweep.json -o out/normals --cache local-cache
eonmesh hotspots out/normals/baseline --threshold 0.15
eonmesh metric-check out/anisotropic
```

### 原始几何法向、连续张量场与大规模网格

- [Reference PLC wall normals](docs/reference-wall-normals.md): 以原始壁面连续节点法向场代替后端细分法向。
- [Exact packed face grouping and controlled scaling](docs/scaling.md): 紧凑无损三角面编码、百万级同机对比与 10,110,954 Tet4 基准。
- `adapt.metric_neighbors` 可选 1～32；对最近中心线边的 SPD 张量做距离加权平均，默认 1 保留原行为。多个分支的切向方向不会因符号相反而相消；不改变质量门槛，也不声称是解误差 Hessian。
- `eonmesh batch examples/branch-reference-sweep.json -o out/reference` 保留所有不合格候选及原因。

### MESH-19～26: 自适应与求解成本

- [Pareto 筛选、局部双锥翻转与显式 Tet4 交换](docs/adaptive-next.md)
- [曲率代理表面细分与连续张量场](docs/surface-metric-next.md)
- [并行 rank 文件输出、边星共形细化及 Poisson 残差标记](docs/parallel-adapt.md)
- 新的 Adaptive mesh and convergence evidence CI 使用固定 EONSim main，实际计算三档 P1 Poisson / Stokes 制造解并独立积分误差；从已计算的中等网格场执行标记及细化后复算。弹性 FSI 保持原多边形几何、时间步与物理参数，改变径向和轴向网格密度，记录求解时间、界面跳跃、质量守恒及 QoI 相对最细计算结果的偏差。这不是患者级验证，也不将最细计算值当解析解。
