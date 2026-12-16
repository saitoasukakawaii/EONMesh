# EONMesh Native 0.4.0

原生扩展版本为 0.4.0，独立 C 接口保持 ABI v1。Python 主包和既有配方默认行为不变。完整构建从[并行与 SDK](native-parallel.md)的命令开始。消费 0.4 系列安装包时使用 `find_package(EONMesh 0.4 REQUIRED COMPONENTS core mpi)`。

## CPP-46～50 跨分区编辑

在相同的 MPI 内部通信器上，所有进程按相同顺序调用 [distributed.hpp](../native/include/eonmesh/distributed.hpp) 的集合操作。局部数据沿用全局节点与单元号。以下片段演示在已有分区上收缩内部边并重新划分。

```cpp
using namespace eonmesh::distributed;
Request request{Operation::collapse, {keep, remove}, 0.05};
auto candidate = edit(comm, local, request);
auto plan = partition(comm, candidate, 1.10);
auto updated = topology(comm, plan.balance.local);
```

| 操作 | Request.nodes 采用的全局编号 | 约束 |
|---|---|---|
| collapse | 保留节点、移除节点 | 两端均在内部，通过球面链接与质量改善检查 |
| flip23 | 共享面三点 | 两个四面体，新对角线不存在 |
| flip32 | 原边两点 | 三个四面体组成闭环 |
| flip44 | 原边两点、新边两点 | 凸八面体，质量改善 |
| smooth | 待移动节点 | 只移动内部点，最差质量必须提高 |

进程 0 指定一次编辑，汇集最多 256 个相关单元。编辑区须为同一材料与解剖编号。定向外壳、体积、标签和最小质量均受检查。flip23、flip32 可显式关闭改善要求，仍应用质量下限。无法通过检查时各进程抛出异常，调用方保留输入。调用方负责提供无自交的有效初始网格。

CPP-49 用四面体交叠体积守恒转移标量 P0 场，检查源和目标的覆盖。平滑保留单元号，收缩与翻转中被替换的单元获得新号，多对多映射的 parent 为 -1。按旧单元号顺序循环分配替换单元的进程和计算权重。调用方若用自定义物理代价，应在重分区前更新 cost。

CPP-50 在进程 0 对最多 100 万个输入单元的面邻接图做确定性广度优先排序和带权分段，坐标不汇总。候选必须满足最大负载与平均值之比上限，且减少跨区面数或在面数持平时降低峰值负载。保留原分区时 migrated 为零。此策略有集中式内存开销，适用于中等规模图。

## CPP-51～55 从 CAD 与曲面生成网格

```bash
python -m pip install '.[cad,surface]' ./native
python -m unittest -v tests.test_construction_native
```

在 CAD 或 surface 配方的 geometry 中设置 `"kernel": "native"`。原有 backend 继续选择 TetGen 等体网格生成器。未安装扩展时显式选择 native 会报错。

- CPP-51 提供可选 [Gmsh C++ 接口](../native/include/eonmesh/gmsh.hpp)。在调用方独占的空模型中使用 import_solids 读取 STEP/BREP 并对多实体做 OCC 布尔分割。STEP 先设置 Geometry.OCCTargetUnit 为 MM。按分割后的实体号传入体和外表面物理标签表，再调用 mesh_solids。调用方管理 Gmsh 会话、选项、比例与异常清理，链接匹配版本的 Gmsh SDK。参见[双实体用例](../native/tests/cad.cpp)。
- CPP-52 在配方流程中保留 Python 管理的 Gmsh 会话和尺寸场，C++ 完成稀疏节点号重排、单位换算和外表面全覆盖核验。
- CPP-53 原生曲面定向检查重复面、共享边、顶点扇和连通性，重建开口边界。CPP-54 在 Python 完成端口定位、平面投影和标签分配后，用 C++ 检查投影多边形自交、耳切封口，复核闭合。
- CPP-55 支持 boundary_layer 下的流体边界层。C++ 计算端口切平面约束下的面积加权法线、邻域平滑和逐层 Wedge6 与 Tet4 连接关系。层距、厚度、间隙保护和碰撞检查沿用现有流程。TetGen 生成约束核心，固体壁层沿用已有实现。

## CPP-56～57 并行测量

在启用 MPI 的 Release 构建中运行以下命令。N 为每轴格数，使用偶数。解析网格每个立方体有 6 个四面体，拆分体对角线后为 12 个。两种材料的 P0 值为 1 和 3，积分应为 2N³。

```bash
mpiexec -n 4 build/native/native_distributed --benchmark 32
mpiexec -n 4 build/native/native_distributed --benchmark 44
```

[原始 CSV](benchmarks/cpp60-mpich.csv) 记录 Linux 单机、GCC、MPICH 5.0.2 的结果。受本机通信环境限制，使用 OFI 共享内存并关闭 CMA。总时间取各进程最大值，覆盖图划分、细化、负载迁移和拓扑重建，排除夹具生成、启动和末尾积分检查。各阶段最大值可能来自不同进程。

| 细化后单元数 | 进程数 | 总时间中位数 | 细化前图划分的跨区面变化 | 重复次数 |
|---:|---:|---:|---:|---:|
| 393216 | 1 | 4.891 s | 0 → 0 | 3 |
| 393216 | 2 | 2.751 s | 258048 → 7478 | 3 |
| 393216 | 4 | 1.522 s | 355328 → 20842 | 3 |
| 1022208 | 4 | 4.600 s | 927344 → 39592 | 1 |

初始按单元号轮流分区，特意产生较多跨区面。基准结果仅适用于该合成算例，不能外推到多机、任意血管网格或求解器。

## CPP-58～60 桌面与交付

[EONStudio #14](https://github.com/saitoasukakawaii/EONStudio/pull/14) 在研究工作台和传统工程窗口增加“网格检查”。选择米制 Gmsh 2.2 ASCII 文件，可导出总体积、最小平均比、原始最差单元编号和面计数等 JSON 指标。仅解析 Tri3 与 Tet4，面统计由体单元重建。该窗口用于只读检查，边界条件仍由 EONMesh 的 bundle 检查核验。

Studio 的构建固定采用 ABI v1 的既有版本。EONMesh CI 用本次生成的 DLL 与 C# 适配器重新发布该版本 Studio 并实际打开有效和倒置网格。Linux 和 Windows SDK 的 Actions 构建包附有 manifest.json，列出来源提交和各文件 SHA-256。Linux 还包含串行 CPython 3.12 wheel、并行静态库与 MPI 测量日志。构建包按 Actions 的保留期保存。
