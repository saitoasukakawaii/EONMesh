# EONMesh Native 0.3.0 并行与接口

沿用 Python 默认路径。原生组件可选，常规 wheel 未启用 MPI 或 OpenMP。下列命令在仓库根目录运行，需要 CMake 3.20+、C++20、GMP 和相应的并行运行库。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DEONMESH_OPENMP=ON -DEONMESH_MPI=ON
cmake --build build --parallel 2
ctest --test-dir build -V
cmake --install build --prefix "$PWD/install"
cmake -S native/tests/consumer -B build/consumer -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build/consumer
mpiexec -n 2 build/consumer/consumer
```

## CPP-36～40

- CPP-36 通过 OpenMP 分配单元度量、面编码和 BVH 查询。批量至少 2048 且未进入并行区时生效。按原下标写入，出错后报告最小失败下标。排序和连接表装配仍为串行。用 OMP_NUM_THREADS 控制线程数。
- CPP-37 在同一 MPI 内部通信器的所有进程上按相同顺序调用 [distributed.hpp](../native/include/eonmesh/distributed.hpp) 的集合操作，包括空分区。每个 Tet4 只提交一次，使用非负 64 位全局编号。tags[j] 标识对面，内部面填 0，外表面填正值。拓扑检查全局编号、共享节点坐标、面方向与标签。
- CPP-38 topology 返回跨区邻居的单元号、进程、材料和标量单元均值快照。共享节点由最小相邻进程号持有。synchronize 将该进程提供的三分量场分发到本地副本。迁移或改网格后重新调用 topology。
- CPP-39 由进程 0 指定 1 到 100000 条内部边及最小平均比。每条边的对边必须围成单一闭环，选中边不能共享单元。refine 拆分整个边星，继承标签、解剖编号、材料、常值场与单元权重。一个子单元沿用原编号，另一个分配新编号，两者均记录直接父编号。任一验证失败则整批拒绝，原输入保持不变。跨区收缩见 [0.4.0](native-construction.md)，外表面边细化尚未支持。
- CPP-40 rebalance 按进程和本地排列对 cost 做前缀求和，按权重中点分配目标分区，仅当最大分区权重下降才采用候选。未优化切边数量。before 和 after 是估计工作量，实际时间取决于通信和下游计算。

通信使用同构节点的定长记录与 MPI_Alltoallv，每轮每进程收发字节数各不超过 INT_MAX。未覆盖异构布局、跨机扩展性和进程故障恢复。测试用例见 [distributed.cpp](../native/tests/distributed.cpp)。除四单元解析例外，三维网格一次拆分 512 条体对角线，校验 6144 个子单元、768 个外表面三角形、128 个材料界面三角形及场积分 1024。

## CPP-41～42

[变换至 EONSim](../native/include/eonmesh/eonsim.hpp) 需额外链接 EONSim::mesh。to_eonsim 接受通过检查的 Tet4 网格和按零基节点号排序的外表面三元组标签表，生成已初始化的串行 MeshPartition。全局节点号和单元号分别从 1 开始，局部编号从 0 开始。内部材料界面不写入外边界。CI 将真实 CFD 和固体算例经此接口传递给下游，检查体积和分片面积，并对 CFD 做 METIS/HDF5 分区读回。双域 FSI 继续使用原来的双文件读入路径。

[EONMedImage 导入](../native/include/eonmesh/medical.hpp) 支持共节点五标签 Tet4。安装 `python -m pip install . ./native` 后，在原有 labelled_tet 配方的 geometry 中加 `"backend": "native"`。Python 读取 NPZ v1，C++ 缩放坐标、保留 AnatomyID，将 1、2、5 映射到流体 10，3、4 映射到固体 20，核对所有外表面与所属域，并要求共享界面。CI 比较合成 voxel 和 TetGen 输入的两条路径。该接口不做医学分割或临床判定。

## CPP-43～45

独立 C 接口仅依赖 C/C++ 编译工具，提供 Tet4 审核。运行以下命令生成动态库、[sdk.h](../native/include/eonmesh/sdk.h) 和 [C# 适配器](../native/sdk/dotnet/EonMesh.cs)。

```bash
cmake -S native/sdk -B build/sdk -DCMAKE_BUILD_TYPE=Release
cmake --build build/sdk --config Release
ctest --test-dir build/sdk -C Release --output-on-failure
cmake --install build/sdk --config Release --prefix "$PWD/sdk"
```

C 端先核对 eonmesh_abi_version() 为 1。调用方持有连续数组，长度按标量个数传递，保证缓冲区有效且互不重叠。失败时返回非零状态并保留原输出。C# 端将 eonmesh_sdk.dll 放入应用目录，并将 EonMesh.cs 加入项目，调用 `EonMesh.Interop.Tet4Audit.Analyze(xyz, cells, regions)`。接口返回外表面与材料界面数、总体积、最小平均比和零基最差单元号。Windows CI 运行 DLL 调用，再把适配器加入固定版本 EONStudio 的临时工作副本编译，不修改上游界面。

完整 C++ 安装包使用 `find_package(EONMesh 0.3 REQUIRED COMPONENTS core mpi)`，链接 EONMesh::core 或 EONMesh::mpi。只构建串行版本时移除 mpi 组件。依赖需安装在目标系统，编译器与 MPI ABI 需匹配。Native mesh core 工作流提供 Ubuntu 24.04 x64 静态库、CPython 3.12 wheel 和独立 C 接口，Windows x64 提供独立 C 接口与 C# 源文件。构建产物随 Actions 保留期到期，不自动发布到软件包仓库。
