# EONMesh 架构审查与 C++ 四面体重构

本轮以仓库基线 `646e1a6` 为起点，检查主程序、配方验证、网格文件、数值内核及安装边界。保留既有的网格与求解器职责划分，见 [架构边界](architecture-boundary.md)。

## 审查结果

| 位置 | 原有问题 | 本轮改动 | 验收方式 |
| --- | --- | --- | --- |
| 配方与质量计算 | 导入数字校验或原生函数入口会间接依赖配方、网格生成与优化流程 | 将纯校验与标签放入 `schema.py`，将扩展加载放入 `_native.py`，保留旧导入名称 | 架构方向测试和旧导入测试 |
| 生成与验收 | 各优化模块反向导入 `bundle` 的私有读写函数 | `bundle_io.py` 提供独立序列化和比较，`tet_evidence.py` 统一阶段快照的字段及形状验证 | 重新计算哈希后篡改网格、标签和质量记录的测试 |
| SPR 与层柱联用 | 层柱阶段重新读取刚写出的初始网格，再计算一次界面张量 | `tet_pipeline.py` 明确控制阶段顺序，同一遍处理传递冻结场。验收重新读取原始快照并独立构造一次场 | 一次 build 含内置 check 共构造两次场，另一次 check 再构造一次 |
| 重构内循环 | 每个候选空腔在 Python 中反复装配小数组和集合 | 新增 C++20 `optimize_tets`，一次调用完成多轮 `spr_pass` 与节点平滑，原生端负责邻接、扩张、候选、搜索和替换 | 同一网格分别运行两个后端，对比连接、节点、重构次数和质量 |
| 原生构建 | Tet4 质量及拓扑逻辑与 GMP、其他几何模块在同一构建目标 | `EONMesh::tet` 可独立构建。完整 `EONMesh::core` 复用相同目标文件，继续提供精确谓词和其他几何能力 | Windows 单独编译，Linux 完整构建及下游 CMake 消费测试 |

### 依赖图

以 `tests/test_architecture.py` 中的 AST 扫描器为准，统计安装包根目录中可静态识别的模块导入，包含函数内部的延迟导入。每个环组指组内任意模块间都存在双向可达路径，即图的强连通分量。统计值反映源码依赖关系，无法直接推断运行时启动耗时。

| 项目 | 基线 | 本轮 |
| --- | ---: | ---: |
| Python 模块 | 155 | 160 |
| 最大循环依赖组的模块数 | 62 | 13 |
| 直接依赖 bundle 的模块 | 54 | 45 |
| 直接依赖 config 的模块 | 111 | 74 |
| 从 spr 可达的模块 | 64 | 5 |
| 从 quality 可达的模块 | 64 | 1 |

改动后仍有六组循环依赖，规模为 13、8、5、3、2、2。最大的组横跨混合单元、分区、拓扑与文件发布。CAD 与曲面处理也各有内部循环。测试要求基础校验、质量、SPR、层柱优化和阶段验收不能再反向依赖发布流程或界面。

## 原生接口与不变量

`eonmesh::spr_pass` 接受正向共形 Tet4、每个节点的对称正定张量、逐单元锁定掩码和四个预算参数。返回新的连接与统计。公共接口见 [spr.hpp](../native/include/eonmesh/spr.hpp)。

- 每轮先构建面邻接和节点到单元的 CSR 表。按质量稳定排序种子，逐步加入相邻顶点并补足面连通空腔。
- 允许 6 至 10 个局部顶点。以符号记录 120 种三角面的方向，优先填充候选数少的面，按最低度量质量剪枝。搜索状态数和种子数受配方限制。
- 只接受等单元数的正向重构，保护局部体积、边界方向、区域编号、单元质量和角度。一次成功重构后，本轮不再使用其中的单元。新内边不能和外部已有边冲突。
- Python 和 C++ 都使用零基编号。绑定复制输入后释放 GIL，返回自有数组。几何计算使用双精度。近退化或并列候选可能因浮点顺序而有不同搜索路径，不能将单个模型上的逐字节一致推广到所有模型。
- [optimization.hpp](../native/include/eonmesh/optimization.hpp) 为独立 C++ 程序提供 `optimize_tets` 和 `optimize_columns`。前者按轮交替进行 SPR 与各向异性节点平滑，额外固定外表面、材料界面和锁定单元上的节点。后者按选定顺序做整柱切向移动和对角线重排。所有站点共用同一方向，柱长保持不变。柱轴偏转会轻微减小原法向投影，详见[层柱约束](layer-opt.md)。
- Python 生成冻结张量和选区。层柱阶段复用本次 CAD 审计重建的布局，避免重复测地搜索。独立验收仍从快照重建选区。仅 Python 参考算法创建逐柱的 Python 邻接索引。
- 两个入口都要求有效的正定张量和正向单元。若层柱整体质量不满足约束，原生优化器恢复原坐标、连接与顺序并清空操作记录。Python 在写包和回读时独立检查标签、界面、层高及质量。

## 构建及使用

原生 CAD 体网格填充、选区重网格和薄层修复另见[约束 Delaunay 后端](native-delaunay.md)。

Windows 需要 CMake 3.20 或更高版本、支持 C++20 的 Visual Studio 和所选 Python 的开发文件。在仓库根目录使用已激活的项目环境运行以下 PowerShell 命令。

```powershell
python -m pip install ".[reverse]" "pybind11>=2.12"
$bind = python -m pybind11 --cmakedir
$python = python -c "import sys;print(sys.executable)"
cmake -S native -B out/tet-build -A x64 -DEONMESH_TET_ONLY=ON -DEONMESH_PYTHON=ON "-Dpybind11_DIR=$bind" "-DPython_EXECUTABLE=$python"
cmake --build out/tet-build --config Release --parallel 2
ctest --test-dir out/tet-build -C Release --output-on-failure
cmake --install out/tet-build --config Release --prefix "$PWD/out/tet-sdk"
$env:PYTHONPATH = "$PWD/out/tet-sdk;$env:PYTHONPATH"
python -c "import _eonmesh_spr"
python -m unittest -v tests.test_spr_native tests.test_optimization_native tests.test_architecture
```

下游 CMake 程序使用 `find_package(EONMesh CONFIG REQUIRED COMPONENTS tet)` 并链接 `EONMesh::tet`。轻量构建无需 GMP，不提供完整 `_eonmesh`、MPI 或 Gmsh SDK 目标。完整 Linux 构建沿用 [原安装方法](native-core.md)，启用 Python 绑定后同时构建两个扩展。

在 [SPR 配方](spr.md) 的 `spr` 和[层柱配方](layer-opt.md) 的 `layer_opt` 中分别添加 `"backend": "native"`。两处独立选择，默认均为 Python。仅做节点平滑时设置 `spr.reconnect=false` 和 `spr.smooth=true`。仅做切向优化时设置 `layer_opt.reconnect=false`。仅重构层柱时设置 `layer_opt.max_tilt_deg=0`。旧版仅支持 `reconnect` 的 `_eonmesh_spr` 扩展需重新编译。显式请求原生模式但扩展不可用时，在调用几何生成器前报错。旧版网格包仍可读取，执行 `check` 无需原生模块。

## 复测

在同一进程环境和线程设置下，对包含 `spr_before.vtu` 的同一目录运行两个后端。输入路径替换为真实网格目录。

```sh
python -m tests.benchmark_spr out/case --backend python --repeat 3 --output out/python.npz
python -m tests.benchmark_spr out/case --backend native --repeat 3 --output out/native.npz
python -m eonmesh check out/case
python -m eonmesh topology out/case --strict
```

计时包含每轮重构、数组转换和节点平滑，排除几何初始划分、文件读写和初始场构造。比较同一输入的 `points`、`cells` 及控制台输出的 `history`。再用带层柱优化的配方从 CAD 重新生成，比较最终求解器文件、标签及共节点表。

要分别计时平滑、切向移动、层柱重排和层柱联合优化，选择同时包含 `spr_before.vtu` 和 `layer_before.vtu` 的网格目录。基准交替运行两个后端，计时包含数组转换，排除 CAD 生成、选区构造和外部验收。程序逐轮对比单元连接、柱顺序和坐标，并报告整体质量检查结果。各子项单独从快照开始，时间不宜直接相加。

```sh
python -m tests.benchmark_optimization out/column-case --repeat 3
```

## 后续工作

1. 将混合单元的布局解析和分区检查从发布流程中拆出，优先缩小剩余的 13 模块循环。保留旧包的回读和篡改测试。
2. 分别统计 CAD 初始剖分、选区构建和验收的成本。涉及 CAD 的算法仍应保持面组与流固界面身份。
3. 当前重构按确定顺序串行提交。并行化前应先实现相交空腔的冲突检测，并验证不同线程数下的确定性。
