# Gmsh 5 并行 Delaunay 与流固网格实测

**先按模型选择算法。** 双实体 CAD 和指定层高的 CAD 算例适合试用 `pdel3d`。在较小的分层狭窄管中，Gmsh 5 的串行 `delaunay` 更快，最差单元也更好。原先使用 `native_delaunay` 的模型可先保持 TetGen 体填充，只升级 Gmsh 并调整表面网格线程。

## 使用方法

```sh
python -m pip install -U ".[reverse]"
python -m eonmesh build examples/parallel-cad-fsi.json -o out/parallel
python -m eonmesh check out/parallel
python -m eonmesh topology out/parallel --strict
python -m eonmesh angle-check out/parallel --threshold 10
```

已有配方在 `geometry` 内添加或修改 `"algorithm": "pdel3d", "threads": 8`。工作台中选择“并行 Delaunay · Gmsh 5”后调整线程数。参见[完整配方](../examples/parallel-cad-fsi.json)。

- 普通 CAD 和分层 CAD 省略 `algorithm` 时，默认由 Gmsh 5 生成表面，TetGen 锁定三角面分域填充。可显式指定 `"algorithm": "tetgen"`。表面阶段默认使用至多 8 个逻辑处理器，体填充不使用这个线程数。见[默认配方](../examples/gmsh-tetgen-fsi.json)。构建时保存解析后的算法与线程数。
- 已有 `delaunay` 仍选 1，`frontal` 仍选 4。仅支持 Gmsh 体算法的局部加密球、近壁场、表面滑移、Netgen 优化和原生 Gmsh 内核在省略算法时沿用串行 Delaunay。无 `algorithm` 的参数化管道仍走原有拉伸法。原来的 `.msh` 输出格式不变。
- `pdel3d` 对应 `Mesh.Algorithm3D=11`，支持直接管道、常规 CAD、近壁尺寸场、指定层高、局部层及带预算的 CAD 规划。`geometry.threads` 同时设置 `General.NumThreads` 和 `Mesh.MaxNumThreads3D`。取 1 至 1024 的整数。并行算法缺省使用至多 4 个逻辑处理器，串行 Gmsh 体算法缺省 1。不要超过作业分配的核心数。
- `native_delaunay` 用 Gmsh 做 CAD 和表面、TetGen 做体填充。可设置 `threads` 供 Gmsh 阶段使用。要将体填充切换到 `pdel3d`，需移除 `native_delaunay`，原来嵌套的 TetGen 局部优化也会随之移除。保留原质量门槛，独立核对拓扑、流固配对、层高和质量。CAD 可试 `optimize_netgen: true`，这会增加后处理时间。表面后端、中心线 Hex8 与 MMG 的算法保持原样。
- Gmsh 有自动回退机制。普通 `build` 在 `manifest.json` 的 `gmsh_meshing.fills` 中逐次记录并行导出次数、日志观察到的线程数和是否发生串行回退。预算重试可能产生多次记录。若调用者已持有 Gmsh 会话，由调用者管理日志，空记录表示未核实。不能仅凭算法编号或设置线程数认定实际使用并行。
- [Gmsh 5 手册](https://gmsh.info/doc/texinfo/gmsh.html#Choosing-the-right-unstructured-algorithm)说明了算法和回退行为。[预印本 `4.3](https://arxiv.org/html/2612.27461v1#S4.SS3) 的大规模结果针对不同的机器和算例，且只计体剖分阶段。

## 同机测试

2026-12-22，Windows 10 x64，i9-12900K，24 个逻辑处理器。Python 3.11.2、NumPy 2.4.6、SciPy 1.16.1。旧版为 [be97cef](https://github.com/saitoasukakawaii/EONMesh/tree/be97cefd07c0e62535c22056aec52a9e7ace29c1) 和 Gmsh 4.15.2，新版为 Gmsh 5.0.0。各组分进程顺序运行，每组每例预热 1 次，再运行 3 次。表中各指标分别取 3 次中位数，记录 0 为预热。不同线程数会影响点的插入顺序，实际单元数和极值可变。

计时为 `bundle._generate` 的墙钟时间，涵盖几何准备、Gmsh 调用、配方内的划分优化、分层构造及数组提取。计时结束后执行正体积、重复单元、面连接、边界、界面双射与反向法向、分层重构等检查。未计入额外端面滑移、修复、文件导出及回读。原始记录另有 `gmsh_call_s`，它计一次 `mesh.generate(3)` 调用，普通 CAD 中可能还包括低维划分和优化。所有并行样本都核实了并行导出日志，未发现串行回退。

| 算例 | 4.15.2 串行 | 5.0 串行 | 5.0 pdel3d 单线程 | 5.0 pdel3d 8 线程 | 相对旧版耗时比值（旧 / 新） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 双实体 CAD，0.13 mm | 5.936 s | 1.906 s | 0.712 s | 0.493 s | 12.03× |
| 分层 CAD，0.24 mm | 0.861 s | 0.468 s | 0.248 s | 0.238 s | 3.62× |
| 狭窄管，2 层流体和 2 层固体 | 2.107 s | 1.946 s | 2.548 s | 2.419 s | 0.87× |

双实体 CAD 的 12.03 倍包含版本、算法、并行度和网格数量变化。只比较同一版 `pdel3d`，1 到 8 线程的加速为 **1.44 倍**。双实体 CAD 吞吐量从每秒约 4.48 万增至 46.95 万个 Tet4。分层 CAD 中升至 8 线程仅再快约 4%。小管道保留了生成器内的 Netgen 优化，端到端的生成时间增加约 15%。

## 质量与规模

Mean ratio 在正四面体上为 1，越高越好。P05 是最差 5% 的分界值。最小二面角是所有单元六个内二面角的最小值。表中箭头连接旧版单线程和新版 8 线程 `pdel3d`。

| 算例 | 四面体数 | 平均 Mean ratio | P05 | 最小 Mean ratio | 最小二面角 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 双实体 CAD | 265,980 → 231,261 | 0.830 → 0.808 | 0.606 → 0.580 | 0.338 → 0.361 | 12.02° → 12.10° |
| 分层 CAD | 61,177 → 57,068 | 0.704 → 0.684 | 0.516 → 0.502 | 0.247 → 0.349 | 7.52° → 11.68° |
| 狭窄管 | 39,868 → 37,097 | 0.547 → 0.534 | 0.306 → 0.306 | 0.218 → 0.190 | 6.03° → 4.04° |

**补充同规模比较。** 将新版双实体 CAD 的尺寸改为 0.124 mm，得到 264,999 个 Tet4，与旧版相差 0.37%。生成耗时 0.557 s，对应 **10.65 倍**。平均质量 0.809，P05 为 0.578，三次最小二面角分别为 11.72°、11.63°、7.33°。该补测匹配了总量，但改变了表面离散，不能视为完全相同的网格。狭窄管和分层 CAD 的两版界面三角形数分别保持 2,560 和 3,710。普通 CAD 在相同目标尺寸下由 12,388 变为 12,390。以上检查不能替代求解器的空间收敛验证。

## 复测

在待测源码根目录设置 `PYTHONPATH=.`，使用其配套解释器运行本分支的 [benchmark_gmsh5.py](../tests/benchmark_gmsh5.py)。旧版也使用此脚本的绝对路径，从旧源码目录执行。设置 `OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`。输出文件须为新路径。

```sh
python tests/benchmark_gmsh5.py --algorithm delaunay --output serial.jsonl
python tests/benchmark_gmsh5.py --algorithm pdel3d --threads 1 --output pdel1.jsonl
python tests/benchmark_gmsh5.py --algorithm pdel3d --threads 8 --output pdel8.jsonl
python tests/benchmark_gmsh5.py --algorithm pdel3d --threads 8 --cases cad --cad-size-mm 0.124 --output count8.jsonl
```

原始逐次数据见 [4.15.2 串行](benchmarks/gmsh415-serial.jsonl)、[5.0 串行](benchmarks/gmsh500-serial.jsonl)、[5.0 并行算法 1 线程](benchmarks/gmsh500-pdel1.jsonl)、[8 线程](benchmarks/gmsh500-pdel8.jsonl)和[同规模补测](benchmarks/gmsh500-count8.jsonl)。

已有双域、流体侧分层的 CAD 网格可用 [benchmark_frozen_fsi.py](../tests/benchmark_frozen_fsi.py) 读取 `volume.vtu` 和 `boundaries.vtu`，固定正层号单元与界面，仅重填流体核心和固体。该脚本要求坐标单位为米，尺寸参数为毫米。它核对分域体积和全部界面三角形，并报告原始质量，不代替整包优化和质量门槛验收。

```sh
python tests/benchmark_frozen_fsi.py path/to/bundle --size-mm 0.24 --pdel3d --threads 8
```
