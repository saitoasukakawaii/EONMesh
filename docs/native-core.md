# CPP-01～20 · 可选 C++20 网格内核

现有 Python 包、命令行和工作台继续使用原有实现。只有显式选择
`backend="native"` 或导入 `eonmesh.native` 的相应函数才会使用本扩展。
原生模块缺失时显式调用会报错。当前验证平台为 Linux x86-64。

## 构建和运行

在 Ubuntu 的仓库根目录执行。原生库使用 GMP 的 C++ 接口对输入的
binary64 值做精确有理数计算。本地构建的 wheel 要求运行环境提供兼容的 GMP 动态库。

```bash
sudo apt-get install g++ cmake libgmp-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
CXX=g++ python -m pip install . ./native
python -c "import _eonmesh"
python -m unittest -v tests.test_native
python -m tests.benchmark_native --grid 56 --tube 64 --splits 256
```

C++ 调用方可通过 CMake 的 add_subdirectory 引入并链接 EONMesh::core。
公共头文件在 native/include/eonmesh。Python wheel 单独构建，使用
scikit-build-core 和 pybind11。扩展复制数组到自有内存，不持有借用的 NumPy 指针。
坐标使用 double，连接表、标签和区域编号使用有符号 64 位整数，节点从 0 编号。

## 功能与验收入口

| 编号 | 实现 | 复核方法 |
|---|---|---|
| CPP-01 | CMake 静态库和 CTest | 独立构建 |
| CPP-02 | Vec、Face、Tet、Id | 公开头文件 |
| CPP-03 | 连续坐标、单元、区域数组 | 非连续 NumPy 输入转连续数组 |
| CPP-04 | 独立 Python 扩展 | 仓库外调用 |
| CPP-05 | 质量、投影、局部操作基准 | tests/benchmark_native.py |
| CPP-06 | Tet4 容器及数据验证 | 无效坐标、单元与区域拒绝 |
| CPP-07 | 节点到单元 CSR | 逐点对照 Python |
| CPP-08 | 面配对及单元相邻表 | 对称性与公共面核对 |
| CPP-09 | 体积及平均比质量 | Python 浮点容差核对 |
| CPP-10 | 有向外表面和流固界面 | 面序、所有者及邻居逐项比对 |
| CPP-11 | 三角形 AABB 层次树 | 空间搜索 |
| CPP-12 | 点到三角形最近点 | 随机点、等距面及边界 |
| CPP-13 | 批量投影和壁面误差 | 解析圆柱及分组采样 |
| CPP-14 | 精确 orient3d 和 insphere 符号 | 下溢量级、共面、共球及相邻浮点数 |
| CPP-15 | 精确三角形相交与候选对筛选 | 共面、接触、贯穿、分离和结果预算 |
| CPP-16 | 内部边星二分 | 中点和共形连接 |
| CPP-17 | 定向内部边收缩 | 单纯复形链接、球面、保护点和参考收缩结果 |
| CPP-18 | 2→3、3→2、4→4 翻转 | 双锥、严格凸八面体与材料保护 |
| CPP-19 | 局部空腔替换及增量更新 | 有向外壳、正定向、体积、质量、邻接与质量缓存 |
| CPP-20 | 失败拒绝、逆序撤销、带标签快照 | 逐数组复原、Python 重新分析 |

## 最小使用示例

```python
import numpy as np
from eonmesh import native
from eonmesh.quality import analyze
from eonmesh.surface_projection import TriangleProjector, sampled_error

p = np.array([[0.,0,-3], [0.,0,3], [-1.,0,0], [0.,-2,0], [1.,0,0], [0.,2,0]])
t = np.array([[0,1,2,3], [0,1,3,4], [0,1,4,5], [0,1,5,2]])
r = np.full(4, 10)
a = analyze(p, t, r, backend="native")
offsets, incident, adjacent = native.topology(p, t, r)
project = TriangleProjector(p, a.faces, backend="native")
print(sampled_error(p, a.faces, project))
session = native.editor(p, t, r, tags=np.arange(len(a.faces))+1)
session.flip44(0, 1, 2, 4)
new_id = session.split(2, 4)
out = session.snapshot()
check = analyze(out["points"], out["cells"], out["regions"])
session.undo()
session.undo()
np.testing.assert_array_equal(session.snapshot()["cells"], t)
```

STL 文件使用 `TriangleProjector.from_stl(path, units="mm", backend="native")`。
低层接口 `native.core().Surface(p, faces)` 提供 project 和 collisions。
collisions 只返回无公共顶点编号的相交面索引对，包含接触，超出结果预算会报错。
共享顶点但有额外重叠的情况不在此检查范围内。intersects 可直接判断两个三角形。
orient3d 的正号对应正体积 Tet4，insphere 内部为正且不依赖四面体朝向。
精确符号仅用于谓词和编辑中的方向检查，投影坐标与质量仍是浮点数。

## 局部编辑约束

- 输入须为已嵌入、共形、正体积的 Tet4 网格。内部边拆分要求闭合边星。
  所有操作只允许单材料空腔，保持有向空腔边界。内部收缩的两个端点都不能在外表面、
  材料界面或 protected_nodes 中。原有壁面和分叉算法的规模保护仍有效。
- collapse(keep, remove) 检查完整链接及收缩后球面，要求局部最小质量改善。
  flip23(face) 和 flip32(u,v) 默认要求改善，显式 improve=False 仍检查质量下限。
  flip44(u,v,a,b) 指定新对角线并要求严格凸性及质量改善。
  本接口单独提供网格原语，不替代 Python 全域分位数验收、重放或场映射。
- 编辑器使用稳定的会话内编号。新单元追加，删除的单元在撤销前保留。
  快照执行全网格复核并重排编号。point_ids 和 cell_ids 从快照行映射回会话编号，
  tags 与快照的 Analysis.faces 对齐。新单元 ID 不代表物理场继承关系。
  深度和存储随历史增长，可从快照新建会话并重新映射保护点。
- 基准使用规则 Freudenthal 立方体与合成管壁。质量时间含数组转换和统计，
  采样时间不含建树，细化单独记录建会话、局部拆分与快照。
  每次输出均经过参考核对。基准不覆盖真实医学几何、完整自适应或物理求解。

## 本次 Linux 验证

[三次独立进程的原始时间](native-benchmark.json) 来自同一台机器上的 Release wheel。
按各列耗时中位数计算，1,053,696 个 Tet4 的分析由 1.524 s 降至 0.482 s，
4,096 面管壁的 14,400 点采样由 4.471 s 降至 0.0318 s。
256 次内部边拆分的中位耗时为 0.0408 s，另需 0.675 s 初始化及 0.580 s 快照。
拆分后有 1,055,232 个 Tet4。全量撤销后坐标、连接表与材料编号逐项复原。
耗时受机器负载影响，不设固定倍数的 CI 通过条件。
