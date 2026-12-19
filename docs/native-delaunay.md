# 原生约束 Delaunay、局部重网格与薄层修复

## 使用范围

`geometry.native_delaunay` 选择 C++ 体网格后端，适用于共享 CAD 的流体和固体双域模型，可选局部四面体边界层。旧配方仍走原有路径。CAD 导入、面划分和尺寸场继续使用 Gmsh。C++ 的 `EONMesh::cdt` 直接调用外部 TetGen 库分别恢复两套闭合三角面并生成初始四面体。EONMesh 负责锁定规定面、共用节点编号、局部拓扑和质量优化。没有六面体中间网格。

新后端要求 `algorithm` 为 `delaunay`，不支持 `optimize_netgen=true` 和体尺寸控制 `refinement_balls`。表面选区仍支持 CAD 面组、球和测地距离。流固共节点、材料界面和外表面在体填充及重构时受保护。层柱由独立流程生成。生成完成后，纯 Python 环境也可以执行 `check`。

## 构建

使用本地 TetGen C++ 源目录。已验证 PyPI 的 tetgen 0.8.4 源码包中的 `src`，其归档 SHA-256 为 `b6ca979ccecf43ddc0d31fa4f5a05da3cfeb4ab0705b8128530745bbab38bb86`。构建过程不自动下载依赖。外部库的授权文件随源码包提供，分发可选构建时请查阅该文件。仅安装 Python tetgen 包无法提供本构建所需的源文件。

以下为 Windows PowerShell 示例，在工程根目录运行，假定已解压源码包并激活 CPython 环境。

```powershell
python -m pip install ".[reverse]" "pybind11>=2.12"
$bind = python -m pybind11 --cmakedir
$python = python -c "import sys;print(sys.executable)"
cmake -S native -B out/cdt -A x64 -DEONMESH_TET_ONLY=ON -DEONMESH_PYTHON=ON "-Dpybind11_DIR=$bind" "-DPython_EXECUTABLE=$python" "-DEONMESH_TETGEN_SOURCE=$pwd/tetgen-0.8.4/src"
cmake --build out/cdt --config Release --parallel
ctest --test-dir out/cdt -C Release --output-on-failure
cmake --install out/cdt --config Release --prefix "$pwd/out/cdt-sdk"
$env:PYTHONPATH = "$pwd/out/cdt-sdk"
python -m unittest tests.test_delaunay_native tests.test_optimization_native
```

下游 C++ 使用 `find_package(EONMesh CONFIG REQUIRED COMPONENTS tet cdt)`。独立的 [remesh](../native/include/eonmesh/remesh.hpp) 仅依赖 `EONMesh::tet`，可用于已有网格。[delaunay](../native/include/eonmesh/delaunay.hpp) 由 `EONMesh::cdt` 提供。输入要求闭合、无自交的三角面，点号从 0 开始。入口检查坐标、三角形和边的重数，调用方应先排除表面相交。顶点或面无法原样恢复时生成失败。

## 配方

将以下字段合入已有 CAD 配方。示例值用于展示参数格式，尺寸与模型有关。已有 `boundary_layer` 和 `layer_opt` 选区、层高、层数、增长率和最大倾角可原样保留。

```json
{
  "geometry": {
    "algorithm": "delaunay",
    "native_delaunay": {
      "radius_edge": 2.3,
      "steiner_limit": 1600,
      "remesh": {
        "regions": [10, 20],
        "threshold": 0.68,
        "passes": 5,
        "max_points": 128,
        "relax_passes": 3
      }
    },
    "target_tetrahedra": {"count": 100000, "tolerance": 0.05, "max_attempts": 2}
  },
  "layer_opt": {"backend": "native", "sliver_passes": 5}
}
```

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| radius_edge | 2.0 | 初始 Delaunay 半径边长比目标，范围 1 到 5 |
| steiner_limit | 1000000 | 各域传给 TetGen 的 Steiner 点预算。这里与重构补点、总单元预算分别设置 |
| remesh.regions | [10, 20] | 选择流体核心或固体所在的物理域 |
| remesh.center 和 radius | 无 | 可选球形区域，与模型配方单位一致。只允许所有角点均在球内的单元参与 |
| remesh.threshold | 0.45 | 触发局部重构的 Mean Ratio 上限 |
| remesh.passes | 4 | 最多 12 轮。0 关闭局部重构，需同时关闭补点和平滑 |
| remesh.max_points | 0 | 每域允许新增的空腔内部点，最多 10000 |
| remesh.relax_passes | 0 | 每域自由节点的平均质量梯度平滑次数，最多 8 次 |
| layer_opt.sliver_passes | 0 | 近壁层低质量柱的额外搜索次数，最多 8 次。需要原生后端和正的倾角上限 |

## 约束与验收

1. 根据规定面和预计体积设置初始尺寸，体积控制参数为尺寸的三次方除以 6。锁定面和预算会限制细分。总量验收以重构后实际四面体数加层单元为准，超出容差且重试耗尽时拒绝输出。
2. 按最差单元优先，枚举闭合边环的 3→2、4→4、5→6 及共享面 2→3 候选。拒绝占用已有对角线、跨材料、跨锁定区域、改变定向壳或无法保持局部体积的候选。同轮各空腔不共享单元。
3. 自由节点可沿 Mean Ratio 总和的梯度回溯搜索。边界、界面和锁定单元的顶点固定。对质量低于 `min(threshold, 0.24)` 的残余单元，可提出偏心内点并扩张空腔。每个新四面体必须为正，空腔不得吞掉已有节点。最多吞并 36 个原单元。无可行候选时保留原单元。
4. 薄层修复在常规整柱重排和切向移动之后执行，优先减少低于目标质量和角度裕量 5°、10° 的单元。沿原柱轴长度更新各层站点，保护首层高度、增长率、界面坐标与层数。原法向投影可能缩短，见[层柱约束](layer-opt.md)。整体质量约束不通过时回退。固定条件可能使部分薄层低质量单元无法消除。
5. `cad_plan.json` 分域记录初始与重构后质量、连通性变更次数及补点数。回读核对单元数收支和分域。最终文件另由 `check` 和 `topology --strict` 验收。质量和几何检查不能代替求解器收敛验证。
