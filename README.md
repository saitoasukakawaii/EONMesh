# EONMesh

面向 EONSim 的 CFD / FSI 四面体网格工具。用一份 JSON 指定几何、边界和尺寸，输出米制的 Gmsh 2.2 ASCII 网格、ParaView 可视化文件和质量报告。流体和固体使用同一组界面节点与三角形，导出时拆分为独立文件。

[配置与边界说明](docs/workflow.md) · [示例输入](examples) · [验证记录](docs/verification.md) · [持续集成](https://github.com/saitoasukakawaii/EONMesh/actions/workflows/test.yml)

## 快速开始

需要 Python 3.10 或更高版本。在仓库根目录运行以下命令。仅使用参数化管道可安装 `python -m pip install .`。安装 `.[surface]` 可使用 TetGen，`.[vtp]` 另含 VTK，`.[cad]` 提供 Gmsh。Linux 使用 Gmsh 时可能需要先安装系统库 `libglu1-mesa`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[all]"
eonmesh build examples/tube-fsi.json -o out/tube-fsi
eonmesh check out/tube-fsi
eonmesh build examples/tube-cfd.json -o out/tube-cfd
eonmesh inspect examples/lumen.obj
eonmesh build examples/surface-fsi.json -o out/surface-fsi
eonmesh inspect examples/two-solids.brep
eonmesh build examples/cad-fsi.json -o out/cad-fsi
```

上例适用于 Linux、macOS 和 WSL。Windows PowerShell 对应的环境激活命令为 `.venv\Scripts\Activate.ps1`。输出路径必须尚不存在。构建先写临时目录，回读核验通过后才发布结果。用 ParaView 打开 `volume.vtu` 按 RegionID 或 MeanRatio 着色，打开 `boundaries.vtu` 按 BoundaryID 查看边界。

## 几何输入

| 类型 | 适用场景 | 处理方式 |
| --- | --- | --- |
| `tube` | 直管、渐缩管、局部狭窄、变壁厚管 | 沿 +x 的分段线性半径，近壁加密，分层管壁，共形 Tet4 |
| `surface` | 三角形 STL、OBJ、PLY、VTK、VTU、VTP | 检查连通性、修正绕向、显式标记平面开口、TetGen 剖分、可选法向挤出管壁 |
| `cad` | STEP、BREP 实体 | Gmsh/OCC 共同分割，按体和面编号指定标签，可局部球形加密 |

配置文件中的几何路径相对该文件解析。长度单位支持 `m`、`cm`、`mm`、`um`，STEP 输入统一按毫米解释。所有导出的坐标为米。表面挤出适合平滑、薄壁几何，狭窄和分叉附近需人工复核外壁自交。

## 输出约定

| 文件 | 用途 |
| --- | --- |
| `fluid.msh` | 流体区域 10。入口 1、出口 2 或 100 及以上，壁面或流体侧界面 3 |
| `solid.msh` | 固体区域 20。近端 11、远端 12、固体侧界面 13、外壁 14 |
| `interface.csv` | FSI 两侧一一对应的局部节点号，从 1 起算 |
| `volume.vtu`、`boundaries.vtu` | 合并体网格和边界。共享界面只存一份，另一侧编号见 OtherSideID |
| `eonsim.json` | EONSim 网格配置片段，需要合入具备物性、求解器、边界条件和时间参数的算例 |
| `quality.json` | 分域体积、单元质量、边界面积、界面统计 |
| `recipe.json`、`manifest.json` | 输入参数快照、依赖版本、几何与输出 SHA-256 摘要 |

仅 FSI 输出固体网格和界面文件。生成器和检查器只处理线性 Tet4 和 Tri3。任务失败时请先处理错误信息，再重新生成。

## 本地测试

```bash
python -m unittest discover -v
```
