# 从闭合管壁 STL 重建流固 CAD

输入应为一件有厚度的管壁，内外壁由至少两个平面环形端面相连。允许分支、管径变化和不均匀壁厚。只需这一份 STL。程序会统一三角面绕序，按精确坐标合并顶点，检查连通性、开边、非流形和自交。遇到开口的单层管腔、两个重叠实体、重复面或不能分离两壁的端面时会报错。普通单层管腔可使用现有的 surface 工作流。

## 安装

在仓库目录执行 `python -m pip install ".[reverse,gui]"`。命令行可只安装 `.[reverse]`。还需 MMGS 曲面程序和能导入 FreeCAD、Part、NumPy 的独立 Python 解释器。工作台读取启动进程的环境变量。命令行还可通过 `--mmgs` 和 `--freecad-python` 指定完整路径。若未指定，程序在 PATH 查找 mmgs 或 mmgs_O3，Windows 上也会检查 Program Files 中的 FreeCAD 安装。

以下为 PowerShell 示例，根据本机安装路径设置。Linux 安装 Gmsh 时还可能需要 libGLU。

~~~powershell
$env:EONMESH_MMGS = "D:\tools\mmg\bin\mmgs.exe"
$env:EONMESH_FREECAD_PYTHON = "C:\Program Files\FreeCAD 1.0\bin\python.exe"
& $env:EONMESH_FREECAD_PYTHON -I -B -c "import FreeCAD as App; import Part, numpy; print(App.Version()[:3], Part.makeBox(2,3,4).Volume)"
python -m eonmesh gui
~~~

第三行按导出进程的隔离模式检查解释器，应打印 FreeCAD 版本和接近 24 的体积。`-I` 会忽略 `PYTHONPATH` 和用户级安装目录，请使用自身就能导入这些模块的解释器。FreeCAD 26.3 初始化时可能清除脚本此前导入的名字，导出脚本会先加载 FreeCAD，再加载读写文件所需的模块。

工作台左侧打开「STL 逆向建模」。上传后先核对端口表，按入口在前、出口在后的顺序填写编号。可分别设定内外壁分片尺度、局部加密球、双向误差上限和体网格参数。生成结束后下载结果包。

## 命令行

~~~powershell
python -m eonmesh wall-ports wall.stl --units mm
python -m eonmesh reverse wall.stl --units mm --patch-size 6 --outer-patch-size 5.2 --max-error 0.4 --size 2.35 --near-wall 1.24 1.7 3.3 --mesh -o out/reconstruction
python -m eonmesh reverse-check out/reconstruction --source wall.stl
~~~

尺寸为示例值，需根据分支直径与源数据分辨率选择。输出目录须为新路径。先在同级临时目录中执行全部计算和检查，通过后整体发布。输入文件保留。可省略 `--mesh` 仅生成几何和配方，之后可编辑配方副本并用 `eonmesh build` 构建网格。配方中的路径相对配方文件解析。

| 参数 | 含义 |
| --- | --- |
| `--units` | 输入坐标可选 m、cm、mm、um。其余命令行尺寸、报告、CAD 和修复后 STL 均为 mm，网格包为米 |
| `--port-order` | 按端面中心的 X、Y、Z 字典序编号，从 1 开始。默认入口取管腔开口面积最大者，其余按编号排序。可用 `--port-order 3 1 2` 将 3 号设为入口、1 和 2 号分别设为第一和第二出口。必须逐一指定所有端口 |
| `--patch-size`、`--outer-patch-size` | 控制二维参数化的粗细，命令行默认 6 mm，外壁默认使用同一值。工作台提供独立的外壁起始值 5.2 mm |
| `--patch-ball X Y Z R H` | 可重复。以坐标 XYZ 为球心，半径 R 内向 MMGS 提供局部目标长度 H，再平滑过渡。H 需小于两侧分片尺度。仅影响曲面拟合 |
| `--max-error` | 两侧 STL 顶点至样条和样条采样点至 STL 的最大采样距离都要达标。省略时仍记录误差。该值无法保证连续曲面全部位置的误差上界 |
| `--size` | CAD 网格目标尺寸。默认由 Gmsh 5 生成表面、TetGen 分域填充。指定 `--near-wall` 时使用 Gmsh Delaunay 和 Netgen 单元优化 |
| `--near-wall H W T` | 流体内部在靠近界面的宽度 W 内目标尺寸为 H，经厚度 T 过渡到背景尺寸。使用距离场，不保证固定层数和首层法向高度 |
| `--boundary-layer H N G` | 在整个共节点界面向流体内生成 N 层 Tet4，首层列高 H 毫米、增长率 G。与 `--near-wall` 互斥，详见 [CAD 指定层高](direct-fsi.md#cad-指定层高) |
| `--layer-config FILE` | 读取独立的 `boundary_layer` JSON 对象，支持按球形范围或公共面独立设置层高、层数、增长率和面尺寸。与上述两个选项互斥 |

流体域为 10，固体域为 20。入口标签 1，出口依次为 2、100、101 等。界面两侧为 3 和 13。固体入口环为 11，各出口环共用 12，外壁为 14。分区由 BREP 的共享面拓扑和端口位置获得。重新导入独立 STEP 后面编号可能变化。

## 几何处理和验收

从连通的共面三角形组识别环形端口。对两壁分别构造粗参数网格，MMGS 和可选的表面简化只用于二维分片。原始 STL 始终是距离计算与投影的目标。相邻三角形经带顶点度数约束的匹配组成四边形。各片经三次细分，使用 9×9 采样和 6×6 控制网拟合双三次 B 样条，按双向投影残差修正。共享控制点保证位置连续，切向平滑用于减小折角。没有施加全局严格 G1 或 G2 连续条件。

程序从修正次数较多的候选开始校验，遇到折叠、自交或奇异参数化时回退。若分片失败、误差过大，调整对应壁面的分片尺度或在局部增加加密球。更小的尺度也可能改变拓扑匹配。圆形端口近似和环中心定位适合近圆的简单管口，强凹、彼此过近或非平面切口可能失败。过大的精细参数网格会提前停止。生产使用前应核对端口顺序、几何误差、单元质量及求解的网格收敛性。

| 文件 | 检查和用途 |
| --- | --- |
| `fluid.step`、`wall.step`、`fsi.step` | 两个独立实体及组合文件。重新导入检查壳闭合、正体积和有效性，并逐片核对组合文件的界面控制点 |
| `shared.brep` | 反向复用已缝合的管壁内表面和端口边建立流体，两个实体共享界面拓扑 |
| `fluid.stl`、`wall.stl` | 从拟合曲面重新离散。回读检查闭合、朝向、自交及正体积 |
| `recipe.json` | 以 shared.brep 为输入的可复用配方。已有 CAD 配方也可在 geometry 中设 `optimize_netgen` 为 true |
| `cad.json`、`reverse.json` | CAD 回读、双向拟合误差、接缝法向差、端口分配、输入与输出的 SHA-256 |
| `mesh/`、`topology.json` | 启用 `--mesh` 时输出分域 MSH、VTU、界面节点映射、质量与严格拓扑报告 |

在 `reverse` 命令中可加 `--virtual-topology 0.15 --auto-size 1.0 --target-tetrahedra 110000 --target-tolerance 0.08`。前两个数分别为接缝投影厚度上限和最小表面尺寸，单位 mm。Python 的 `planning` 字典可传入 `virtual_topology`、`auto_size`、`target_tetrahedra` 三项。使用 `--layer-config` 可进一步指定沿壁测地距离，详见 [CAD 网格控制](cad-planning.md)。

工作台的「局部流固界面分层」支持多个选区和近壁四面体总数上限。也可以将[局部分层示例](direct-fsi.md#流固界面局部分层)中的对象保存为 `layers.json`，运行 `python -m eonmesh reverse wall.stl --layer-config layers.json --mesh -o out/local`。示例中的坐标和面号只适用于对应示例几何，使用实际模型时请替换。新拟合的曲面编号可能随重建参数变化，首次可按球形范围选区，或先导出 CAD，再用 `eonmesh inspect` 查询共享 BREP 的公共面并修改配方。

工作台可勾选「指定流体侧四面体层高」，或调用以下命令。使用 Python 接口时向 `eonmesh.reverse.reverse` 传入 `boundary_layer={"first_height": 0.16, "layers": 2, "growth": 1.25}`。未加 `--mesh` 时配置写入配方，实际分层和碰撞检查发生在执行 `build` 时。

```bash
python -m eonmesh reverse wall.stl --size 2.35 --boundary-layer 0.16 2 1.25 --mesh -o out/layered
python -m eonmesh reverse-check out/layered --source wall.stl
```

`reverse-check` 对照报告核对输出文件和可选原始 STL 的哈希，复核界面与误差统计，并对网格重新执行 EONMesh 校验及严格拓扑检查。该命令不重新拟合或启动 FreeCAD。文件哈希便于发现意外更改，不能证明来源可信。

运行 `python -m unittest tests.test_reverse -v` 可以检查识别、拟合、误差门限和失败时的输出隔离。设置两项可执行程序环境变量后，测试还会用生成的变径管完成 STEP 和网格回读。
