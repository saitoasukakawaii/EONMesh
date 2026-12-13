# 三角面自交检查与分叉管壁挤出

## 复现 Y 形分叉

[分叉几何](../examples/branch.obj) 是一个合成的三开口管腔，采用毫米单位。先核对开口和配置，再生成流固共形网格。

```bash
python -m pip install -e '.[surface]'
eonmesh inspect examples/branch.obj
eonmesh build examples/branch-fsi.json -o out/branch-fsi
eonmesh check out/branch-fsi
```

[示例配置](../examples/branch-fsi.json) 将左、右出口分别标为 101 和 102。开口编号按中心坐标排序，因此位于主干的入口编号为 2，物理标签为 1。用 Netgen 对照时，安装 `.[netgen]`，将 `backend` 改为 `"netgen"`，删除 `max_volume` 和可选的 `min_ratio`，设置 `"size": 0.7`。两个后端都以输入文件的单位解释长度，导出坐标统一为米。

## 壁厚与方向

`wall.thickness` 定义每个内壁节点到对应外壁节点的直线位移长度。沿平滑后方向挤出时，这个长度与内外两曲面间的最短距离可能不同。每层位移增量为 `thickness / layers`。程序不自动减薄管壁。

`wall.smoothing_iterations` 允许 0 到 100 的整数，默认 0。初始方向由相邻三角面的面积加权法向得到。每轮把节点的单位方向与邻点的平均单位方向相加，再归一化。开口边缘的位移在每轮归一化前投影到端面平面。平滑仅调整挤出方向，保留内腔几何与网格连接关系。

在本示例中，壁厚为 0.18 mm，等距分为两层。一次使用 TetGen 0.8.4 的实测结果如下。不同版本的剖分和面编号可能有差异。

| 方向平滑次数 | 检查结果 |
| --- | --- |
| 0 | 第二层有棱柱折叠，停止输出 |
| 5 | 1,955 个流体四面体、4,056 个固体四面体，676 个共形界面三角形，最小 mean ratio 约为 0.06994 |
| 5，壁厚增至 0.8 mm | 检出三角面相交，停止输出 |

调高平滑次数可能改善局部方向，也可能使方向偏离曲面法线过多。遇到折叠时应先核对分叉处曲率、三角形形状及厚度的物理依据。平滑仍无法通过检查时，应考虑单独提供外壁几何并划分固体域。

## 检查范围与报错位置

1. 表面补口后，体网格生成前，先检查闭合的内腔表面。输入出错时，三角形编号从 0 开始，顺序为原始三角面和按开口编号补入的面。执行 `inspect` 仅用于核对开口，完整的相交检查在 `build` 中执行。
2. 挤出完成后，将内壁、中间层、流体端面、固体端部环面及外壁一起检查。错误消息中 `extruded wall` 的两面编号对应上述拼接数组，从 0 开始。每张界面只保留一份。
3. 两处都使用 libigl 的 CGAL 相交检测。先通过包围盒筛选三角形对，再检测相交或接触。共享同一顶点或边的正常邻接允许通过，超出共享部分的重叠、非邻接面接触、完全重合的面和不同编号的重合节点都会触发失败。检测不会切割或移动曲面。
4. 另行计算每个挤出四面体的有向体积。非正时报告从 1 开始的层号和从 0 开始的内壁三角面编号。检查不设最小间隙阈值，也不验证未离散的原始曲面或变形后的管壁。

其他后端可对采用全局节点编号的完整体网格调用以下接口。检查失败会抛出 `ValueError`，错误消息包含上下文和面编号。流固界面在 `analysis.faces` 中只出现一次。

```python
from eonmesh.collision import check_intersections
from eonmesh.quality import analyze

analysis = analyze(points, tets, regions)
check_intersections(points, analysis.faces, context="combined mesh")
```
