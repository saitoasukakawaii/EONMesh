# Tet10 外表面和材料界面的连续相交检查

单元的雅可比行列式为正，仍可能有一块曲面伸入另一块曲面。整网升阶和[局部升阶](cae-workflows.md)在输出前都会检查所有外表面和材料界面。材料界面只保留一份，过渡区的直边按弦中点表示。检查覆盖三角形内部、边和角点，允许的接触仅限拓扑上共用的点和边。

## 从源网格复核

```sh
python -m eonmesh build examples/wcn-fsi.json -o out/tet10-fsi
python -m eonmesh adaptive-tet10 out/tet10-fsi --settings examples/adaptive-order.json -o out/tet10-curved
python -m eonmesh adaptive-tet10-check out/tet10-fsi out/tet10-curved
python -m eonmesh quadratic-tet out/tet10-fsi -o out/tet10-uniform
python -m eonmesh quadratic-tet-check out/tet10-fsi out/tet10-uniform
```

在 1,944 个四面体的狭窄管算例中，局部升阶产生 1,080 个 Tet10，其余 864 个保留 Tet4。504 个面中有 5,468 对控制包围盒相交，其中 792 对共边，2,532 对仅共顶点。包含子面在内共检查 10,736 对，最深细分两层。整网升阶示例未指定曲边目标，5,452 对候选在根层通过。

如果生成时提供了 `--prescription targets.npz`，复核命令也要传入同一文件。复核重算原始网格的几何、连接、物理标签、约束和数值记录，修改 VTU 再更新哈希仍会失败。较早版本的输出没有这项记录，需要从源网格重新生成到新目录。

## 判据与限制

- 把每条曲边两端 P、Q 和插值中点 M 转为三个 Bernstein 控制点 P、2M−(P+Q)/2、Q。整个二次三角面落在六个控制点的凸包中。每个面的两列导数都是一次函数，检查叉积的二次 Bernstein 系数能否严格投影到同一个方向。对二次映射 q 有 q(u)−q(v) = Dq((u+v)/2)(u−v)，所以整个参数域内导数满秩也排除了单面自交。
- 用分层包围盒剔除明显分开的面。对剩余的无公共顶点面寻找能严格分开控制凸包的平面。若共用一个顶点，要求经过该点的平面严格分开其余控制点。
- 共用曲边 E 时，任一面上的点都可写成 E(s) 与其余三个控制点凸包内某点的凸组合。曲边割线 E(t)−E(s) 平行于中点处切向量。分别用首尾两条切向量与两侧离边控制点相对边上控制点的向量做叉积，第二侧取反。所有叉积严格投影同号时，两侧相对中点切线的横向投影符号相反，排除了公共曲边外的接触。
- 无法确认时，将参数三角形四等分，按二次曲面精确限制公式重算控制点。子三角形用原面连接关系继承公共点和边。这个过程不改动网格。浮点计算保留舍入裕量，结果属于充分条件。失败可能是穿透、相切、间隙过小或检查预算不足。
- 检查仅覆盖当前构形的物理表面。若两个断开的闭合体整个相互嵌套，表面可以完全分离。该项不能单独证明体域无包含，也不检查两帧之间的运动。

解析管还会检查[整块壁面的径向误差](tube-error.md)。

## 预算和定位

局部升阶在设置中使用 `surface_contact` 对象。整网升阶可用 `--contact-settings limits.json` 直接传入同样的对象。以下为默认值。

```json
{"max_depth": 14, "max_pairs": 3000000, "max_tests": 8000000}
```

`max_pairs` 计根层候选对。`max_tests` 计单面和成对检查总和，包括子面。超过任何限制都停止输出。结果见 `order.json` 或 `quadratic.json` 的 `surface_contact`。异常中的面号按源包 `eonmesh.partition._load(source)[3].faces` 从零计数，对应局部升阶结果里的 `SourceFaceID`。Python 中可捕获 `CurvedContactError` 并读取 `triangles` 和 `depth`。

可运行 `python -m unittest tests.test_curved_contact` 复现实例。曲面 z = 0.8xy 在 x、y 均至少为 0.1 且 x+y ≤ 0.45 的区域内最高达到 0.0405，边中点连接的四片线性面在此处均为零。将对面高度置于 0.04051、0.0405 和 0.03，分别验证近距离分离、相切和穿透。
