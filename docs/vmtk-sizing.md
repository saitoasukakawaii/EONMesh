# 按中心线和局部管径加密壁面

对 `geometry.type = "surface"` 的管腔，`geometry.surface_size.centerline` 可以在体网格生成前调整壁面三角形的目标边长。细支管和狭窄段能获得更小的单元。长度、坐标和半径均采用配方中的 `units`。如果不设置该字段，沿用原有的曲率加密和标签交界处的最小尺寸规则。

## 从已封口的管腔提取中心线

在项目根目录运行 `python -m pip install ".[surface,centerline]"`。以 [branch-fsi.json](../examples/branch-fsi.json) 为例，在其 `geometry` 内添加以下 `surface_size`，并把原有 `wall` 中的 `normal_source` 设为 `"reference"`。

```json
{
  "surface_size": {
    "min_size": 0.35,
    "max_size": 0.7,
    "angle_deg": 60,
    "gradation": 0.5,
    "max_faces": 500000,
    "centerline": {
      "spacing": 0.1,
      "samples_per_diameter": 4,
      "mode": "radius"
    }
  },
  "wall": {
    "thickness": 0.18,
    "layers": 2,
    "smoothing_iterations": 5,
    "normal_source": "reference"
  }
}
```

系统先按照 `ports` 和已有标签封口，再从入口 1 向每个出口（2 或 ≥100）提取体素路径。半径是路径点到壁面 3 的最近距离，测量时排除端盖。体素步长 `spacing` 要足够小，才能分辨最细支管。网格上限为 800 万体素，超过时应增加步长或提供中心线。此处提取的路径用于加密过程，与顶层 `centerline` 的导出设置相互独立。

在这个分叉示例中，封口后有 402 个三角形，按上述参数加密后有 3,802 个。上游（z < −2 mm）的目标边长中位数约为 0.56 mm，下游（z > 2.8 mm）为 0.35 mm。该配置用原始壁面的参考法向外推 0.18 mm 的固体壁。用加密后网格的默认法向测试时触发了自交检查，因此这里显式指定参考法向。

## 使用已有的中心线

如果已有分支坐标，可用以下对象替换上一段的 `surface_size.centerline`。此方式无需安装中心线提取依赖。

```json
{
  "mode": "radius",
  "samples_per_diameter": 4,
  "paths": [
    {
      "points": [[0, 0, -3], [0, 0, 0], [-2.4, 0, 3.25]],
      "radii": [1.2, 1.2, 0.8]
    },
    {
      "points": [[0, 0, 0], [2.4, 0, 3.25]],
      "radii": [1.2, 0.8]
    }
  ]
}
```

`paths` 与 `spacing` 二选一。每条路径至少含两个三维点，相邻点不能重合。不同路径之间不会自动补线。提供坐标时请核对其原点、朝向和单位，程序不会验证手工路径是否完整覆盖所有分支或全程位于管腔内。

## 尺寸如何作用于三角面

1. 将壁面顶点和待检查边的中点投影到最近的有限线段。`radius` 是默认模式，它按投影位置线性插值两端半径，手工路径须为每个点提供正半径。等距时取较小的半径。`distance` 直接采用壁面点到投影点的距离，此时可省略 `radii`。
2. 设上一步所得值为 r，目标边长为 `2r / samples_per_diameter`，再限制到 `[min_size, max_size]`。每个直径的采样数至少为 1。壁面按曲率和局部管径给出的较小值加密。启用中心线时，端口环沿用壁面尺寸，端盖与壁面的夹角不计入壁面曲率。端盖内部不直接采样中心线距离。
3. 按网格边限制尺寸变化，使相邻顶点目标值之差不超过 `gradation × 边长`。超过目标边长的边会同时在两侧三角形上二分，并保留各自标签。每轮重新检查新顶点的尺寸渐变。若超出 `max_faces` 预算则报错。

这一步只细分已有三角面，保留原始顶点及分片平面。过密区域不会被粗化。目标边长用于控制表面分辨率，实际体网格还受剖分器、体积上限和分层设置影响。详见 [VMTK 对照说明](vmtk-meshing.md) 和 [回归测试](../tests/test_vmtk_sizing.py)。
