# 分叉处的棱柱边界层局部修复

在表面配方的 `geometry.boundary_layer` 中加入 `"branch_repair": {}` 即可启用。未配置时保留原有行为。可以在 `examples/branch-fsi.json` 的 `geometry` 下增加以下字段，文件保留在原目录以便读取 `branch.obj`。

```json
{
  "boundary_layer": {
    "thickness": 0.5,
    "layers": 2,
    "max_neighbor_ratio": 1.5,
    "branch_repair": {
      "min_cosine": 0.02,
      "shrink_factor": 0.7,
      "min_fraction": 0.25,
      "max_retries": 8
    }
  }
}
```

这里的 0.5 mm 是整个流体边界层的目标总厚度。固体壁厚仍由 `geometry.wall` 独立控制。这个偏厚的示例用于触发局部折叠，实际计算应按近壁分辨率要求设置厚度和增长率。

## 处理步骤

1. 对壁面三角形法向按顶角加权，可用 `smoothing_iterations` 在壁面邻接图上平滑。逐点约束方向与每个入射面的夹角余弦，保持端口边缘位移位于原平面内。端口内部节点通过调和插值随边缘移动，原始外壁和端口轮廓保持不变。
2. 可叠加 `clearance_guard`，先根据朝内射线的对壁距离限制厚度。若它和局部修复都指定最小保留比例，取二者中较大值。`branch_repair` 与原有的 `feedback_guard` 互斥。
3. 体网格填充前，检查内表面朝向、每层 Wedge6 在整个参考单元上的最小雅可比和所有可能的三四面体剖分顺序。即使填充器重排节点，也能提前发现中间四面体翻转。再用 CGAL 联合检查各层三角面、端口中心面和端口周围各层环带的接触。
4. 同一轮内一并处理折叠单元，或处理一对实际碰撞的三角面。受影响的列按 `shrink_factor` 回退，在壁面图上传播必要的厚度上限，满足相邻厚度比后重新检查。达到保留比例下限后仍失败、超出重试次数或无法满足方向约束时停止，保留错误原因。原始表面自身的交叉不会被自动修补。
5. 填充后再次检查实际 Wedge6、对应 Tet4 连接、逐列层厚、每层壳面接触、流体体积和各标记边界的面积与形心。离散壳面检查不涵盖任意连续扫掠体积之间的所有相交情形。

## 参数及验收

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `branch_repair.min_cosine` | 0.02 | 与相邻面法向的余弦下限，取值大于 0、小于 1。过大会使尖角处无可行方向。 |
| `branch_repair.shrink_factor` | 0.7 | 每轮局部缩减系数，取值大于 0、小于 1。 |
| `branch_repair.min_fraction` | 0.25 | 每个节点相对其原始目标厚度的保留比例下限，取值大于 0、不超过 1。 |
| `branch_repair.max_retries` | 8 | 最多回退次数，整数 0 至 20。设为 0 只检查初始候选。 |
| `max_neighbor_ratio` | 1.5 | 相邻节点的最大厚度比，取值 1 至 10。设为 1 会将缩减传播至整个连通壁面。 |

`prisms.json` 中的 `prescribed_layer_thickness.branch_repair` 记录方向纠正数、失败原因、每次减薄节点数、最终保留比例和相邻厚度比。读取 `fluid_prisms.npz` 中的源表面和修复记录后，可离线重算折叠情况、验证碰撞三角面对、检查最终实物网格，无需重新调用体网格生成器。若发生减薄，验收时还应核对 `automatic_thickness_reduction` 和逐列厚度，确认近壁分辨率仍满足计算要求。

在上述分叉样例上，初始 736 个 Wedge6 中有 8 个雅可比不合格。两轮回退合计减薄 203 个节点中的 36 个，最终总厚度范围为 0.245 至 0.5 mm。可运行 `python -m unittest discover -s tests -p test_branch_repair.py` 复查分叉、狭窄段对壁碰撞、端口细化和记录篡改场景。
