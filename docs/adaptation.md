# 中心线、尺寸场与 MMG3D 重网格

## 快速运行

```bash
python -m pip install ".[centerline,mmg]"
eonmesh build examples/adaptive.json -o out/neck
eonmesh check out/neck
eonmesh build examples/mmg-fsi.json -o out/paired
```

[狭窄管示例](../examples/adaptive.json)将以下两个选项放在配方的顶层，与 `geometry` 并列。删除 `adapt` 后只计算中心线和尺寸场。单独使用 `uniform` 或 `optimize` 时可省略 `centerline`。

```json
{
  "centerline": {
    "spacing": 0.2, "samples_per_diameter": 7,
    "min_size": 0.3, "max_size": 1.1
  },
  "adapt": {
    "mode": "centerline", "preserve_surface": false,
    "hausdorff": 0.04, "max_volume_change": 0.01
  }
}
```

## MESH-01 计算路径和尺寸

1. 以流体域的闭合外表面建立 VTK 体素掩膜。入口标签为 1，按出口标签分别寻找从入口至各出口的路径。每个标签应对应一个平面端口。端口种子位于面积加权中心附近的内腔体素。
2. 用 SciPy 欧氏距离变换估计离散净空，沿六邻接网格以净空平方的倒数作为通行代价，使用 scikit-image 的 MCP_Geometric 累积最小代价。六邻接减少对角穿壁，斜向血管中的路径会有阶梯，路径长度可能高估。各分支会重复存储公共主干。
3. 用 VTK 空间索引计算路径采样点到壁面三角形的最短距离 $r$。半径估计排除进出口端面。把 $2r / n$ 截断在 `min_size` 和 `max_size` 之间，$n$ 为 `samples_per_diameter`。网格节点取最近路径样点的目标尺寸。
4. 打开 `centerline.vtu` 按 `OutletID` 区分分支，按 `Radius_m` 和 `TargetSize_m` 查看半径及目标尺寸。体网格的点数据也含 `TargetSize_m`。路径由重网格**前**的流体几何计算。

`spacing` 与输入几何同单位，建议先取最窄直径的 1/10 左右，再根据开口与路径位置检查分辨率。过粗时窄分支可能断开或跨越窄间隙。体素上限为 800 万。该估计用于网格加密，不能把体素路径长度视为高精度血管测量。双腔或近距离平行分支可能相互影响，须检查路径和尺寸场。

## MESH-04 选择适配方式

| mode | 输入 | 处理 |
| --- | --- | --- |
| centerline | 上述中心线配置 | 把各节点的目标尺寸作为 Medit 标量度量传给 MMG3D |
| uniform | 正数 `size` | 所有节点采用相同目标尺寸 |
| optimize | 不提供 `size` | 调用 MMG3D 的 `-optim` 进行质量优化 |

在分域导出之前，对同一个共形 Tet4 网格执行 MMG3D。保留体和面的物理编号。流固界面只提交一份三角面。每次调用使用独立临时目录，返回失败、丢失标签、三角面自交、出现翻转或分域体积变化超限时终止。默认 `gradation` 为 1.3，必须大于 1。原始几何的长度单位用于传入 MMG 的尺寸、`hausdorff` 和重网格坐标。

- `preserve_surface` 默认为 true，运行 `-nosurf` 并回查所有边界和界面的坐标、连接关系及标签。适用于已经核准分界面的双域模型。锁定面限制了近壁尺寸调整。
- 允许移动表面时须显式给出正的 `hausdorff`。它是传入 MMG 的几何逼近参数，程序另行核验各区域体积。默认相对变化上限 `max_volume_change` 为 0.01。体积相近不能证明局部几何完全一致。
- `quality.min_mean_ratio` 作为重网格后的逐单元质量门槛。适配可能提高平均质量并降低局部最低值。请检查 `adaptation.json` 中的 `before`、`after`、`relative_volume_change`。重网格会改变单元和节点编号，程序没有转移已有求解场。
- 当前不对混合单元和细分解剖标签进行 MMG3D 适配。混合网格使用独立的径向层参数。夹层经重网格后需要额外的解剖标签传递验证。

## Netgen 表面后端

```bash
python -m pip install ".[netgen]"
eonmesh build examples/netgen-fsi.json -o out/netgen
```

`geometry.backend` 取 `netgen` 时用长度 `size` 控制边界长边的共享中点细分及 Netgen 的 `maxh`。不要同时指定 TetGen 专用的 `max_volume` 或 `min_ratio`。边界三角形通过独立的 FaceDescriptor 保留原有标记，导出的 Tet4 统一转换参考方向。两个后端都核对各分区面积和内腔体积。外壁由离散法向生成，不同三角剖分下外壁体积可能略有不同。
