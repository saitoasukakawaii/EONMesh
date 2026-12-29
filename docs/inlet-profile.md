# 平面入口速度表与逐腔流量复查

多边形入口的角点可能都在同一圆上，但新插入的边中点在圆内。将圆形抛物线剖面直接代入这些点会给出非零速度，与固定流固交线的约束冲突。`poisson` 是 EONMesh 的显式选项，适用于有内点的平面入口，已有圆形和矩形配置保持各自的剖面。

## 从已核验的 Tet4 网格生成

```sh
python -m pip install ".[surface,dissection]"
python -m eonmesh build examples/regrid-tube.json -o out/tube
python -m eonmesh inlet-profile out/tube examples/inlet-poisson.json -o out/inlet
python -m eonmesh inlet-profile-check out/tube out/inlet
```

输入周期单位为秒，时间从零开始严格递增。单腔每行为时间和流量，双腔为时间、第一腔流量和第二腔流量。流量单位 m³/s，向内为正，允许回流。至少包含两个不同相位。省略周期终点时自动补上首相位的流量，显式终点的每一个分量都必须闭合。

双腔使用与[流道拓扑检查](dual-lumen.md)相同的参考入口顺序。按面积重心的 X、Y、Z 坐标排序，重心相同时按面积排序。检查 `profile.json` 内各腔重心和法向是否对应预期。几何排序不代表真实的解剖名称。

```sh
python -m eonmesh inlet-profile out/dual/mesh examples/inlet-dual.json -o out/dual-inlet
python -m eonmesh inlet-profile-check out/dual/mesh out/dual-inlet
```

每腔的标签 1 须构成有内点、边连通、朝向一致的平面三角形集。程序核对轮廓和壁面节点，检查自交，再使用线性三角形求解

$$
-\Delta_\Gamma w = 1,\qquad w|_{\partial\Gamma}=0.
$$

用单元梯度重算内点弱残差。拒绝负的离散剖面、无内点、非平面、方向错误或不匹配的轮廓。设 $n$ 为外法向，按给定向内流量 $Q(t)$ 将 $-nw$ 缩放到离散面通量 $-Q(t)$。直接对每个三角形的有向面积向量和三个节点的平均速度做内积，逐腔逐相位复核。相邻相位线性插值，因此离散通量在整个区间内保持同一线性波形。这个可分离的速度模型没有模拟入口发展段、旋流或脉动流的径向相位差。

## 接入 EONSim

- `inlet.dat` 使用 `EON_NODAL_INLET_V1 SI LPS`，沿用网格的坐标基，不做影像坐标变换。表中记录不重复的相位、面积和有符号外流体积。节点坐标后依次存储每个相位的三个速度分量，最后是从零开始的朝外三角形。
- `inlet.json` 中的对象可作为求解配置的 `fsi.inlet`，与 `inlet.dat` 放在同一配置目录。求解器独立核验总流量时间序列，EONMesh 同时核验各腔。固定共形弹性 FSI 节点入口不叠加启动斜坡，若需平滑起始，应在流量表中明确给出。
- `profile.vtu` 包含轮廓、流道号、单位流量速度和首相位速度。`profile.json` 记录求解包摘要、波形、面积、各腔体积和误差。每次网格改变后都要重新生成节点表。

用 `--results` 可以从已有流体输出复查全部端点。两个命令须指向同一组输出。

```sh
python -m eonmesh inlet-profile out/dual/mesh examples/inlet-dual.json --results out/solved -o out/checked
python -m eonmesh inlet-profile-check out/dual/mesh --results out/solved out/checked
```

目录中应有 `result.csv` 和每个时间步的 `result_stepK.vtu` 或 `result_stepK.pvtu`。并行模式检查各分区的拥有者、坐标、场和连接，复核时间索引与引用文件，绑定文件摘要，再重建逐点参考坐标。复查对象是入口端点速度与流量，无法据此断言求解器内部的所有阶段均守恒。

## 同条件的多级网格实算

```sh
python -m eonmesh mesh-study-run examples/fsi-study-poisson.json --solver ../build/sim/eonsim -o out/study
python -m eonmesh mesh-study-check out/study
python -m eonmesh mesh-study-wall out/study -o out/study-wall
python -m eonmesh mesh-study-wall-check out/study out/study-wall
```

研究为每个网格生成独立入口表，原始流量列与物理设置保持一致。复查模式从每一级网格重建表并复核末周期输出的每个采样时刻，包括入口网格位移和各节点速度。表文件和实测流量均纳入续算核对。

在仓库八边形示例中，目标表面尺寸从 1.8 mm 减小至 1.3 mm，入口边缘节点从 8 个增至 16 个，新增边中点离圆心约 1.848 mm。五个网格的末周期共 45 个采样点，最大入口流量偏差为 $1.59\times10^{-22}$ m³/s。法向组通过示例阈值，切向组的压降、TAWSS 和 OSI 仍超差。

双腔示例在 0.02 秒的指定流量为 $+3\times10^{-8}$ 和 $-3\times10^{-8}$ m³/s。单进程及双进程 MPI 各运行 16 步，两腔共 32 个实测入口流量逐项一致。以上是合成几何的数值回归，仅说明这些输入的入口约束及复查结果。
