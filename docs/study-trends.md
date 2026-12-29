# 分方向加密、续算与收敛趋势

实算目录还可以生成[逐面差异与加密标记](study-wall.md)。它核对不同级别的壁面重叠区域，显示全壁平均值可能抵消的局部偏差。用[固定网格的周期与时间步对照](study-time.md)分别检查启动影响和时间分辨率。

`mesh-study-trends` 接受已有观测表或一整份 EONSim 求解研究。输入为求解目录时先从每个算例的流场、固体场和时间记录重新计算末周期观测量，再与导出的周期表、壁面 VTU 和研究报告核对。输出 `index.html` 与 `trends.json`。页面在本地浏览器打开，展开各项查看数据点、相邻差值和阶次，不依赖外部脚本。

## 使用给定的观测表

```sh
python -m eonmesh mesh-study-trends examples/directional-study.json -o out/demo-trends
python -m eonmesh mesh-study-trends-check examples/directional-study.json out/demo-trends
```

上述表格是合成输入。直接读取观测表只能检验数据结构、控制变量和数值变化。要复查求解器和原始结果，运行下面的研究。

## 在实算结果上追加更细层级

```sh
python -m eonmesh mesh-study-run examples/fsi-study.json --solver ../build/sim/eonsim -o out/study
python -m eonmesh mesh-study-run examples/fsi-study-extended.json --solver ../build/sim/eonsim --extend-from out/study -o out/extended
python -m eonmesh mesh-study-check out/extended
python -m eonmesh mesh-study-trends out/extended -o out/trends
python -m eonmesh mesh-study-trends-check out/extended out/trends
```

使用实际的 EONSim 可执行文件路径。基础案例的求解前提见[实算流程](cae-workflows.md)。`--extend-from` 只允许向已有方向追加更细层级或增加方向，原有几何、物理条件、求解器文件摘要、时间步、周期及验收阈值保持一致。先完整核验旧研究，再重建旧网格并核对摘要，仅复制可复查的求解文件。保留原求解耗时。新报告中的 `runs.json` 记录复用项，`prior-settings.json` 和 `prior-runs.json` 保留上一份输入与结果清单。新目录可以独立复查，不修改旧研究。

在本地的短管段验证中，原 7 个算例加上新增的 10 个算例，与 17 个全部重算的网格摘要及观测值逐一相同。按示例阈值，核心区末两级通过，切向末两级压降超差，法向末两级压降、TAWSS 和 OSI 超差。这只描述该组网格、时间窗和求解条件。降低单方向间距还可能降低最差单元质量。表格同时列出质量与求解耗时。

## 读图和公式

- 细化方向为切向、近壁法向或核心。管段的切向实验改变轴向间距，固定周向扇区数。图中从左到右由粗至细，横坐标采用间距的对数。参照值为本方向最细一级。允许的绝对偏差为 `absolute + relative × abs(最细值)`。原有观测量与质量验收规则不变。
- 对每个相邻三级窗口，使用各自的间距 $h_0>h_1>h_2$ 和观测量 $q_0,q_1,q_2$ 拟合 $q(h)=Q+C h^p$。一般的非等比例加密不能直接使用固定加密比的阶次公式。取 $a=\ln(h_0/h_1)$、$b=\ln(h_1/h_2)$，通过二分求正根。

$$
\frac{q_0-q_1}{q_1-q_2}=\frac{\exp(pa)-1}{1-\exp(-pb)},\qquad
Q=q_2+\frac{q_2-q_1}{\exp(pb)-1}.
$$

- 三个值相同、相邻变化接近舍入误差、变化反向、间距过近、无正根或阶次不可分辨时，报告保留原因，不输出该窗口的外推值。用于保护数值分辨率的界限包括对数间距小于 1e-7、阶次超过 64 或 $pb$ 小于 1e-7。
- 有连续两个可拟合窗口时，还显示两次拟合阶次之差。阶次波动、外推修正量超出容差或周期质量显著下降时，应检查网格和时间分辨率。拟合结果只用于诊断，不能替代原始观测验收或证明连续解误差。
