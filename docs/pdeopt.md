# PDE 网格优化（协议 1，候选实现）

本模块不重复实现 FEM/PETSc。EONSim-new 的独立 eonsim-meshopt 程序
负责数值求解；EONMesh 仅负责参数、边界、执行、独立几何验收和输出。
它是可选后端，原来的网格生成不要求安装 PETSc。

安装 EONSim-new 的 meshopt 目标后，将 eonsim-meshopt 放入 PATH，或在
可信本地环境设 EONSIM_MESHOPT。配方不允许指定可执行文件和任意求解器
命令。协议通过 --version 检查，记录实际二进制 SHA-256。

    eonmesh build examples/pde-fsi.json -o out/pde
    eonmesh check out/pde

可选顶层参数：
    {"meshopt":{"method":"laplace","iterations":20,"min_relative_volume":1e-6}}

方法：laplace、weighted-laplace、metric-graph、linear-elasticity、
hyperelastic、winslow、mmpde、tmop-tet4。目标能量方法尚未完成外部
数值基准验收；tmop-tet4 是仿射 Tet4 目标矩阵模型而非完整高阶 TMOP。
metric-graph、mmpde、tmop-tet4 接受三个正的对角度量；默认均为 1。
对于 hyperelastic 或 tmop-tet4，可选 matrix_free: true。
可设置 weight_power、poisson、timeout。协议 1 支持固定拓扑 Tet4，
锁定全部外边界和流固界面，禁止改变拓扑。暂不接受混合单元或夹层
内部解剖标签的几何更新。单独优化流体与固体后按原始节点 ID 合并。
若同时使用 MMG，先执行 MMG，再执行 PDE 固定拓扑优化。

MPI 工作台候选：在 meshopt 配方中设置 `"ranks": 2`，默认 1，可取 1–64 的整数。
Linux/WSL 本地 MPI 环境中通过受信任的 `EONSIM_MPIEXEC`（默认 PATH 中的
`mpiexec`）启动匹配的 `eonsim-meshopt`。每个域独立使用所请求的进程数，
分区存放在该次调用的临时目录，不改变拓扑；不得超过域单元数。
配方不允许执行任意命令或注入 MPI 参数。每个回执必须报告实际 rank 数，
旧串行回执缺少该字段时只按 1 rank 验证。MPI 超时时终止本地进程组。
本接口不是 Slurm 或跨机器任务调度器。新增并行工作台集成需通过最新固定
EONSim 提交的真实 CI，不能将旧的独立 MPI CLI 测试当作本次验收。

meshopt_before.vtu 存储 PDE 前的完整几何，meshopt.json 保存质量前后、
后端身份、实际配置及两域回执，均纳入 bundle manifest。check 无需
后端即可独立复核节点、连通性、正体积、相对体积、区域质量、接口
一致性及回执数值。quality_stalled 或 all_nodes_fixed 可以返回有效
不变网格，不代表质量改善。已有求解场不随网格转移。

本仓库 mock transport 测试只证明协议和独立验收逻辑；真正的数值
验证必须使用对应 EONSim-new 构建产物和真实 CLI。固定 EONSim-new 候选提交 fe181416c355629cc84ceba968a69c84b4872359 的
真实双仓库 CI 已通过（run 49096828950）。上游 PR #140 的完整核心数值
验收仍未通过；此接口保持实验性、可选，不代表生产资格。

真实双仓库测试入口（需要安装 Python 依赖和实际构建的 EONSim 二进制）：

    EONSIM_MESHOPT=/absolute/path/to/eonsim-meshopt python -m unittest discover -s tests -p test_pdeopt.py -v

同时设置 `EONSIM_MPIEXEC=/absolute/path/to/mpiexec` 以执行真实双 rank 网格包。
未设置环境变量时，真实后端测试明确跳过，不将 mock 通过视为实算通过。
