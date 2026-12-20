# Rocket-Catch 开发与协作规范

## 1. 文档维护约定
1. 开展新阶段工作前先核对 `README.md`、`PROJECT_RECORD.md` 与 `PLAN.md`。
2. `README.md` 与 `docs/` 负责记录工程架构、参数口径、CLI 用法与验证方法；`项目概览.md` 保持简明的阶段总结。
3. 每次完成建模验证、控制器迭代或关键实验后，同步更新 `PROJECT_RECORD.md`。

## 2. 模块化包结构
- 统一可安装 Python 包 `rocket_catch/`（`pip install -e . --no-build-isolation --no-deps`）：
  - `rocket_catch/dynamics/`：参数真源（`SystemParams` 子类 `TrussCatch3DParams` 与 `SolidSteelBeamParams`）、QEM（`qem.py`）、FSM/eFSM（`fsm.py`）、接触力学（`contact.py`）与末段悬停推力（`thrust.py`）。
  - `rocket_catch/assets/`：`CatchSystemAssets` 协议与注册表（`get_system`、`list_systems`），提供 `TRUSS_3D`、`TRUSS_3D_RIGID`、`STEEL_BEAM_S355` 三套资产及参数化 MJCF 生成器。
  - `rocket_catch/trajectories/`：`BaseTrajectory` 接口与抱臂合拢参考轨迹。
  - `rocket_catch/controllers/`：`ControllerBase` 统一接口，包含 Level 1 `RootPDController`、Level 2 `AdmittanceImpedanceController`、Level 3 `RLVariableImpedanceController`、数据记录器 `Logger` 与命令行入口。
  - `rocket_catch/runner/`：全三维 6-DOF MuJoCo 仿真推进器与多视角 3D GIF 渲染器。
  - `rocket_catch/tasks/mujoco_rl/`：变阻抗强化学习环境 `CatchVICEnv`、并行 `SubprocVecEnv` 与自包含 PyTorch PPO 训练器。
- 统一验证与评估测试集位于 `benchmarks/`（`python -m benchmarks --suite <name>`）。

## 3. 物理建模与代码严谨性
- **单一参数真源**：箭体、抱臂与接触物理常数统一定义于 `rocket_catch/dynamics/params.py`，不在下游脚本硬编码。
- **单位制明确**：内部仿真统一使用 `t-m-s / kN / kN·m`，图表和 JSON 字段明确标注单位。
- **物理口径透明**：明确区分不同离散精度（`N=6/12/24`、QEM 节点数）、阻尼形式（Rayleigh vs 完整模态阻尼 `C0`）及多点接触刚度标定系数。
- **跨分支基准对齐**：保持 `STEEL_BEAM_S355` 与 `build_efsm_beam_mjcf` 和 `research/model-method-comparison` 分支（Abaqus B31 FEM96 基准）严格一致。
- **可移植路径**：统一使用基于 `Path(__file__).resolve()` 或仓库根目录的相对路径，不写死本机绝对路径。

## 4. 常用自检命令
- 资产注册检查：`python -c "from rocket_catch.assets import list_systems; print(list_systems())"`
- S355 钢梁 FEM96 对标：`python -m benchmarks --suite steel_align`
- 全三维 6-DOF 刚柔对比：`python -m benchmarks --suite rigid_vs_flex`
- 控制器 CLI 运行：`python -m rocket_catch.controllers --system TRUSS_3D --control pd --mode headless`
