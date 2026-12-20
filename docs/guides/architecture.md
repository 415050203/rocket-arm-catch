# 系统架构与跨分支对齐说明

![系统整体架构图](../images/system_architecture.png)

![仓库工程文件架构图](../images/repo_file_architecture.png)

## 1. 模块化工程分层

`rocket_catch` 将物理参数、模型资产、参考轨迹、三级控制器、仿真推进器、强化学习训练与验证基准解耦为职责单一的独立子模块：

| 层级 | 核心模块 | 职责说明 |
| :--- | :--- | :--- |
| 参数层 | `rocket_catch/dynamics/params.py` | `SystemParams` 统一参数真源，区分 `TrussCatch3DParams` 与 `SolidSteelBeamParams` |
| 物理层 | `rocket_catch/dynamics/{qem,fsm,contact,thrust}.py` | QEM 求解器、双轴梯形 FSM / 扩展 eFSM 刚度与模态阻尼、Hunt-Crossley 接触与悬停推力关机 |
| 资产层 | `rocket_catch/assets/{_types,_registry,mjcf_builder}.py` | `CatchSystemAssets` 协议与 `get_system(name)` 注册表（`TRUSS_3D`、`TRUSS_3D_RIGID`、`STEEL_BEAM_S355`） |
| 轨迹层 | `rocket_catch/trajectories/{base,arm_close}.py` | `BaseTrajectory.sample(t) -> CatchTarget`（五次多项式平滑合拢与走廊保持） |
| 控制层 | `rocket_catch/controllers/{base,pd,impedance,rl_vic,run,utils}.py` | 统一 `ControllerBase` 接口、PD / 导纳阻抗 / PPO 变阻抗三级控制器、`Logger` 与 CLI 入口 |
| 仿真层 | `rocket_catch/runner/mujoco_sim.py` | 全三维 6-DOF MuJoCo 仿真推进器与多视角 3D GIF 渲染 |
| 强化学习层 | `rocket_catch/tasks/mujoco_rl/{catch_vic,ppo}/` | 27 维观测 / 6 维变阻抗动作 `CatchVICEnv`、并行 `SubprocVecEnv` 与自包含 PyTorch PPO 训练器 |
| 基准测试层 | `benchmarks/` | `python -m benchmarks --suite qem\|fsm\|steel_align\|contact\|rigid_vs_flex\|impedance\|eval_ctrl\|sweep\|monte_carlo` |

## 2. 与 Abaqus FEM96 建模对标说明

团队协作基准仓库 [`zzhe80647-web/Rocket-Capture-Dynamics`](https://github.com/zzhe80647-web/Rocket-Capture-Dynamics)（`research/model-method-comparison` 分支）在 S355 实心矩形钢梁（$12\times 0.6\times 1.5\text{ m}$，$E=210\text{ GPa}$，$\nu=0.30$，$\rho=7850\text{ kg/m}^3$，$\kappa=5/6$，$\zeta=0.0005$）上完成了 **QEM / 扩展 FSM（eFSM）/ Abaqus B31 FEM96** 对比；本仓库在此基础上扩展至**双轴柔性变截面钢桁架抱臂、带顶部承重挂耳的 6-DOF 箭体、三维接触摩擦与三级柔顺控制**。

两套参数与两套有限段离散方案在代码层完全共存且边界清晰：
- `STEEL_BEAM_S355`（`SolidSteelBeamParams` + `build_efsm_beam_mjcf`）：运行 `python -m benchmarks --suite steel_align` 即可复现 Abaqus FEM96 静力与前三阶模态对标。
- `TRUSS_3D`（`TrussCatch3DParams` + `build_capture_3d_mjcf`）：支撑全三维 6-DOF 捕获动力学分析、PPO 变阻抗训练与蒙特卡洛安全包络打靶。
