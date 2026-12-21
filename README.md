# Rocket-Catch：可重复使用火箭柔性抱臂 3D 捕获仿真与柔顺控制

面向可重复使用火箭塔架“筷子式”抱臂回收场景的全三维 6-DOF 刚柔耦合接触动力学仿真、有限元对标验证与三级柔顺控制（PD / 导纳阻抗 / PPO 变阻抗强化学习）框架。

![全三维 6-DOF 火箭柔性抱臂捕获系统](results/week2_mujoco/fig0_3d_system_configuration.png)

---

## 一、核心内容与进展

| 模块 | 主要工作 | 当前状态 |
| :--- | :--- | :--- |
| **理论基准（QEM）** | 复现肖乃佳 (2011) 平面几何精确梁弱形式求积元求解器，通过悬臂梁纯弯成整圆解析算例（11 节点误差 $7.73\times 10^{-5}$），给出大变形静力与模态参考解 | 已完成并验证 |
| **有限元跨库对标** | 集成 S355 实心矩形钢梁（$12\times 0.6\times 1.5\text{ m}$，$E=210\text{ GPa}$）扩展有限段模型（eFSM），对标协作基准仓库 `Rocket-Capture-Dynamics`（`research/model-method-comparison` 分支）Abaqus B31 FEM96 静力与前三阶模态基准 | 已完成并验证 |
| **全三维 6-DOF 捕获模型** | 建立 26 m / 30 t 箭体（顶部对称圆柱承重挂耳、质心下置 10 m、末段悬停推力与落座关机）+ 双轴柔性 6 段变截面空间钢桁架抱臂 + 3D 重力与库仑摩擦（$\mu=0.30$），完成 Hunt-Crossley 接触标定与刚柔对比 | 已完成并验证 |
| **三级柔顺控制 + PPO** | 实现 Level 1 根部 PD、Level 2 在线可调导纳/阻抗 + 柔性抑振、Level 3 50 Hz PPO 变阻抗 + 500 Hz 导纳内环双层控制器，及多进程并行 `SubprocVecEnv` 与自包含 PyTorch PPO 训练器 | 代码与冒烟验证已完成，待运行正式训练 |
| **误差敏感性与捕获包络** | 实现 5 维单因素 3D 误差扫描（$\Delta y, \Delta x, v_y, v_z, \phi$）与配对并行蒙特卡洛打靶，自动输出对比图与安全捕获包络图 | 代码与冒烟验证已完成，待训后全量出图 |

---

## 二、环境安装

推荐使用 Python 3.10+（已验证 Python 3.12 + **MuJoCo 3.8.1** + PyTorch 2.x；`pyproject.toml` 已锁定 `mujoco==3.8.1` 以确保与标定基线严格一致）：

```powershell
# 1. 可编辑安装核心包 rocket_catch
pip install -e . --no-build-isolation --no-deps

# 2. 若需运行 PPO 强化学习训练，请确保已安装 torch
pip install torch
```

---

## 三、常用运行命令

### 1. 运行单次 3D 捕获仿真与多视角 GIF 渲染

```powershell
# Level 1：根部 PD 控制（无头模式，输出峰值接触力、弯矩、挠度与姿态指标）
python -m rocket_catch.controllers --system TRUSS_3D --control pd --mode headless

# Level 2：固定导纳/阻抗柔顺控制
python -m rocket_catch.controllers --system TRUSS_3D --control impedance --mode headless

# Level 3：PPO 变阻抗控制并渲染 3D 多视角动画
python -m rocket_catch.controllers --system TRUSS_3D --control rl_vic --checkpoint results/week3_rl/best_policy.pt --mode render --out-gif results/demo_rl_vic.gif
```

### 2. 运行建模与动力学验证基准

```powershell
# 一键运行全部基础验证（QEM 理论基准 / FSM 标定 / S355 Abaqus 对标 / 接触验证 / 刚柔对比）
python -m benchmarks --suite all

# 也可以按需单独运行某一项：
python -m benchmarks --suite steel_align     # S355 钢梁 vs Abaqus FEM96 对标
python -m benchmarks --suite rigid_vs_flex   # 3D 6-DOF 刚体臂 vs 柔性臂对比 + 3D 动画
python -m benchmarks --suite impedance       # Level 2 阻抗参数 (K_d, B_d, K_flex) 敏感性扫描
```

### 3. 启动 PPO 变阻抗训练与训后全套评估

```powershell
# 第一步：启动多进程并行 PPO 训练（默认 16 并行环境、150 updates / 360,000 步，自动保存 best_policy.pt 与训练曲线）
python -m rocket_catch.tasks.mujoco_rl.ppo --num-envs 16 --total-steps 360000 --save-dir results/week3_rl
# （也支持使用已注册命令：rocket-catch-train --num-envs 16 --total-steps 360000）

# 第二步：训练完成后，一键生成三级控制对比图、3D 并排对比动图、单因素扫描图与 500 次蒙特卡洛包络图
# （内部已自动设置单线程数学库与每进程模型/权重缓存，默认 --workers 8 稳定无崩溃）
python -m benchmarks --suite all_post_train --checkpoint results/week3_rl/best_policy.pt --n-trials 500 --workers 8
```

---

## 四、仓库结构

```text
.
├── pyproject.toml                       # 包配置、依赖与 CLI 入口（rocket-catch / rocket-catch-train）
├── rocket_catch/                        # 核心 Python 包
│   ├── dynamics/                        # 物理参数真源、QEM 求解器、FSM/eFSM、Hunt-Crossley 接触、悬停推力
│   ├── assets/                          # 系统资产注册表（TRUSS_3D / TRUSS_3D_RIGID / STEEL_BEAM_S355）与 MJCF 生成器
│   ├── trajectories/                    # 抱臂五次多项式合拢与走廊保持参考轨迹
│   ├── controllers/                     # Level 1 PD / Level 2 导纳阻抗 / Level 3 PPO 变阻抗 / Logger / CLI
│   ├── runner/                          # 3D 6-DOF MuJoCo 仿真推进器与多视角 GIF 渲染
│   └── tasks/mujoco_rl/                 # CatchVICEnv（27 维观测、6 维动作）、并行 SubprocVecEnv 与 PyTorch PPO
├── benchmarks/                          # 统一验证与评估脚本（python -m benchmarks --suite <name>）
├── docs/                                # 系统架构图与建模说明（docs/guides/architecture.md）
├── results/                             # 分阶段验证图表、标定 JSON、3D 动画与方法对比归档
├── 项目概览.md                           # 阶段进展与核心结论摘要
├── PROJECT_RECORD.md                    # 里程碑变更记录
└── PLAN.md                              # 四周研究与实现计划
```

---

## 五、已注册系统与物理单位制

所有 MuJoCo 仿真内部统一使用 **`t - m - s`（吨-米-秒）** 单位制，对应力单位为 **`kN`**、力矩为 **`kN·m`**、刚度为 **`kN/m`**，与国际单位制严格等价且数值条件数更佳。

| 系统注册名 | 参数类 | 物理构型与用途 |
| :--- | :--- | :--- |
| `TRUSS_3D` | `TrussCatch3DParams` | 26 m / 30 t 6-DOF 箭体（顶部对称圆柱挂耳 + 质心下置 10 m）+ 双轴柔性 6 段变截面钢桁架抱臂 + 3D 重力与摩擦 |
| `TRUSS_3D_RIGID` | `TrussCatch3DParams` | 同质量、惯量与接触几何的纯刚体抱臂对照组 |
| `STEEL_BEAM_S355` | `SolidSteelBeamParams` | 与协作基准仓库 `Rocket-Capture-Dynamics` 严格一致的 S355 实心矩形钢梁（$12\times 0.6\times 1.5\text{ m}$，$E=210\text{ GPa}$，$\rho=7850\text{ kg/m}^3$，eFSM） |

更多细节可查看 [架构与建模说明](docs/guides/architecture.md)、[阶段记录](PROJECT_RECORD.md) 与 [项目概览](项目概览.md)。
