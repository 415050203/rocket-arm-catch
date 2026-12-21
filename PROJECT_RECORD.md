# 项目总记录（PROJECT_RECORD）

| 日期 | 阶段 / 变更内容 | 核心状态与验证结果 |
| :--- | :--- | :--- |
| Week 1 | 复现肖乃佳 (2011) 平面几何精确梁 QEM 求解器并计算抱臂静力基准 | 已完成；整圆算例 11 节点误差 $7.73\times 10^{-5} < 10^{-4}$，产出 `results/week1_qem/` |
| Week 2 (v1.0) | 搭建平面 6 段复合梯形 FSM 抱臂 + 解析 Hunt-Crossley 接触标定 | 已完成；静挠度误差 `< 0.4%`，FFT 一阶频率误差 `1.15%`，Hunt-Crossley 跨速度峰值误差 `0.06% ~ 0.42%` |
| Week 2 (v2.0) | 升级为全三维 6-DOF 箭体（顶部对称圆柱挂耳 + 质心下置 10 m + 主发落座关机）+ 双轴柔性变截面钢桁架抱臂 | 已完成；双轴 QEM/频率误差 `< 3%`；修正 3D 多点接触刚度倍增；零误差对称性、手算挠度（`5.57` vs `5.58 cm`）与 4 倍加密步长收敛（`< 0.6%`）全部通过 |
| 2026-12-19 | 对齐队友仓库 `zzhe80647-web/Rocket-Capture-Dynamics` 并完成模块化重构与仓库清理 | 已清理旧目录 `01_qem_benchmark / 02_mujoco_model / configs` 及过期二维产物，统一迁入 `rocket_catch/` + `benchmarks/`；S355 钢梁静力与模态精确对齐队友 Abaqus FEM96 基准；已只读并入队友零转速+12 rpm 旋转刚化精选报告、总表与图表至 `results/teammate_method_comparison/`；全套 5 项基准回归通过 |
| 2026-12-19 | 补齐 Week 3 全部控制与 PPO 变阻抗 RL 代码 + Week 4 单因素扫描与蒙特卡洛打靶基准 | 已完成全部代码编写与端到端冒烟验证；Level 2 固定阻抗 20 组网格 + 柔振阻尼消融已跑完（9 工况安全率较 PD 从 `66.7%` 提升至 `77.8%`）；PPO 多进程 `SubprocVecEnv`、9 工况验证、`RLVariableImpedanceController`、图 4 / 图 5 / 图 6 / 图 7 生成链路全部零报错通过 |
| 2026-12-21 | 基于 PR #1 默认 320k 训练诊断，完成 PPO 稳定化升级与工程防崩修复 | 锁定 `mujoco==3.8.1`；评估进程池改为单线程 BLAS + 每进程缓存模型/权重（默认 `--workers 8`，修复 Windows `0xc0000409`）；PPO 升级为共模走廊平移 `q_shift` + 差模夹口 `q_gap` 解耦动作基、动作一阶低通、`TanhNormal` 精确对数概率、回报归一化 `ReturnScaler`、独立 Actor/Critic 优化器与 KL 早停，并加入接触前走廊对齐与双挂耳均载引导；60-update 实测 `vf_loss` 由 `141~888` 降至 `0.02~0.09`，9 工况均值峰值力首次突破至 `540.2 kN`（优于调参固定阻抗 `550.3 kN`），征服原超限硬工况 `fast_vy_neg` 与 `steep_vz` |

## 边界说明（明确已做 / 未做）
- **已完成（代码与验证）**：
  - Week 1–2：QEM 静力与零速模态、3D 双轴柔性抱臂与队友 S355 eFSM 对标、Hunt-Crossley 接触标定、刚柔对照与 3D 渲染；
  - Week 3 代码：Level 1 PD、Level 2 在线可调导纳/阻抗（含实测 20 组敏感性扫描 `results/week3_ctrl/impedance_sensitivity.json`）、Level 3 `RLVariableImpedanceController`、27 维观测 / 6 维变阻抗动作 MDP、Windows `spawn` 安全并行 `SubprocVecEnv`、自包含 PyTorch `PPOTrainer`；
  - Week 4 代码：5 维单因素扫描（`single_factor_sweep.py` -> 图 5）、配对并行蒙特卡洛打靶（`monte_carlo_envelope.py` -> 图 6）、三级控制器对比与 3D 并排对比动图（`eval_controllers.py` -> 图 4 & 图 7），全链路已通过端到端冒烟验证。
- **待执行（训练与最终出图）**：
  1. 启动正式 PPO 训练：`python -m rocket_catch.tasks.mujoco_rl.ppo --num-envs 16 --total-steps 320000 --save-dir results/week3_rl`；
  2. 训后一键跑完 Week 3 & Week 4 全部正式图表与 500～1000 次蒙特卡洛打靶：`python -m benchmarks --suite all_post_train --checkpoint results/week3_rl/best_policy.pt --n-trials 500 --workers 16`。
