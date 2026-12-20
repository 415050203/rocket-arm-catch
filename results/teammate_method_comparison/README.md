# 队友单梁建模方法对比精选成果（只读归档）

> **来源仓库**：[`zzhe80647-web/Rocket-Capture-Dynamics`](https://github.com/zzhe80647-web/Rocket-Capture-Dynamics)  
> **来源分支**：`research/model-method-comparison`（commit `993306540a022a0d6de3d544c2ac20d39571f25d`）  
> **导入原则**：严格只读复制原始汇总报告、误差总表、对比图与旋转动画（未改动任何原始数值），未搬运体积庞大的 Abaqus `.odb` 及历史 `.zip` 备份包。

## 目录内容

### 1. `zero_speed/` — 零转速三种建模方法对比（eFSM vs QEM vs Abaqus B31 FEM96）
- `结论与选型.md`：零转速静力、模态、6 秒卸载时程与累计相位对比报告及方法选型结论
- `三种方法误差汇总.xlsx` / `比较指标数据.json` / `各方法频率与振型误差.csv` / `统一钢梁与阻尼参数.json`
- 核心报告图：`精度与相位对比.png`、`前三阶振型对比.png`、`各精度卸载曲线对比.png`

### 2. `rotating_12rpm/` — 12 rpm 匀速旋转刚化与陀螺动力学对比（FSM24 vs QEM11 vs FEM96）
- 阶段报告：`README.md`、`静力模态_详细计算与对比报告.md`、`旋转卸载_详细计算与对比报告.md`、`刚化对比_详细计算与对比报告.md`
- 核心数据总表：`旋转刚化_核心并排总表.csv`、`QEM11_固定零速振型_刚度项分解.csv`、`旋转卸载_三种方法_旋转卸载误差总表.csv`、`旋转卸载_旋转与零转速_卸载差异.csv`、`旋转卸载_能量与耗散汇总.csv`、`离散差异与转速效应_量级区分.csv`
- 核心报告图与动画：`旋转刚化_三方法核心影响.png`、`QEM11_刚化与旋转软化的抵消.png`、`三方法逐一_转与不转_卸载末段并排.png`、`旋转卸载_三种方法_完整时程与末段放大.png`、`旋转卸载_能量与耗散核查.png`、`根部匀速转动_实际卸载_变形放大1000倍.gif`

## 与本仓库代码的对应验证
本仓库 [benchmarks/steel_beam_align.py](../../benchmarks/steel_beam_align.py) 已基于 `rocket_catch` 独立复现上述 S355 钢梁（`STEEL_BEAM_S355`）的 QEM11 与 eFSM6/12/24 静力与前三阶模态，与 `zero_speed/比较指标数据.json` 中的 Abaqus FEM96 误差表精确吻合至小数点后 4 位（结果见 `results/alignment/`）。
