"""Week 5 Benchmark: Dual-Window Coupled Rocket (TVC/RCS) + Flexible Catch-Arm Evaluation.

Compares 5 progressive control architectures across BOTH windows:
    * Window 1 (``terminal_1p2m``): Standard 1.2 m terminal catch error envelope (same as main)
    * Window 2 (``approach_8m``): High-altitude 6~10 m large-dispersion approach window

Outputs:
    * ``fig8_coupled_approach_showcase.png`` — 6-panel 8 m approach coupled trajectory, TVC,
      attitude convergence, contact loads, and online variable impedance modulation
    * ``fig9_dual_window_monte_carlo.png`` — Paired dual-window Monte Carlo safe-catch & P95 force comparison
    * ``anim_coupled_approach_catch.gif`` — 3D MuJoCo rendered coupled approach-to-catch animation
    * ``coupled_benchmark_summary.json``
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest, wilcoxon

from benchmarks.eval_controllers import load_tuned_impedance_kwargs
from rocket_catch.assets import get_system
from rocket_catch.controllers.coupled import CoupledCatchController
from rocket_catch.controllers.impedance import AdmittanceImpedanceController
from rocket_catch.controllers.pd import RootPDController
from rocket_catch.controllers.rl_vic import RLVariableImpedanceController
from rocket_catch.runner.mujoco_sim import CatchInitialCondition, run_catch_episode
from rocket_catch.tasks.mujoco_rl.catch_vic.env import sample_random_ic
from rocket_catch.tasks.mujoco_rl.coupled_catch.env import sample_approach_ic
from rocket_catch.trajectories.arm_close import QuinticCloseTrajectory

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

_WORKER: dict[str, Any] = {}


def _build_all_five_controllers(
    params: Any,
    imp_kw: dict[str, float],
    arm_ppo_ckpt: str | None,
    joint_ppo_ckpt: str | None,
) -> dict[str, Any]:
    arm_p = Path(arm_ppo_ckpt) if arm_ppo_ckpt else None
    joint_p = Path(joint_ppo_ckpt) if joint_ppo_ckpt else None
    has_arm = arm_p is not None and arm_p.exists()
    has_joint = joint_p is not None and joint_p.exists()

    ctrls: dict[str, Any] = {
        "arm_pd": RootPDController(params),
        "arm_ppo": RLVariableImpedanceController(params, checkpoint_path=arm_p if has_arm else None, device="cpu"),
        "coupled_imp": CoupledCatchController(
            params=params,
            arm_controller=AdmittanceImpedanceController(params, **imp_kw),
            coupled_corridor=True,
        ),
        "coupled_arm_ppo": CoupledCatchController(
            params=params,
            arm_controller=RLVariableImpedanceController(params, checkpoint_path=arm_p if has_arm else None, device="cpu"),
            coupled_corridor=True,
        ),
    }
    if has_joint:
        ctrls["coupled_joint_ppo"] = CoupledCatchController(
            params=params,
            joint_checkpoint_path=joint_p,
            coupled_corridor=True,
            device="cpu",
        )
    return ctrls


def _init_coupled_worker(imp_kw: dict[str, float], arm_ckpt: str | None, joint_ckpt: str | None) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    assets = get_system("TRUSS_3D")
    params = assets.params
    model = assets.load_model()
    traj = QuinticCloseTrajectory.from_degrees(
        open_angle_deg=14.0,
        nominal_close_angle_rad=params.arm.nominal_close_angle_rad,
        corridor_clearance_deg=0.80,
        duration_s=1.10,
    )
    ctrls = _build_all_five_controllers(params, imp_kw, arm_ckpt, joint_ckpt)
    _WORKER.clear()
    _WORKER.update({"assets": assets, "params": params, "model": model, "traj": traj, "ctrls": ctrls})


def _eval_coupled_trial(args: tuple[str, int, float, CatchInitialCondition, str]) -> dict[str, Any]:
    window_name, trial_id, dur_s, ic, ctrl_name = args
    assets = _WORKER["assets"]
    params = _WORKER["params"]
    model = _WORKER["model"]
    traj = _WORKER["traj"]
    ctrl = _WORKER["ctrls"][ctrl_name]

    res = run_catch_episode(assets, ctrl, traj, ic=ic, duration_s=dur_s, model=model)
    m = res["metrics"]
    pf = max(float(m["peak_pin_fn_kN"]), float(m["peak_hull_fn_kN"]))
    pm = float(m["max_combined_moment_kNm"])
    caught = bool(m["catch_success"])
    safe = caught and pf <= params.contact.allowable_contact_force and pm <= params.contact.yield_root_moment
    return {
        "window": window_name,
        "trial_id": trial_id,
        "controller": ctrl_name,
        "peak_force_kN": pf,
        "max_moment_kNm": pm,
        "final_tilt_deg": float(m["final_tilt_deg"]),
        "caught": caught,
        "safe": safe,
    }


def _paired_significance(
    rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]
) -> dict[str, float | int]:
    """Compute exact paired McNemar (safe rate) and Wilcoxon (peak force/moment) tests."""
    by_id_a = {int(r["trial_id"]): r for r in rows_a}
    by_id_b = {int(r["trial_id"]): r for r in rows_b}
    common = sorted(set(by_id_a) & set(by_id_b))
    if not common:
        return {}

    sa = np.array([bool(by_id_a[i]["safe"]) for i in common], dtype=bool)
    sb = np.array([bool(by_id_b[i]["safe"]) for i in common], dtype=bool)
    n_a_only = int(np.sum(sa & (~sb)))
    n_b_only = int(np.sum((~sa) & sb))
    n_disc = n_a_only + n_b_only
    p_mcnemar = float(binomtest(n_a_only, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0

    fa = np.array([float(by_id_a[i]["peak_force_kN"]) for i in common], dtype=float)
    fb = np.array([float(by_id_b[i]["peak_force_kN"]) for i in common], dtype=float)
    ma = np.array([float(by_id_a[i]["max_moment_kNm"]) for i in common], dtype=float)
    mb = np.array([float(by_id_b[i]["max_moment_kNm"]) for i in common], dtype=float)

    df = fa - fb
    dm = ma - mb
    p_force = float(wilcoxon(df, zero_method="wilcox").pvalue) if np.any(np.abs(df) > 1e-9) else 1.0
    p_moment = float(wilcoxon(dm, zero_method="wilcox").pvalue) if np.any(np.abs(dm) > 1e-9) else 1.0

    return {
        "n_paired": len(common),
        "safe_rate_diff_pct": float((np.mean(sa) - np.mean(sb)) * 100.0),
        "mcnemar_a_only": n_a_only,
        "mcnemar_b_only": n_b_only,
        "mcnemar_p_value": p_mcnemar,
        "mean_force_diff_kN": float(np.mean(df)),
        "wilcoxon_force_p_value": p_force,
        "mean_moment_diff_kNm": float(np.mean(dm)),
        "wilcoxon_moment_p_value": p_moment,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = max(len(rows), 1)
    pf = np.asarray([r["peak_force_kN"] for r in rows], dtype=float)
    pm = np.asarray([r["max_moment_kNm"] for r in rows], dtype=float)
    return {
        "n_trials": int(len(rows)),
        "catch_rate": float(sum(1 for r in rows if r["caught"]) / n),
        "safe_rate": float(sum(1 for r in rows if r["safe"]) / n),
        "mean_peak_force_kN": float(np.mean(pf)),
        "p95_peak_force_kN": float(np.percentile(pf, 95)),
        "p95_moment_kNm": float(np.percentile(pm, 95)),
    }


def _plot_fig8_approach_showcase(
    res_arm_only: dict[str, Any],
    res_coupled: dict[str, Any],
    coupled_label: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), dpi=155)
    fig.suptitle(
        f"图 8：高空大偏差进近窗口（8 m / Δy=+1.6 m / vy=+1.2 m/s / 6° 倾角）箭–塔耦合捕获过程",
        fontsize=13.5,
        fontweight="bold",
    )

    t_c = res_coupled["t"]
    t_a = res_arm_only["t"]

    # (a) Pin lateral-altitude trajectory (Y vs Z)
    ax = axes[0, 0]
    ax.plot(res_arm_only["pin_xyz"][:, 1], res_arm_only["pin_xyz"][:, 2], "--", color="#dc2626", lw=1.9, label="仅抱臂控制 (火箭无控)")
    ax.plot(res_coupled["pin_xyz"][:, 1], res_coupled["pin_xyz"][:, 2], "-", color="#16a34a", lw=2.3, label=coupled_label)
    ax.axhline(0.95, color="k", ls=":", lw=1.2, label="抱臂捕获轨道高度")
    ax.axvline(0.0, color="#6b7280", ls="--", lw=1.0)
    z_top = max(9.5, float(np.max(res_coupled["pin_xyz"][:, 2])) + 0.8)
    ax.set_ylim(-3.5, z_top)
    ax.set_xlabel("顶部挂耳横向位置 y (m)")
    ax.set_ylabel("挂耳高度 z (m)")
    ax.set_title("(a) 进近与纠偏轨迹 (y-z 平面)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.3)

    # (b) Booster 3D tilt convergence
    ax = axes[0, 1]
    ax.plot(t_a, res_arm_only["tilt_deg"], "--", color="#dc2626", lw=1.8, label="仅抱臂控制")
    ax.plot(t_c, res_coupled["tilt_deg"], "-", color="#16a34a", lw=2.2, label=coupled_label)
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("箭体合成倾角 (deg)")
    ax.set_title("(b) TVC/RCS 主动调姿与竖直落座")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.3)

    # (c) Rocket main thrust & 2D TVC gimbal angles
    ax = axes[0, 2]
    ax.plot(t_c, res_coupled["thrust"], "-", color="#ea580c", lw=2.0, label="主发推力 T (kN)")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("推力 (kN)", color="#ea580c")
    ax.set_title("(c) 主发节流、平滑关机与二维 TVC 摆角")
    ax.grid(True, ls="--", alpha=0.4)
    ax2 = ax.twinx()
    ax2.plot(t_c, res_coupled["gimbal_x_deg"], "-", color="#2563eb", lw=1.5, alpha=0.85, label="摆角 $g_x$ (deg)")
    ax2.plot(t_c, res_coupled["gimbal_y_deg"], "--", color="#7c3aed", lw=1.5, alpha=0.85, label="摆角 $g_y$ (deg)")
    ax2.set_ylabel("TVC 摆角 (deg)", color="#2563eb")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.8)

    # (d) Contact forces (pin & hull)
    ax = axes[1, 0]
    ax.plot(t_c, res_coupled["pin_max"], "-", color="#ea580c", lw=2.0, label=f"挂耳竖向峰值 ({res_coupled['metrics']['peak_pin_fn_kN']:.0f} kN)")
    ax.plot(t_c, res_coupled["hull_max"], "-", color="#2563eb", lw=1.8, label=f"侧壁水平峰值 ({res_coupled['metrics']['peak_hull_fn_kN']:.0f} kN)")
    ax.plot(t_c, res_coupled["fz_total"], "--", color="#16a34a", lw=1.6, label="总竖向承托力 $F_z$")
    ax.axhline(600.0, color="k", ls=":", lw=1.3, label="600 kN 许用红线")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("接触力 (kN)")
    ax.set_title("(d) 柔和落座接触力历程")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.0, loc="upper right")

    # (e) Structural bending moment
    ax = axes[1, 1]
    ax.plot(t_c, res_coupled["m_comb_max"], "-", color="#16a34a", lw=2.1, label=f"组合弯矩 (峰值 {res_coupled['metrics']['max_combined_moment_kNm']:.0f} kN·m)")
    ax.axhline(8000.0, color="k", ls=":", lw=1.3, label="8000 kN·m 屈服红线")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("弯矩 (kN·m)")
    ax.set_title("(e) 柔性抱臂最大组合弯矩")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.3)

    # (f) Booster vertical & lateral velocity flare
    ax = axes[1, 2]
    ax.plot(t_c, res_coupled["vel_xyz"][:, 2], "-", color="#2563eb", lw=2.0, label="竖向速度 $v_z$")
    ax.plot(t_c, res_coupled["vel_xyz"][:, 1], "--", color="#16a34a", lw=1.8, label="横向速度 $v_y$")
    ax.plot(t_c, res_coupled["vel_xyz"][:, 0], ":", color="#7c3aed", lw=1.7, label="纵向速度 $v_x$")
    ax.axhline(0.0, color="k", ls="-", lw=0.8, alpha=0.5)
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("速度 (m/s)")
    ax.set_title("(f) 三维速度消减与末端减速拉平")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.3)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_fig9_dual_window_mc(summary: dict[str, dict[str, dict[str, float]]], out_path: Path) -> None:
    order = [c for c in ["arm_pd", "arm_ppo", "coupled_imp", "coupled_arm_ppo", "coupled_joint_ppo"] if c in summary["terminal"]]
    labels_map = {
        "arm_pd": "仅抱臂\nPD",
        "arm_ppo": "仅抱臂\n6-D PPO",
        "coupled_imp": "箭控+抱臂\n固定阻抗",
        "coupled_arm_ppo": "箭控+抱臂\n6-D PPO",
        "coupled_joint_ppo": "10-D 联合\n耦合 PPO",
    }
    colors = ["#dc2626", "#f59e0b", "#2563eb", "#0d9488", "#16a34a"][: len(order)]
    x = np.arange(len(order))

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=155)
    fig.suptitle("图 9：双窗口配对蒙特卡洛对比（仅抱臂控制 vs 箭–塔耦合控制）", fontsize=13.5, fontweight="bold")

    for idx, (wkey, wtitle) in enumerate(
        [("terminal", "(a) 标准终端捕获窗口 (1.2 m 高度, 同 main 包络)"), ("approach", "(b) 高空大偏差进近窗口 (6~10 m, ±2 m, ±8°)")]
    ):
        ax = axes[idx]
        safe_vals = [summary[wkey][c]["safe_rate"] * 100.0 for c in order]
        catch_vals = [summary[wkey][c]["catch_rate"] * 100.0 for c in order]
        p95_vals = [summary[wkey][c]["p95_peak_force_kN"] for c in order]

        bars = ax.bar(x - 0.18, safe_vals, width=0.34, color=colors, alpha=0.92, label="安全捕获率 ≤600 kN (%)")
        ax.bar(x + 0.18, catch_vals, width=0.34, color=colors, alpha=0.38, hatch="//", edgecolor="#1f2937", label="机械捕获率 (%)")
        for b, sv, pf in zip(bars, safe_vals, p95_vals, strict=True):
            ax.text(
                b.get_x() + b.get_width() * 0.5,
                sv + 2.2,
                f"{sv:.1f}%\n(P95:{pf:.0f})",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )
        ax.set_xticks(x, [labels_map[c] for c in order], fontsize=8.8)
        ax.set_ylim(0.0, 118.0)
        ax.set_ylabel("捕获率 (%)")
        ax.set_title(wtitle, fontweight="bold")
        ax.grid(True, axis="y", ls="--", alpha=0.4)
        ax.legend(loc="upper left", fontsize=8.3)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    parser = argparse.ArgumentParser(description="Week 5 Dual-Window Coupled Rocket + Arm Benchmark")
    parser.add_argument("--arm-ckpt", type=str, default="results/week3_rl/best_policy.pt")
    parser.add_argument("--joint-ckpt", type=str, default="results/week5_coupled_rl/best_policy.pt")
    parser.add_argument("--n-trials", type=int, default=200, help="Paired trials per window per controller.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/week5_coupled")
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    imp_kw = load_tuned_impedance_kwargs()

    assets = get_system("TRUSS_3D")
    params = assets.params
    model = assets.load_model()
    traj = QuinticCloseTrajectory.from_degrees(
        open_angle_deg=14.0,
        nominal_close_angle_rad=params.arm.nominal_close_angle_rad,
        corridor_clearance_deg=0.80,
        duration_s=1.10,
    )

    arm_ckpt = args.arm_ckpt if Path(args.arm_ckpt).exists() else None
    joint_ckpt = args.joint_ckpt if Path(args.joint_ckpt).exists() else None
    ctrls = _build_all_five_controllers(params, imp_kw, arm_ckpt, joint_ckpt)
    ctrl_names = list(ctrls.keys())

    # 1. High-altitude 8 m approach showcase (Fig. 8 + optional 3D GIF, 22 deg wide-open wait)
    app_ic = CatchInitialCondition(
        rocket_pos_xy=(8.5, 1.60),
        pin_clearance_z=7.50,
        rocket_vel_xyz=(-0.80, 1.20, -2.40),
        rocket_euler_deg=(5.5, -4.0, 8.0),
        rocket_omega_xyz=(0.05, -0.04, 0.06),
        open_angle_deg=22.0,
    )
    best_coupled_key = "coupled_joint_ppo" if "coupled_joint_ppo" in ctrls else "coupled_imp"
    best_coupled_lbl = "10-D 联合耦合 PPO" if best_coupled_key == "coupled_joint_ppo" else "箭控 TVC/RCS + 抱臂柔顺阻抗"

    res_arm_only = run_catch_episode(assets, ctrls["arm_ppo"], traj, ic=app_ic, duration_s=8.0, model=model)
    res_coupled = run_catch_episode(
        assets,
        ctrls[best_coupled_key],
        traj,
        ic=app_ic,
        duration_s=8.0,
        render_3d_every=0 if args.no_gif else 50,
        model=model,
    )
    print(
        f"[Approach 8m Showcase] arm_ppo: ok={res_arm_only['metrics']['catch_success']} "
        f"| {best_coupled_key}: ok={res_coupled['metrics']['catch_success']} "
        f"pin={res_coupled['metrics']['peak_pin_fn_kN']:.1f} kN hull={res_coupled['metrics']['peak_hull_fn_kN']:.1f} kN "
        f"M={res_coupled['metrics']['max_combined_moment_kNm']:.0f} kN·m tilt_end={res_coupled['metrics']['final_tilt_deg']:.2f}°"
    )

    fig8_path = out_dir / "fig8_coupled_approach_showcase.png"
    _plot_fig8_approach_showcase(res_arm_only, res_coupled, best_coupled_lbl, fig8_path)
    print(f"Saved Report Fig. 8 -> {fig8_path.resolve()}")

    if not args.no_gif and res_coupled["frames"]:
        from rocket_catch.runner.mujoco_sim import render_3d_catch_gif

        gif_path = out_dir / "anim_coupled_approach_catch.gif"
        render_3d_catch_gif(res_coupled, gif_path)
        print(f"Saved Coupled 3D GIF -> {gif_path.resolve()}")

    # 2. Dual-Window Paired Monte Carlo (terminal 1.2 m + approach 6~10 m)
    rng = np.random.default_rng(args.seed)
    term_ics = [sample_random_ic(rng, params, dr_scale=1.0, open_angle_deg=14.0) for _ in range(args.n_trials)]
    app_ics = [sample_approach_ic(rng, params, dr_scale=1.0, open_angle_deg=22.0) for _ in range(args.n_trials)]

    tasks = (
        [("terminal", i, 4.0, ic, c) for c in ctrl_names for i, ic in enumerate(term_ics)]
        + [("approach", i, 8.0, ic, c) for c in ctrl_names for i, ic in enumerate(app_ics)]
    )
    print(
        f"[Dual-Window MC] Running {len(tasks)} paired simulations "
        f"({args.n_trials} trials x 2 windows x {len(ctrl_names)} controllers, workers={args.workers})..."
    )
    if args.workers <= 1:
        _init_coupled_worker(imp_kw, arm_ckpt, joint_ckpt)
        rows = [_eval_coupled_trial(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_coupled_worker,
            initargs=(imp_kw, arm_ckpt, joint_ckpt),
        ) as ex:
            rows = list(ex.map(_eval_coupled_trial, tasks))

    # Save per-trial paired results for exact statistical auditability
    trials_csv = out_dir / "coupled_mc_trials.csv"
    if rows:
        with trials_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved per-trial paired CSV -> {trials_csv.resolve()}")

    summary: dict[str, dict[str, dict[str, float]]] = {"terminal": {}, "approach": {}}
    paired_tests: dict[str, dict[str, dict[str, float | int]]] = {"terminal": {}, "approach": {}}
    ref_ctrl = "coupled_joint_ppo" if "coupled_joint_ppo" in ctrl_names else "coupled_imp"

    for wkey in ("terminal", "approach"):
        print(f"\n=== Dual-Window MC Summary [{wkey}] (N={args.n_trials}) ===")
        ref_rows = [r for r in rows if r["window"] == wkey and r["controller"] == ref_ctrl]
        for c in ctrl_names:
            sub = [r for r in rows if r["window"] == wkey and r["controller"] == c]
            s = _summarize(sub)
            summary[wkey][c] = s
            note = " [pre-B12 ref]" if c in ("arm_ppo", "coupled_arm_ppo") else ""
            print(
                f"  {c:18s} | catch={s['catch_rate']*100:5.1f}% | safe(<=600kN)={s['safe_rate']*100:5.1f}% "
                f"| mean_F={s['mean_peak_force_kN']:5.1f} kN | P95_F={s['p95_peak_force_kN']:5.1f} kN "
                f"| P95_M={s['p95_moment_kNm']:6.1f} kN·m{note}"
            )
            if c != ref_ctrl:
                st_pair = _paired_significance(ref_rows, sub)
                paired_tests[wkey][f"{ref_ctrl}_vs_{c}"] = st_pair
        if paired_tests[wkey]:
            print(f"  -- Paired tests ({ref_ctrl} vs baselines, [{wkey}]) --")
            for k_pair, pv in paired_tests[wkey].items():
                print(
                    f"    {k_pair:36s} | dSafe={pv['safe_rate_diff_pct']:+5.1f}% (McNemar p={pv['mcnemar_p_value']:.4g}) "
                    f"| dF={pv['mean_force_diff_kN']:+6.1f} kN (Wilcoxon p={pv['wilcoxon_force_p_value']:.4g})"
                )

    fig9_path = out_dir / "fig9_dual_window_monte_carlo.png"
    _plot_fig9_dual_window_mc(summary, fig9_path)
    print(f"Saved Report Fig. 9 -> {fig9_path.resolve()}")

    payload = {
        "n_trials_per_window": args.n_trials,
        "seed": args.seed,
        "arm_ckpt": arm_ckpt,
        "arm_ckpt_note": "Pre-B12 6-D arm-only checkpoint (cross-asset reference only on B12 geometry)." if arm_ckpt else None,
        "joint_ckpt": joint_ckpt,
        "trials_csv": str(trials_csv.resolve()),
        "approach_showcase": {
            "arm_ppo": res_arm_only["metrics"],
            best_coupled_key: res_coupled["metrics"],
        },
        "dual_window_summary": summary,
        "paired_significance": paired_tests,
    }
    json_path = out_dir / "coupled_benchmark_summary.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {json_path.resolve()}")
    return payload


if __name__ == "__main__":
    main()
