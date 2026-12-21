"""Week 4 Benchmark: Paired 3D 6-DOF Monte Carlo Envelope Analysis -> Report Core Fig. 6."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.eval_controllers import load_tuned_impedance_kwargs
from rocket_catch.assets import get_system
from rocket_catch.controllers.impedance import AdmittanceImpedanceController
from rocket_catch.controllers.pd import RootPDController
from rocket_catch.controllers.rl_vic import RLVariableImpedanceController
from rocket_catch.runner.mujoco_sim import CatchInitialCondition, run_catch_episode
from rocket_catch.tasks.mujoco_rl.catch_vic.env import sample_random_ic
from rocket_catch.trajectories.arm_close import QuinticCloseTrajectory

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

_WORKER_STATE: dict[str, Any] = {}


def _init_mc_worker(imp_kw: dict[str, float], ckpt_str: str | None) -> None:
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
    ckpt_p = Path(ckpt_str) if ckpt_str else None
    ctrls = {
        "pd": RootPDController(params),
        "impedance": AdmittanceImpedanceController(params, **imp_kw),
        "rl_vic": RLVariableImpedanceController(
            params, checkpoint_path=ckpt_p if (ckpt_p and ckpt_p.exists()) else None, device="cpu"
        ),
    }
    _WORKER_STATE.clear()
    _WORKER_STATE.update({"assets": assets, "params": params, "model": model, "traj": traj, "ctrls": ctrls})


def _run_mc_trial(args: tuple[int, CatchInitialCondition, str]) -> dict[str, Any]:
    trial_id, ic, ctrl_name = args
    assets = _WORKER_STATE["assets"]
    params = _WORKER_STATE["params"]
    model = _WORKER_STATE["model"]
    traj = _WORKER_STATE["traj"]
    ctrl = _WORKER_STATE["ctrls"][ctrl_name]

    res = run_catch_episode(assets, ctrl, traj, ic=ic, duration_s=4.0, model=model)
    m = res["metrics"]
    pf = max(float(m["peak_pin_fn_kN"]), float(m["peak_hull_fn_kN"]))
    pm = float(m["max_combined_moment_kNm"])
    caught = bool(m["catch_success"])
    safe = caught and pf <= params.contact.allowable_contact_force and pm <= params.contact.yield_root_moment
    return {
        "trial_id": trial_id,
        "controller": ctrl_name,
        "dx": float(ic.rocket_pos_xy[0] - params.rocket.nominal_x),
        "dy": float(ic.rocket_pos_xy[1]),
        "vx": float(ic.rocket_vel_xyz[0]),
        "vy": float(ic.rocket_vel_xyz[1]),
        "vz": float(ic.rocket_vel_xyz[2]),
        "roll_deg": float(ic.rocket_euler_deg[0]),
        "pitch_deg": float(ic.rocket_euler_deg[1]),
        "yaw_deg": float(ic.rocket_euler_deg[2]),
        "peak_force_kN": pf,
        "peak_pin_fn_kN": float(m["peak_pin_fn_kN"]),
        "peak_hull_fn_kN": float(m["peak_hull_fn_kN"]),
        "max_moment_kNm": pm,
        "max_tip_horiz_cm": float(m["max_tip_horiz_def_cm"]),
        "final_tilt_deg": float(m["final_tilt_deg"]),
        "caught": caught,
        "safe": safe,
    }


def _summarize_controller(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = max(len(rows), 1)
    pf = np.asarray([r["peak_force_kN"] for r in rows], dtype=float)
    pm = np.asarray([r["max_moment_kNm"] for r in rows], dtype=float)
    tilts = np.asarray([r["final_tilt_deg"] for r in rows], dtype=float)
    return {
        "n_trials": int(len(rows)),
        "catch_rate": float(sum(1 for r in rows if r["caught"]) / n),
        "safe_rate": float(sum(1 for r in rows if r["safe"]) / n),
        "mean_peak_force_kN": float(np.mean(pf)),
        "median_peak_force_kN": float(np.median(pf)),
        "p95_peak_force_kN": float(np.percentile(pf, 95)),
        "max_peak_force_kN": float(np.max(pf)),
        "mean_max_moment_kNm": float(np.mean(pm)),
        "p95_max_moment_kNm": float(np.percentile(pm, 95)),
        "mean_final_tilt_deg": float(np.mean(tilts)),
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run paired N-trial 3D Monte Carlo打靶 across all 3 controllers and plot Report Fig. 6."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    parser = argparse.ArgumentParser(description="Week 4 Parallel 3D Monte Carlo Envelope Analysis (Fig. 6)")
    parser.add_argument("--n-trials", type=int, default=500, help="Number of paired random 3D trials per controller.")
    parser.add_argument("--dr-scale", type=float, default=1.0, help="Error envelope scale [0.0, 1.0].")
    parser.add_argument("--checkpoint", type=str, default="results/week3_rl/best_policy.pt", help="PPO checkpoint path.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for paired trials.")
    parser.add_argument("--out-dir", type=str, default="results/week4_error", help="Output directory.")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assets = get_system("TRUSS_3D")
    params = assets.params
    rng = np.random.default_rng(args.seed)
    ics = [sample_random_ic(rng, params, dr_scale=args.dr_scale, open_angle_deg=14.0) for _ in range(args.n_trials)]

    imp_kw = load_tuned_impedance_kwargs()
    ckpt_exists = Path(args.checkpoint).exists()
    ckpt_arg = args.checkpoint if ckpt_exists else None
    if not ckpt_exists:
        print(f"[WARN] PPO checkpoint '{args.checkpoint}' not found; evaluating Level-3 VIC at zero-action baseline.")

    controllers = ["pd", "impedance", "rl_vic"]
    tasks = [(tid, ic, c) for c in controllers for tid, ic in enumerate(ics)]

    print(
        f"[Monte Carlo] Running {len(tasks)} paired 3D simulations "
        f"({args.n_trials} trials x 3 controllers, workers={args.workers})..."
    )
    if args.workers <= 1:
        _init_mc_worker(imp_kw, ckpt_arg)
        all_rows = [_run_mc_trial(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_mc_worker,
            initargs=(imp_kw, ckpt_arg),
        ) as ex:
            all_rows = list(ex.map(_run_mc_trial, tasks))

    by_ctrl = {c: [r for r in all_rows if r["controller"] == c] for c in controllers}
    summary = {c: _summarize_controller(by_ctrl[c]) for c in controllers}

    print("\n=== Monte Carlo 3D 6-DOF Catch Envelope Summary ===")
    for c in controllers:
        s = summary[c]
        print(
            f"  {c:9s} | catch={s['catch_rate']*100:5.1f}% | safe(<=600kN)={s['safe_rate']*100:5.1f}% "
            f"| mean_F={s['mean_peak_force_kN']:5.1f} kN | P95_F={s['p95_peak_force_kN']:5.1f} kN "
            f"| P95_M={s['p95_max_moment_kNm']:6.1f} kN·m"
        )

    csv_path = out_dir / "monte_carlo_trials.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    rl_title = "Level 3: PPO 变阻抗" if ckpt_exists else "Level 3: PPO (未训练基准)"
    titles = {
        "pd": "Level 1: 根部 PD 控制",
        "impedance": "Level 2: 固定导纳/阻抗",
        "rl_vic": rl_title,
    }
    colors = {"pd": "#dc2626", "impedance": "#2563eb", "rl_vic": "#16a34a"}

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=155)
    fig.suptitle(
        f"图 6：三维 6-DOF 蒙特卡洛打靶安全捕获包络对比 (N = {args.n_trials} 次配对随机工况)",
        fontsize=14.0,
        fontweight="bold",
    )

    panel_map = [("pd", axes[0, 0]), ("impedance", axes[0, 1]), ("rl_vic", axes[1, 0])]
    for idx, (c, ax) in enumerate(panel_map):
        rows = by_ctrl[c]
        safe_pts = [r for r in rows if r["safe"]]
        over_pts = [r for r in rows if r["caught"] and not r["safe"]]
        fail_pts = [r for r in rows if not r["caught"]]

        if safe_pts:
            ax.scatter(
                [r["dy"] for r in safe_pts],
                [r["vy"] for r in safe_pts],
                c="#16a34a",
                s=22,
                alpha=0.80,
                label=f"安全捕获 ≤600kN ({len(safe_pts)})",
            )
        if over_pts:
            ax.scatter(
                [r["dy"] for r in over_pts],
                [r["vy"] for r in over_pts],
                c="#f59e0b",
                s=26,
                marker="^",
                alpha=0.85,
                label=f"捕获但超载 >600kN ({len(over_pts)})",
            )
        if fail_pts:
            ax.scatter(
                [r["dy"] for r in fail_pts],
                [r["vy"] for r in fail_pts],
                c="#dc2626",
                s=34,
                marker="x",
                linewidths=1.5,
                label=f"捕获失败 ({len(fail_pts)})",
            )
        s = summary[c]
        ax.set_title(f"({chr(97 + idx)}) {titles[c]} — 安全率 {s['safe_rate']*100:.1f}%", fontweight="bold")
        ax.set_xlabel("初始横向偏置 $\\Delta y$ (m)")
        ax.set_ylabel("初始横向漂移速度 $v_y$ (m/s)")
        ax.set_xlim(-0.88, 0.88)
        ax.set_ylim(-1.32, 1.32)
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend(fontsize=8.2, loc="upper left")

    ax = axes[1, 1]
    for c in controllers:
        pf = np.sort([r["peak_force_kN"] for r in by_ctrl[c]])
        cdf = np.arange(1, len(pf) + 1) / len(pf) * 100.0
        s = summary[c]
        ax.plot(
            pf,
            cdf,
            color=colors[c],
            lw=2.2,
            label=f"{titles[c]} (P95={s['p95_peak_force_kN']:.0f} kN, 安全率={s['safe_rate']*100:.1f}%)",
        )
    ax.axvline(600.0, color="k", ls=":", lw=1.4, label="许用接触力红线 (600 kN)")
    ax.set_xlabel("单臂峰值接触力 (kN)")
    ax.set_ylabel("累积分布比例 CDF (%)")
    ax.set_title("(d) 峰值碰撞力累积分布曲线 (CDF)", fontweight="bold")
    ax.set_ylim(0.0, 102.0)
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.3, loc="lower right")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig_path = out_dir / "fig6_monte_carlo_envelope.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    payload = {
        "n_trials": args.n_trials,
        "dr_scale": args.dr_scale,
        "seed": args.seed,
        "checkpoint": args.checkpoint,
        "rl_trained": ckpt_exists,
        "summary": summary,
    }
    json_path = out_dir / "monte_carlo_results.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Report Fig. 6 -> {fig_path.resolve()}")
    print(f"Saved -> {json_path.resolve()}")
    print(f"Saved -> {csv_path.resolve()}")
    return payload


if __name__ == "__main__":
    main()
