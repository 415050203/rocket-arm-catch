"""Week 4 Benchmark: Single-Factor 3D Error Sensitivity Sweep -> Report Core Fig. 5."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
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
from rocket_catch.trajectories.arm_close import QuinticCloseTrajectory

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Per-worker cached objects to avoid repeated MuJoCo XML & PyTorch checkpoint reloads
_WORKER_STATE: dict[str, Any] = {}


def _init_sweep_worker(imp_kw: dict[str, float], ckpt_str: str | None) -> None:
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


def _make_single_factor_ic(axis_name: str, val: float) -> CatchInitialCondition:
    x, y = 7.5, 0.0
    vx, vy, vz = 0.0, 0.0, -1.20
    roll, pitch, yaw = 0.0, 0.0, 0.0
    if axis_name == "dy":
        y = val
    elif axis_name == "dx":
        x = 7.5 + val
    elif axis_name == "vy":
        vy = val
    elif axis_name == "vz":
        vz = val
    elif axis_name == "roll_deg":
        roll = val
        pitch = -0.5 * val
    else:
        raise ValueError(f"Unknown error axis: {axis_name}")
    return CatchInitialCondition(
        rocket_pos_xy=(x, y),
        pin_clearance_z=1.20,
        rocket_vel_xyz=(vx, vy, vz),
        rocket_euler_deg=(roll, pitch, yaw),
        rocket_omega_xyz=(0.0, 0.0, 0.0),
    )


def _eval_axis_point(args: tuple[str, float, str]) -> dict[str, Any]:
    axis_name, val, ctrl_name = args
    assets = _WORKER_STATE["assets"]
    params = _WORKER_STATE["params"]
    model = _WORKER_STATE["model"]
    traj = _WORKER_STATE["traj"]
    ctrl = _WORKER_STATE["ctrls"][ctrl_name]

    ic = _make_single_factor_ic(axis_name, val)
    res = run_catch_episode(assets, ctrl, traj, ic=ic, duration_s=4.0, model=model)
    m = res["metrics"]
    pf = max(float(m["peak_pin_fn_kN"]), float(m["peak_hull_fn_kN"]))
    pm = float(m["max_combined_moment_kNm"])
    caught = bool(m["catch_success"])
    safe = caught and pf <= params.contact.allowable_contact_force and pm <= params.contact.yield_root_moment
    return {
        "axis": axis_name,
        "value": float(val),
        "controller": ctrl_name,
        "peak_force_kN": pf,
        "peak_pin_fn_kN": float(m["peak_pin_fn_kN"]),
        "peak_hull_fn_kN": float(m["peak_hull_fn_kN"]),
        "max_moment_kNm": pm,
        "max_tip_horiz_cm": float(m["max_tip_horiz_def_cm"]),
        "caught": caught,
        "safe": safe,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run Week 4 single-factor 3D error sensitivity sweep and plot Report Core Fig. 5."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    parser = argparse.ArgumentParser(description="Week 4 Single-Factor 3D Error Sweep (Fig. 5)")
    parser.add_argument("--checkpoint", type=str, default="results/week3_rl/best_policy.pt", help="PPO checkpoint path.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    parser.add_argument("--out-dir", type=str, default="results/week4_error", help="Output directory.")
    parser.add_argument("--quick", action="store_true", help="Use 5 points per axis instead of 9 (fast smoke mode).")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    imp_kw = load_tuned_impedance_kwargs()
    ckpt_exists = Path(args.checkpoint).exists()
    ckpt_arg = args.checkpoint if ckpt_exists else None
    n_pts = 5 if args.quick else 9

    axes_spec = [
        ("dy", "横向位置误差 $\\Delta y$ (m)", np.linspace(-0.80, 0.80, n_pts)),
        ("dx", "纵向位置误差 $\\Delta x$ (m)", np.linspace(-0.80, 0.80, n_pts)),
        ("vy", "横向漂移速度 $v_y$ (m/s)", np.linspace(-1.20, 1.20, n_pts)),
        ("vz", "竖向下降速度 $v_z$ (m/s)", np.linspace(-2.00, -0.60, n_pts)),
        ("roll_deg", "初始滚转/俯仰倾角 $\\phi$ (deg)", np.linspace(-4.0, 4.0, n_pts)),
    ]
    controllers = ["pd", "impedance", "rl_vic"]
    tasks = [
        (axis_name, float(val), ctrl_name)
        for axis_name, _, grid in axes_spec
        for val in grid
        for ctrl_name in controllers
    ]

    print(
        f"[Single-Factor Sweep] Running {len(tasks)} 3D simulations "
        f"({n_pts} pts x 5 axes x 3 controllers, workers={args.workers})..."
    )
    if args.workers <= 1:
        _init_sweep_worker(imp_kw, ckpt_arg)
        rows = [_eval_axis_point(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_sweep_worker,
            initargs=(imp_kw, ckpt_arg),
        ) as ex:
            rows = list(ex.map(_eval_axis_point, tasks))

    rl_lbl = "Level 3: PPO 变阻抗" if ckpt_exists else "Level 3: PPO (未训练基准)"
    styles = {
        "pd": ("Level 1: 根部 PD", "#dc2626", "o--"),
        "impedance": ("Level 2: 固定阻抗", "#2563eb", "s-."),
        "rl_vic": (rl_lbl, "#16a34a", "^-"),
    }

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), dpi=155)
    fig.suptitle(
        "图 5：三维初始状态单因素误差敏感性扫描 (峰值接触力与 600 kN 安全边界)",
        fontsize=14.0,
        fontweight="bold",
    )

    safe_counts: dict[str, list[float]] = {c: [] for c in controllers}
    axis_labels_short = ["$\\Delta y$", "$\\Delta x$", "$v_y$", "$v_z$", "倾角 $\\phi$"]

    for idx, (axis_name, xlabel, _) in enumerate(axes_spec):
        ax = axes[idx // 3, idx % 3]
        for c in controllers:
            sub = sorted([r for r in rows if r["axis"] == axis_name and r["controller"] == c], key=lambda x: x["value"])
            xs = [r["value"] for r in sub]
            ys = [r["peak_force_kN"] for r in sub]
            lbl, col, fmt = styles[c]
            ax.plot(xs, ys, fmt, color=col, lw=1.9, ms=5.0, label=lbl)
            for r in sub:
                if not r["caught"]:
                    ax.plot(r["value"], r["peak_force_kN"], "kx", ms=8.5, mew=2.0)
            safe_counts[c].append(100.0 * sum(1 for r in sub if r["safe"]) / max(len(sub), 1))

        ax.axhline(600.0, color="k", ls=":", lw=1.3, label="600 kN 许用红线" if idx == 0 else None)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("单臂峰值接触力 (kN)")
        ax.set_title(f"({chr(97 + idx)}) {xlabel.split(' ')[0]} 敏感性")
        ax.grid(True, ls="--", alpha=0.4)
        if idx == 0:
            ax.legend(fontsize=8.2, loc="upper center")

    ax = axes[1, 2]
    x_pos = np.arange(len(axis_labels_short))
    w = 0.25
    for i, c in enumerate(controllers):
        lbl, col, _ = styles[c]
        ax.bar(x_pos + (i - 1) * w, safe_counts[c], width=w, color=col, alpha=0.88, label=lbl)
    ax.set_xticks(x_pos, axis_labels_short)
    ax.set_ylim(0.0, 112.0)
    ax.set_ylabel("安全捕获率 ≤600 kN (%)")
    ax.set_title("(f) 各误差轴安全捕获率汇总")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=8.2, loc="lower right")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig_path = out_dir / "fig5_single_factor_sensitivity.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    for c in controllers:
        sub = [r for r in rows if r["controller"] == c]
        safe_pct = 100.0 * sum(1 for r in sub if r["safe"]) / len(sub)
        mean_f = float(np.mean([r["peak_force_kN"] for r in sub]))
        max_f = float(np.max([r["peak_force_kN"] for r in sub]))
        print(f"[Sweep {c:9s}] safe(<=600kN)={safe_pct:5.1f}% | mean_peak={mean_f:5.1f} kN | max_peak={max_f:5.1f} kN")

    payload = {
        "checkpoint": args.checkpoint,
        "rl_trained": ckpt_exists,
        "points_per_axis": n_pts,
        "rows": rows,
    }
    json_path = out_dir / "single_factor_sweep.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Report Fig. 5 -> {fig_path.resolve()}")
    print(f"Saved -> {json_path.resolve()}")
    return payload


if __name__ == "__main__":
    main()
