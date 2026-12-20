"""Week 3 Benchmark: Level-2 Fixed-Impedance (K_d, B_d, flex_damp_gain) sensitivity sweep."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rocket_catch.assets import get_system
from rocket_catch.controllers.impedance import AdmittanceImpedanceController
from rocket_catch.runner.mujoco_sim import CatchInitialCondition, run_catch_episode
from rocket_catch.trajectories.arm_close import QuinticCloseTrajectory

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _tuning_cases() -> list[CatchInitialCondition]:
    return [
        CatchInitialCondition((7.5, 0.35), 1.20, (0.0, 0.60, -1.30), (2.0, -1.5, 3.0), (0.02, -0.02, 0.03)),
        CatchInitialCondition((7.5, 0.60), 1.20, (0.0, 0.55, -1.40), (2.5, 1.0, 4.0), (0.03, 0.01, 0.02)),
        CatchInitialCondition((7.3, -0.45), 1.20, (0.3, -0.85, -1.45), (-2.5, -1.5, -4.0), (-0.03, -0.02, -0.03)),
    ]


def _eval_impedance_point(args: tuple[float, float, float]) -> dict[str, Any]:
    k_d, b_d, flex_gain = args
    assets = get_system("TRUSS_3D")
    params = assets.params
    traj = QuinticCloseTrajectory.from_degrees(
        open_angle_deg=14.0,
        nominal_close_angle_rad=params.arm.nominal_close_angle_rad,
        corridor_clearance_deg=0.80,
        duration_s=1.10,
    )
    ctrl = AdmittanceImpedanceController(
        params,
        m_d=220.0,
        k_d=k_d,
        b_d=b_d,
        flex_damp_gain=flex_gain,
    )

    cases = _tuning_cases()
    peak_forces, peak_pins, peak_hulls, tip_defs, moments = [], [], [], [], []
    caught_n, safe_n = 0, 0
    for ic in cases:
        res = run_catch_episode(assets, ctrl, traj, ic=ic, duration_s=4.0)
        m = res["metrics"]
        pf = max(float(m["peak_pin_fn_kN"]), float(m["peak_hull_fn_kN"]))
        pm = float(m["max_combined_moment_kNm"])
        caught = bool(m["catch_success"])
        safe = caught and pf <= params.contact.allowable_contact_force and pm <= params.contact.yield_root_moment
        caught_n += int(caught)
        safe_n += int(safe)
        peak_forces.append(pf)
        peak_pins.append(float(m["peak_pin_fn_kN"]))
        peak_hulls.append(float(m["peak_hull_fn_kN"]))
        tip_defs.append(float(m["max_tip_horiz_def_cm"]))
        moments.append(pm)

    n = len(cases)
    return {
        "k_d": float(k_d),
        "b_d": float(b_d),
        "flex_damp_gain": float(flex_gain),
        "catch_rate": float(caught_n / n),
        "safe_rate": float(safe_n / n),
        "mean_peak_force_kN": float(np.mean(peak_forces)),
        "max_peak_force_kN": float(np.max(peak_forces)),
        "mean_peak_pin_kN": float(np.mean(peak_pins)),
        "mean_peak_hull_kN": float(np.mean(peak_hulls)),
        "mean_tip_horiz_cm": float(np.mean(tip_defs)),
        "mean_max_moment_kNm": float(np.mean(moments)),
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run (K_d, B_d) grid sensitivity sweep + flex-damping ablation for Level-2 Impedance."""
    parser = argparse.ArgumentParser(description="Level-2 Admittance/Impedance Parameter Sensitivity Sweep")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    parser.add_argument("--out-dir", type=str, default="results/week3_ctrl", help="Output directory.")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kd_grid = [3500.0, 5500.0, 7500.0, 10000.0, 14000.0]
    bd_grid = [1600.0, 2600.0, 3800.0, 5200.0]
    grid_tasks = [(k, b, 1500.0) for k in kd_grid for b in bd_grid]

    print(f"[Impedance Sweep] Evaluating {len(grid_tasks)} (K_d, B_d) grid points x 3 off-nominal cases...")
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        grid_results = list(ex.map(_eval_impedance_point, grid_tasks))

    # Rank by safe_rate, catch_rate, then lowest mean_peak_force_kN
    best_grid = max(
        grid_results,
        key=lambda r: (r["safe_rate"], r["catch_rate"], -r["mean_peak_force_kN"], -r["mean_tip_horiz_cm"]),
    )

    # Flex-damping ablation at best (K_d, B_d)
    flex_gains = [0.0, 800.0, 1500.0, 2500.0]
    flex_tasks = [(best_grid["k_d"], best_grid["b_d"], g) for g in flex_gains]
    with ProcessPoolExecutor(max_workers=min(4, max(1, args.workers))) as ex:
        flex_results = list(ex.map(_eval_impedance_point, flex_tasks))

    best_overall = max(
        flex_results,
        key=lambda r: (r["safe_rate"], r["catch_rate"], -r["mean_peak_force_kN"], -r["mean_tip_horiz_cm"]),
    )

    print(
        f"[Impedance Best] K_d={best_overall['k_d']:.0f}, B_d={best_overall['b_d']:.0f}, "
        f"flex_damp={best_overall['flex_damp_gain']:.0f} | "
        f"safe={best_overall['safe_rate']*100:.0f}% | "
        f"mean_peak={best_overall['mean_peak_force_kN']:.1f} kN | "
        f"tip_horiz={best_overall['mean_tip_horiz_cm']:.2f} cm"
    )

    # Plot 3-panel sensitivity figure
    force_mat = np.zeros((len(bd_grid), len(kd_grid)))
    tip_mat = np.zeros((len(bd_grid), len(kd_grid)))
    for r in grid_results:
        ki = kd_grid.index(r["k_d"])
        bi = bd_grid.index(r["b_d"])
        force_mat[bi, ki] = r["mean_peak_force_kN"]
        tip_mat[bi, ki] = r["mean_tip_horiz_cm"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=150)
    fig.suptitle("Level 2 固定阻抗参数 $(K_d, B_d)$ 与主动柔性阻尼敏感性分析", fontsize=13.5, fontweight="bold")

    ax = axes[0]
    im0 = ax.imshow(force_mat, origin="lower", aspect="auto", cmap="RdYlGn_r")
    ax.set_xticks(range(len(kd_grid)), [f"{k/1000:.1f}k" for k in kd_grid])
    ax.set_yticks(range(len(bd_grid)), [f"{b/1000:.1f}k" for b in bd_grid])
    ax.set_xlabel("虚拟刚度 $K_d$ (kN·m/rad)")
    ax.set_ylabel("虚拟阻尼 $B_d$ (kN·m·s/rad)")
    ax.set_title("(a) 均值单臂峰值接触力 (kN)")
    for bi in range(len(bd_grid)):
        for ki in range(len(kd_grid)):
            ax.text(ki, bi, f"{force_mat[bi, ki]:.0f}", ha="center", va="center", fontsize=8.5, color="black")
    fig.colorbar(im0, ax=ax, shrink=0.85)

    ax = axes[1]
    im1 = ax.imshow(tip_mat, origin="lower", aspect="auto", cmap="YlOrBr")
    ax.set_xticks(range(len(kd_grid)), [f"{k/1000:.1f}k" for k in kd_grid])
    ax.set_yticks(range(len(bd_grid)), [f"{b/1000:.1f}k" for b in bd_grid])
    ax.set_xlabel("虚拟刚度 $K_d$ (kN·m/rad)")
    ax.set_ylabel("虚拟阻尼 $B_d$ (kN·m·s/rad)")
    ax.set_title("(b) 臂端最大水平弹性挠度 (cm)")
    for bi in range(len(bd_grid)):
        for ki in range(len(kd_grid)):
            ax.text(ki, bi, f"{tip_mat[bi, ki]:.1f}", ha="center", va="center", fontsize=8.5, color="black")
    fig.colorbar(im1, ax=ax, shrink=0.85)

    ax = axes[2]
    g_vals = [r["flex_damp_gain"] for r in flex_results]
    f_vals = [r["mean_peak_force_kN"] for r in flex_results]
    t_vals = [r["mean_tip_horiz_cm"] for r in flex_results]
    ax.plot(g_vals, f_vals, "o-", color="#dc2626", lw=2.0, label="均值峰值接触力 (kN)")
    ax.axhline(600.0, color="k", ls=":", lw=1.2, label="600 kN 许用红线")
    ax.set_xlabel("柔性根部速率阻尼增益 $K_{\\mathrm{flex}}$")
    ax.set_ylabel("均值峰值接触力 (kN)", color="#dc2626")
    ax.set_title("(c) 主动柔性抑振消融实验")
    ax.grid(True, ls="--", alpha=0.4)
    ax2 = ax.twinx()
    ax2.plot(g_vals, t_vals, "s--", color="#2563eb", lw=1.8, label="臂端水平挠度 (cm)")
    ax2.set_ylabel("臂端最大水平挠度 (cm)", color="#2563eb")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8.0)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig_path = out_dir / "fig_impedance_sensitivity.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    payload = {
        "best_params": {
            "k_d": best_overall["k_d"],
            "b_d": best_overall["b_d"],
            "flex_damp_gain": best_overall["flex_damp_gain"],
            "m_d": 220.0,
        },
        "best_metrics": best_overall,
        "grid_results": grid_results,
        "flex_ablation": flex_results,
    }
    json_path = out_dir / "impedance_sensitivity.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {fig_path.resolve()}")
    print(f"Saved -> {json_path.resolve()}")
    return payload


if __name__ == "__main__":
    main()
