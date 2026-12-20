"""Week 3 Benchmark: 3-Level Controller Comparison (PD vs Impedance vs PPO VIC).

Generates Report Core Fig. 4 (6-panel quantitative comparison including online K_d/B_d
modulation) and Report Core Fig. 7 (side-by-side 3D MuJoCo rendered PD vs PPO GIF).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rocket_catch.assets import get_system
from rocket_catch.controllers.impedance import AdmittanceImpedanceController
from rocket_catch.controllers.pd import RootPDController
from rocket_catch.controllers.rl_vic import RLVariableImpedanceController
from rocket_catch.dynamics.params import SystemParams
from rocket_catch.runner.mujoco_sim import CatchInitialCondition, run_catch_episode
from rocket_catch.tasks.mujoco_rl.ppo.trainer import build_validation_suite
from rocket_catch.trajectories.arm_close import QuinticCloseTrajectory

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_tuned_impedance_kwargs(
    json_path: Path = Path("results/week3_ctrl/impedance_sensitivity.json"),
) -> dict[str, float]:
    """Load best tuned Level-2 impedance gains if available, else return safe defaults."""
    if json_path.exists():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            bp = data.get("best_params", {})
            return {
                "m_d": float(bp.get("m_d", 220.0)),
                "k_d": float(bp.get("k_d", 7000.0)),
                "b_d": float(bp.get("b_d", 3200.0)),
                "flex_damp_gain": float(bp.get("flex_damp_gain", 1500.0)),
            }
        except Exception:
            pass
    return {"m_d": 220.0, "k_d": 7000.0, "b_d": 3200.0, "flex_damp_gain": 1500.0}


def build_three_controllers(
    params: SystemParams,
    checkpoint_path: str | Path | None = "results/week3_rl/best_policy.pt",
) -> dict[str, Any]:
    """Instantiate Level-1 PD, Level-2 Tuned Impedance, and Level-3 PPO VIC."""
    imp_kw = load_tuned_impedance_kwargs()
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else None
    rl_ctrl = RLVariableImpedanceController(
        params,
        checkpoint_path=ckpt if (ckpt is not None and ckpt.exists()) else None,
    )
    return {
        "pd": RootPDController(params),
        "impedance": AdmittanceImpedanceController(params, **imp_kw),
        "rl_vic": rl_ctrl,
    }


def _plot_fig4_comparison(
    results: dict[str, dict[str, Any]],
    out_path: Path,
    rl_trained: bool,
    allowable_force: float = 600.0,
    yield_moment: float = 8000.0,
) -> None:
    rl_label = "Level 3: PPO 变阻抗" if rl_trained else "Level 3: PPO 变阻抗 (未训练基准)"
    styles = {
        "pd": ("Level 1: 根部 PD", "#dc2626", "--", 1.8),
        "impedance": ("Level 2: 固定导纳/阻抗", "#2563eb", "-.", 1.9),
        "rl_vic": (rl_label, "#16a34a", "-", 2.2),
    }

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), dpi=155)
    fig.suptitle(
        "图 4：三维 6-DOF 柔性抱臂三级控制器对比 (PD vs 固定阻抗 vs PPO 变阻抗)",
        fontsize=14.0,
        fontweight="bold",
    )

    # (a) Pin contact normal force
    ax = axes[0, 0]
    for key, (lbl, col, ls, lw) in styles.items():
        r = results[key]
        ax.plot(r["t"], r["pin_max"], ls=ls, color=col, lw=lw, label=f"{lbl} ({r['metrics']['peak_pin_fn_kN']:.0f} kN)")
    ax.axhline(allowable_force, color="k", ls=":", lw=1.3, label=f"许用红线 {allowable_force:.0f} kN")
    ax.set_title("(a) 顶部挂耳竖向峰值接触力 $F_{n,\\mathrm{pin}}$")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("接触力 (kN)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.2, loc="upper right")

    # (b) Hull contact normal force
    ax = axes[0, 1]
    for key, (lbl, col, ls, lw) in styles.items():
        r = results[key]
        ax.plot(r["t"], r["hull_max"], ls=ls, color=col, lw=lw, label=f"{lbl} ({r['metrics']['peak_hull_fn_kN']:.0f} kN)")
    ax.axhline(allowable_force, color="k", ls=":", lw=1.3)
    ax.set_title("(b) 箭体侧壁水平峰值接触力 $F_{n,\\mathrm{hull}}$")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("接触力 (kN)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.2, loc="upper right")

    # (c) Combined root bending moment
    ax = axes[0, 2]
    for key, (lbl, col, ls, lw) in styles.items():
        r = results[key]
        ax.plot(r["t"], r["m_comb_max"], ls=ls, color=col, lw=lw, label=f"{lbl} ({r['metrics']['max_combined_moment_kNm']:.0f})")
    ax.axhline(yield_moment, color="k", ls=":", lw=1.3, label=f"屈服红线 {yield_moment:.0f} kN·m")
    ax.set_title("(c) 柔性抱臂最大组合弯矩 $M_{\\mathrm{comb}}$")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("弯矩 (kN·m)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.2, loc="upper right")

    # (d) Horizontal tip elastic vibration
    ax = axes[1, 0]
    for key, (lbl, col, ls, lw) in styles.items():
        r = results[key]
        tip_cm = np.maximum(np.abs(r["tip_y_top"]), np.abs(r["tip_y_bot"])) * 100.0
        ax.plot(r["t"], tip_cm, ls=ls, color=col, lw=lw, label=f"{lbl} ({r['metrics']['max_tip_horiz_def_cm']:.1f} cm)")
    ax.set_title("(d) 臂端水平弹性振动幅值 $|u_y|$")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("水平挠度 (cm)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.2, loc="upper right")

    # (e) 3D Booster tilt angle
    ax = axes[1, 1]
    for key, (lbl, col, ls, lw) in styles.items():
        r = results[key]
        ax.plot(r["t"], r["tilt_deg"], ls=ls, color=col, lw=lw, label=f"{lbl} (末态 {r['metrics']['final_tilt_deg']:.2f}°)")
    ax.set_title("(e) 三维箭体姿态倾角收敛历程")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("合成倾角 (deg)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.2, loc="upper right")

    # (f) Online PPO Variable-Impedance modulation (K_d & B_d)
    ax = axes[1, 2]
    r_rl = results["rl_vic"]
    t_rl = r_rl["t"]
    kd_arr = r_rl["k_d"]
    bd_arr = r_rl["b_d"]
    ax.plot(t_rl, kd_arr[:, 0] / 1000.0, "-", color="#16a34a", lw=2.0, label="上臂 $K_d$ (×10³)")
    ax.plot(t_rl, kd_arr[:, 1] / 1000.0, "--", color="#059669", lw=1.6, label="下臂 $K_d$ (×10³)")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("虚拟刚度 $K_d$ (10³ kN·m/rad)", color="#16a34a")
    ax.set_title("(f) Level 3 PPO 在线变阻抗调参曲线")
    ax.grid(True, ls="--", alpha=0.4)
    ax2 = ax.twinx()
    ax2.plot(t_rl, bd_arr[:, 0] / 1000.0, "-", color="#7c3aed", lw=1.8, alpha=0.85, label="上臂 $B_d$ (×10³)")
    ax2.plot(t_rl, bd_arr[:, 1] / 1000.0, ":", color="#9333ea", lw=1.6, alpha=0.85, label="下臂 $B_d$ (×10³)")
    ax2.set_ylabel("虚拟阻尼 $B_d$ (10³ kN·m·s/rad)", color="#7c3aed")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.6, ncol=2)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _render_side_by_side_gif(
    res_pd: dict[str, Any],
    res_rl: dict[str, Any],
    gif_path: Path,
    rl_trained: bool,
    allowable_force: float = 600.0,
) -> Path:
    """Compose Report Core Fig. 7: side-by-side 3D PD vs PPO VIC animated GIF."""
    frames_pd = res_pd["frames"]
    frames_rl = res_rl["frames"]
    n_frames = min(len(frames_pd), len(frames_rl))
    if n_frames == 0:
        return gif_path

    t_pd, f_pd = res_pd["t"], np.maximum(res_pd["pin_max"], res_pd["hull_max"])
    t_rl, f_rl = res_rl["t"], np.maximum(res_rl["pin_max"], res_rl["hull_max"])
    ymax = max(float(np.max(f_pd)), float(np.max(f_rl)), allowable_force + 60.0) * 1.10

    fig = plt.figure(figsize=(11.8, 6.4), dpi=105)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.5, 1.0], hspace=0.22, wspace=0.06)
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])
    ax_tel = fig.add_subplot(gs[1, :])

    rl_title = "Level 3: PPO 变阻抗柔顺捕获" if rl_trained else "Level 3: PPO 变阻抗 (未训练基准)"
    imgs = []
    for k in range(n_frames):
        t_now = frames_pd[k]["t"]
        ax_left.clear()
        ax_left.imshow(frames_pd[k]["iso"])
        ax_left.axis("off")
        ax_left.set_title(
            f"Level 1: 刚性 PD 控制 (峰值 {res_pd['metrics']['peak_pin_fn_kN']:.0f}/{res_pd['metrics']['peak_hull_fn_kN']:.0f} kN)",
            fontsize=10.2,
            fontweight="bold",
            color="#b91c1c",
        )

        ax_right.clear()
        ax_right.imshow(frames_rl[k]["iso"])
        ax_right.axis("off")
        ax_right.set_title(
            f"{rl_title} (峰值 {res_rl['metrics']['peak_pin_fn_kN']:.0f}/{res_rl['metrics']['peak_hull_fn_kN']:.0f} kN)",
            fontsize=10.2,
            fontweight="bold",
            color="#15803d",
        )

        ax_tel.clear()
        ax_tel.plot(t_pd, f_pd, "--", color="#dc2626", lw=1.9, label="Level 1 PD 峰值接触力")
        ax_tel.plot(t_rl, f_rl, "-", color="#16a34a", lw=2.2, label="Level 3 PPO 变阻抗峰值接触力")
        ax_tel.axhline(allowable_force, color="k", ls=":", lw=1.2, label=f"许用红线 {allowable_force:.0f} kN")
        ax_tel.axvline(t_now, color="#111827", ls="--", lw=1.4)
        ax_tel.set_xlim(0.0, float(t_pd[-1]))
        ax_tel.set_ylim(0.0, ymax)
        ax_tel.set_xlabel(f"时间 t = {t_now:.2f} s")
        ax_tel.set_ylabel("单臂峰值力 (kN)")
        ax_tel.grid(True, ls="--", alpha=0.4)
        ax_tel.legend(loc="upper right", fontsize=8.5, ncol=3)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        imgs.append(buf[:, :, :3].copy())

    plt.close(fig)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(gif_path, imgs, duration=0.065, loop=0)
    return gif_path


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Compare Level 1 PD, Level 2 Impedance, and Level 3 PPO VIC and output Fig. 4 & Fig. 7."""
    parser = argparse.ArgumentParser(description="3-Level Controller Comparison Benchmark (Fig. 4 & Fig. 7)")
    parser.add_argument("--checkpoint", type=str, default="results/week3_rl/best_policy.pt", help="PPO checkpoint path.")
    parser.add_argument("--out-dir", type=str, default="results/week3_ctrl", help="Output directory.")
    parser.add_argument("--no-gif", action="store_true", help="Skip 3D MuJoCo GIF rendering.")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assets = get_system("TRUSS_3D")
    params = assets.params
    traj = QuinticCloseTrajectory.from_degrees(
        open_angle_deg=14.0,
        nominal_close_angle_rad=params.arm.nominal_close_angle_rad,
        corridor_clearance_deg=0.80,
        duration_s=1.10,
    )
    ctrls = build_three_controllers(params, checkpoint_path=args.checkpoint)
    rl_trained = bool(ctrls["rl_vic"].is_trained)
    if not rl_trained:
        print(f"[WARN] PPO checkpoint '{args.checkpoint}' not found; evaluating Level-3 VIC at zero-action baseline.")

    # Primary off-nominal 3D showcase case for Fig. 4 & Fig. 7
    showcase_ic = CatchInitialCondition(
        rocket_pos_xy=(7.5, 0.35),
        pin_clearance_z=1.20,
        rocket_vel_xyz=(0.0, 0.60, -1.30),
        rocket_euler_deg=(2.0, -1.5, 3.0),
        rocket_omega_xyz=(0.02, -0.02, 0.03),
    )

    render_every = 0 if args.no_gif else 35
    showcase_results: dict[str, dict[str, Any]] = {}
    for name, ctrl in ctrls.items():
        do_render = render_every if (name in ("pd", "rl_vic") and render_every > 0) else 0
        showcase_results[name] = run_catch_episode(
            assets, ctrl, traj, ic=showcase_ic, duration_s=4.0, render_3d_every=do_render
        )
        m = showcase_results[name]["metrics"]
        print(
            f"[Showcase {name:9s}] pin={m['peak_pin_fn_kN']:5.1f} kN | hull={m['peak_hull_fn_kN']:5.1f} kN "
            f"| M_max={m['max_combined_moment_kNm']:6.1f} kN·m | tip_y={m['max_tip_horiz_def_cm']:4.2f} cm "
            f"| tilt_end={m['final_tilt_deg']:4.2f}° | ok={m['catch_success']}"
        )

    # Also evaluate all 3 controllers on the 9-case 3D validation suite
    suite = build_validation_suite()
    suite_summary: dict[str, dict[str, float]] = {}
    for name, ctrl in ctrls.items():
        peaks, moments = [], []
        caught_n, safe_n = 0, 0
        for _, ic in suite:
            res = run_catch_episode(assets, ctrl, traj, ic=ic, duration_s=4.0)
            m = res["metrics"]
            pf = max(float(m["peak_pin_fn_kN"]), float(m["peak_hull_fn_kN"]))
            pm = float(m["max_combined_moment_kNm"])
            c = bool(m["catch_success"])
            s = c and pf <= params.contact.allowable_contact_force and pm <= params.contact.yield_root_moment
            caught_n += int(c)
            safe_n += int(s)
            peaks.append(pf)
            moments.append(pm)
        suite_summary[name] = {
            "catch_rate": float(caught_n / len(suite)),
            "safe_rate": float(safe_n / len(suite)),
            "mean_peak_force_kN": float(np.mean(peaks)),
            "max_peak_force_kN": float(np.max(peaks)),
            "mean_max_moment_kNm": float(np.mean(moments)),
        }
        ss = suite_summary[name]
        print(
            f"[9-Case   {name:9s}] catch={ss['catch_rate']*100:5.1f}% | safe(<=600kN)={ss['safe_rate']*100:5.1f}% "
            f"| mean_peak={ss['mean_peak_force_kN']:5.1f} kN | max_peak={ss['max_peak_force_kN']:5.1f} kN"
        )

    fig4_path = out_dir / "fig4_three_level_control_comparison.png"
    _plot_fig4_comparison(
        showcase_results,
        fig4_path,
        rl_trained=rl_trained,
        allowable_force=params.contact.allowable_contact_force,
        yield_moment=params.contact.yield_root_moment,
    )
    print(f"Saved Report Fig. 4 -> {fig4_path.resolve()}")

    gif_path = out_dir / "anim_pd_vs_rl_catch.gif"
    if not args.no_gif:
        _render_side_by_side_gif(
            showcase_results["pd"],
            showcase_results["rl_vic"],
            gif_path,
            rl_trained=rl_trained,
            allowable_force=params.contact.allowable_contact_force,
        )
        print(f"Saved Report Fig. 7 -> {gif_path.resolve()}")

    payload = {
        "checkpoint": str(args.checkpoint),
        "rl_trained": rl_trained,
        "showcase_metrics": {k: v["metrics"] for k, v in showcase_results.items()},
        "nine_case_summary": suite_summary,
    }
    json_path = out_dir / "three_level_comparison.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {json_path.resolve()}")
    return payload


if __name__ == "__main__":
    main()
