"""3D 6-DOF Rigid vs Flexible catch-arm comparison benchmark using the refactored package."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco

from rocket_catch.assets import get_system
from rocket_catch.controllers.pd import RootPDController
from rocket_catch.runner.mujoco_sim import (
    CatchInitialCondition,
    render_3d_catch_gif,
    run_catch_episode,
    set_initial_3d_capture_state,
)
from rocket_catch.trajectories.arm_close import QuinticCloseTrajectory

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def render_3d_configuration_figure(out_dir: Path) -> Path:
    """Render 2-panel 3D MuJoCo configuration + top catch-pin close-up (Report Core Fig. 1)."""
    assets = get_system("TRUSS_3D")
    assets.save_xml()
    params = assets.params
    model = assets.load_model()
    data = mujoco.MjData(model)

    q_top = params.arm.nominal_close_angle_rad + math.radians(1.5)
    ic = CatchInitialCondition(
        rocket_pos_xy=(params.rocket.nominal_x, 0.0),
        pin_clearance_z=0.55,
        rocket_vel_xyz=(0.0, 0.0, 0.0),
        rocket_euler_deg=(0.0, 0.0, 0.0),
        rocket_omega_xyz=(0.0, 0.0, 0.0),
    )
    set_initial_3d_capture_state(model, data, params, ic, top_angle_rad=q_top, bot_angle_rad=-q_top)
    plume_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rocket_plume")
    if plume_gid >= 0:
        model.geom_rgba[plume_gid, 3] = 0.65

    renderer = mujoco.Renderer(model, height=640, width=720)
    renderer.update_scene(data, camera="iso_view")
    img_iso = renderer.render().copy()
    renderer.update_scene(data, camera="closeup_pins")
    img_close = renderer.render().copy()
    renderer.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.2), dpi=180)
    ax1.imshow(img_iso)
    ax1.axis("off")
    ax1.set_title("(a) 全三维 6-DOF 箭体-塔架-双柔性抱臂整体构型", fontsize=11.5, fontweight="bold")
    ax1.text(
        0.03,
        0.04,
        "• 箭体: 6-DOF 刚体 (D=4 m, H=26 m, m=30 t, 质心低于挂耳 10 m)\n"
        "• 抱臂: 双轴柔性 6段 FSM (EI_h=6e5, EI_v=1.2e6 kN·m²)\n"
        "• 环境: 3D 重力 g=-9.81 m/s² + 库仑摩擦 (μ=0.30)",
        transform=ax1.transAxes,
        fontsize=8.8,
        color="white",
        bbox=dict(boxstyle="round,pad=0.4", fc=(0.08, 0.12, 0.18, 0.80), ec="#60a5fa"),
    )

    ax2.imshow(img_close)
    ax2.axis("off")
    ax2.set_title("(b) 顶部承重挂耳（Catch Pins）与抱臂缓冲导轨局部特写", fontsize=11.5, fontweight="bold")
    ax2.text(
        0.03,
        0.04,
        "• 顶部左右对称圆柱承重挂耳 (橙色, 悬伸 1.15 m, r=0.24 m)\n"
        "• 抱臂顶部橙黄色承重缓冲轨承担竖向落座冲击与 294.3 kN 自重\n"
        "• 抱臂内侧竖直面承担箭体圆柱侧壁横向导向与夹持缓冲",
        transform=ax2.transAxes,
        fontsize=8.8,
        color="white",
        bbox=dict(boxstyle="round,pad=0.4", fc=(0.08, 0.12, 0.18, 0.80), ec="#f59e0b"),
    )

    fig.suptitle("可重复使用火箭全三维 6-DOF 柔性抱臂捕获系统几何模型（MuJoCo 3D 实景渲染）", fontsize=13.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path = out_dir / "fig0_3d_system_configuration.png"
    fig.savefig(fig_path)
    plt.close(fig)
    return fig_path


def plot_3d_rigid_vs_flex_comparison(
    res_rigid: dict[str, object],
    res_flex: dict[str, object],
    allowable_force: float,
    rocket_weight_kN: float,
    out_dir: Path,
) -> Path:
    """Generate Report Core Fig. 3: 6-Panel 3D 6-DOF Rigid vs Flexible Comparison."""
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 9.0), dpi=180)
    ax1, ax2, ax3, ax4, ax5, ax6 = axes.flat
    tr, tf = res_rigid["t"], res_flex["t"]

    ax1.plot(tr, res_rigid["pin_max"], "-", lw=2.0, color="#dc2626", label="纯刚体抱臂：单臂挂耳峰值力")
    ax1.plot(tf, res_flex["pin_max"], "-", lw=2.2, color="#2563eb", label="3D 柔性抱臂：单臂挂耳峰值力")
    ax1.axhline(allowable_force, color="k", ls=":", lw=1.2, label=f"许用红线 {allowable_force:.0f} kN")
    ax1.axhline(rocket_weight_kN / 2.0, color="#16a34a", ls="--", lw=1.2, label=f"单臂静重 mg/2 = {rocket_weight_kN/2:.1f} kN")
    ax1.set_xlim(0.5, 4.0)
    ax1.set_xlabel("时间 t (s)")
    ax1.set_ylabel("顶部挂耳法向接触力 $F_{n,\\mathrm{pin}}$ (kN)")
    ax1.set_title("(a) 顶部挂耳落座竖向冲击力对比")
    ax1.grid(True, ls="--", alpha=0.45)
    ax1.legend(fontsize=8.0, loc="upper right")

    ax2.plot(tr, res_rigid["hull_max"], "-", lw=2.0, color="#dc2626", label="纯刚体抱臂：箭体侧壁冲击力")
    ax2.plot(tf, res_flex["hull_max"], "-", lw=2.2, color="#2563eb", label="3D 柔性抱臂：箭体侧壁冲击力")
    ax2.axhline(allowable_force, color="k", ls=":", lw=1.2, label=f"许用红线 {allowable_force:.0f} kN")
    ax2.set_xlim(0.2, 3.5)
    ax2.set_xlabel("时间 t (s)")
    ax2.set_ylabel("箭体侧壁水平接触力 $F_{n,\\mathrm{hull}}$ (kN)")
    ax2.set_title("(b) 箭体侧壁水平导向/夹持冲击力对比")
    ax2.grid(True, ls="--", alpha=0.45)
    ax2.legend(fontsize=8.2, loc="upper right")

    ax3.plot(tf, res_flex["tip_y_top"] * 100.0, "-", lw=2.0, color="#2563eb", label="上臂水平弯曲挠度 $\\delta_y$")
    ax3.plot(tf, res_flex["tip_z_top"] * 100.0, "-", lw=2.1, color="#ea580c", label="上臂竖向承重挠度 $\\delta_z$")
    ax3.plot(tf, res_flex["tip_z_bot"] * 100.0, "--", lw=1.8, color="#16a34a", label="下臂竖向承重挠度 $\\delta_z$")
    ax3.axhline(0.0, color="#dc2626", ls=":", lw=1.4, label="纯刚体抱臂挠度 (= 0)")
    ax3.set_xlim(0.0, 4.0)
    ax3.set_xlabel("时间 t (s)")
    ax3.set_ylabel("臂端弹性挠度 (cm)")
    ax3.set_title("(c) 3D 柔性抱臂水平/竖向双向弯曲挠度与振动")
    ax3.grid(True, ls="--", alpha=0.45)
    ax3.legend(fontsize=8.0, loc="lower right")

    ax4.plot(tr, res_rigid["pin_xyz"][:, 2], "-", lw=1.9, color="#dc2626", label="刚体臂：挂耳高度 $z_{\\mathrm{pin}}$")
    ax4.plot(tf, res_flex["pin_xyz"][:, 2], "-", lw=2.1, color="#2563eb", label="柔性臂：挂耳高度 $z_{\\mathrm{pin}}$")
    ax4_r = ax4.twinx()
    ax4_r.plot(tf, res_flex["vel_xyz"][:, 2], ":", lw=1.8, color="#0f766e", label="柔性臂：竖向速度 $v_z$")
    ax4_r.plot(tf, res_flex["thrust"] / 100.0, "-.", lw=1.4, color="#9333ea", alpha=0.75, label="主发推力 T / 100 (kN)")
    ax4.set_xlim(0.0, 4.0)
    ax4.set_xlabel("时间 t (s)")
    ax4.set_ylabel("顶部挂耳高度 $z_{\\mathrm{pin}}$ (m)")
    ax4_r.set_ylabel("竖向速度 $v_z$ (m/s) / 缩放推力")
    ax4.set_title("(d) 箭体下降落座、主发关机与挂耳稳态悬停")
    ax4.grid(True, ls="--", alpha=0.45)
    l1, lb1 = ax4.get_legend_handles_labels()
    l2, lb2 = ax4_r.get_legend_handles_labels()
    ax4.legend(l1 + l2, lb1 + lb2, fontsize=7.6, loc="upper right")

    ax5.plot(tf, res_flex["euler_deg"][:, 0], "-", lw=2.0, color="#2563eb", label="柔性臂：滚转角 Roll ($\\phi$)")
    ax5.plot(tf, res_flex["euler_deg"][:, 1], "-", lw=2.0, color="#ea580c", label="柔性臂：俯仰角 Pitch ($\\theta$)")
    ax5.plot(tf, res_flex["euler_deg"][:, 2], "-", lw=1.9, color="#16a34a", label="柔性臂：偏航角 Yaw ($\\psi$)")
    ax5.plot(tr, res_rigid["tilt_deg"], "--", lw=1.5, color="#dc2626", alpha=0.7, label="刚体臂：总倾角 $|\\phi,\\theta|$")
    ax5.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax5.set_xlim(0.0, 4.0)
    ax5.set_xlabel("时间 t (s)")
    ax5.set_ylabel("三维姿态角 (deg)")
    ax5.set_title("(e) 6-DOF 三维姿态摆动与质心下置自稳定响应")
    ax5.grid(True, ls="--", alpha=0.45)
    ax5.legend(fontsize=8.0, loc="upper right")

    ax6.plot(tr, res_rigid["fz_total"], "-", lw=1.8, color="#dc2626", alpha=0.85, label="刚体臂：总竖向承托力 $F_z$")
    ax6.plot(tf, res_flex["fz_total"], "-", lw=2.1, color="#2563eb", label="柔性臂：总竖向承托力 $F_z$")
    ax6.axhline(rocket_weight_kN, color="#16a34a", ls="--", lw=1.4, label=f"箭体总重 mg = {rocket_weight_kN:.1f} kN")
    ax6_r = ax6.twinx()
    ax6_r.plot(tf, res_flex["m_comb_max"], ":", lw=1.9, color="#7c3aed", label="柔性臂最大 3D 合弯矩")
    ax6.set_xlim(0.5, 4.0)
    ax6.set_xlabel("时间 t (s)")
    ax6.set_ylabel("双臂总竖向承托力 $F_z$ (kN)")
    ax6_r.set_ylabel("3D 合弯矩 $\\sqrt{M_y^2+M_z^2}$ (kN·m)", color="#7c3aed")
    ax6.set_title("(f) 双臂总竖向承托力与三维结构合弯矩")
    ax6.grid(True, ls="--", alpha=0.45)
    l1, lb1 = ax6.get_legend_handles_labels()
    l2, lb2 = ax6_r.get_legend_handles_labels()
    ax6.legend(l1 + l2, lb1 + lb2, fontsize=7.6, loc="upper right")

    fig.suptitle("全三维 6-DOF 火箭顶部挂耳捕获刚柔耦合对比（含位置/速度/三维姿态初始误差）", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = out_dir / "fig3_3d_rigid_vs_flexible_comparison.png"
    fig.savefig(fig_path)
    plt.close(fig)
    return fig_path


def main() -> None:
    out_dir = PROJECT_ROOT / "results" / "week2_mujoco"
    out_dir.mkdir(parents=True, exist_ok=True)

    flex_assets = get_system("TRUSS_3D")
    rigid_assets = get_system("TRUSS_3D_RIGID")
    params = flex_assets.params

    cfg_fig = render_3d_configuration_figure(out_dir)
    print(f"Saved 3D configuration figure -> {cfg_fig}")

    traj = QuinticCloseTrajectory.from_degrees(
        open_angle_deg=14.0,
        nominal_close_angle_rad=params.arm.nominal_close_angle_rad,
        corridor_clearance_deg=0.80,
        duration_s=1.10,
    )
    ic = CatchInitialCondition(
        rocket_pos_xy=(params.rocket.nominal_x, 0.35),
        pin_clearance_z=1.20,
        rocket_vel_xyz=(0.0, 0.60, -1.30),
        rocket_euler_deg=(2.0, -1.5, 3.0),
        rocket_omega_xyz=(0.02, -0.02, 0.03),
        open_angle_deg=14.0,
    )

    res_rigid = run_catch_episode(rigid_assets, RootPDController(params), traj, ic, duration_s=4.0, render_3d_every=0)
    res_flex = run_catch_episode(flex_assets, RootPDController(params), traj, ic, duration_s=4.0, render_3d_every=30)

    mr, mf = res_rigid["metrics"], res_flex["metrics"]
    print("\n--- Full 3D 6-DOF Catch Comparison (Apples-to-Apples Moment Incl. Self-Weight) ---")
    print(f"  Pin Vertical Peak Force  : Rigid = {mr['peak_pin_fn_kN']:7.1f} kN | Flex = {mf['peak_pin_fn_kN']:7.1f} kN")
    print(f"  Hull Lateral Peak Force  : Rigid = {mr['peak_hull_fn_kN']:7.1f} kN | Flex = {mf['peak_hull_fn_kN']:7.1f} kN")
    print(f"  Steady Vertical Support  : Rigid = {mr['steady_fz_kN']:7.1f} kN | Flex = {mf['steady_fz_kN']:7.1f} kN")
    print(f"  Max Arm Tip Horiz Defl   : Rigid = {mr['max_tip_horiz_def_cm']:7.2f} cm | Flex = {mf['max_tip_horiz_def_cm']:7.2f} cm")
    print(f"  Max Arm Tip Vert Sag     : Rigid = {mr['max_tip_vert_def_cm']:7.2f} cm | Flex = {mf['max_tip_vert_def_cm']:7.2f} cm")
    print(f"  Max 3D Bending Moment    : Rigid = {mr['max_combined_moment_kNm']:7.1f} kN·m | Flex = {mf['max_combined_moment_kNm']:7.1f} kN·m")

    with open(out_dir / "rigid_vs_flex_3d_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"rigid": mr, "flexible": mf}, f, indent=2, ensure_ascii=False)

    fig3 = plot_3d_rigid_vs_flex_comparison(
        res_rigid,
        res_flex,
        allowable_force=params.contact.allowable_contact_force,
        rocket_weight_kN=params.rocket.mass * abs(params.contact.gravity_z),
        out_dir=out_dir,
    )
    print(f"Saved 3D comparison figure -> {fig3}")

    gif_path = render_3d_catch_gif(res_flex, out_dir / "anim_3d_rocket_catch.gif", params.contact.allowable_contact_force)
    print(f"Saved 3D animation -> {gif_path}")


if __name__ == "__main__":
    main()
