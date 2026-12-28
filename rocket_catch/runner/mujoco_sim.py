"""3D 6-DOF MuJoCo catch-episode rollout engine, state extraction, and 3D GIF renderer."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from rocket_catch.controllers.utils import Logger
from rocket_catch.dynamics.contact import extract_contact_wrenches, nominal_pin_touchdown_com_z
from rocket_catch.dynamics.fsm import compute_arm_gravity_sag_qpos, compute_trapezoidal_fsm_params
from rocket_catch.dynamics.params import SystemParams
from rocket_catch.dynamics.rocket_actuators import RocketActuatorModel
from rocket_catch.dynamics.thrust import HoverDescentThrustModel

if TYPE_CHECKING:
    from rocket_catch.assets._types import CatchSystemAssets
    from rocket_catch.controllers.base import CatchState, ControllerBase
    from rocket_catch.trajectories.base import BaseTrajectory

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


@dataclass(frozen=True)
class CatchInitialCondition:
    """Initial 3D 6-DOF rocket state & arm opening angle for a catch rollout."""

    rocket_pos_xy: tuple[float, float] = (7.5, 0.35)
    pin_clearance_z: float = 1.20
    rocket_vel_xyz: tuple[float, float, float] = (0.0, 0.60, -1.30)
    rocket_euler_deg: tuple[float, float, float] = (2.0, -1.5, 3.0)
    rocket_omega_xyz: tuple[float, float, float] = (0.02, -0.02, 0.03)
    open_angle_deg: float = 14.0


def _euler_xyz_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=float,
    )


def _quat_to_euler_xyz(quat: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def set_initial_3d_capture_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    params: SystemParams,
    ic: CatchInitialCondition,
    top_angle_rad: float | None = None,
    bot_angle_rad: float | None = None,
) -> None:
    """Initialize 3D 6-DOF booster pose and pre-sagged flexible catch arms."""
    mujoco.mj_resetData(model, data)

    open_rad = math.radians(ic.open_angle_deg)
    th_top = open_rad if top_angle_rad is None else top_angle_rad
    th_bot = -open_rad if bot_angle_rad is None else bot_angle_rad

    for jname, val in (("top_root_drive", th_top), ("bot_root_drive", th_bot)):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val

    qy_sag = compute_arm_gravity_sag_qpos(params.arm, params.contact, params.fsm_stiffness_scale)
    for prefix in ("top", "bot"):
        for j, qv in enumerate(qy_sag):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_flex_y_{j}")
            if jid >= 0:
                data.qpos[model.jnt_qposadr[jid]] = qv

    fj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rocket_free")
    qadr = model.jnt_qposadr[fj_id]
    vadr = model.jnt_dofadr[fj_id]

    z_com = nominal_pin_touchdown_com_z(params.rocket, params.arm) + ic.pin_clearance_z
    roll, pitch, yaw = (math.radians(a) for a in ic.rocket_euler_deg)
    data.qpos[qadr : qadr + 3] = [ic.rocket_pos_xy[0], ic.rocket_pos_xy[1], z_com]
    data.qpos[qadr + 3 : qadr + 7] = _euler_xyz_to_quat(roll, pitch, yaw)
    data.qvel[vadr : vadr + 3] = list(ic.rocket_vel_xyz)
    data.qvel[vadr + 3 : vadr + 6] = list(ic.rocket_omega_xyz)
    mujoco.mj_forward(model, data)


def get_arm_centerline(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    prefix: str = "top",
    n_segments: int = 6,
    return_3d: bool = False,
) -> np.ndarray:
    """Return ``(N+1, 2)`` or ``(N+1, 3)`` world coordinates of arm nodes and tip."""
    dim = 3 if return_3d else 2
    pts = np.zeros((n_segments + 1, dim), dtype=float)
    for j in range(n_segments):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_node_{j}")
        pts[j] = data.site_xpos[sid, :dim]
    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_tip_site")
    pts[n_segments] = data.site_xpos[tip_sid, :dim]
    return pts


def get_arm_tip_3d_deflection(
    model: mujoco.MjModel, data: mujoco.MjData, prefix: str = "top"
) -> tuple[float, float]:
    """Return ``(horiz_y, vert_z)`` elastic tip deflection (m) relative to rotated root hub."""
    root_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_root_site")
    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_tip_site")
    if root_sid < 0:
        return float(data.site_xpos[tip_sid, 1]), float(data.site_xpos[tip_sid, 2])
    xmat = data.site_xmat[root_sid].reshape(3, 3)
    rel = data.site_xpos[tip_sid] - data.site_xpos[root_sid]
    return float(np.dot(xmat[:, 1], rel)), float(np.dot(xmat[:, 2], rel))


def get_arm_bending_moments(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    prefix: str,
    k_list: list[float],
    b_list: list[float],
    axis: str = "",
) -> np.ndarray:
    """Return internal elastic + viscous bending moments (kN·m) across all flex joints."""
    moments = np.zeros(len(k_list), dtype=float)
    suffix = f"_{axis}" if axis else ""
    for j, (kj, bj) in enumerate(zip(k_list, b_list)):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_flex{suffix}_{j}")
        if jid < 0 and axis == "z":
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_flex_{j}")
        if jid >= 0:
            q = data.qpos[model.jnt_qposadr[jid]]
            qd = data.qvel[model.jnt_dofadr[jid]]
            moments[j] = kj * q + bj * qd
    return moments


def get_rocket_6dof_state(
    model: mujoco.MjModel, data: mujoco.MjData, com_below_pin: float = 10.0
) -> dict[str, object]:
    """Extract 6-DOF rocket position, Euler angles (deg), linear & angular velocity, and pin center."""
    fj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rocket_free")
    qadr = model.jnt_qposadr[fj_id]
    vadr = model.jnt_dofadr[fj_id]
    pos = data.qpos[qadr : qadr + 3].copy()
    quat = data.qpos[qadr + 3 : qadr + 7].copy()
    vel = data.qvel[vadr : vadr + 3].copy()
    omega = data.qvel[vadr + 3 : vadr + 6].copy()
    roll, pitch, yaw = _quat_to_euler_xyz(quat)
    pin_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "rocket_pin_center")
    pin_pos = data.site_xpos[pin_sid].copy() if pin_sid >= 0 else pos + np.array([0.0, 0.0, com_below_pin])
    return {
        "pos": pos,
        "pin_pos": pin_pos,
        "quat": quat,
        "euler_deg": np.degrees([roll, pitch, yaw]),
        "tilt_deg": float(math.degrees(math.hypot(roll, pitch))),
        "vel": vel,
        "omega": omega,
    }


def run_catch_episode(
    assets: CatchSystemAssets,
    controller: ControllerBase,
    trajectory: BaseTrajectory,
    ic: CatchInitialCondition | None = None,
    duration_s: float = 4.0,
    render_3d_every: int = 0,
    render_size: tuple[int, int] = (480, 380),
    model: mujoco.MjModel | None = None,
    rocket_controller: object | None = None,
) -> dict[str, object]:
    """Execute one full 3D 6-DOF catch episode using ``assets``, ``controller``, and ``trajectory``.

    When ``rocket_controller`` is provided (or ``controller`` exposes
    ``compute_rocket_command``), switches the booster from the open-loop
    :class:`HoverDescentThrustModel` to the full 6-DOF TVC + RCS
    :class:`RocketActuatorModel`.
    """
    params = assets.params
    ic = ic or CatchInitialCondition()
    model = model if model is not None else assets.load_model()
    data = mujoco.MjData(model)

    kz_list, bz_list = compute_trapezoidal_fsm_params(
        params.arm, axis="horiz", stiffness_scale=params.fsm_stiffness_scale, damping_beta=params.fsm_damping_beta_horiz
    )
    ky_list, by_list = compute_trapezoidal_fsm_params(
        params.arm, axis="vert", stiffness_scale=params.fsm_stiffness_scale, damping_beta=params.fsm_damping_beta_vert
    )
    # Analytical arm self-weight gravity root bending moment (for apples-to-apples rigid moment comparison)
    m_self_grav = 0.5 * params.arm.linear_mass * abs(params.contact.gravity_z) * (params.arm.length ** 2)

    set_initial_3d_capture_state(model, data, params, ic)
    controller.reset()

    use_coupled_rocket = (rocket_controller is not None) or hasattr(controller, "compute_rocket_command")
    if use_coupled_rocket:
        rocket_act = RocketActuatorModel(params.rocket, params.contact, params.rocket_actuator)
        rocket_act.reset()
        if rocket_controller is not None and hasattr(rocket_controller, "reset"):
            rocket_controller.reset()
        thrust_model = None
    else:
        rocket_act = None
        thrust_model = HoverDescentThrustModel(params.rocket, params.contact)
        thrust_model.reset()
    logger = Logger()

    top_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "top_root_drive")
    bot_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "bot_root_drive")
    flex_z_ids = [
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_flex_z_{j}") for j in range(params.arm.n_segments)]
        for p in ("top", "bot")
    ]

    dt = params.contact.sim_dt
    n_steps = int(round(duration_s / dt))

    renderer = mujoco.Renderer(model, height=render_size[1], width=render_size[0]) if render_3d_every > 0 else None
    rendered_frames: list[dict[str, object]] = []

    for i in range(n_steps + 1):
        t_now = i * dt
        cw = extract_contact_wrenches(model, data, params.arm)
        st = get_rocket_6dof_state(model, data, params.rocket.com_below_pin)

        arm_q = np.array([data.qpos[model.jnt_qposadr[top_jid]], data.qpos[model.jnt_qposadr[bot_jid]]], dtype=float)
        arm_qd = np.array([data.qvel[model.jnt_dofadr[top_jid]], data.qvel[model.jnt_dofadr[bot_jid]]], dtype=float)

        flex_q = np.zeros((2, params.arm.n_segments), dtype=float)
        flex_qd = np.zeros((2, params.arm.n_segments), dtype=float)
        if assets.flexible:
            for s_idx in range(2):
                for j_idx, jid in enumerate(flex_z_ids[s_idx]):
                    if jid >= 0:
                        flex_q[s_idx, j_idx] = data.qpos[model.jnt_qposadr[jid]]
                        flex_qd[s_idx, j_idx] = data.qvel[model.jnt_dofadr[jid]]

        pin_fn_tot = float(cw["top_fn_pin"] + cw["bot_fn_pin"])
        engine_cutoff_flag = (
            (rocket_act.cutoff_time is not None) if rocket_act is not None else (thrust_model.cutoff_time is not None)
        )
        last_t = rocket_act.thrust_state if rocket_act is not None else 0.0
        last_gx = rocket_act.gx_state if rocket_act is not None else 0.0
        last_gy = rocket_act.gy_state if rocket_act is not None else 0.0

        state_dict: CatchState = {
            "t": t_now,
            "arm_q": arm_q,
            "arm_qd": arm_qd,
            "arm_flex_q": flex_q,
            "arm_flex_qd": flex_qd,
            "contact_torque_z": np.array([float(cw["top_torque_root_z"]), float(cw["bot_torque_root_z"])], dtype=float),
            "contact_fn_hull": np.array([float(cw["top_fn_hull"]), float(cw["bot_fn_hull"])], dtype=float),
            "contact_fn_pin": np.array([float(cw["top_fn_pin"]), float(cw["bot_fn_pin"])], dtype=float),
            "rocket_pos": st["pos"],
            "rocket_pin_pos": st["pin_pos"],
            "rocket_quat": st["quat"],
            "rocket_vel": st["vel"],
            "rocket_euler_deg": st["euler_deg"],
            "rocket_omega": st["omega"],
            "engine_cutoff": engine_cutoff_flag,
            "fz_total": float(cw["top_fz"] + cw["bot_fz"]),
            "rocket_thrust_kN": float(last_t),
            "rocket_gimbal_rad": np.array([last_gx, last_gy], dtype=float),
        }

        target_dict = trajectory.sample(t_now)
        tau_cmd = controller.update(target_dict, state_dict)
        data.ctrl[0] = float(tau_cmd[0])
        data.ctrl[1] = float(tau_cmd[1])

        if rocket_act is not None:
            if hasattr(controller, "compute_rocket_command"):
                r_cmd = controller.compute_rocket_command(state_dict)
            else:
                r_cmd = rocket_controller.compute(
                    pin_pos=st["pin_pos"],
                    vel=st["vel"],
                    quat_ib=st["quat"],
                    omega_b=st["omega"],
                    arm_q=arm_q,
                )
            r_out = rocket_act.apply(model, data, t_now, r_cmd, pin_fn_tot, float(st["pin_pos"][2]))
            thrust_kN = r_out.thrust_kN
            gx_deg = math.degrees(r_out.gimbal_x_rad)
            gy_deg = math.degrees(r_out.gimbal_y_rad)
            rcs_b = r_out.rcs_torque_b_kNm
        else:
            thrust_kN = thrust_model.update(model, data, t_now, pin_fn_tot)
            gx_deg = 0.0
            gy_deg = 0.0
            rcs_b = np.zeros(3, dtype=float)

        ty_t, tz_t = get_arm_tip_3d_deflection(model, data, "top")
        ty_b, tz_b = get_arm_tip_3d_deflection(model, data, "bot")

        if assets.flexible:
            mz_t = get_arm_bending_moments(model, data, "top", kz_list, bz_list, axis="z")
            my_t = get_arm_bending_moments(model, data, "top", ky_list, by_list, axis="y")
            mz_b = get_arm_bending_moments(model, data, "bot", kz_list, bz_list, axis="z")
            my_b = get_arm_bending_moments(model, data, "bot", ky_list, by_list, axis="y")
            m_max = max(float(np.max(np.hypot(mz_t, my_t))), float(np.max(np.hypot(mz_b, my_b))))
        else:
            # Include arm self-weight gravity root moment for strict apples-to-apples comparison
            m_t = math.hypot(float(cw["top_torque_root_y"]) + m_self_grav, float(cw["top_torque_root_z"]))
            m_b = math.hypot(float(cw["bot_torque_root_y"]) + m_self_grav, float(cw["bot_torque_root_z"]))
            m_max = max(m_t, m_b)

        k_d_log = np.asarray(controller.target.get("k_d", np.full(2, np.nan)), dtype=float)
        b_d_log = np.asarray(controller.target.get("b_d", np.full(2, np.nan)), dtype=float)
        bias_log = np.asarray(controller.target.get("delta_q_bias", np.zeros(2)), dtype=float)

        logger.log(
            t=t_now,
            fn_pin_top=float(cw["top_fn_pin"]),
            fn_pin_bot=float(cw["bot_fn_pin"]),
            fn_hull_top=float(cw["top_fn_hull"]),
            fn_hull_bot=float(cw["bot_fn_hull"]),
            fz_total=float(cw["top_fz"] + cw["bot_fz"]),
            thrust=thrust_kN,
            pin_xyz=st["pin_pos"],
            vel_xyz=st["vel"],
            euler_deg=st["euler_deg"],
            tilt_deg=float(st["tilt_deg"]),
            tip_y_top=ty_t,
            tip_z_top=tz_t,
            tip_y_bot=ty_b,
            tip_z_bot=tz_b,
            m_comb_max=m_max,
            tau_cmd=tau_cmd,
            k_d=k_d_log,
            b_d=b_d_log,
            delta_q_bias=bias_log,
            gimbal_x_deg=gx_deg,
            gimbal_y_deg=gy_deg,
            rcs_torque_b=rcs_b,
        )

        if renderer is not None and (i % render_3d_every == 0):
            renderer.update_scene(data, camera="iso_view")
            img_iso = renderer.render().copy()
            renderer.update_scene(data, camera="closeup_pins")
            img_close = renderer.render().copy()
            rendered_frames.append({"t": t_now, "iso": img_iso, "close": img_close})

        if i < n_steps:
            mujoco.mj_step(model, data)

    if renderer is not None:
        renderer.close()

    arr = logger.to_arrays()
    arr["pin_max"] = np.maximum(arr["fn_pin_top"], arr["fn_pin_bot"])
    arr["hull_max"] = np.maximum(arr["fn_hull_top"], arr["fn_hull_bot"])

    cutoff_t = rocket_act.cutoff_time if rocket_act is not None else thrust_model.cutoff_time
    mg_kN = params.rocket.mass * abs(params.contact.gravity_z)
    final_vel = np.asarray(arr["vel_xyz"][-1], dtype=float)
    final_vz = float(final_vel[2])
    final_speed = float(np.linalg.norm(final_vel))
    # Strictly unified with RL evaluate_catch_success() (position, tilt, load, and settled velocity)
    catch_ok = bool(
        float(arr["pin_xyz"][-1, 2]) > 0.50
        and float(arr["tilt_deg"][-1]) < 15.0
        and float(arr["fz_total"][-1]) > 0.65 * mg_kN
        and abs(final_vz) < 0.55
        and final_speed < 1.25
    )
    metrics = {
        "system": assets.name,
        "flexible": assets.flexible,
        "engine_cutoff_time_s": float(cutoff_t) if cutoff_t is not None else -1.0,
        "peak_pin_fn_kN": float(np.max(arr["pin_max"])),
        "peak_hull_fn_kN": float(np.max(arr["hull_max"])),
        "peak_total_fz_kN": float(np.max(arr["fz_total"])),
        "steady_fz_kN": float(np.mean(arr["fz_total"][-200:])),
        "max_tip_horiz_def_cm": float(max(np.max(np.abs(arr["tip_y_top"])), np.max(np.abs(arr["tip_y_bot"]))) * 100.0),
        "max_tip_vert_def_cm": float(max(np.max(np.abs(arr["tip_z_top"])), np.max(np.abs(arr["tip_z_bot"]))) * 100.0),
        "max_combined_moment_kNm": float(np.max(arr["m_comb_max"])),
        "max_tilt_deg": float(np.max(arr["tilt_deg"])),
        "final_tilt_deg": float(arr["tilt_deg"][-1]),
        "final_pin_z_m": float(arr["pin_xyz"][-1, 2]),
        "final_vz_m_s": final_vz,
        "final_speed_m_s": final_speed,
        "catch_success": catch_ok,
    }

    arr["frames"] = rendered_frames
    arr["metrics"] = metrics
    return arr


def render_3d_catch_gif(res: dict[str, object], gif_path: Path, allowable_force: float = 600.0) -> Path:
    """Compose multi-angle 3D MuJoCo frames + synchronized telemetry strip into an animated GIF."""
    frames = res["frames"]
    t_all = res["t"]
    pin_all = res["pin_max"]
    hull_all = res["hull_max"]
    fz_all = res["fz_total"]
    ymax = max(float(np.max(pin_all)), float(np.max(hull_all)), allowable_force + 50.0) * 1.08

    fig = plt.figure(figsize=(11.4, 6.4), dpi=105)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.5, 1.0], hspace=0.22, wspace=0.06)
    ax_iso = fig.add_subplot(gs[0, 0])
    ax_cls = fig.add_subplot(gs[0, 1])
    ax_tel = fig.add_subplot(gs[1, :])

    gif_imgs = []
    for fr in frames:
        t_now = fr["t"]
        ax_iso.clear()
        ax_iso.imshow(fr["iso"])
        ax_iso.axis("off")
        ax_iso.set_title(f"3D 整体视角 (t = {t_now:.2f} s)", fontsize=10.5, fontweight="bold")

        ax_cls.clear()
        ax_cls.imshow(fr["close"])
        ax_cls.axis("off")
        ax_cls.set_title("顶部挂耳与变截面柔性抱臂特写", fontsize=10.5, fontweight="bold")

        ax_tel.clear()
        ax_tel.plot(t_all, pin_all, "-", lw=2.0, color="#ea580c", label="挂耳竖向峰值力 $F_{n,\\mathrm{pin}}$")
        ax_tel.plot(t_all, hull_all, "-", lw=1.8, color="#2563eb", label="侧壁水平峰值力 $F_{n,\\mathrm{hull}}$")
        ax_tel.plot(t_all, fz_all, "--", lw=1.6, color="#16a34a", label="总竖向承托力 $F_z$")
        ax_tel.axhline(allowable_force, color="k", ls=":", lw=1.1, label=f"许用红线 {allowable_force:.0f} kN")
        ax_tel.axvline(t_now, color="#111827", ls="--", lw=1.5)
        ax_tel.set_xlim(0.0, float(t_all[-1]))
        ax_tel.set_ylim(0.0, ymax)
        ax_tel.set_xlabel("时间 t (s)")
        ax_tel.set_ylabel("接触力 (kN)")
        ax_tel.grid(True, ls="--", alpha=0.4)
        ax_tel.legend(loc="upper right", fontsize=8.0, ncol=4)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        gif_imgs.append(buf[:, :, :3].copy())

    plt.close(fig)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(gif_path, gif_imgs, duration=0.065, loop=0)
    return gif_path
