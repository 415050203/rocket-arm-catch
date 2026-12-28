"""6-DOF Rocket TVC + RCS actuator dynamics in MuJoCo (adapted from Stage-B 6-DOF model).

Applies realistic 3D main-engine thrust vectoring (circular 2D gimbal cone + lever-arm
moment ``r_T x T_B`` + first-order servo/throttle lag) and 3-axis RCS attitude torques
directly to the MuJoCo 6-DOF booster body via ``data.xfrc_applied``, with smooth
pin-touchdown engine cutoff.

Coordinate convention (100% aligned with Stage-B ``rocket_stage_b`` & MuJoCo):
    * World frame: ENU (``+Z`` upward)
    * Booster body frame: ``+z_B`` engine -> nose; nozzle sits at ``-z_B`` relative to CoM
    * Quaternion ``q_IB``: scalar-first ``[w, x, y, z]``, mapping body -> world (``R_IB @ v_B``)
    * Units: ``t - m - s / kN / kN·m``
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from rocket_catch.dynamics.params import ContactSafetyParams, RocketActuatorParams, RocketParams


def normalize_quaternion(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=float)
    n = float(np.linalg.norm(arr))
    if n <= 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return arr / n


def quaternion_conjugate(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=float)
    return np.array([arr[0], -arr[1], -arr[2], -arr[3]], dtype=float)


def quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, av = float(a[0]), np.asarray(a[1:4], dtype=float)
    bw, bv = float(b[0]), np.asarray(b[1:4], dtype=float)
    return np.concatenate(([aw * bw - float(np.dot(av, bv))], aw * bv + bw * av + np.cross(av, bv)))


def rotation_matrix_body_to_inertial(q_ib: np.ndarray) -> np.ndarray:
    w, x, y, z = normalize_quaternion(q_ib)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def quaternion_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(ax))
    if n <= 1e-15 or abs(angle_rad) <= 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    half = 0.5 * float(angle_rad)
    return np.concatenate(([math.cos(half)], math.sin(half) * ax / n))


def quaternion_from_z_axis_and_yaw(z_world_des: np.ndarray, yaw_rad: float = 0.0) -> np.ndarray:
    """Build scalar-first ``q_IB`` aligning body ``+z_B`` with ``z_world_des`` at given yaw."""
    z_b = np.asarray(z_world_des, dtype=float)
    zn = float(np.linalg.norm(z_b))
    z_b = np.array([0.0, 0.0, 1.0], dtype=float) if zn <= 1e-12 else z_b / zn

    x_ref = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0], dtype=float)
    y_b = np.cross(z_b, x_ref)
    yn = float(np.linalg.norm(y_b))
    if yn <= 1e-12:
        y_b = np.array([-math.sin(yaw_rad), math.cos(yaw_rad), 0.0], dtype=float)
    else:
        y_b /= yn
    x_b = np.cross(y_b, z_b)
    R = np.column_stack((x_b, y_b, z_b))

    tr = float(np.trace(R))
    if tr > 0.0:
        s = 2.0 * math.sqrt(max(tr + 1.0, 1e-15))
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 1e-15))
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] >= R[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 1e-15))
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 1e-15))
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return normalize_quaternion(q)


def quaternion_error_body(q_cur: np.ndarray, q_des: np.ndarray) -> np.ndarray:
    """Return 3D body-frame attitude error vector ``2 * vec(q_cur^* ⊗ q_des)``."""
    q_err = quaternion_multiply(quaternion_conjugate(normalize_quaternion(q_cur)), normalize_quaternion(q_des))
    if q_err[0] < 0.0:
        q_err = -q_err
    return 2.0 * q_err[1:4]


@dataclass(frozen=True)
class RocketActuatorCommand:
    """Commanded main-engine throttle, 2D TVC gimbal angles, and 3-axis RCS torque."""

    thrust_kN: float = 0.0
    gimbal_x_rad: float = 0.0
    gimbal_y_rad: float = 0.0
    rcs_torque_b_kNm: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class RocketActuatorOutput:
    """Realized booster actuator forces and torques after lag, saturation & cutoff."""

    thrust_kN: float
    gimbal_x_rad: float
    gimbal_y_rad: float
    thrust_b_kN: np.ndarray
    engine_torque_b_kNm: np.ndarray
    rcs_torque_b_kNm: np.ndarray
    force_world_kN: np.ndarray
    torque_world_kNm: np.ndarray
    engine_cutoff: bool


class RocketActuatorModel:
    """Applies TVC main engine + 3-axis RCS wrenches to MuJoCo ``rocket_body``.

    Includes first-order servo/throttle lag, circular 2D gimbal saturation, authentic
    ``r_T x T_B`` engine torque, and automatic smooth cutoff on catch-pin touchdown.
    """

    def __init__(
        self,
        rocket: RocketParams,
        contact: ContactSafetyParams,
        act: RocketActuatorParams,
    ) -> None:
        self.rocket = rocket
        self.contact = contact
        self.act = act
        self.engine_pos_b = np.asarray(act.engine_pos_b_m, dtype=float)
        self.rcs_lim = np.asarray(act.max_rcs_torque_kNm, dtype=float)
        self.mg = rocket.mass * abs(contact.gravity_z)

        self.cutoff_time: float | None = None
        self.thrust_state: float = self.mg
        self.gx_state: float = 0.0
        self.gy_state: float = 0.0
        self.last_output: RocketActuatorOutput | None = None

    def reset(self, init_thrust_kN: float | None = None) -> None:
        self.cutoff_time = None
        self.thrust_state = self.mg if init_thrust_kN is None else float(init_thrust_kN)
        self.gx_state = 0.0
        self.gy_state = 0.0
        self.last_output = None

    @staticmethod
    def _clip_gimbal(gx: float, gy: float, max_rad: float) -> tuple[float, float]:
        mag = math.hypot(gx, gy)
        if mag > max_rad and mag > 1e-15:
            scale = max_rad / mag
            return gx * scale, gy * scale
        return gx, gy

    def apply(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        t_now: float,
        cmd: RocketActuatorCommand,
        pin_fn_total: float,
        pin_z_m: float,
    ) -> RocketActuatorOutput:
        """Advance actuator lag by ``sim_dt``, write ``xfrc_applied``, and update plume."""
        dt = self.contact.sim_dt

        # Automatic pin-touchdown cutoff trigger
        if self.cutoff_time is None and (
            pin_fn_total >= self.act.cutoff_pin_force_kN
            or (pin_z_m < 0.78 and pin_fn_total >= 20.0)
        ):
            self.cutoff_time = float(t_now)

        # Target throttle & gimbal with saturation
        if self.cutoff_time is None:
            t_req = max(0.0, float(cmd.thrust_kN))
            t_cmd = 0.0 if t_req < 0.5 * self.act.min_thrust_kN else float(
                np.clip(t_req, self.act.min_thrust_kN, self.act.max_thrust_kN)
            )
            gx_cmd, gy_cmd = self._clip_gimbal(
                float(cmd.gimbal_x_rad), float(cmd.gimbal_y_rad), self.act.max_gimbal_rad
            )
            rcs_scale = 1.0
        else:
            dt_cut = max(0.0, t_now - self.cutoff_time)
            ramp_t = max(0.0, 1.0 - dt_cut / max(self.act.cutoff_ramp_s, 1e-3))
            t_cmd = self.thrust_state * ramp_t if dt_cut < dt else 0.0
            gx_cmd, gy_cmd = 0.0, 0.0
            rcs_scale = max(0.0, 1.0 - dt_cut / max(self.act.rcs_post_cutoff_s, 1e-3))

        # First-order throttle and TVC servo lag
        if self.cutoff_time is not None:
            dt_cut = max(0.0, t_now - self.cutoff_time)
            if dt_cut >= self.act.cutoff_ramp_s:
                self.thrust_state = 0.0
            else:
                self.thrust_state = max(0.0, self.thrust_state * (1.0 - dt / max(self.act.cutoff_ramp_s - dt_cut + dt, dt)))
        else:
            a_t = min(1.0, dt / max(self.act.throttle_tau_s, dt))
            self.thrust_state += a_t * (t_cmd - self.thrust_state)

        a_g = min(1.0, dt / max(self.act.gimbal_tau_s, dt))
        self.gx_state += a_g * (gx_cmd - self.gx_state)
        self.gy_state += a_g * (gy_cmd - self.gy_state)
        self.gx_state, self.gy_state = self._clip_gimbal(self.gx_state, self.gy_state, self.act.max_gimbal_rad)

        # Stage-B exact 3D thrust vector in body frame
        g_ang = math.hypot(self.gx_state, self.gy_state)
        if g_ang <= 1e-12:
            dir_b = np.array([0.0, 0.0, 1.0], dtype=float)
        else:
            s_scale = math.sin(g_ang) / g_ang
            dir_b = np.array([s_scale * self.gx_state, s_scale * self.gy_state, math.cos(g_ang)], dtype=float)

        thrust_b = self.thrust_state * dir_b
        eng_torque_b = np.cross(self.engine_pos_b, thrust_b)
        rcs_b = np.clip(np.asarray(cmd.rcs_torque_b_kNm, dtype=float), -self.rcs_lim, self.rcs_lim) * rcs_scale
        total_torque_b = eng_torque_b + rcs_b

        # Transform body forces & torques to world frame for MuJoCo xfrc_applied
        fj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rocket_free")
        qadr = int(model.jnt_qposadr[fj_id])
        q_ib = data.qpos[qadr + 3 : qadr + 7]
        R_ib = rotation_matrix_body_to_inertial(q_ib)

        f_world = R_ib @ thrust_b
        m_world = R_ib @ total_torque_b

        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rocket_body")
        data.xfrc_applied[bid, 0:3] = f_world
        data.xfrc_applied[bid, 3:6] = m_world

        # Visual engine plume alpha scales with active thrust
        plume_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rocket_plume")
        if plume_gid >= 0:
            alpha = float(np.clip(self.thrust_state / max(self.mg, 1.0) * 0.72, 0.0, 0.85))
            model.geom_rgba[plume_gid, 3] = alpha if self.thrust_state > 5.0 else 0.0

        out = RocketActuatorOutput(
            thrust_kN=float(self.thrust_state),
            gimbal_x_rad=float(self.gx_state),
            gimbal_y_rad=float(self.gy_state),
            thrust_b_kN=thrust_b,
            engine_torque_b_kNm=eng_torque_b,
            rcs_torque_b_kNm=rcs_b,
            force_world_kN=f_world,
            torque_world_kNm=m_world,
            engine_cutoff=self.cutoff_time is not None,
        )
        self.last_output = out
        return out
