"""Rocket-side 6-DOF Cascade Guidance & TVC/RCS Attitude Controller (ported from Stage-C).

Follows Stage-C ``CascadedController6DoF`` directly in ``t-m-s / kN / kN·m`` units:
    1. Outer translational loop closes strictly on booster CoM ``com_pos`` (minimum-phase)
       with overdamped lateral tracking and smooth terminal vertical flare.
    2. Desired inertial thrust vector is rotated to body frame and steered directly by the
       2D TVC gimbal (zero tail-wag-dog phase lag!).
    3. Inner quaternion attitude loop drives the booster upright (``q_des = upright``) with
       Euler gyroscopic feedforward and exact engine-moment compensation allocated to 3-axis RCS.
    4. Supports optional bidirectional corridor coupling once arms initiate closing, plus
       4-D RL residual injection ``[dT, dgx, dgy, dRCS_z]``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from rocket_catch.dynamics.contact import nominal_pin_touchdown_com_z
from rocket_catch.dynamics.params import SystemParams
from rocket_catch.dynamics.rocket_actuators import (
    RocketActuatorCommand,
    normalize_quaternion,
    quaternion_error_body,
    rotation_matrix_body_to_inertial,
)


@dataclass(frozen=True)
class RocketCascadeCfg:
    """Critically damped gains for 30 t / 26 m reusable booster terminal catch guidance."""

    kp_xy: float = 1.15
    """Outer-loop CoM lateral position gain (1/s²)."""
    kd_xy: float = 2.30
    """Outer-loop CoM lateral velocity damping gain (1/s, ζ ≈ 1.07 critically damped)."""
    kd_z: float = 2.40
    """Vertical descent-rate tracking gain (1/s)."""
    vz_touchdown_m_s: float = -0.55
    """Target vertical speed right at pin touchdown (m/s) for ultra-soft <=600 kN impact."""
    vz_approach_max_m_s: float = -2.40
    """Maximum descent speed during high-altitude approach (m/s)."""
    flare_slope_per_s: float = 0.30
    """Linear descent speed vs pin clearance slope ``vz_des = vz_td - slope * z_clear``."""
    # Inner quaternion upright attitude loop (kN·m/rad & kN·m·s/rad)
    k_att_xy: float = 3200.0
    k_rate_xy: float = 3800.0
    k_att_z: float = 300.0
    k_rate_z: float = 400.0
    max_thrust_tilt_deg: float = 8.0
    """Thrust-vector tilt cone limit relative to local vertical (deg)."""
    corridor_blend: float = 0.45
    """Blend weight toward live catch-arm corridor centerline once arms initiate closing."""


class RocketCascadeController:
    """6-DOF booster cascade guidance & TVC/RCS attitude controller for tower capture."""

    def __init__(
        self,
        params: SystemParams,
        cfg: RocketCascadeCfg | None = None,
        coupled_corridor: bool = True,
    ) -> None:
        self.params = params
        self.cfg = cfg or RocketCascadeCfg()
        self.coupled_corridor = bool(coupled_corridor)
        self.z_td_pin = (
            nominal_pin_touchdown_com_z(params.rocket, params.arm) + params.rocket.com_below_pin
        )
        self.inertia = np.array(
            [params.rocket.inertia_xy, params.rocket.inertia_xy, params.rocket.inertia_z],
            dtype=float,
        )
        self.k_att = np.array([self.cfg.k_att_xy, self.cfg.k_att_xy, self.cfg.k_att_z], dtype=float)
        self.k_rate = np.array([self.cfg.k_rate_xy, self.cfg.k_rate_xy, self.cfg.k_rate_z], dtype=float)

    def reset(self) -> None:
        pass

    def compute(
        self,
        pin_pos: np.ndarray,
        vel: np.ndarray,
        quat_ib: np.ndarray,
        omega_b: np.ndarray,
        arm_q: np.ndarray | None = None,
        residual: np.ndarray | None = None,
        closing_active: bool = True,
        com_pos: np.ndarray | None = None,
    ) -> RocketActuatorCommand:
        """Compute 6-DOF rocket TVC + RCS command with optional 4-D RL residual."""
        r = self.params.rocket
        act = self.params.rocket_actuator
        c = self.cfg
        g_vec = np.array([0.0, 0.0, self.params.contact.gravity_z], dtype=float)

        ctrl_xy = np.asarray(pin_pos[:2] if com_pos is None else com_pos[:2], dtype=float)
        z_clear = max(0.0, float(pin_pos[2]) - self.z_td_pin)

        # 1. Target lateral catch point (fixed tower center during open approach;
        #    corridor-coupled once arms initiate closing)
        y_target = float(r.nominal_y)
        if self.coupled_corridor and closing_active and arm_q is not None:
            q_mid = 0.5 * float(arm_q[0] + arm_q[1])
            x_st = float(np.clip(ctrl_xy[0], 4.5, 10.5))
            y_corridor = float(np.clip(x_st * math.sin(q_mid), -1.0, 1.0))
            y_target = (1.0 - c.corridor_blend) * r.nominal_y + c.corridor_blend * y_corridor

        pos_err_xy = np.array([r.nominal_x - float(ctrl_xy[0]), y_target - float(ctrl_xy[1])], dtype=float)
        v_xy = np.asarray(vel[:2], dtype=float)
        a_xy = c.kp_xy * pos_err_xy - c.kd_xy * v_xy

        # 2. Smooth terminal flare descent profile (gentle hover-pause if still off-center near arms)
        vz_des = max(c.vz_approach_max_m_s, c.vz_touchdown_m_s - c.flare_slope_per_s * z_clear)
        lat_err_norm = float(np.linalg.norm(pos_err_xy))
        if 0.9 < z_clear < 2.6 and lat_err_norm > 0.25:
            vz_des = max(vz_des, -0.55)

        a_z = c.kd_z * (vz_des - float(vel[2]))
        a_cmd = np.array([float(a_xy[0]), float(a_xy[1]), float(a_z)], dtype=float)

        # 3. Desired inertial thrust vector & cone clamp (Stage-C exact law)
        f_des = r.mass * (a_cmd - g_vec)
        fn = float(np.linalg.norm(f_des))
        if fn < 1e-6:
            desired_i = np.array([0.0, 0.0, 1.0], dtype=float)
            thrust_cmd = 0.0
        else:
            desired_i = f_des / fn
            max_tilt = math.radians(c.max_thrust_tilt_deg)
            tilt = math.acos(float(np.clip(desired_i[2], -1.0, 1.0)))
            if tilt > max_tilt:
                h = desired_i[:2]
                hn = float(np.linalg.norm(h))
                desired_i = (
                    np.array([math.sin(max_tilt) * h[0] / hn, math.sin(max_tilt) * h[1] / hn, math.cos(max_tilt)])
                    if hn > 1e-12
                    else np.array([0.0, 0.0, 1.0])
                )
            thrust_cmd = float(np.clip(float(np.dot(f_des, desired_i)), act.min_thrust_kN, act.max_thrust_kN))

        # 4. Direct TVC gimbal steering in body frame (zero tail-wag-dog phase lag!)
        q_cur = normalize_quaternion(quat_ib)
        R_ib = rotation_matrix_body_to_inertial(q_cur)
        desired_b = R_ib.T @ desired_i
        gx_cmd = math.atan2(float(desired_b[0]), max(float(desired_b[2]), 1e-6))
        gy_cmd = math.atan2(float(desired_b[1]), max(float(desired_b[2]), 1e-6))
        g_mag = math.hypot(gx_cmd, gy_cmd)
        if g_mag > act.max_gimbal_rad:
            s = act.max_gimbal_rad / g_mag
            gx_cmd *= s
            gy_cmd *= s

        # 5. Inner-loop upright quaternion attitude stabilization + TVC moment compensation via RCS
        q_des = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        e_q = quaternion_error_body(q_cur, q_des)
        w = np.asarray(omega_b, dtype=float)
        m_req = self.k_att * e_q - self.k_rate * w + np.cross(w, self.inertia * w)

        # Optional 4-D RL residual injection (surgical authority stacked on Stage-C cascade)
        if residual is not None:
            res = np.clip(np.asarray(residual, dtype=float), -1.0, 1.0)
            thrust_cmd = float(np.clip(thrust_cmd + res[0] * 55.0, act.min_thrust_kN, act.max_thrust_kN))
            gx_cmd += float(res[1]) * math.radians(2.0)
            gy_cmd += float(res[2]) * math.radians(2.0)
            g_mag2 = math.hypot(gx_cmd, gy_cmd)
            if g_mag2 > act.max_gimbal_rad:
                s2 = act.max_gimbal_rad / g_mag2
                gx_cmd *= s2
                gy_cmd *= s2
            m_req[2] += float(res[3]) * 50.0

        # Realized TVC engine moment -> exact RCS feed-forward compensation
        g_ang = math.hypot(gx_cmd, gy_cmd)
        if g_ang <= 1e-12:
            t_b_prov = np.array([0.0, 0.0, thrust_cmd], dtype=float)
        else:
            sc = math.sin(g_ang) / g_ang
            t_b_prov = thrust_cmd * np.array([sc * gx_cmd, sc * gy_cmd, math.cos(g_ang)], dtype=float)
        m_eng_prov = np.cross(np.asarray(act.engine_pos_b_m, dtype=float), t_b_prov)
        rcs_lim = np.asarray(act.max_rcs_torque_kNm, dtype=float)
        rcs_cmd = np.clip(m_req - m_eng_prov, -rcs_lim, rcs_lim)

        return RocketActuatorCommand(
            thrust_kN=thrust_cmd,
            gimbal_x_rad=gx_cmd,
            gimbal_y_rad=gy_cmd,
            rcs_torque_b_kNm=(float(rcs_cmd[0]), float(rcs_cmd[1]), float(rcs_cmd[2])),
        )
