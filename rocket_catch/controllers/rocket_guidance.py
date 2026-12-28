"""Rocket-side 6-DOF Cascade Guidance & TVC/RCS Attitude Controller (adapted from Stage-C).

Implements outer position/velocity guidance -> tilt-to-translate attitude shaping ->
quaternion PD + Euler gyroscopic feedforward -> primary TVC gimbal + overflow/yaw RCS
control allocation, with optional bidirectional catch-arm corridor coupling and RL
residual injection.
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
    quaternion_from_z_axis_and_yaw,
)


@dataclass(frozen=True)
class RocketCascadeCfg:
    """Tuning gains for 30 t / 26 m reusable booster terminal catch guidance."""

    kp_xy: float = 0.55
    """Outer-loop lateral position gain (1/s²)."""
    kd_xy: float = 1.45
    """Outer-loop lateral velocity damping gain (1/s)."""
    kd_z: float = 2.20
    """Vertical descent-rate tracking gain (1/s)."""
    # Smooth terminal descent profile: flares from high-altitude approach to soft touchdown
    vz_touchdown_m_s: float = -0.55
    """Target vertical speed right at pin touchdown (m/s) for ultra-soft <=600 kN impact."""
    vz_approach_max_m_s: float = -2.20
    """Maximum descent speed during high-altitude approach (m/s)."""
    flare_slope_per_s: float = 0.30
    """Linear descent speed vs pin clearance slope ``vz_des = vz_td - slope * z_clear``."""
    # Attitude inner loop (body-frame torque gains in kN·m/rad & kN·m·s/rad)
    k_att_xy: float = 1800.0
    k_rate_xy: float = 2600.0
    k_att_z: float = 220.0
    k_rate_z: float = 320.0
    max_tilt_approach_deg: float = 10.0
    """Maximum commanded tilt during approach to translate laterally into the corridor."""
    upright_blend_z_m: float = 1.80
    """Pin clearance below which commanded tilt blends smoothly to 0 deg upright."""
    # Bidirectional rocket-arm coupling
    corridor_blend: float = 0.50
    """Blend weight toward live catch-arm corridor centerline (0 = blind nominal, 0.5 = coupled)."""
    hold_hover_until_close_rad: float = 0.14
    """If arm opening exceeds this clearance while pin is close, gently slow descent."""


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
        self.lever_z = abs(float(params.rocket_actuator.engine_pos_b_m[2]))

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
    ) -> RocketActuatorCommand:
        """Compute 6-DOF rocket TVC + RCS command with optional 4-D RL residual.

        Args:
            pin_pos: World position of booster top catch-pin center ``(3,)`` (m).
            vel: Booster CoM world velocity ``(3,)`` (m/s).
            quat_ib: Scalar-first quaternion ``[w, x, y, z]`` mapping body -> world.
            omega_b: Body-frame angular velocity ``(3,)`` (rad/s).
            arm_q: Optional current catch-arm root angles ``[top, bot]`` (rad) for coupling.
            residual: Optional 4-D normalized RL residual ``[dT, dgx, dgy, drcs_z] in [-1, 1]^4``.
        """
        r = self.params.rocket
        act = self.params.rocket_actuator
        c = self.cfg
        g_vec = np.array([0.0, 0.0, self.params.contact.gravity_z], dtype=float)

        z_clear = max(0.0, float(pin_pos[2]) - self.z_td_pin)

        # 1. Target lateral catch point (optionally coupled to live arm corridor centerline)
        y_target = float(r.nominal_y)
        if self.coupled_corridor and arm_q is not None:
            q_mid = 0.5 * float(arm_q[0] + arm_q[1])
            x_st = float(np.clip(pin_pos[0], 4.5, 10.5))
            y_corridor = float(np.clip(x_st * math.sin(q_mid), -1.2, 1.2))
            y_target = (1.0 - c.corridor_blend) * r.nominal_y + c.corridor_blend * y_corridor

        pos_err_xy = np.array([r.nominal_x - float(pin_pos[0]), y_target - float(pin_pos[1])], dtype=float)
        a_xy = c.kp_xy * pos_err_xy - c.kd_xy * np.asarray(vel[:2], dtype=float)

        # 2. Smooth terminal flare descent speed profile
        vz_des = max(c.vz_approach_max_m_s, c.vz_touchdown_m_s - c.flare_slope_per_s * z_clear)
        # Coupled waiting: if booster is close vertically but lateral error is still large, slow descent
        lat_err_norm = float(np.linalg.norm(pos_err_xy))
        if self.coupled_corridor and z_clear < 2.2 and lat_err_norm > 0.65:
            vz_des = max(vz_des, -0.35)

        a_z = c.kd_z * (vz_des - float(vel[2]))
        a_cmd = np.array([float(a_xy[0]), float(a_xy[1]), float(a_z)], dtype=float)

        # 3. Desired world thrust vector & altitude-blended upright tilt cone
        f_des = r.mass * (a_cmd - g_vec)
        fn = float(np.linalg.norm(f_des))
        if fn < 1e-6:
            z_des_world = np.array([0.0, 0.0, 1.0], dtype=float)
            thrust_cmd = 0.0
        else:
            z_des_world = f_des / fn
            # Smoothly taper allowed tilt to 0 deg near touchdown so pins land level
            upright_frac = float(np.clip((z_clear - 0.35) / max(c.upright_blend_z_m, 0.2), 0.0, 1.0))
            max_tilt = math.radians(c.max_tilt_approach_deg) * upright_frac
            tilt = math.acos(float(np.clip(z_des_world[2], -1.0, 1.0)))
            if tilt > max_tilt:
                h = z_des_world[:2]
                hn = float(np.linalg.norm(h))
                if hn > 1e-12 and max_tilt > 1e-6:
                    z_des_world = np.array(
                        [math.sin(max_tilt) * h[0] / hn, math.sin(max_tilt) * h[1] / hn, math.cos(max_tilt)],
                        dtype=float,
                    )
                else:
                    z_des_world = np.array([0.0, 0.0, 1.0], dtype=float)
            thrust_cmd = float(np.clip(float(np.dot(f_des, z_des_world)), act.min_thrust_kN, act.max_thrust_kN))

        # 4. Inner-loop quaternion attitude stabilization + Euler gyroscopic feedforward
        q_cur = normalize_quaternion(quat_ib)
        q_des = quaternion_from_z_axis_and_yaw(z_des_world, yaw_rad=0.0)
        e_q = quaternion_error_body(q_cur, q_des)
        w = np.asarray(omega_b, dtype=float)
        gyro_ff = np.cross(w, self.inertia * w)
        m_req = self.k_att * e_q - self.k_rate * w + gyro_ff

        # 5. Primary TVC gimbal allocation for pitch/roll + overflow & yaw allocation to RCS
        # Since r_T = (0, 0, -L_z), M_eng = r_T x T_B = (+L_z * T_y, -L_z * T_x, 0)
        t_eff = max(thrust_cmd, act.min_thrust_kN)
        tx_req = -float(m_req[1]) / max(self.lever_z, 1.0)
        ty_req = float(m_req[0]) / max(self.lever_z, 1.0)
        gx_cmd = math.atan2(tx_req, t_eff)
        gy_cmd = math.atan2(ty_req, t_eff)
        g_mag = math.hypot(gx_cmd, gy_cmd)
        if g_mag > act.max_gimbal_rad:
            s = act.max_gimbal_rad / g_mag
            gx_cmd *= s
            gy_cmd *= s

        # Compute realized engine torque to determine exact RCS overflow + yaw
        g_ang = math.hypot(gx_cmd, gy_cmd)
        if g_ang <= 1e-12:
            t_b_prov = np.array([0.0, 0.0, thrust_cmd], dtype=float)
        else:
            sc = math.sin(g_ang) / g_ang
            t_b_prov = thrust_cmd * np.array([sc * gx_cmd, sc * gy_cmd, math.cos(g_ang)], dtype=float)
        m_eng_prov = np.cross(np.asarray(act.engine_pos_b_m, dtype=float), t_b_prov)
        rcs_cmd = m_req - m_eng_prov

        # 6. Optional 4-D RL residual injection (stacked safely on top of cascade baseline)
        if residual is not None:
            res = np.clip(np.asarray(residual, dtype=float), -1.0, 1.0)
            thrust_cmd = float(np.clip(thrust_cmd + res[0] * 85.0, act.min_thrust_kN, act.max_thrust_kN))
            gx_cmd += float(res[1]) * math.radians(3.0)
            gy_cmd += float(res[2]) * math.radians(3.0)
            g_mag2 = math.hypot(gx_cmd, gy_cmd)
            if g_mag2 > act.max_gimbal_rad:
                s2 = act.max_gimbal_rad / g_mag2
                gx_cmd *= s2
                gy_cmd *= s2
            rcs_cmd[2] += float(res[3]) * 60.0

        rcs_lim = np.asarray(act.max_rcs_torque_kNm, dtype=float)
        rcs_cmd = np.clip(rcs_cmd, -rcs_lim, rcs_lim)

        return RocketActuatorCommand(
            thrust_kN=thrust_cmd,
            gimbal_x_rad=gx_cmd,
            gimbal_y_rad=gy_cmd,
            rcs_torque_b_kNm=(float(rcs_cmd[0]), float(rcs_cmd[1]), float(rcs_cmd[2])),
        )
