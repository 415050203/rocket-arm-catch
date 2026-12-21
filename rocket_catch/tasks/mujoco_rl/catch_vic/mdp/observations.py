"""Observation & action-mapping functions shared identically by RL training and deployment."""

from __future__ import annotations

import math

import numpy as np

from rocket_catch.controllers.base import CatchState, CatchTarget
from rocket_catch.dynamics.params import SystemParams
from rocket_catch.tasks.mujoco_rl.catch_vic.cfg import ActionMappingCfg

OBS_DIM = 27
ACT_DIM = 6


def compute_observation(
    state: CatchState,
    target: CatchTarget,
    params: SystemParams,
    t_now: float,
    episode_duration_s: float,
    engine_cutoff: bool,
    fz_total_kN: float,
) -> np.ndarray:
    """Build normalized 27-D physical observation vector for PPO policy.

    Layout (27 floats):
        [0:3]   Booster pin-center relative position ``(x - x_nom, y, z_pin - 0.95)`` (m)
        [3:6]   Booster linear velocity ``(vx, vy, vz)`` (m/s)
        [6:9]   Booster attitude ``(roll, pitch, yaw)`` (rad)
        [9:12]  Booster angular velocity ``(wx, wy, wz)`` (rad/s)
        [12:14] Root arm angle tracking error ``arm_q - q_target`` (rad)
        [14:16] Root arm angular velocity ``arm_qd`` (rad/s)
        [16:18] Root horizontal elastic deflection ``flex_q[:, 0]`` (rad, scaled x10)
        [18:20] Root horizontal elastic bending rate ``flex_qd[:, 0]`` (rad/s)
        [20:22] Lateral hull contact normal forces ``fn_hull / F_allow``
        [22:24] Vertical catch-pin contact normal forces ``fn_pin / F_allow``
        [24]    Normalized episode phase ``t / T_ep``
        [25]    Engine cutoff flag (0.0 before touchdown, 1.0 after)
        [26]    Normalized total vertical support load ``fz_total / (m*g)``
    """
    r = params.rocket
    f_allow = max(params.contact.allowable_contact_force, 1.0)
    mg = max(r.mass * abs(params.contact.gravity_z), 1.0)

    pos = np.asarray(state["rocket_pos"], dtype=float)
    pin_pos = np.asarray(state.get("rocket_pin_pos", pos + np.array([0.0, 0.0, r.com_below_pin])), dtype=float)
    vel = np.asarray(state["rocket_vel"], dtype=float)
    euler_rad = np.radians(np.asarray(state["rocket_euler_deg"], dtype=float))
    omega = np.asarray(state["rocket_omega"], dtype=float)

    arm_q_err = np.asarray(state["arm_q"], dtype=float) - np.asarray(target["arm_q"], dtype=float)
    arm_qd = np.asarray(state["arm_qd"], dtype=float)

    flex_q0 = np.asarray(state["arm_flex_q"], dtype=float)[:, 0] if "arm_flex_q" in state else np.zeros(2)
    flex_qd0 = np.asarray(state["arm_flex_qd"], dtype=float)[:, 0] if "arm_flex_qd" in state else np.zeros(2)

    fn_hull = np.asarray(state.get("contact_fn_hull", np.zeros(2)), dtype=float) / f_allow
    fn_pin = np.asarray(state.get("contact_fn_pin", np.zeros(2)), dtype=float) / f_allow

    obs = np.concatenate(
        [
            np.array([pin_pos[0] - r.nominal_x, pin_pos[1], pin_pos[2] - 0.95], dtype=float),
            vel,
            euler_rad,
            omega,
            arm_q_err,
            arm_qd,
            10.0 * flex_q0,
            flex_qd0,
            fn_hull,
            fn_pin,
            np.array(
                [
                    np.clip(t_now / max(episode_duration_s, 1e-3), 0.0, 1.0),
                    1.0 if engine_cutoff else 0.0,
                    fz_total_kN / mg,
                ],
                dtype=float,
            ),
        ]
    )
    return obs.astype(np.float32)


def decode_vic_action(
    action: np.ndarray, cfg: ActionMappingCfg
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode normalized action ``a in [-1, 1]^6`` into ``(K_d[2], B_d[2], delta_q_bias[2])``.

    * ``a[0:2]`` -> per-arm virtual stiffness ``K_d`` (log-linear, ``a=0`` -> geometric midpoint)
    * ``a[2:4]`` -> per-arm virtual damping ``B_d`` (log-linear, ``a=0`` -> geometric midpoint)
    * ``a[4]``   -> common-mode lateral corridor shift ``q_shift`` (both arms slew together
      to track rocket lateral drift without widening the catch gap)
    * ``a[5]``   -> differential-mode grasp gap adjustment ``q_gap`` (tightly bounded to
      prevent accidental pin slip-off)
    """
    a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
    u_k = 0.5 * (a[0:2] + 1.0)
    u_b = 0.5 * (a[2:4] + 1.0)
    k_d = np.exp(math.log(cfg.k_d_min) + u_k * (math.log(cfg.k_d_max) - math.log(cfg.k_d_min)))
    b_d = np.exp(math.log(cfg.b_d_min) + u_b * (math.log(cfg.b_d_max) - math.log(cfg.b_d_min)))
    q_shift = float(a[4]) * cfg.shift_max_rad
    q_gap = float(a[5]) * cfg.gap_max_rad
    bias = np.array([q_shift + q_gap, q_shift - q_gap], dtype=float)
    return k_d, b_d, bias
