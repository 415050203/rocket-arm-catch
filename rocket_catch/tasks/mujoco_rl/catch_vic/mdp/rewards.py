"""Physically interpretable reward function for 3D 6-DOF variable-impedance capture."""

from __future__ import annotations

import math

import numpy as np

from rocket_catch.dynamics.params import SystemParams
from rocket_catch.tasks.mujoco_rl.catch_vic.cfg import RewardWeightsCfg


def compute_step_reward(
    pin_pos: np.ndarray,
    vel: np.ndarray,
    tilt_deg: float,
    omega: np.ndarray,
    peak_pin_fn: float,
    peak_hull_fn: float,
    max_moment_kNm: float,
    flex_qd_norm: float,
    fz_total_kN: float,
    tau_cmd: np.ndarray,
    action: np.ndarray,
    prev_action: np.ndarray,
    params: SystemParams,
    weights: RewardWeightsCfg,
) -> tuple[float, dict[str, float]]:
    """Compute per-control-step dense reward and breakdown dictionary."""
    f_allow = params.contact.allowable_contact_force
    m_yield = params.contact.yield_root_moment
    tau_lim = params.arm.torque_limit
    mg = params.rocket.mass * abs(params.contact.gravity_z)

    # 1. Centering, damping & attitude stabilization
    r_pos = -weights.pos_y_weight * (float(pin_pos[1]) ** 2 + 0.15 * float(pin_pos[0] - params.rocket.nominal_x) ** 2)
    r_vel = -weights.vel_weight * float(np.dot(vel, vel))
    tilt_rad = math.radians(tilt_deg)
    r_tilt = -weights.tilt_weight * (tilt_rad ** 2)
    r_omega = -weights.ang_vel_weight * float(np.dot(omega, omega))

    # 2. Contact impact force reduction + sharp excess penalty above 600 kN red line
    f_peak = max(peak_pin_fn, peak_hull_fn)
    f_norm = f_peak / f_allow
    f_excess = max(0.0, (f_peak - 0.85 * f_allow) / f_allow)
    f_redline = max(0.0, (f_peak - f_allow) / f_allow)
    r_force = (
        -weights.force_norm_weight * (f_norm ** 2)
        - weights.force_excess_weight * (f_excess ** 2 + 2.5 * f_redline ** 2)
    )

    # 3. Structural bending moment safety & elastic vibration suppression
    m_excess = max(0.0, (max_moment_kNm - 0.85 * m_yield) / m_yield)
    r_moment = -weights.moment_excess_weight * (m_excess ** 2)
    r_vib = -weights.flex_vib_weight * (flex_qd_norm ** 2)

    # 4. Control effort & action smoothness
    r_act = -weights.action_rate_weight * float(np.mean((action - prev_action) ** 2))
    r_tau = -weights.torque_effort_weight * float(np.mean((tau_cmd / tau_lim) ** 2))

    # 5. Settled safe-suspension bonus (rewarding calm hanging on both arms)
    is_settled = (
        pin_pos[2] > 0.60
        and fz_total_kN > 0.70 * mg
        and abs(vel[2]) < 0.25
        and tilt_deg < 8.0
        and f_peak < f_allow
    )
    r_settled = weights.settled_step_bonus if is_settled else 0.0

    total = weights.alive_bonus + r_pos + r_vel + r_tilt + r_omega + r_force + r_moment + r_vib + r_act + r_tau + r_settled
    terms = {
        "r_pos": r_pos,
        "r_vel": r_vel,
        "r_tilt": r_tilt,
        "r_force": r_force,
        "r_moment": r_moment,
        "r_vib": r_vib,
        "r_settled": r_settled,
    }
    return float(total), terms
