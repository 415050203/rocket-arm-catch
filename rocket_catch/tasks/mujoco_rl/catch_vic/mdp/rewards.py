"""Well-conditioned physical reward function for 3D 6-DOF variable-impedance capture."""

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
    engine_cutoff: bool = False,
    arm_q: np.ndarray | None = None,
    fn_pin_pair: np.ndarray | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute bounded per-control-step dense reward and breakdown dictionary."""
    f_allow = params.contact.allowable_contact_force
    m_yield = params.contact.yield_root_moment
    tau_lim = params.arm.torque_limit
    mg = params.rocket.mass * abs(params.contact.gravity_z)

    # 1. Cooperative lateral corridor alignment (strong during approach/capture, gentle post-cutoff)
    r_align = 0.0
    if arm_q is not None:
        q_mid = 0.5 * float(arm_q[0] + arm_q[1])
        x_station = float(np.clip(pin_pos[0], 4.5, 10.5))
        y_corridor = x_station * math.sin(q_mid)
        lead_s = 0.0 if engine_cutoff else 0.25
        y_target = float(np.clip(pin_pos[1] + lead_s * vel[1], -0.95, 0.95))
        align_err = y_corridor - y_target
        align_scale = 0.20 if engine_cutoff else 1.0
        r_align = -align_scale * weights.corridor_align_weight * min(align_err ** 2, 2.0)

    # 2. Symmetric dual-pin load sharing (prevents one arm taking >600 kN while other is unloaded)
    r_balance = 0.0
    if fn_pin_pair is not None and (float(fn_pin_pair[0]) + float(fn_pin_pair[1])) > 20.0:
        imbalance = abs(float(fn_pin_pair[0]) - float(fn_pin_pair[1])) / f_allow
        r_balance = -weights.pin_balance_weight * min(imbalance ** 2, 2.0)

    # 3. Gentle centering, velocity damping, and 3D attitude stabilization
    r_pos = -weights.pos_y_weight * min(
        float(pin_pos[1]) ** 2 + 0.15 * float(pin_pos[0] - params.rocket.nominal_x) ** 2,
        4.0,
    )
    v_lat_sq = float(vel[0] ** 2 + vel[1] ** 2)
    if engine_cutoff:
        r_vel = -weights.vel_post_weight * min(float(np.dot(vel, vel)), 6.0)
    else:
        r_vel = -weights.vel_lat_weight * min(v_lat_sq, 4.0)

    tilt_rad = math.radians(tilt_deg)
    r_tilt = -weights.tilt_weight * min(tilt_rad ** 2, 0.5)
    r_omega = -weights.ang_vel_weight * min(float(np.dot(omega, omega)), 2.0)

    # 4. Contact force shaping with smooth capped hinge (avoids gradient bombs on outlier spikes)
    f_peak = max(peak_pin_fn, peak_hull_fn)
    f_norm = min(f_peak / f_allow, 2.5)
    f_excess = min(max(0.0, (f_peak - 0.85 * f_allow) / f_allow), 1.5)
    f_redline = min(max(0.0, (f_peak - f_allow) / f_allow), 1.5)
    r_force = (
        -weights.force_norm_weight * (f_norm ** 2)
        - weights.force_excess_weight * (f_excess ** 2 + 1.5 * f_redline ** 2)
    )

    # 5. Structural bending moment safety & elastic vibration suppression
    m_excess = min(max(0.0, (max_moment_kNm - 0.85 * m_yield) / m_yield), 1.5)
    r_moment = -weights.moment_excess_weight * (m_excess ** 2)
    r_vib = -weights.flex_vib_weight * min(flex_qd_norm ** 2, 4.0)

    # 6. Control effort & action smoothness
    r_act = -weights.action_rate_weight * float(np.mean((action - prev_action) ** 2))
    r_tau = -weights.torque_effort_weight * float(np.mean((tau_cmd / tau_lim) ** 2))

    # 7. Settled safe-suspension bonus
    is_settled = (
        pin_pos[2] > 0.60
        and fz_total_kN > 0.70 * mg
        and abs(vel[2]) < 0.25
        and tilt_deg < 8.0
        and f_peak < f_allow
    )
    r_settled = weights.settled_step_bonus if is_settled else 0.0

    raw_total = (
        weights.alive_bonus
        + r_align
        + r_balance
        + r_pos
        + r_vel
        + r_tilt
        + r_omega
        + r_force
        + r_moment
        + r_vib
        + r_act
        + r_tau
        + r_settled
    )
    total = float(np.clip(raw_total, -weights.step_reward_clip, weights.step_reward_clip))
    terms = {
        "r_align": r_align,
        "r_balance": r_balance,
        "r_pos": r_pos,
        "r_vel": r_vel,
        "r_tilt": r_tilt,
        "r_force": r_force,
        "r_moment": r_moment,
        "r_vib": r_vib,
        "r_settled": r_settled,
    }
    return total, terms


def compute_terminal_reward(
    terminated_fail: bool,
    caught: bool,
    safe: bool,
    ep_peak_force_kN: float,
    ep_peak_moment_kNm: float,
    params: SystemParams,
    weights: RewardWeightsCfg,
) -> float:
    """Compute episode-end reward directly aligned with safe-catch & peak-force reduction."""
    if terminated_fail:
        return -weights.failure_terminal_penalty

    f_allow = params.contact.allowable_contact_force
    m_yield = params.contact.yield_root_moment

    if not caught:
        return -0.60 * weights.failure_terminal_penalty

    force_margin = (f_allow - ep_peak_force_kN) / f_allow
    if safe:
        r_term = weights.success_terminal_bonus + weights.peak_margin_bonus * max(0.0, force_margin)
    else:
        over_f = min(max(0.0, (ep_peak_force_kN - f_allow) / f_allow), 1.5)
        over_m = min(max(0.0, (ep_peak_moment_kNm - m_yield) / m_yield), 1.5)
        r_term = 0.25 * weights.success_terminal_bonus - weights.peak_overforce_penalty * (over_f + over_m)
    return float(r_term)
