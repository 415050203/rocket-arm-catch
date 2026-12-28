"""Observation and reward terms for 10-D Joint Coupled Rocket + Catch-Arm PPO."""

from __future__ import annotations

import math

import numpy as np

from rocket_catch.controllers.base import CatchState, CatchTarget
from rocket_catch.dynamics.contact import nominal_pin_touchdown_com_z
from rocket_catch.dynamics.params import SystemParams
from rocket_catch.tasks.mujoco_rl.catch_vic.mdp import (
    compute_observation,
    compute_step_reward,
    compute_terminal_reward,
)
from rocket_catch.tasks.mujoco_rl.coupled_catch.cfg import CoupledCatchEnvCfg

COUPLED_OBS_DIM = 33
COUPLED_ACT_DIM = 10


def compute_coupled_observation(
    state: CatchState,
    target: CatchTarget,
    params: SystemParams,
    t_now: float,
    obs_time_scale_s: float,
    engine_cutoff: bool,
    fz_total_kN: float,
    thrust_kN: float,
    gimbal_rad: np.ndarray,
    closing_active: bool,
) -> np.ndarray:
    """Build 33-D observation extending the 27-D catch state with 6 rocket-arm coupling terms."""
    base_27 = compute_observation(
        state=state,
        target=target,
        params=params,
        t_now=t_now,
        episode_duration_s=obs_time_scale_s,
        engine_cutoff=engine_cutoff,
        fz_total_kN=fz_total_kN,
    )
    z_td_pin = nominal_pin_touchdown_com_z(params.rocket, params.arm) + params.rocket.com_below_pin
    pin_pos = np.asarray(state["rocket_pin_pos"], dtype=float)
    z_clear = (float(pin_pos[2]) - z_td_pin) / 10.0

    arm_q = np.asarray(state["arm_q"], dtype=float)
    q_mid = 0.5 * float(arm_q[0] + arm_q[1])
    x_st = float(np.clip(pin_pos[0], 4.5, 10.5))
    y_corr_err = (x_st * math.sin(q_mid) - float(pin_pos[1])) / 2.0

    act_p = params.rocket_actuator
    extra_6 = np.array(
        [
            float(thrust_kN) / max(act_p.max_thrust_kN, 1.0),
            float(gimbal_rad[0]) / max(act_p.max_gimbal_rad, 1e-3),
            float(gimbal_rad[1]) / max(act_p.max_gimbal_rad, 1e-3),
            float(np.clip(z_clear, -0.5, 2.0)),
            float(np.clip(y_corr_err, -2.0, 2.0)),
            1.0 if closing_active else 0.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([base_27, extra_6]).astype(np.float32)


def compute_coupled_step_reward(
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
    arm_action: np.ndarray,
    prev_arm_action: np.ndarray,
    rocket_residual: np.ndarray,
    params: SystemParams,
    cfg: CoupledCatchEnvCfg,
    engine_cutoff: bool,
    arm_q: np.ndarray,
    fn_pin_pair: np.ndarray,
) -> tuple[float, dict[str, float]]:
    """Compute dense step reward for coupled rocket TVC/RCS + flexible catch-arm control."""
    base_rew, terms = compute_step_reward(
        pin_pos=pin_pos,
        vel=vel,
        tilt_deg=tilt_deg,
        omega=omega,
        peak_pin_fn=peak_pin_fn,
        peak_hull_fn=peak_hull_fn,
        max_moment_kNm=max_moment_kNm,
        flex_qd_norm=flex_qd_norm,
        fz_total_kN=fz_total_kN,
        tau_cmd=tau_cmd,
        action=arm_action,
        prev_action=prev_arm_action,
        params=params,
        weights=cfg.rewards,
        engine_cutoff=engine_cutoff,
        arm_q=arm_q,
        fn_pin_pair=fn_pin_pair,
    )
    z_td_pin = nominal_pin_touchdown_com_z(params.rocket, params.arm) + params.rocket.com_below_pin
    z_clear = max(0.0, float(pin_pos[2]) - z_td_pin)

    # Gentle residual regularization so rocket RL augments rather than fights cascade guidance
    r_rock_act = -cfg.rocket_effort_weight * float(np.mean(rocket_residual ** 2))
    # Encourage clean terminal horizontal & touchdown-speed funnel during high approach
    r_approach = 0.0
    if not engine_cutoff and z_clear > 0.3:
        dx = float(pin_pos[0]) - params.rocket.nominal_x
        dy = float(pin_pos[1]) - params.rocket.nominal_y
        vz_soft = max(0.0, -float(vel[2]) - (0.65 + 0.30 * z_clear))
        r_approach = -cfg.approach_track_weight * min(0.25 * (dx * dx + dy * dy) + vz_soft * vz_soft, 3.0)

    total = float(np.clip(base_rew + r_rock_act + r_approach, -cfg.rewards.step_reward_clip, cfg.rewards.step_reward_clip))
    terms["r_rock_act"] = r_rock_act
    terms["r_approach"] = r_approach
    return total, terms


__all__ = [
    "COUPLED_ACT_DIM",
    "COUPLED_OBS_DIM",
    "compute_coupled_observation",
    "compute_coupled_step_reward",
    "compute_terminal_reward",
]
