"""Termination and success predicates for 3D 6-DOF rocket capture episodes."""

from __future__ import annotations

import numpy as np

from rocket_catch.dynamics.params import SystemParams
from rocket_catch.tasks.mujoco_rl.catch_vic.cfg import CatchVICEnvCfg


def check_termination(
    pin_pos: np.ndarray,
    tilt_deg: float,
    max_moment_kNm: float,
    t_now: float,
    cfg: CatchVICEnvCfg,
) -> tuple[bool, bool, str]:
    """Check failure termination and horizon truncation.

    Returns:
        Tuple ``(terminated_fail, truncated_timeout, reason)``.
    """
    if float(pin_pos[2]) < cfg.min_pin_z_m:
        return True, False, "dropped_below_arms"
    if tilt_deg > cfg.max_tilt_deg:
        return True, False, "excessive_tilt"
    if not (cfg.min_rocket_x_m <= float(pin_pos[0]) <= cfg.max_rocket_x_m):
        return True, False, "escaped_capture_window"
    if max_moment_kNm > cfg.catastrophic_moment_kNm:
        return True, False, "structural_yield_failure"
    if t_now >= cfg.episode_duration_s - 1e-6:
        return False, True, "time_limit"
    return False, False, ""


def evaluate_catch_success(
    pin_pos: np.ndarray,
    vel: np.ndarray,
    tilt_deg: float,
    fz_total_kN: float,
    ep_peak_force_kN: float,
    ep_peak_moment_kNm: float,
    params: SystemParams,
) -> tuple[bool, bool]:
    """Evaluate mechanical catch success and strict safety-envelope success.

    Returns:
        Tuple ``(caught_mechanically, caught_safely)`` where ``caught_safely`` also
        enforces ``ep_peak_force <= F_allow (600 kN)`` and ``ep_peak_moment <= M_yield``.
    """
    mg = params.rocket.mass * abs(params.contact.gravity_z)
    caught = (
        float(pin_pos[2]) > 0.50
        and tilt_deg < 15.0
        and fz_total_kN > 0.65 * mg
        and abs(float(vel[2])) < 0.55
        and float(np.linalg.norm(vel)) < 1.25
    )
    safe = (
        caught
        and ep_peak_force_kN <= params.contact.allowable_contact_force
        and ep_peak_moment_kNm <= params.contact.yield_root_moment
    )
    return bool(caught), bool(safe)
