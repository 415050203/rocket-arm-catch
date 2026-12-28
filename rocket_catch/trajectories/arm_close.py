"""Smooth quintic arm-closing and fixed-corridor reference trajectories."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from rocket_catch.controllers.base import CatchTarget
from rocket_catch.trajectories.base import BaseTrajectory


@dataclass
class QuinticCloseTrajectory(BaseTrajectory):
    """C2-continuous quintic polynomial closing trajectory for symmetric dual arms."""

    q_open_top: float
    """Initial open root angle of the top (+Y) arm (rad)."""
    q_close_top: float
    """Target closed root angle of the top (+Y) arm (rad)."""
    duration_s: float = 1.10
    """Closing duration T_close (s)."""

    @classmethod
    def from_degrees(
        cls,
        open_angle_deg: float,
        nominal_close_angle_rad: float,
        corridor_clearance_deg: float = 0.80,
        duration_s: float = 1.10,
    ) -> QuinticCloseTrajectory:
        """Construct symmetric quintic closing schedule from angle specs."""
        return cls(
            q_open_top=math.radians(open_angle_deg),
            q_close_top=nominal_close_angle_rad + math.radians(corridor_clearance_deg),
            duration_s=duration_s,
        )

    def sample(self, t: float) -> CatchTarget:
        """Sample symmetric ``[top, bot]`` target angle, velocity, and acceleration."""
        if t <= 0.0:
            qt, qdt, qddt = self.q_open_top, 0.0, 0.0
        elif t >= self.duration_s:
            qt, qdt, qddt = self.q_close_top, 0.0, 0.0
        else:
            s = t / self.duration_s
            dq = self.q_close_top - self.q_open_top
            poly = 10.0 * s ** 3 - 15.0 * s ** 4 + 6.0 * s ** 5
            dpoly = (30.0 * s ** 2 - 60.0 * s ** 3 + 30.0 * s ** 4) / self.duration_s
            ddpoly = (60.0 * s - 180.0 * s ** 2 + 120.0 * s ** 3) / (self.duration_s ** 2)
            qt = self.q_open_top + dq * poly
            qdt = dq * dpoly
            qddt = dq * ddpoly

        return {
            "arm_q": np.array([qt, -qt], dtype=float),
            "arm_qd": np.array([qdt, -qdt], dtype=float),
            "arm_qdd": np.array([qddt, -qddt], dtype=float),
        }


@dataclass
class HoldCorridorTrajectory(BaseTrajectory):
    """Constant symmetric corridor holding trajectory (zero velocity/acceleration)."""

    q_hold_top: float
    """Constant top (+Y) arm root angle (rad)."""

    def sample(self, t: float) -> CatchTarget:
        del t
        return {
            "arm_q": np.array([self.q_hold_top, -self.q_hold_top], dtype=float),
            "arm_qd": np.zeros(2, dtype=float),
            "arm_qdd": np.zeros(2, dtype=float),
        }


def _hermite_quintic(
    t_rel: float, T: float, q0: float, qd0: float, q1: float
) -> tuple[float, float, float]:
    """C2-smooth quintic connecting ``(q0, qd0, 0)`` at ``t=0`` to ``(q1, 0, 0)`` at ``t=T``."""
    if t_rel <= 0.0:
        return q0, qd0, 0.0
    if t_rel >= T:
        return q1, 0.0, 0.0
    s = t_rel / T
    # Standard Hermite-quintic with qdd0 = qd1 = qdd1 = 0
    dq = q1 - q0
    v0 = qd0 * T
    c3 = 10.0 * dq - 6.0 * v0
    c4 = -15.0 * dq + 8.0 * v0
    c5 = 6.0 * dq - 3.0 * v0
    q = q0 + v0 * s + c3 * s ** 3 + c4 * s ** 4 + c5 * s ** 5
    qd = (v0 + 3.0 * c3 * s ** 2 + 4.0 * c4 * s ** 3 + 5.0 * c5 * s ** 4) / T
    qdd = (6.0 * c3 * s + 12.0 * c4 * s ** 2 + 20.0 * c5 * s ** 3) / (T ** 2)
    return q, qd, qdd


class TwoStageMechazillaPlanner:
    """Physically realistic low-speed two-stage hydraulic Mechazilla arm closing planner.

    Eliminates fast sideways arm-to-hull slap by separating high-altitude approach into:
      * **Stage 1 (Wide-open wait)**: Hold wide-open corridor (e.g. ``22°``) while booster is high.
      * **Stage 2 (Calm hydraulic pre-close)**: Smoothly glide from ``22°`` to a generous
        ``5.5°`` standoff buffer (``±0.72 m`` clear of hull) over ``2.2 s`` (peak tip speed ~1.8 m/s).
      * **Stage 3 (Ultra-gentle final capture close)**: Once booster is vertically close and
        laterally centered (``t_go <= 1.75 s``, ``|y| <= 0.35 m``), softly close the remaining
        ``4.75°`` over ``1.40 s`` (peak sideways speed ``< 0.8 m/s``, zero velocity at catch!).
    """

    def __init__(
        self,
        open_angle_deg: float,
        nominal_close_angle_rad: float,
        corridor_clearance_deg: float = 0.75,
        standoff_clearance_deg: float = 5.50,
        preclose_duration_s: float = 2.00,
        final_duration_s: float = 1.25,
        terminal_duration_s: float = 1.12,
        close_trigger_clearance_m: float = 2.10,
    ) -> None:
        self.q_open = math.radians(open_angle_deg)
        self.q_close = float(nominal_close_angle_rad) + math.radians(corridor_clearance_deg)
        self.q_standoff = float(nominal_close_angle_rad) + math.radians(standoff_clearance_deg)
        # Only high-altitude wide-open approach (>=17 deg) uses two-stage pre-close;
        # standard 1.2 m terminal window (14 deg) closes directly in one smooth S-curve.
        self.use_two_stage = float(open_angle_deg) >= 17.0
        self.preclose_duration_s = float(preclose_duration_s)
        self.final_duration_s = float(final_duration_s)
        self.terminal_duration_s = float(terminal_duration_s)
        self.close_trigger_clearance_m = float(close_trigger_clearance_m)
        self.reset()

    def reset(self) -> None:
        self.t_preclose_start: float | None = None
        self.t_final_start: float | None = None
        self._final_q0: float = self.q_open
        self._final_qd0: float = 0.0
        self._final_dur: float = self.final_duration_s
        self._last_q: float = self.q_open
        self._last_qd: float = 0.0

    @property
    def final_closing_active(self) -> bool:
        return self.t_final_start is not None

    def sample(
        self,
        t_now: float,
        z_clear: float,
        y_pin: float,
        vy: float,
        vz: float,
    ) -> CatchTarget:
        v_down = max(-float(vz), 0.45)
        t_go = max(0.0, float(z_clear)) / v_down

        # Stage 2 trigger (high-altitude calm pre-close to 5.5 deg standoff buffer)
        if self.use_two_stage and self.t_preclose_start is None and self.t_final_start is None:
            if (z_clear <= 4.40 and abs(y_pin) <= 1.15) or (z_clear <= 2.60):
                self.t_preclose_start = t_now

        # Evaluate Stage 1 / Stage 2 reference before checking Stage 3 trigger
        if self.t_final_start is None:
            if self.t_preclose_start is not None:
                qt, qdt, qddt = _hermite_quintic(
                    t_now - self.t_preclose_start,
                    self.preclose_duration_s,
                    self.q_open,
                    0.0,
                    self.q_standoff,
                )
            else:
                qt, qdt, qddt = self.q_open, 0.0, 0.0

            # Stage 3 trigger (ultra-gentle final capture close)
            if self.use_two_stage:
                lat_ready = (abs(y_pin) <= 0.40) and (abs(vy) <= 0.65)
                trigger_final = (
                    (t_go <= 2.15 and z_clear <= self.close_trigger_clearance_m and lat_ready)
                    or (z_clear <= 1.05)
                )
            else:
                # 1.2 m terminal window starts close to rail -> start smooth closing immediately
                trigger_final = (t_go <= 1.80 and z_clear <= 1.80) or (z_clear <= 1.40)

            if trigger_final:
                self.t_final_start = t_now
                self._final_q0 = qt
                self._final_qd0 = qdt
                if self.use_two_stage:
                    span_ratio = abs(qt - self.q_close) / max(abs(self.q_standoff - self.q_close), 1e-4)
                    self._final_dur = float(np.clip(self.final_duration_s * max(1.0, span_ratio ** 0.45), 1.05, 1.55))
                else:
                    self._final_dur = self.terminal_duration_s

        if self.t_final_start is not None:
            qt, qdt, qddt = _hermite_quintic(
                t_now - self.t_final_start,
                self._final_dur,
                self._final_q0,
                self._final_qd0,
                self.q_close,
            )

        self._last_q = qt
        self._last_qd = qdt
        return {
            "arm_q": np.array([qt, -qt], dtype=float),
            "arm_qd": np.array([qdt, -qdt], dtype=float),
            "arm_qdd": np.array([qddt, -qddt], dtype=float),
        }
