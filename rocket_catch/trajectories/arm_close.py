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
