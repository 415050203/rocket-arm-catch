"""Time-parameterized catch-arm reference trajectories."""

from __future__ import annotations

from rocket_catch.trajectories.arm_close import HoldCorridorTrajectory, QuinticCloseTrajectory
from rocket_catch.trajectories.base import BaseTrajectory

__all__ = [
    "BaseTrajectory",
    "HoldCorridorTrajectory",
    "QuinticCloseTrajectory",
]
