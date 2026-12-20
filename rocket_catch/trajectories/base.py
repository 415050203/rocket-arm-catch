"""Abstract base class for time-parameterized catch-arm reference trajectories."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rocket_catch.controllers.base import CatchTarget


class BaseTrajectory(ABC):
    """Abstract base class returning ``CatchTarget`` dictionaries at time ``t``."""

    @abstractmethod
    def sample(self, t: float) -> CatchTarget:
        """Sample desired arm angles, angular velocities, and accelerations at ``t`` (s)."""
        ...
