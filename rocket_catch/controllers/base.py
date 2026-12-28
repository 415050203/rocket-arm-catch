"""Base controller interfaces and dict-based state/target schemas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, TypedDict

import numpy as np

if TYPE_CHECKING:
    from rocket_catch.dynamics.params import SystemParams


class CatchState(TypedDict, total=False):
    """Measured state dictionary passed to catch-arm controllers."""

    t: float
    """Simulation time (s)."""
    arm_q: np.ndarray
    """Root drive joint angles ``[top, bot]`` (rad)."""
    arm_qd: np.ndarray
    """Root drive angular velocities ``[top, bot]`` (rad/s)."""
    arm_flex_q: np.ndarray
    """Optional elastic bending angles (rad), shape ``(2, N)``."""
    arm_flex_qd: np.ndarray
    """Optional elastic bending rates (rad/s), shape ``(2, N)``."""
    contact_torque_z: np.ndarray
    """External horizontal contact torque on each arm about root Z ``[top, bot]`` (kN·m)."""
    contact_fn_hull: np.ndarray
    """Lateral hull contact normal forces ``[top, bot]`` (kN)."""
    contact_fn_pin: np.ndarray
    """Vertical catch-pin contact normal forces ``[top, bot]`` (kN)."""
    rocket_pos: np.ndarray
    """Booster CoM world position ``(3,)`` (m)."""
    rocket_pin_pos: np.ndarray
    """Booster top catch-pin center world position ``(3,)`` (m)."""
    rocket_quat: np.ndarray
    """Booster scalar-first attitude quaternion ``[w, x, y, z]``."""
    rocket_vel: np.ndarray
    """Booster CoM world velocity ``(3,)`` (m/s)."""
    rocket_euler_deg: np.ndarray
    """Booster XYZ Euler angles ``(3,)`` (deg)."""
    rocket_omega: np.ndarray
    """Booster angular velocity ``(3,)`` (rad/s)."""
    engine_cutoff: bool
    """Whether landing engine cutoff has occurred."""
    fz_total: float
    """Total vertical support force carried by both arms (kN)."""
    rocket_thrust_kN: float
    """Current realized main-engine thrust magnitude (kN)."""
    rocket_gimbal_rad: np.ndarray
    """Current realized 2D TVC gimbal angles ``[gx, gy]`` (rad)."""


class CatchTarget(TypedDict, total=False):
    """Desired trajectory reference dictionary."""

    arm_q: np.ndarray
    """Desired root drive angles ``[top, bot]`` (rad)."""
    arm_qd: np.ndarray
    """Desired root drive angular velocities ``[top, bot]`` (rad/s)."""
    arm_qdd: np.ndarray
    """Desired root drive angular accelerations ``[top, bot]`` (rad/s²)."""
    k_d: np.ndarray
    """Optional active virtual rotational stiffness ``[top, bot]`` (kN·m/rad)."""
    b_d: np.ndarray
    """Optional active virtual rotational damping ``[top, bot]`` (kN·m·s/rad)."""
    delta_q_bias: np.ndarray
    """Optional active compliant angle bias ``[top, bot]`` (rad)."""


class ControllerBase(ABC):
    """Abstract base class for catch-arm controllers (Level 1 PD, Level 2 Impedance, Level 3 RL)."""

    def __init__(self, params: SystemParams) -> None:
        self.params = params
        self.target: CatchTarget = {}

    @abstractmethod
    def update(self, target: CatchTarget, state: CatchState) -> np.ndarray:
        """Compute saturated root actuator torques ``[tau_top, tau_bot]`` (kN·m)."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """Reset any internal controller memory/filter states."""
        ...
