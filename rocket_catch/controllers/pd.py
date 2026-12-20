"""Level 1 Controller: Torque-limited root PD servo."""

from __future__ import annotations

import numpy as np

from rocket_catch.controllers.base import CatchState, CatchTarget, ControllerBase
from rocket_catch.dynamics.params import SystemParams


class RootPDController(ControllerBase):
    """Joint-space PD position/velocity servo on the dual root slewing hinges."""

    def __init__(
        self,
        params: SystemParams,
        kp: float | None = None,
        kd: float | None = None,
    ) -> None:
        super().__init__(params)
        self.kp = params.pd_kp if kp is None else float(kp)
        self.kd = params.pd_kd if kd is None else float(kd)

    def reset(self) -> None:
        self.target = {}

    def update(self, target: CatchTarget, state: CatchState) -> np.ndarray:
        """Compute torque-limited PD command ``[tau_top, tau_bot]`` (kN·m)."""
        self.target = target
        q_err = target["arm_q"] - state["arm_q"]
        qd_err = target["arm_qd"] - state["arm_qd"]
        tau = self.kp * q_err + self.kd * qd_err
        lim = self.params.arm.torque_limit
        return np.clip(tau, -lim, lim)
