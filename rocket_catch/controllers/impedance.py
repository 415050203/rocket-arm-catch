"""Level 2 Controller: Contact-torque admittance/impedance compliant control + flex damping."""

from __future__ import annotations

import numpy as np

from rocket_catch.controllers.base import CatchState, CatchTarget, ControllerBase
from rocket_catch.dynamics.params import SystemParams


class AdmittanceImpedanceController(ControllerBase):
    """Outer-loop rotational admittance filter + inner-loop PD servo + flex-rate damping.

    Admittance outer loop for each arm (top, bot):
        ``M_d * ddot(delta_q) + B_d * dot(delta_q) + K_d * delta_q = tau_contact_z``
    so when the rocket pushes outward on an arm, the compliant reference
    ``q_r = q_d + delta_q + delta_q_bias`` yields smoothly in the direction of impact,
    transforming stiff contact shock into programmable virtual stiffness ``K_d`` and
    damping ``B_d``.

    Supports scalar or per-arm ``(2,)`` online updates via :meth:`set_impedance` so
    Level 3 RL Variable-Impedance Control wraps this exact physics loop cleanly.
    """

    def __init__(
        self,
        params: SystemParams,
        m_d: float = 220.0,
        b_d: float = 3200.0,
        k_d: float = 7000.0,
        kp_inner: float | None = None,
        kd_inner: float | None = None,
        flex_damp_gain: float = 1500.0,
        tau_lpf_alpha: float = 0.25,
        max_yield_rad: float = 0.20,
    ) -> None:
        super().__init__(params)
        self.m_d = float(m_d)
        self.b_d = np.full(2, float(b_d), dtype=float)
        self.k_d = np.full(2, float(k_d), dtype=float)
        self._default_b_d = self.b_d.copy()
        self._default_k_d = self.k_d.copy()
        self.kp_inner = params.pd_kp if kp_inner is None else float(kp_inner)
        self.kd_inner = params.pd_kd if kd_inner is None else float(kd_inner)
        self.flex_damp_gain = float(flex_damp_gain)
        self.tau_lpf_alpha = float(np.clip(tau_lpf_alpha, 0.01, 1.0))
        self.max_yield_rad = float(max_yield_rad)

        self._delta_q = np.zeros(2, dtype=float)
        self._delta_qd = np.zeros(2, dtype=float)
        self._delta_q_bias = np.zeros(2, dtype=float)
        self._tau_ext_filt = np.zeros(2, dtype=float)

    def reset(self) -> None:
        self._delta_q[:] = 0.0
        self._delta_qd[:] = 0.0
        self._delta_q_bias[:] = 0.0
        self._tau_ext_filt[:] = 0.0
        self.k_d = self._default_k_d.copy()
        self.b_d = self._default_b_d.copy()
        self.target = {}

    def set_impedance(
        self,
        k_d: float | np.ndarray,
        b_d: float | np.ndarray,
        delta_q_bias: float | np.ndarray = 0.0,
    ) -> None:
        """Update per-arm virtual impedance ``(K_d, B_d)`` and reference angle bias online."""
        self.k_d = np.broadcast_to(np.asarray(k_d, dtype=float), (2,)).copy()
        self.b_d = np.broadcast_to(np.asarray(b_d, dtype=float), (2,)).copy()
        self._delta_q_bias = np.broadcast_to(np.asarray(delta_q_bias, dtype=float), (2,)).copy()

    def update(self, target: CatchTarget, state: CatchState) -> np.ndarray:
        """Advance admittance filter by ``sim_dt`` and return saturated root torques (kN·m)."""
        dt = self.params.contact.sim_dt
        tau_ext_raw = np.asarray(state.get("contact_torque_z", np.zeros(2, dtype=float)), dtype=float)
        self._tau_ext_filt = (1.0 - self.tau_lpf_alpha) * self._tau_ext_filt + self.tau_lpf_alpha * tau_ext_raw

        delta_qdd = (
            self._tau_ext_filt - self.b_d * self._delta_qd - self.k_d * self._delta_q
        ) / max(self.m_d, 1e-3)
        self._delta_qd += delta_qdd * dt
        self._delta_q = np.clip(
            self._delta_q + self._delta_qd * dt, -self.max_yield_rad, self.max_yield_rad
        )

        q_ref = target["arm_q"] + self._delta_q + self._delta_q_bias
        qd_ref = target["arm_qd"] + self._delta_qd
        self.target = {
            "arm_q": q_ref,
            "arm_qd": qd_ref,
            "k_d": self.k_d.copy(),
            "b_d": self.b_d.copy(),
            "delta_q_bias": self._delta_q_bias.copy(),
        }

        tau = self.kp_inner * (q_ref - state["arm_q"]) + self.kd_inner * (qd_ref - state["arm_qd"])
        if self.flex_damp_gain != 0.0 and "arm_flex_qd" in state:
            # Active structural damping targeting the dominant root elastic bending velocity
            tau = tau - self.flex_damp_gain * state["arm_flex_qd"][:, 0]

        lim = self.params.arm.torque_limit
        return np.clip(tau, -lim, lim)
