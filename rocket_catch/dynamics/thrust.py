"""Booster landing hover-descent thrust model with pin-touchdown engine cutoff."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from rocket_catch.dynamics.params import ContactSafetyParams, RocketParams


@dataclass
class HoverDescentThrustModel:
    """Applies gravity-balancing descent thrust until catch-pin touchdown triggers cutoff."""

    rocket: RocketParams
    contact: ContactSafetyParams
    spool_down_s: float = 0.14
    trigger_pin_force_kN: float = 15.0
    cutoff_time: float | None = None

    def reset(self) -> None:
        """Reset engine cutoff trigger state."""
        self.cutoff_time = None

    def update(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        t_now: float,
        pin_force_total_kN: float,
    ) -> float:
        """Update booster external thrust wrench and visual exhaust plume alpha.

        Returns:
            Applied axial thrust magnitude (kN).
        """
        if self.cutoff_time is None and pin_force_total_kN > self.trigger_pin_force_kN:
            self.cutoff_time = t_now

        weight_kN = self.rocket.mass * abs(self.contact.gravity_z)
        if self.cutoff_time is None:
            throttle = 1.0
        else:
            elapsed = t_now - self.cutoff_time
            throttle = float(np.clip(1.0 - elapsed / max(self.spool_down_s, 1e-4), 0.0, 1.0))

        thrust_kN = throttle * weight_kN
        plume_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rocket_plume")
        if plume_gid >= 0:
            model.geom_rgba[plume_gid, 3] = 0.78 * throttle

        rocket_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rocket")
        if thrust_kN > 0.0:
            rmat = data.xmat[rocket_bid].reshape(3, 3)
            data.xfrc_applied[rocket_bid, :3] = thrust_kN * rmat[:, 2]
            data.xfrc_applied[rocket_bid, 3:6] = 0.0
        else:
            data.xfrc_applied[rocket_bid, :] = 0.0

        return thrust_kN
