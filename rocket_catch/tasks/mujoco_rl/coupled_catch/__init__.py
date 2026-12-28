"""10-D Joint Coupled Rocket (TVC/RCS) + Flexible Catch-Arm (VIC) PPO RL task."""

from __future__ import annotations

from rocket_catch.tasks.mujoco_rl.coupled_catch.cfg import CoupledCatchEnvCfg, CoupledPPOCfg

__all__ = ["CoupledCatchEnvCfg", "CoupledPPOCfg"]
