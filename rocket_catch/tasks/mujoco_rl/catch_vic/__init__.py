"""3D 6-DOF Rocket Catch Variable-Impedance Control (VIC) RL task package."""

from __future__ import annotations

from rocket_catch.tasks.mujoco_rl.catch_vic.cfg import (
    ActionMappingCfg,
    CatchVICEnvCfg,
    PPOCfg,
    RewardWeightsCfg,
)

__all__ = [
    "ActionMappingCfg",
    "CatchVICEnvCfg",
    "PPOCfg",
    "RewardWeightsCfg",
]
