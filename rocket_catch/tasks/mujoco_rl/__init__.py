"""MuJoCo RL tasks and self-contained PPO trainer for 3D catch-arm variable-impedance control."""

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
