"""MDP terms for 3D 6-DOF variable-impedance rocket capture."""

from __future__ import annotations

from rocket_catch.tasks.mujoco_rl.catch_vic.mdp.observations import (
    ACT_DIM,
    OBS_DIM,
    compute_observation,
    decode_vic_action,
)
from rocket_catch.tasks.mujoco_rl.catch_vic.mdp.rewards import (
    compute_step_reward,
    compute_terminal_reward,
)
from rocket_catch.tasks.mujoco_rl.catch_vic.mdp.terminations import (
    check_termination,
    evaluate_catch_success,
)

__all__ = [
    "ACT_DIM",
    "OBS_DIM",
    "check_termination",
    "compute_observation",
    "compute_step_reward",
    "compute_terminal_reward",
    "decode_vic_action",
    "evaluate_catch_success",
]
