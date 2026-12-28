"""Configuration dataclasses for 10-D Joint Coupled Rocket + Catch-Arm PPO RL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from rocket_catch.controllers.rocket_guidance import RocketCascadeCfg
from rocket_catch.tasks.mujoco_rl.catch_vic.cfg import ActionMappingCfg, RewardWeightsCfg


@dataclass(frozen=True)
class CoupledCatchEnvCfg:
    """Dual-window environment config for coupled 6-DOF Rocket TVC/RCS + Arm VIC."""

    system_name: str = "TRUSS_3D"
    window_mode: Literal["terminal", "approach", "mixed"] = "mixed"
    """Initial condition window: ``terminal`` (1.2 m), ``approach`` (6~10 m), or 50/50 ``mixed``."""
    terminal_duration_s: float = 4.0
    """Per-episode horizon (s) for 1.2 m terminal window (strictly matches evaluation)."""
    approach_duration_s: float = 8.0
    """Per-episode horizon (s) for 6~10 m approach window (strictly matches evaluation)."""
    episode_duration_s: float = 8.0
    """Fallback horizon (s) when window tag is unspecified."""
    eval_terminal_duration_s: float = 4.0
    eval_approach_duration_s: float = 8.0
    obs_time_scale_s: float = 8.0
    train_approach_max_z: float | None = None
    """Optional altitude cap for approach training; ``None`` samples full 6~10 m envelope."""
    ctrl_substeps: int = 10
    """Physics substeps per 50 Hz RL step (10 x 0.002 s = 0.02 s)."""
    open_angle_deg: float = 14.0
    approach_open_angle_deg: float = 22.0
    """Wide-open waiting angle (deg) during high-altitude approach (±3.5 m clearance)."""
    close_duration_s: float = 1.12
    corridor_clearance_deg: float = 0.75
    close_trigger_clearance_m: float = 2.10
    """Pin altitude clearance (m) below which arms initiate final dual-gated closing."""
    dr_scale: float = 1.0
    # Safety termination bounds (generous horizontally for approach window)
    min_pin_z_m: float = -0.50
    max_tilt_deg: float = 35.0
    min_rocket_x_m: float = 1.5
    max_rocket_x_m: float = 13.0
    catastrophic_moment_kNm: float = 12000.0
    rocket_residual_lpf_alpha: float = 0.45
    rocket_effort_weight: float = 0.06
    approach_track_weight: float = 0.14
    touchdown_flare_weight: float = 0.40
    action_map: ActionMappingCfg = field(default_factory=lambda: ActionMappingCfg(gap_max_rad=0.018))
    rewards: RewardWeightsCfg = field(default_factory=RewardWeightsCfg)
    rocket_cascade: RocketCascadeCfg = field(default_factory=RocketCascadeCfg)


@dataclass
class CoupledPPOCfg:
    """Hyperparameters for stabilized 10-D Joint Coupled Rocket + Arm PPO."""

    num_envs: int = 16
    rollout_steps: int = 400
    """Control steps per env per PPO update (400 x 0.02 s = 8.0 s = 1 full approach or 2 terminal episodes)."""
    total_timesteps: int = 409_600
    """Total control steps (64 PPO updates x 16 envs x 400 steps)."""
    gamma: float = 0.995
    gae_lambda: float = 0.97
    clip_eps: float = 0.20
    target_kl: float = 0.025
    ent_coef: float = 0.0
    vf_coef: float = 0.50
    max_grad_norm: float = 0.50
    actor_lr: float = 2.5e-4
    critic_lr: float = 5.0e-4
    lr_end_ratio: float = 0.15
    update_epochs: int = 8
    minibatch_size: int = 256
    hidden_dims: tuple[int, ...] = (256, 256)
    init_log_std: float = -1.15
    normalize_returns: bool = True
    eval_every_updates: int = 8
    save_every_updates: int = 16
    seed: int = 42
    device: str = "auto"
    save_dir: str = "results/week5_coupled_rl"
