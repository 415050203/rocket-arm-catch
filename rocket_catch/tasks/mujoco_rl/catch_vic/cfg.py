"""Task configuration & PPO hyperparameters for 3D 6-DOF Variable-Impedance RL."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ActionMappingCfg:
    """Maps normalized RL actions ``a in [-1, 1]^6`` to physical variable impedance."""

    k_d_min: float = 2500.0
    """Minimum virtual rotational stiffness K_d (kN·m/rad)."""
    k_d_max: float = 18000.0
    """Maximum virtual rotational stiffness K_d (kN·m/rad)."""
    b_d_min: float = 1200.0
    """Minimum virtual rotational damping B_d (kN·m·s/rad)."""
    b_d_max: float = 8000.0
    """Maximum virtual rotational damping B_d (kN·m·s/rad)."""
    bias_max_rad: float = 0.10
    """Maximum compliant reference angle bias |delta_q_bias| (rad, ~5.7 deg)."""
    m_d: float = 220.0
    """Fixed virtual inertia M_d (t·m²) for admittance stability."""
    flex_damp_gain: float = 1500.0
    """Inner-loop structural root flex-rate damping gain."""


@dataclass(frozen=True)
class RewardWeightsCfg:
    """Physically interpretable reward weights for safe & soft 3D rocket capture."""

    alive_bonus: float = 0.15
    pos_y_weight: float = 1.2
    vel_weight: float = 0.8
    tilt_weight: float = 1.5
    ang_vel_weight: float = 0.6
    # Contact force shaping: gentle baseline + strong hinge penalty above 600 kN limit
    force_norm_weight: float = 0.6
    force_excess_weight: float = 12.0
    moment_excess_weight: float = 8.0
    flex_vib_weight: float = 0.4
    action_rate_weight: float = 0.08
    torque_effort_weight: float = 0.05
    # Terminal / settled-catch bonuses and catastrophic penalties
    settled_step_bonus: float = 1.2
    success_terminal_bonus: float = 25.0
    failure_terminal_penalty: float = 35.0


@dataclass(frozen=True)
class CatchVICEnvCfg:
    """Environment configuration for 3D 6-DOF PPO Variable-Impedance Control."""

    system_name: str = "TRUSS_3D"
    episode_duration_s: float = 4.0
    ctrl_substeps: int = 10
    """Physics substeps per RL control step (10 * 0.002 s = 0.02 s = 50 Hz)."""
    open_angle_deg: float = 14.0
    close_duration_s: float = 1.10
    corridor_clearance_deg: float = 0.80
    # Domain randomization scale in [0.0, 1.0] (1.0 = full ErrorEnvelopeParams)
    dr_scale: float = 1.0
    # Safety termination bounds
    min_pin_z_m: float = -0.50
    max_tilt_deg: float = 30.0
    min_rocket_x_m: float = 2.0
    max_rocket_x_m: float = 11.5
    catastrophic_moment_kNm: float = 12000.0
    action_map: ActionMappingCfg = field(default_factory=ActionMappingCfg)
    rewards: RewardWeightsCfg = field(default_factory=RewardWeightsCfg)


@dataclass
class PPOCfg:
    """Hyperparameters for self-contained PyTorch PPO training."""

    num_envs: int = 16
    """Parallel MuJoCo worker processes (28-core CPU handles 16~20 effortlessly)."""
    rollout_steps: int = 200
    """Control steps per env per PPO update (200 * 0.02 s = 1 full 4.0 s episode)."""
    total_timesteps: int = 320_000
    """Total environment control steps (~100 PPO updates x 16 envs x 200 steps)."""
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    vf_clip_eps: float = 0.20
    ent_coef: float = 0.005
    vf_coef: float = 0.50
    max_grad_norm: float = 0.50
    learning_rate: float = 3.0e-4
    lr_end: float = 3.0e-5
    update_epochs: int = 8
    minibatch_size: int = 256
    hidden_dims: tuple[int, ...] = (256, 256)
    init_log_std: float = -0.70
    eval_every_updates: int = 10
    save_every_updates: int = 20
    seed: int = 42
    device: str = "auto"
    save_dir: str = "results/week3_rl"
