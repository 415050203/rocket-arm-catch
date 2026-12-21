"""Task configuration & PPO hyperparameters for 3D 6-DOF Variable-Impedance RL."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ActionMappingCfg:
    """Maps normalized RL actions ``a in [-1, 1]^6`` to physical variable impedance.

    Uses a physically decoupled eigenbasis for the compliant angle reference bias:
        * ``a[0:2]`` -> per-arm virtual stiffness ``K_d`` (kN·m/rad, log-linear)
        * ``a[2:4]`` -> per-arm virtual damping ``B_d`` (kN·m·s/rad, log-linear)
        * ``a[4]``   -> common-mode lateral corridor shift ``q_shift`` (both arms slew together)
        * ``a[5]``   -> differential-mode grasp gap adjustment ``q_gap`` (tight pin-safe bound)
    """

    k_d_min: float = 2500.0
    """Minimum virtual rotational stiffness K_d (kN·m/rad)."""
    k_d_max: float = 22000.0
    """Maximum virtual rotational stiffness K_d (kN·m/rad)."""
    b_d_min: float = 1200.0
    """Minimum virtual rotational damping B_d (kN·m·s/rad)."""
    b_d_max: float = 7000.0
    """Maximum virtual rotational damping B_d (kN·m·s/rad)."""
    shift_max_rad: float = 0.13
    """Maximum common-mode lateral corridor shift |q_shift| (rad, ~7.4 deg ≈ ±0.98 m reach)."""
    gap_max_rad: float = 0.025
    """Maximum differential-mode gap offset |q_gap| (rad, ~1.4 deg; prevents pin slip-off)."""
    action_lpf_alpha: float = 0.45
    """First-order LPF coefficient on 50 Hz RL actions for smooth hydraulic execution."""
    m_d: float = 220.0
    """Fixed virtual inertia M_d (t·m²) for admittance stability."""
    flex_damp_gain: float = 800.0
    """Inner-loop structural root flex-rate damping gain."""


@dataclass(frozen=True)
class RewardWeightsCfg:
    """Well-conditioned reward weights prioritized for safe <=600 kN 3D capture."""

    alive_bonus: float = 0.10
    # Dense cooperative tracking: align catch-corridor centerline with drifting booster
    corridor_align_weight: float = 2.00
    pin_balance_weight: float = 0.80
    pos_y_weight: float = 0.04
    vel_lat_weight: float = 0.20
    vel_post_weight: float = 0.35
    tilt_weight: float = 0.80
    ang_vel_weight: float = 0.25
    # Primary objective: minimize contact impact peaks & enforce 600 kN / 8000 kN·m limits
    force_norm_weight: float = 0.90
    force_excess_weight: float = 5.50
    moment_excess_weight: float = 4.00
    flex_vib_weight: float = 0.20
    action_rate_weight: float = 0.06
    torque_effort_weight: float = 0.02
    # Settled suspension & terminal peak-force alignment
    settled_step_bonus: float = 0.30
    success_terminal_bonus: float = 18.0
    peak_margin_bonus: float = 18.0
    peak_overforce_penalty: float = 20.0
    failure_terminal_penalty: float = 25.0
    step_reward_clip: float = 5.0


@dataclass(frozen=True)
class CatchVICEnvCfg:
    """Environment configuration for 3D 6-DOF PPO Variable-Impedance Control."""

    system_name: str = "TRUSS_3D"
    episode_duration_s: float = 3.0
    """Training episode horizon (s); covers full approach, impact, and capture settling."""
    eval_episode_duration_s: float = 4.0
    """Full validation/evaluation episode horizon (s)."""
    obs_time_scale_s: float = 4.0
    """Fixed time normalization constant for obs[24] across training and 4.0 s deployment."""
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
    """Hyperparameters for stabilized self-contained PyTorch PPO training."""

    num_envs: int = 16
    """Parallel MuJoCo worker processes."""
    rollout_steps: int = 150
    """Control steps per env per PPO update (150 * 0.02 s = 3.0 s = 1 full training episode)."""
    total_timesteps: int = 360_000
    """Total environment control steps (150 PPO updates x 16 envs x 150 steps = 2400 episodes)."""
    gamma: float = 0.995
    gae_lambda: float = 0.97
    clip_eps: float = 0.20
    target_kl: float = 0.025
    """Early-stop remaining PPO epochs when minibatch KL exceeds 1.5 * target_kl."""
    ent_coef: float = 0.0
    vf_coef: float = 0.50
    max_grad_norm: float = 0.50
    actor_lr: float = 3.0e-4
    critic_lr: float = 5.0e-4
    lr_end_ratio: float = 0.15
    update_epochs: int = 8
    minibatch_size: int = 256
    hidden_dims: tuple[int, ...] = (256, 256)
    init_log_std: float = -0.90
    """Initial Gaussian log_std (~0.41) for responsive exploration in the safe eigenbasis."""
    normalize_returns: bool = True
    """Normalize step rewards by running discounted return std (keeps vf_loss O(0.05))."""
    eval_every_updates: int = 10
    save_every_updates: int = 25
    seed: int = 42
    device: str = "auto"
    save_dir: str = "results/week3_rl"
