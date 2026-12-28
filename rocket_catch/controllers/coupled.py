"""Unified Coupled Rocket (TVC/RCS) + Flexible Catch-Arm Controller.

Supports two coupled control tiers seamlessly inside :func:`run_catch_episode`:
    * **Coupled Level A (Hierarchical Bidirectional)**: Stage-C 6-DOF Rocket Cascade
      (TVC + RCS) paired with any arm controller (PD, Fixed Impedance, or 6-D Arm PPO).
    * **Coupled Level B (Joint 10-D Coupled PPO)**: Single 50 Hz PPO policy jointly
      modulating 6-D arm variable impedance + 4-D rocket TVC/throttle/RCS residuals
      stacked on top of the Stage-C cascade & 500 Hz admittance inner loops.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rocket_catch.controllers.base import CatchState, CatchTarget, ControllerBase
from rocket_catch.controllers.impedance import AdmittanceImpedanceController
from rocket_catch.controllers.rocket_guidance import RocketCascadeCfg, RocketCascadeController
from rocket_catch.dynamics.contact import nominal_pin_touchdown_com_z
from rocket_catch.dynamics.params import SystemParams
from rocket_catch.dynamics.rocket_actuators import RocketActuatorCommand
from rocket_catch.tasks.mujoco_rl.catch_vic.cfg import ActionMappingCfg
from rocket_catch.tasks.mujoco_rl.catch_vic.mdp import decode_vic_action
from rocket_catch.tasks.mujoco_rl.coupled_catch.mdp import (
    COUPLED_ACT_DIM,
    COUPLED_OBS_DIM,
    compute_coupled_observation,
)
from rocket_catch.tasks.mujoco_rl.ppo.network import ActorCritic, RunningMeanStd
from rocket_catch.trajectories.arm_close import QuinticCloseTrajectory


class CoupledCatchController(ControllerBase):
    """Coupled 6-DOF Rocket + Flexible Catch-Arm controller for terminal & approach capture."""

    def __init__(
        self,
        params: SystemParams,
        arm_controller: ControllerBase | None = None,
        rocket_cfg: RocketCascadeCfg | None = None,
        coupled_corridor: bool = True,
        joint_checkpoint_path: str | Path | None = None,
        close_trigger_clearance_m: float = 1.75,
        device: str = "cpu",
    ) -> None:
        super().__init__(params)
        self.device = torch.device(device)
        self.close_trigger_clearance_m = float(close_trigger_clearance_m)
        self.z_td_pin = nominal_pin_touchdown_com_z(params.rocket, params.arm) + params.rocket.com_below_pin

        self.action_map = ActionMappingCfg()
        self.rocket_residual_lpf_alpha = 0.45
        self.ctrl_substeps = 10
        self.obs_time_scale_s = 8.0
        self.rocket_cfg = rocket_cfg or RocketCascadeCfg()

        self.joint_checkpoint_path: Path | None = (
            Path(joint_checkpoint_path) if joint_checkpoint_path is not None else None
        )
        self.joint_model: ActorCritic | None = None
        self.obs_rms = RunningMeanStd(COUPLED_OBS_DIM)
        self.is_joint_rl = False

        if self.joint_checkpoint_path is not None:
            self._load_joint_checkpoint(self.joint_checkpoint_path)

        self.rocket_ctrl = RocketCascadeController(
            params, cfg=self.rocket_cfg, coupled_corridor=coupled_corridor
        )

        if self.is_joint_rl:
            self.arm_ctrl: ControllerBase = AdmittanceImpedanceController(
                params=params,
                m_d=self.action_map.m_d,
                flex_damp_gain=self.action_map.flex_damp_gain,
            )
        else:
            self.arm_ctrl = (
                arm_controller
                if arm_controller is not None
                else AdmittanceImpedanceController(params=params, m_d=220.0, k_d=14000.0, b_d=2600.0, flex_damp_gain=0.0)
            )

        self.base_trajectory: QuinticCloseTrajectory | None = None
        self._hold_pd = AdmittanceImpedanceController(
            params=params, m_d=220.0, k_d=16000.0, b_d=4000.0, flex_damp_gain=0.0
        )
        self._t_close_start: float | None = None
        self._tick = 0
        self._filt_arm_act = np.zeros(6, dtype=np.float32)
        self._filt_rock_res = np.zeros(4, dtype=np.float32)

    def _load_joint_checkpoint(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Joint coupled PPO checkpoint not found: {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        env_dict = ckpt.get("env_cfg", {})
        if "action_map" in env_dict:
            valid = set(ActionMappingCfg.__dataclass_fields__.keys())
            self.action_map = ActionMappingCfg(**{k: v for k, v in env_dict["action_map"].items() if k in valid})
        if "rocket_cascade" in env_dict:
            valid_r = set(RocketCascadeCfg.__dataclass_fields__.keys())
            self.rocket_cfg = RocketCascadeCfg(**{k: v for k, v in env_dict["rocket_cascade"].items() if k in valid_r})
        self.ctrl_substeps = int(env_dict.get("ctrl_substeps", self.ctrl_substeps))
        self.obs_time_scale_s = float(env_dict.get("obs_time_scale_s", self.obs_time_scale_s))
        self.close_trigger_clearance_m = float(
            env_dict.get("close_trigger_clearance_m", self.close_trigger_clearance_m)
        )
        self.rocket_residual_lpf_alpha = float(
            env_dict.get("rocket_residual_lpf_alpha", self.rocket_residual_lpf_alpha)
        )

        ppo_dict = ckpt.get("ppo_cfg", {})
        hidden_dims = tuple(ppo_dict.get("hidden_dims", (256, 256)))
        init_log_std = float(ppo_dict.get("init_log_std", -1.0))
        use_tanh = bool(ckpt.get("use_tanh_action", True))

        self.joint_model = ActorCritic(
            obs_dim=COUPLED_OBS_DIM,
            act_dim=COUPLED_ACT_DIM,
            hidden_dims=hidden_dims,
            init_log_std=init_log_std,
            use_tanh_action=use_tanh,
        ).to(self.device)
        self.joint_model.load_state_dict(ckpt["actor_critic"])
        self.joint_model.eval()
        if "obs_rms" in ckpt:
            self.obs_rms.load_state_dict(ckpt["obs_rms"])
        self.is_joint_rl = True

    def reset(self) -> None:
        self.arm_ctrl.reset()
        self._hold_pd.reset()
        self.rocket_ctrl.reset()
        self.base_trajectory = None
        self._t_close_start = None
        self._tick = 0
        self._filt_arm_act[:] = 0.0
        self._filt_rock_res[:] = 0.0
        if self.is_joint_rl and isinstance(self.arm_ctrl, AdmittanceImpedanceController):
            k_d, b_d, bias = decode_vic_action(self._filt_arm_act, self.action_map)
            self.arm_ctrl.set_impedance(k_d, b_d, bias)
        self.target = {}

    def _effective_arm_target(self, state: CatchState) -> CatchTarget:
        t_now = float(state.get("t", 0.0))
        if self.base_trajectory is None:
            arm_q = np.asarray(state["arm_q"], dtype=float)
            init_open_deg = max(14.0, float(np.degrees(max(abs(arm_q[0]), abs(arm_q[1])))))
            self.base_trajectory = QuinticCloseTrajectory.from_degrees(
                open_angle_deg=init_open_deg,
                nominal_close_angle_rad=self.params.arm.nominal_close_angle_rad,
                corridor_clearance_deg=0.75,
                duration_s=1.05,
            )

        pin_pos = np.asarray(state["rocket_pin_pos"], dtype=float)
        vel = np.asarray(state["rocket_vel"], dtype=float)
        z_clear = max(0.0, float(pin_pos[2]) - self.z_td_pin)
        v_down = max(-float(vel[2]), 0.45)
        t_go = z_clear / v_down
        lat_aligned = (abs(float(pin_pos[1])) <= 0.90) and (abs(float(vel[1])) <= 1.10)
        if self._t_close_start is None and (
            (t_go <= 1.35 and z_clear <= self.close_trigger_clearance_m and lat_aligned)
            or (z_clear <= 0.75)
        ):
            self._t_close_start = t_now
        t_rel = 0.0 if self._t_close_start is None else max(0.0, t_now - self._t_close_start)
        return self.base_trajectory.sample(t_rel)

    def update(self, target: CatchTarget, state: CatchState) -> np.ndarray:
        """Compute arm root torques (hold wide open until dual gate triggers, then close)."""
        eff_target = self._effective_arm_target(state)
        closing_active = self._t_close_start is not None

        if not closing_active and not self.is_joint_rl:
            # Hold wide-open waiting stance cleanly with zero premature arm-PPO swing
            tau = self._hold_pd.update(eff_target, state)
            self.target = self._hold_pd.target
            self._tick += 1
            return tau

        if self.is_joint_rl and self.joint_model is not None:
            if self._tick % self.ctrl_substeps == 0:
                obs = compute_coupled_observation(
                    state=state,
                    target=eff_target,
                    params=self.params,
                    t_now=float(state.get("t", 0.0)),
                    obs_time_scale_s=self.obs_time_scale_s,
                    engine_cutoff=bool(state.get("engine_cutoff", False)),
                    fz_total_kN=float(state.get("fz_total", 0.0)),
                    thrust_kN=float(state.get("rocket_thrust_kN", 0.0)),
                    gimbal_rad=np.asarray(state.get("rocket_gimbal_rad", np.zeros(2)), dtype=float),
                    closing_active=closing_active,
                )
                obs_t = torch.as_tensor(
                    self.obs_rms.normalize(obs), dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                with torch.no_grad():
                    act_10 = self.joint_model.act_deterministic(obs_t).squeeze(0).cpu().numpy()

                a_arm_alpha = float(np.clip(self.action_map.action_lpf_alpha, 0.05, 1.0))
                a_rock_alpha = float(np.clip(self.rocket_residual_lpf_alpha, 0.05, 1.0))
                self._filt_arm_act = (1.0 - a_arm_alpha) * self._filt_arm_act + a_arm_alpha * act_10[:6]
                self._filt_rock_res = (1.0 - a_rock_alpha) * self._filt_rock_res + a_rock_alpha * act_10[6:10]

                if isinstance(self.arm_ctrl, AdmittanceImpedanceController):
                    # While wide-open waiting, suppress arm angle bias so arms never collide prematurely
                    arm_a = self._filt_arm_act.copy()
                    if not closing_active:
                        arm_a[4:6] = 0.0
                    k_d, b_d, bias = decode_vic_action(arm_a, self.action_map)
                    self.arm_ctrl.set_impedance(k_d, b_d, bias)

        tau = self.arm_ctrl.update(eff_target, state)
        self.target = self.arm_ctrl.target
        self._tick += 1
        return tau

    def compute_rocket_command(self, state: CatchState) -> RocketActuatorCommand:
        """Compute coupled 6-DOF rocket TVC + RCS command for the current physics tick."""
        return self.rocket_ctrl.compute(
            pin_pos=np.asarray(state["rocket_pin_pos"], dtype=float),
            vel=np.asarray(state["rocket_vel"], dtype=float),
            quat_ib=np.asarray(state["rocket_quat"], dtype=float),
            omega_b=np.asarray(state["rocket_omega"], dtype=float),
            arm_q=np.asarray(state["arm_q"], dtype=float),
            residual=self._filt_rock_res if self.is_joint_rl else None,
            closing_active=self._t_close_start is not None,
            com_pos=np.asarray(state["rocket_pos"], dtype=float),
        )
