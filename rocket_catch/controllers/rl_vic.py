"""Level 3 Controller: PPO-driven online Variable-Impedance Control (VIC)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rocket_catch.controllers.base import CatchState, CatchTarget, ControllerBase
from rocket_catch.controllers.impedance import AdmittanceImpedanceController
from rocket_catch.dynamics.params import SystemParams
from rocket_catch.tasks.mujoco_rl.catch_vic.cfg import ActionMappingCfg
from rocket_catch.tasks.mujoco_rl.catch_vic.mdp import (
    ACT_DIM,
    OBS_DIM,
    compute_observation,
    decode_vic_action,
)
from rocket_catch.tasks.mujoco_rl.ppo.network import ActorCritic, RunningMeanStd


class RLVariableImpedanceController(ControllerBase):
    """Two-layer Level-3 controller: 50 Hz PPO policy + 500 Hz admittance inner loop.

    At every ``ctrl_substeps`` physics ticks (50 Hz), the trained PPO actor observes the
    27-D physical state and outputs normalized variable-impedance commands
    ``a in [-1, 1]^6``, mapped to per-arm ``(K_d, B_d, delta_q_bias)`` inside
    :class:`AdmittanceImpedanceController`.

    If ``checkpoint_path`` is ``None``, the policy defaults cleanly to ``a = 0`` (the
    safe Level-2 geometric midpoint), keeping deployment code crash-free even before
    training completes.
    """

    def __init__(
        self,
        params: SystemParams,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
        action_map: ActionMappingCfg | None = None,
        ctrl_substeps: int = 10,
        episode_duration_s: float = 4.0,
    ) -> None:
        super().__init__(params)
        self.device = torch.device(device)
        self.action_map = action_map or ActionMappingCfg()
        self.ctrl_substeps = int(ctrl_substeps)
        self.episode_duration_s = float(episode_duration_s)
        self.checkpoint_path: Path | None = Path(checkpoint_path) if checkpoint_path is not None else None
        self.is_trained = False

        self.model: ActorCritic | None = None
        self.obs_rms = RunningMeanStd(OBS_DIM)

        if self.checkpoint_path is not None:
            self._load_checkpoint(self.checkpoint_path)

        self.inner = AdmittanceImpedanceController(
            params=params,
            m_d=self.action_map.m_d,
            flex_damp_gain=self.action_map.flex_damp_gain,
        )
        self._tick = 0
        self._last_action = np.zeros(ACT_DIM, dtype=np.float32)
        self._filt_action = np.zeros(ACT_DIM, dtype=np.float32)

    def _load_checkpoint(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"PPO checkpoint not found: {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)

        env_dict = ckpt.get("env_cfg", {})
        if "action_map" in env_dict:
            valid_fields = set(ActionMappingCfg.__dataclass_fields__.keys())
            filtered_am = {k: v for k, v in env_dict["action_map"].items() if k in valid_fields}
            # Backward compatibility with v1 checkpoints that had no action_lpf_alpha
            if "action_lpf_alpha" not in env_dict["action_map"]:
                filtered_am["action_lpf_alpha"] = 1.0
            self.action_map = ActionMappingCfg(**filtered_am)
        self.ctrl_substeps = int(env_dict.get("ctrl_substeps", self.ctrl_substeps))
        self.episode_duration_s = float(
            env_dict.get("obs_time_scale_s", env_dict.get("episode_duration_s", self.episode_duration_s))
        )

        ppo_dict = ckpt.get("ppo_cfg", {})
        hidden_dims = tuple(ppo_dict.get("hidden_dims", (256, 256)))
        init_log_std = float(ppo_dict.get("init_log_std", -1.25))
        use_tanh = bool(ckpt.get("use_tanh_action", False))

        self.model = ActorCritic(
            obs_dim=OBS_DIM,
            act_dim=ACT_DIM,
            hidden_dims=hidden_dims,
            init_log_std=init_log_std,
            use_tanh_action=use_tanh,
        ).to(self.device)
        self.model.load_state_dict(ckpt["actor_critic"])
        self.model.eval()

        if "obs_rms" in ckpt:
            self.obs_rms.load_state_dict(ckpt["obs_rms"])
        self.is_trained = True

    def reset(self) -> None:
        self.inner.reset()
        self._tick = 0
        self._last_action[:] = 0.0
        self._filt_action[:] = 0.0
        k_d, b_d, bias = decode_vic_action(self._filt_action, self.action_map)
        self.inner.set_impedance(k_d, b_d, bias)
        self.target = {}

    def update(self, target: CatchTarget, state: CatchState) -> np.ndarray:
        """Query PPO policy at 50 Hz and step inner admittance loop at 500 Hz."""
        if self._tick % self.ctrl_substeps == 0:
            if self.model is not None:
                obs = compute_observation(
                    state=state,
                    target=target,
                    params=self.params,
                    t_now=float(state.get("t", 0.0)),
                    episode_duration_s=self.episode_duration_s,
                    engine_cutoff=bool(state.get("engine_cutoff", False)),
                    fz_total_kN=float(state.get("fz_total", 0.0)),
                )
                obs_norm = self.obs_rms.normalize(obs)
                obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=self.device).unsqueeze(0)
                with torch.no_grad():
                    self._last_action = self.model.act_deterministic(obs_t).squeeze(0).cpu().numpy()
            else:
                self._last_action[:] = 0.0

            alpha = float(np.clip(self.action_map.action_lpf_alpha, 0.05, 1.0))
            self._filt_action = (1.0 - alpha) * self._filt_action + alpha * self._last_action
            k_d, b_d, bias = decode_vic_action(self._filt_action, self.action_map)
            self.inner.set_impedance(k_d, b_d, bias)

        tau = self.inner.update(target, state)
        self.target = self.inner.target
        self._tick += 1
        return tau
