"""3D 6-DOF Coupled Rocket (TVC/RCS) + Flexible Catch-Arm (VIC) MuJoCo RL Environment."""

from __future__ import annotations

import math
import multiprocessing as mp
from multiprocessing.connection import Connection
import os
from typing import Any, Literal

import mujoco
import numpy as np

from rocket_catch.assets import get_system
from rocket_catch.controllers.base import CatchState
from rocket_catch.controllers.impedance import AdmittanceImpedanceController
from rocket_catch.controllers.rocket_guidance import RocketCascadeController
from rocket_catch.dynamics.contact import extract_contact_wrenches, nominal_pin_touchdown_com_z
from rocket_catch.dynamics.fsm import compute_trapezoidal_fsm_params
from rocket_catch.dynamics.params import SystemParams
from rocket_catch.dynamics.rocket_actuators import RocketActuatorModel
from rocket_catch.runner.mujoco_sim import (
    CatchInitialCondition,
    get_rocket_6dof_state,
    set_initial_3d_capture_state,
)
from rocket_catch.tasks.mujoco_rl.catch_vic.env import sample_random_ic
from rocket_catch.tasks.mujoco_rl.catch_vic.mdp import (
    check_termination,
    compute_terminal_reward,
    decode_vic_action,
    evaluate_catch_success,
)
from rocket_catch.tasks.mujoco_rl.coupled_catch.cfg import CoupledCatchEnvCfg
from rocket_catch.tasks.mujoco_rl.coupled_catch.mdp import (
    COUPLED_ACT_DIM,
    COUPLED_OBS_DIM,
    compute_coupled_observation,
    compute_coupled_step_reward,
)
from rocket_catch.trajectories.arm_close import TwoStageMechazillaPlanner


def sample_approach_ic(
    rng: np.random.Generator,
    params: SystemParams,
    dr_scale: float = 1.0,
    open_angle_deg: float = 22.0,
    max_clearance_m: float | None = None,
) -> CatchInitialCondition:
    """Sample a high-altitude large-dispersion 3D approach IC from ``ApproachEnvelopeParams``."""
    s = float(np.clip(dr_scale, 0.0, 1.5))
    env = params.approach_envelope
    r = params.rocket

    z_lo, z_hi = env.pin_clearance_range
    if max_clearance_m is not None:
        z_hi = min(z_hi, float(max_clearance_m))
        z_lo = min(z_lo, z_hi)
    z_clear = float(rng.uniform(z_lo, z_hi)) if z_hi > z_lo else float(z_lo)

    dx = float(rng.uniform(*env.pos_x_range)) * s
    dy = float(rng.uniform(*env.pos_y_range)) * s
    vx = float(rng.uniform(*env.vel_x_range)) * s
    vy = float(rng.uniform(*env.vel_y_range)) * s
    vz_nom = -2.0
    vz_raw = float(rng.uniform(*env.vel_z_range))
    vz = vz_nom + (vz_raw - vz_nom) * s

    roll = float(rng.uniform(*env.tilt_deg_range)) * s
    pitch = float(rng.uniform(*env.tilt_deg_range)) * s
    yaw = float(rng.uniform(*env.yaw_deg_range)) * s
    wx = float(rng.uniform(*env.omega_xy_range)) * s
    wy = float(rng.uniform(*env.omega_xy_range)) * s
    wz = float(rng.uniform(*env.omega_z_range)) * s

    return CatchInitialCondition(
        rocket_pos_xy=(r.nominal_x + dx, r.nominal_y + dy),
        pin_clearance_z=z_clear,
        rocket_vel_xyz=(vx, vy, vz),
        rocket_euler_deg=(roll, pitch, yaw),
        rocket_omega_xyz=(wx, wy, wz),
        open_angle_deg=open_angle_deg,
    )


def sample_coupled_ic(
    rng: np.random.Generator,
    params: SystemParams,
    window_mode: Literal["terminal", "approach", "mixed"] = "mixed",
    dr_scale: float = 1.0,
    open_angle_deg: float = 14.0,
    approach_open_angle_deg: float = 22.0,
    train_approach_max_z: float | None = None,
) -> tuple[CatchInitialCondition, str]:
    """Sample an IC from terminal, approach, or 50/50 mixed dual window."""
    if window_mode == "terminal":
        return sample_random_ic(rng, params, dr_scale=dr_scale, open_angle_deg=open_angle_deg), "terminal"
    if window_mode == "approach":
        return (
            sample_approach_ic(
                rng, params, dr_scale=dr_scale, open_angle_deg=approach_open_angle_deg, max_clearance_m=train_approach_max_z
            ),
            "approach",
        )
    if float(rng.random()) < 0.5:
        return sample_random_ic(rng, params, dr_scale=dr_scale, open_angle_deg=open_angle_deg), "terminal"
    return (
        sample_approach_ic(
            rng, params, dr_scale=dr_scale, open_angle_deg=approach_open_angle_deg, max_clearance_m=train_approach_max_z
        ),
        "approach",
    )


class CoupledCatchEnv:
    """Single-process 3D 6-DOF Coupled Rocket TVC/RCS + Flexible Catch-Arm VIC environment.

    Outer 50 Hz PPO policy outputs ``a in [-1, 1]^10``:
        * ``a[0:6]`` -> decoupled arm VIC ``(K_d[2], B_d[2], q_shift, q_gap)``
        * ``a[6:10]`` -> rocket residual ``(dThrust, dGimbal_x, dGimbal_y, dRCS_z)``
          stacked cleanly on top of :class:`RocketCascadeController`.
    """

    obs_dim: int = COUPLED_OBS_DIM
    act_dim: int = COUPLED_ACT_DIM

    def __init__(self, cfg: CoupledCatchEnvCfg | None = None, seed: int = 0) -> None:
        self.cfg = cfg or CoupledCatchEnvCfg()
        self.rng = np.random.default_rng(seed)
        self.dr_scale = float(self.cfg.dr_scale)

        self.assets = get_system(self.cfg.system_name)
        self.params = self.assets.params
        self.model = self.assets.load_model()
        self.data = mujoco.MjData(self.model)
        self.z_td_pin = nominal_pin_touchdown_com_z(self.params.rocket, self.params.arm) + self.params.rocket.com_below_pin

        kz, bz = compute_trapezoidal_fsm_params(
            self.params.arm, axis="horiz", stiffness_scale=self.params.fsm_stiffness_scale, damping_beta=self.params.fsm_damping_beta_horiz
        )
        ky, by = compute_trapezoidal_fsm_params(
            self.params.arm, axis="vert", stiffness_scale=self.params.fsm_stiffness_scale, damping_beta=self.params.fsm_damping_beta_vert
        )
        self._kz_arr = np.asarray(kz, dtype=float)
        self._bz_arr = np.asarray(bz, dtype=float)
        self._ky_arr = np.asarray(ky, dtype=float)
        self._by_arr = np.asarray(by, dtype=float)

        self.arm_ctrl = AdmittanceImpedanceController(
            self.params, m_d=self.cfg.action_map.m_d, flex_damp_gain=self.cfg.action_map.flex_damp_gain
        )
        self.rocket_ctrl = RocketCascadeController(
            self.params, cfg=self.cfg.rocket_cascade, coupled_corridor=True
        )
        self.rocket_act = RocketActuatorModel(
            self.params.rocket, self.params.contact, self.params.rocket_actuator
        )
        self.arm_planner = TwoStageMechazillaPlanner(
            open_angle_deg=self.cfg.open_angle_deg,
            nominal_close_angle_rad=self.params.arm.nominal_close_angle_rad,
            corridor_clearance_deg=self.cfg.corridor_clearance_deg,
            close_trigger_clearance_m=self.cfg.close_trigger_clearance_m,
        )

        # Pre-cache joint addresses for fast stepping
        top_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "top_root_drive")
        bot_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bot_root_drive")
        self._top_qadr = int(self.model.jnt_qposadr[top_jid])
        self._bot_qadr = int(self.model.jnt_qposadr[bot_jid])
        self._top_vadr = int(self.model.jnt_dofadr[top_jid])
        self._bot_vadr = int(self.model.jnt_dofadr[bot_jid])

        n_seg = self.params.arm.n_segments
        self._flex_z_qadr = np.full((2, n_seg), -1, dtype=int)
        self._flex_z_vadr = np.full((2, n_seg), -1, dtype=int)
        self._flex_y_qadr = np.full((2, n_seg), -1, dtype=int)
        self._flex_y_vadr = np.full((2, n_seg), -1, dtype=int)
        for s_idx, prefix in enumerate(("top", "bot")):
            for j_idx in range(n_seg):
                jz = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_flex_z_{j_idx}")
                if jz >= 0:
                    self._flex_z_qadr[s_idx, j_idx] = int(self.model.jnt_qposadr[jz])
                    self._flex_z_vadr[s_idx, j_idx] = int(self.model.jnt_dofadr[jz])
                jy = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_flex_y_{j_idx}")
                if jy >= 0:
                    self._flex_y_qadr[s_idx, j_idx] = int(self.model.jnt_qposadr[jy])
                    self._flex_y_vadr[s_idx, j_idx] = int(self.model.jnt_dofadr[jy])

        self._t_now = 0.0
        self._t_close_start: float | None = None
        self._step_idx = 0
        self._ep_horizon_s = float(self.cfg.episode_duration_s)
        self._prev_arm_act = np.zeros(6, dtype=np.float32)
        self._filt_arm_act = np.zeros(6, dtype=np.float32)
        self._filt_rock_res = np.zeros(4, dtype=np.float32)
        self._ep_return = 0.0
        self._ep_peak_pin_fn = 0.0
        self._ep_peak_hull_fn = 0.0
        self._ep_peak_moment = 0.0
        self._window_tag = "terminal"

    def set_dr_scale(self, scale: float) -> None:
        self.dr_scale = float(np.clip(scale, 0.0, 1.5))

    def _build_state(self) -> tuple[CatchState, dict[str, Any], dict[str, float]]:
        cw = extract_contact_wrenches(self.model, self.data, self.params.arm)
        st = get_rocket_6dof_state(self.model, self.data, self.params.rocket.com_below_pin)

        arm_q = np.array([self.data.qpos[self._top_qadr], self.data.qpos[self._bot_qadr]], dtype=float)
        arm_qd = np.array([self.data.qvel[self._top_vadr], self.data.qvel[self._bot_vadr]], dtype=float)

        flex_q = np.zeros((2, self.params.arm.n_segments), dtype=float)
        flex_qd = np.zeros((2, self.params.arm.n_segments), dtype=float)
        if self.assets.flexible:
            for s_idx in range(2):
                flex_q[s_idx] = self.data.qpos[self._flex_z_qadr[s_idx]]
                flex_qd[s_idx] = self.data.qvel[self._flex_z_vadr[s_idx]]

        fz_total = float(cw["top_fz"] + cw["bot_fz"])
        state: CatchState = {
            "t": self._t_now,
            "arm_q": arm_q,
            "arm_qd": arm_qd,
            "arm_flex_q": flex_q,
            "arm_flex_qd": flex_qd,
            "contact_torque_z": np.array([float(cw["top_torque_root_z"]), float(cw["bot_torque_root_z"])], dtype=float),
            "contact_fn_hull": np.array([float(cw["top_fn_hull"]), float(cw["bot_fn_hull"])], dtype=float),
            "contact_fn_pin": np.array([float(cw["top_fn_pin"]), float(cw["bot_fn_pin"])], dtype=float),
            "rocket_pos": st["pos"],
            "rocket_pin_pos": st["pin_pos"],
            "rocket_quat": st["quat"],
            "rocket_vel": st["vel"],
            "rocket_euler_deg": st["euler_deg"],
            "rocket_omega": st["omega"],
            "engine_cutoff": self.rocket_act.cutoff_time is not None,
            "fz_total": fz_total,
            "rocket_thrust_kN": float(self.rocket_act.thrust_state),
            "rocket_gimbal_rad": np.array([self.rocket_act.gx_state, self.rocket_act.gy_state], dtype=float),
        }
        return state, st, cw

    def _compute_max_bending_moment(self) -> float:
        if not self.assets.flexible:
            return 0.0
        m_max = 0.0
        qpos, qvel = self.data.qpos, self.data.qvel
        for s_idx in range(2):
            mz = self._kz_arr * qpos[self._flex_z_qadr[s_idx]] + self._bz_arr * qvel[self._flex_z_vadr[s_idx]]
            my = self._ky_arr * qpos[self._flex_y_qadr[s_idx]] + self._by_arr * qvel[self._flex_y_vadr[s_idx]]
            m_arm = float(np.max(np.hypot(mz, my)))
            if m_arm > m_max:
                m_max = m_arm
        return m_max

    def _sample_arm_target(self, pin_pos: np.ndarray, vel: np.ndarray) -> dict[str, np.ndarray]:
        z_clear = max(0.0, float(pin_pos[2]) - self.z_td_pin)
        target = self.arm_planner.sample(
            t_now=self._t_now,
            z_clear=z_clear,
            y_pin=float(pin_pos[1]),
            vy=float(vel[1]),
            vz=float(vel[2]),
        )
        if self.arm_planner.final_closing_active and self._t_close_start is None:
            self._t_close_start = self.arm_planner.t_final_start
        return target

    def reset(
        self,
        ic: CatchInitialCondition | None = None,
        dr_scale: float | None = None,
        episode_duration_s: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        scale = self.dr_scale if dr_scale is None else float(dr_scale)
        if ic is None:
            ic, self._window_tag = sample_coupled_ic(
                self.rng,
                self.params,
                window_mode=self.cfg.window_mode,
                dr_scale=scale,
                open_angle_deg=self.cfg.open_angle_deg,
                approach_open_angle_deg=self.cfg.approach_open_angle_deg,
                train_approach_max_z=self.cfg.train_approach_max_z,
            )
        else:
            self._window_tag = "approach" if ic.pin_clearance_z > 3.0 else "terminal"

        self.arm_planner = TwoStageMechazillaPlanner(
            open_angle_deg=ic.open_angle_deg,
            nominal_close_angle_rad=self.params.arm.nominal_close_angle_rad,
            corridor_clearance_deg=self.cfg.corridor_clearance_deg,
            close_trigger_clearance_m=self.cfg.close_trigger_clearance_m,
        )
        set_initial_3d_capture_state(self.model, self.data, self.params, ic)
        self.arm_ctrl.reset()
        self.rocket_ctrl.reset()
        self.rocket_act.reset()

        self._t_now = 0.0
        self._t_close_start = None
        self._step_idx = 0
        default_dur = (
            self.cfg.approach_duration_s if self._window_tag == "approach" else self.cfg.terminal_duration_s
        )
        self._ep_horizon_s = float(default_dur if episode_duration_s is None else episode_duration_s)
        self._prev_arm_act[:] = 0.0
        self._filt_arm_act[:] = 0.0
        self._filt_rock_res[:] = 0.0
        k_d0, b_d0, bias0 = decode_vic_action(self._filt_arm_act, self.cfg.action_map)
        self.arm_ctrl.set_impedance(k_d0, b_d0, bias0)

        self._ep_return = 0.0
        self._ep_peak_pin_fn = 0.0
        self._ep_peak_hull_fn = 0.0
        self._ep_peak_moment = 0.0

        state, st, cw = self._build_state()
        target = self._sample_arm_target(st["pin_pos"], st["vel"])
        obs = compute_coupled_observation(
            state=state,
            target=target,
            params=self.params,
            t_now=0.0,
            obs_time_scale_s=self.cfg.obs_time_scale_s,
            engine_cutoff=False,
            fz_total_kN=float(cw["top_fz"] + cw["bot_fz"]),
            thrust_kN=float(self.rocket_act.thrust_state),
            gimbal_rad=np.zeros(2, dtype=float),
            closing_active=self._t_close_start is not None,
        )
        return obs, {"ic": ic, "window": self._window_tag}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        a_clip = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        a_arm = float(np.clip(self.cfg.action_map.action_lpf_alpha, 0.05, 1.0))
        a_rock = float(np.clip(self.cfg.rocket_residual_lpf_alpha, 0.05, 1.0))
        self._filt_arm_act = (1.0 - a_arm) * self._filt_arm_act + a_arm * a_clip[:6]
        self._filt_rock_res = (1.0 - a_rock) * self._filt_rock_res + a_rock * a_clip[6:10]

        arm_a = self._filt_arm_act.copy()
        if self._t_close_start is None:
            arm_a[:] = 0.0
        k_d, b_d, bias = decode_vic_action(arm_a, self.cfg.action_map)
        self.arm_ctrl.set_impedance(k_d, b_d, bias)

        dt = self.params.contact.sim_dt
        step_peak_pin = 0.0
        step_peak_hull = 0.0
        step_max_moment = 0.0
        last_tau = np.zeros(2, dtype=float)

        for _ in range(self.cfg.ctrl_substeps):
            state, st, cw = self._build_state()
            target = self._sample_arm_target(st["pin_pos"], st["vel"])
            last_tau = self.arm_ctrl.update(target, state)
            self.data.ctrl[0] = float(last_tau[0])
            self.data.ctrl[1] = float(last_tau[1])

            r_cmd = self.rocket_ctrl.compute(
                pin_pos=st["pin_pos"],
                vel=st["vel"],
                quat_ib=st["quat"],
                omega_b=st["omega"],
                arm_q=state["arm_q"],
                residual=self._filt_rock_res,
                closing_active=self._t_close_start is not None,
                com_pos=st["pos"],
            )
            pin_fn_tot = float(cw["top_fn_pin"] + cw["bot_fn_pin"])
            self.rocket_act.apply(self.model, self.data, self._t_now, r_cmd, pin_fn_tot, float(st["pin_pos"][2]))

            step_peak_pin = max(step_peak_pin, float(cw["top_fn_pin"]), float(cw["bot_fn_pin"]))
            step_peak_hull = max(step_peak_hull, float(cw["top_fn_hull"]), float(cw["bot_fn_hull"]))
            step_max_moment = max(step_max_moment, self._compute_max_bending_moment())

            mujoco.mj_step(self.model, self.data)
            self._t_now += dt

        self._step_idx += 1
        next_state, st, cw = self._build_state()
        step_peak_pin = max(step_peak_pin, float(cw["top_fn_pin"]), float(cw["bot_fn_pin"]))
        step_peak_hull = max(step_peak_hull, float(cw["top_fn_hull"]), float(cw["bot_fn_hull"]))
        step_max_moment = max(step_max_moment, self._compute_max_bending_moment())

        self._ep_peak_pin_fn = max(self._ep_peak_pin_fn, step_peak_pin)
        self._ep_peak_hull_fn = max(self._ep_peak_hull_fn, step_peak_hull)
        self._ep_peak_moment = max(self._ep_peak_moment, step_max_moment)

        fz_total = float(cw["top_fz"] + cw["bot_fz"])
        flex_qd_norm = float(np.linalg.norm(next_state["arm_flex_qd"][:, 0]))

        reward, terms = compute_coupled_step_reward(
            pin_pos=st["pin_pos"],
            vel=st["vel"],
            tilt_deg=float(st["tilt_deg"]),
            omega=st["omega"],
            peak_pin_fn=step_peak_pin,
            peak_hull_fn=step_peak_hull,
            max_moment_kNm=step_max_moment,
            flex_qd_norm=flex_qd_norm,
            fz_total_kN=fz_total,
            tau_cmd=last_tau,
            arm_action=self._filt_arm_act,
            prev_arm_action=self._prev_arm_act,
            rocket_residual=self._filt_rock_res,
            params=self.params,
            cfg=self.cfg,
            engine_cutoff=self.rocket_act.cutoff_time is not None,
            arm_q=next_state["arm_q"],
            fn_pin_pair=next_state["contact_fn_pin"],
            closing_active=self._t_close_start is not None,
        )

        # Horizon check uses active episode duration (allows 4.0s terminal / 8.0s approach eval)
        terminated = False
        truncated = False
        reason = ""
        if float(st["pin_pos"][2]) < self.cfg.min_pin_z_m:
            terminated, reason = True, "dropped_below_arms"
        elif float(st["tilt_deg"]) > self.cfg.max_tilt_deg:
            terminated, reason = True, "excessive_tilt"
        elif not (self.cfg.min_rocket_x_m <= float(st["pin_pos"][0]) <= self.cfg.max_rocket_x_m):
            terminated, reason = True, "escaped_capture_window"
        elif step_max_moment > self.cfg.catastrophic_moment_kNm:
            terminated, reason = True, "structural_yield_failure"
        elif self._t_now >= self._ep_horizon_s - 1e-6:
            truncated, reason = True, "time_limit"

        caught, safe = False, False
        if terminated or truncated:
            ep_peak_force = max(self._ep_peak_pin_fn, self._ep_peak_hull_fn)
            caught, safe = evaluate_catch_success(
                pin_pos=st["pin_pos"],
                vel=st["vel"],
                tilt_deg=float(st["tilt_deg"]),
                fz_total_kN=fz_total,
                ep_peak_force_kN=ep_peak_force,
                ep_peak_moment_kNm=self._ep_peak_moment,
                params=self.params,
            )
            reward += compute_terminal_reward(
                terminated_fail=terminated,
                caught=caught,
                safe=safe,
                ep_peak_force_kN=ep_peak_force,
                ep_peak_moment_kNm=self._ep_peak_moment,
                params=self.params,
                weights=self.cfg.rewards,
            )

        if not math.isfinite(reward):
            reward = -self.cfg.rewards.failure_terminal_penalty
            terminated = True
            reason = "numerical_nan"

        self._ep_return += reward
        self._prev_arm_act = self._filt_arm_act.copy()

        next_target = self._sample_arm_target(st["pin_pos"], st["vel"])
        obs = compute_coupled_observation(
            state=next_state,
            target=next_target,
            params=self.params,
            t_now=self._t_now,
            obs_time_scale_s=self.cfg.obs_time_scale_s,
            engine_cutoff=self.rocket_act.cutoff_time is not None,
            fz_total_kN=fz_total,
            thrust_kN=float(self.rocket_act.thrust_state),
            gimbal_rad=np.array([self.rocket_act.gx_state, self.rocket_act.gy_state], dtype=float),
            closing_active=self._t_close_start is not None,
        )
        obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

        info: dict[str, Any] = {"t": self._t_now, "reason": reason, "window": self._window_tag, "terms": terms}
        if terminated or truncated:
            info["episode"] = {
                "return": float(self._ep_return),
                "length": int(self._step_idx),
                "window": self._window_tag,
                "caught": bool(caught),
                "safe": bool(safe),
                "peak_pin_fn_kN": float(self._ep_peak_pin_fn),
                "peak_hull_fn_kN": float(self._ep_peak_hull_fn),
                "peak_force_kN": float(max(self._ep_peak_pin_fn, self._ep_peak_hull_fn)),
                "peak_moment_kNm": float(self._ep_peak_moment),
                "final_tilt_deg": float(st["tilt_deg"]),
                "reason": reason,
            }
        return obs, float(reward), terminated, truncated, info


class DummyCoupledVecEnv:
    def __init__(self, cfg: CoupledCatchEnvCfg, num_envs: int = 1, base_seed: int = 0) -> None:
        self.num_envs = int(num_envs)
        self.obs_dim = COUPLED_OBS_DIM
        self.act_dim = COUPLED_ACT_DIM
        self.envs = [CoupledCatchEnv(cfg=cfg, seed=base_seed + i) for i in range(self.num_envs)]

    def set_dr_scale(self, scale: float) -> None:
        for e in self.envs:
            e.set_dr_scale(scale)

    def reset(self) -> np.ndarray:
        return np.stack([e.reset()[0] for e in self.envs], axis=0)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        obs_l, rew_l, term_l, trunc_l, infos = [], [], [], [], []
        for i, env in enumerate(self.envs):
            obs, rew, term, trunc, info = env.step(actions[i])
            if term or trunc:
                info["final_observation"] = obs.copy()
                obs, _ = env.reset()
            obs_l.append(obs)
            rew_l.append(rew)
            term_l.append(term)
            trunc_l.append(trunc)
            infos.append(info)
        return (
            np.stack(obs_l, axis=0),
            np.asarray(rew_l, dtype=np.float32),
            np.asarray(term_l, dtype=bool),
            np.asarray(trunc_l, dtype=bool),
            infos,
        )

    def close(self) -> None:
        pass


def _coupled_worker_loop(
    remote: Connection,
    parent_remote: Connection,
    cfg: CoupledCatchEnvCfg,
    seed: int,
) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    parent_remote.close()
    env = CoupledCatchEnv(cfg=cfg, seed=seed)
    try:
        while True:
            cmd, payload = remote.recv()
            if cmd == "reset":
                obs, _ = env.reset()
                remote.send(obs)
            elif cmd == "step":
                obs, rew, term, trunc, info = env.step(payload)
                if term or trunc:
                    info["final_observation"] = obs.copy()
                    obs, _ = env.reset()
                remote.send((obs, rew, term, trunc, info))
            elif cmd == "set_dr_scale":
                env.set_dr_scale(float(payload))
                remote.send(None)
            elif cmd == "close":
                remote.close()
                break
            else:
                raise ValueError(f"Unknown worker command: {cmd}")
    except EOFError:
        pass


class SubprocCoupledVecEnv:
    def __init__(self, cfg: CoupledCatchEnvCfg, num_envs: int, base_seed: int = 0) -> None:
        self.num_envs = int(num_envs)
        self.obs_dim = COUPLED_OBS_DIM
        self.act_dim = COUPLED_ACT_DIM
        self._closed = False
        ctx = mp.get_context("spawn")
        self._remotes, self._work_remotes = zip(*[ctx.Pipe() for _ in range(self.num_envs)], strict=True)
        self._procs = []
        for idx, (wr, r) in enumerate(zip(self._work_remotes, self._remotes, strict=True)):
            p = ctx.Process(target=_coupled_worker_loop, args=(wr, r, cfg, base_seed + idx), daemon=True)
            p.start()
            wr.close()
            self._procs.append(p)

    def set_dr_scale(self, scale: float) -> None:
        for r in self._remotes:
            r.send(("set_dr_scale", float(scale)))
        for r in self._remotes:
            r.recv()

    def reset(self) -> np.ndarray:
        for r in self._remotes:
            r.send(("reset", None))
        return np.stack([r.recv() for r in self._remotes], axis=0)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        for r, a in zip(self._remotes, actions, strict=True):
            r.send(("step", a))
        results = [r.recv() for r in self._remotes]
        obs_l, rew_l, term_l, trunc_l, infos = zip(*results, strict=True)
        return (
            np.stack(obs_l, axis=0),
            np.asarray(rew_l, dtype=np.float32),
            np.asarray(term_l, dtype=bool),
            np.asarray(trunc_l, dtype=bool),
            list(infos),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for r in self._remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()


def make_coupled_vec_env(
    cfg: CoupledCatchEnvCfg, num_envs: int, base_seed: int = 0
) -> DummyCoupledVecEnv | SubprocCoupledVecEnv:
    if num_envs <= 1:
        return DummyCoupledVecEnv(cfg=cfg, num_envs=1, base_seed=base_seed)
    return SubprocCoupledVecEnv(cfg=cfg, num_envs=num_envs, base_seed=base_seed)
