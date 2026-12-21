"""3D 6-DOF MuJoCo RL environment and spawn-safe parallel vectorized wrapper."""

from __future__ import annotations

import math
import multiprocessing as mp
from multiprocessing.connection import Connection
import os
from typing import Any

import mujoco
import numpy as np

from rocket_catch.assets import get_system
from rocket_catch.controllers.base import CatchState
from rocket_catch.controllers.impedance import AdmittanceImpedanceController
from rocket_catch.dynamics.contact import extract_contact_wrenches
from rocket_catch.dynamics.fsm import compute_trapezoidal_fsm_params
from rocket_catch.dynamics.params import SystemParams
from rocket_catch.dynamics.thrust import HoverDescentThrustModel
from rocket_catch.runner.mujoco_sim import (
    CatchInitialCondition,
    get_rocket_6dof_state,
    set_initial_3d_capture_state,
)
from rocket_catch.tasks.mujoco_rl.catch_vic.cfg import CatchVICEnvCfg
from rocket_catch.tasks.mujoco_rl.catch_vic.mdp import (
    ACT_DIM,
    OBS_DIM,
    check_termination,
    compute_observation,
    compute_step_reward,
    compute_terminal_reward,
    decode_vic_action,
    evaluate_catch_success,
)
from rocket_catch.trajectories.arm_close import QuinticCloseTrajectory


def sample_random_ic(
    rng: np.random.Generator,
    params: SystemParams,
    dr_scale: float = 1.0,
    open_angle_deg: float = 14.0,
) -> CatchInitialCondition:
    """Sample a 3D 6-DOF rocket initial condition inside ``ErrorEnvelopeParams``.

    ``dr_scale`` linearly scales dispersion around the nominal hover-descent state
    (``0.0`` = nominal zero-error catch, ``1.0`` = full 3D error envelope).
    """
    s = float(np.clip(dr_scale, 0.0, 1.5))
    env = params.error_envelope
    r = params.rocket

    dx = float(rng.uniform(*env.pos_x_range)) * s
    dy = float(rng.uniform(*env.pos_y_range)) * s
    vx = float(rng.uniform(*env.vel_x_range)) * s
    vy = float(rng.uniform(*env.vel_y_range)) * s
    vz_nom = r.nominal_descent_vz
    vz_raw = float(rng.uniform(*env.vel_z_range))
    vz = vz_nom + (vz_raw - vz_nom) * s

    roll = float(rng.uniform(*env.tilt_deg_range)) * s
    pitch = float(rng.uniform(*env.tilt_deg_range)) * s
    yaw = float(rng.uniform(*env.yaw_deg_range)) * s
    wx = float(rng.uniform(*env.omega_xy_range)) * s
    wy = float(rng.uniform(*env.omega_xy_range)) * s
    wz = float(rng.uniform(*env.omega_z_range)) * s
    pin_z_clear = 1.20 + float(rng.uniform(-0.15, 0.15)) * min(s, 1.0)

    return CatchInitialCondition(
        rocket_pos_xy=(r.nominal_x + dx, r.nominal_y + dy),
        pin_clearance_z=pin_z_clear,
        rocket_vel_xyz=(vx, vy, vz),
        rocket_euler_deg=(roll, pitch, yaw),
        rocket_omega_xyz=(wx, wy, wz),
        open_angle_deg=open_angle_deg,
    )


class CatchVICEnv:
    """Single-process 3D 6-DOF flexible catch-arm Variable-Impedance RL environment.

    Outer RL policy runs at 50 Hz (``ctrl_substeps = 10`` physics steps of ``0.002 s``),
    outputting normalized actions ``a in [-1, 1]^6`` that modulate per-arm virtual
    stiffness ``K_d``, virtual damping ``B_d``, and compliant angle bias ``delta_q_bias``
    inside :class:`AdmittanceImpedanceController`.
    """

    obs_dim: int = OBS_DIM
    act_dim: int = ACT_DIM

    def __init__(self, cfg: CatchVICEnvCfg | None = None, seed: int = 0) -> None:
        self.cfg = cfg or CatchVICEnvCfg()
        self.rng = np.random.default_rng(seed)
        self.dr_scale = float(self.cfg.dr_scale)

        self.assets = get_system(self.cfg.system_name)
        self.params = self.assets.params
        self.model = self.assets.load_model()
        self.data = mujoco.MjData(self.model)

        self.kz_list, self.bz_list = compute_trapezoidal_fsm_params(
            self.params.arm,
            axis="horiz",
            stiffness_scale=self.params.fsm_stiffness_scale,
            damping_beta=self.params.fsm_damping_beta_horiz,
        )
        self.ky_list, self.by_list = compute_trapezoidal_fsm_params(
            self.params.arm,
            axis="vert",
            stiffness_scale=self.params.fsm_stiffness_scale,
            damping_beta=self.params.fsm_damping_beta_vert,
        )

        self.controller = AdmittanceImpedanceController(
            self.params,
            m_d=self.cfg.action_map.m_d,
            flex_damp_gain=self.cfg.action_map.flex_damp_gain,
        )
        self.thrust_model = HoverDescentThrustModel(self.params.rocket, self.params.contact)
        self.trajectory = QuinticCloseTrajectory.from_degrees(
            open_angle_deg=self.cfg.open_angle_deg,
            nominal_close_angle_rad=self.params.arm.nominal_close_angle_rad,
            corridor_clearance_deg=self.cfg.corridor_clearance_deg,
            duration_s=self.cfg.close_duration_s,
        )

        # Pre-cache MuJoCo joint IDs and addresses for fast stepping
        self._top_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "top_root_drive")
        self._bot_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bot_root_drive")
        self._top_qadr = int(self.model.jnt_qposadr[self._top_jid])
        self._bot_qadr = int(self.model.jnt_qposadr[self._bot_jid])
        self._top_vadr = int(self.model.jnt_dofadr[self._top_jid])
        self._bot_vadr = int(self.model.jnt_dofadr[self._bot_jid])

        self._flex_z_qadr = np.full((2, self.params.arm.n_segments), -1, dtype=int)
        self._flex_z_vadr = np.full((2, self.params.arm.n_segments), -1, dtype=int)
        self._flex_y_qadr = np.full((2, self.params.arm.n_segments), -1, dtype=int)
        self._flex_y_vadr = np.full((2, self.params.arm.n_segments), -1, dtype=int)
        for s_idx, prefix in enumerate(("top", "bot")):
            for j_idx in range(self.params.arm.n_segments):
                jid_z = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_flex_z_{j_idx}")
                if jid_z >= 0:
                    self._flex_z_qadr[s_idx, j_idx] = int(self.model.jnt_qposadr[jid_z])
                    self._flex_z_vadr[s_idx, j_idx] = int(self.model.jnt_dofadr[jid_z])
                jid_y = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_flex_y_{j_idx}")
                if jid_y >= 0:
                    self._flex_y_qadr[s_idx, j_idx] = int(self.model.jnt_qposadr[jid_y])
                    self._flex_y_vadr[s_idx, j_idx] = int(self.model.jnt_dofadr[jid_y])
        self._kz_arr = np.asarray(self.kz_list, dtype=float)
        self._bz_arr = np.asarray(self.bz_list, dtype=float)
        self._ky_arr = np.asarray(self.ky_list, dtype=float)
        self._by_arr = np.asarray(self.by_list, dtype=float)

        self._t_now: float = 0.0
        self._step_idx: int = 0
        self._prev_action = np.zeros(ACT_DIM, dtype=np.float32)
        self._filt_action = np.zeros(ACT_DIM, dtype=np.float32)
        self._ep_return: float = 0.0
        self._ep_peak_pin_fn: float = 0.0
        self._ep_peak_hull_fn: float = 0.0
        self._ep_peak_moment: float = 0.0
        self._current_ic: CatchInitialCondition | None = None

    def set_dr_scale(self, scale: float) -> None:
        """Adjust domain randomization scale online (for curriculum training)."""
        self.dr_scale = float(np.clip(scale, 0.0, 1.5))

    def _build_state_and_metrics(self) -> tuple[CatchState, dict[str, Any], dict[str, float]]:
        cw = extract_contact_wrenches(self.model, self.data, self.params.arm)
        st = get_rocket_6dof_state(self.model, self.data, self.params.rocket.com_below_pin)

        arm_q = np.array([self.data.qpos[self._top_qadr], self.data.qpos[self._bot_qadr]], dtype=float)
        arm_qd = np.array([self.data.qvel[self._top_vadr], self.data.qvel[self._bot_vadr]], dtype=float)

        flex_q = np.zeros((2, self.params.arm.n_segments), dtype=float)
        flex_qd = np.zeros((2, self.params.arm.n_segments), dtype=float)
        if self.assets.flexible:
            for s_idx in range(2):
                for j_idx in range(self.params.arm.n_segments):
                    qadr = self._flex_z_qadr[s_idx, j_idx]
                    if qadr >= 0:
                        flex_q[s_idx, j_idx] = self.data.qpos[qadr]
                        flex_qd[s_idx, j_idx] = self.data.qvel[self._flex_z_vadr[s_idx, j_idx]]

        fz_total = float(cw["top_fz"] + cw["bot_fz"])
        state_dict: CatchState = {
            "t": self._t_now,
            "arm_q": arm_q,
            "arm_qd": arm_qd,
            "arm_flex_q": flex_q,
            "arm_flex_qd": flex_qd,
            "contact_torque_z": np.array(
                [float(cw["top_torque_root_z"]), float(cw["bot_torque_root_z"])], dtype=float
            ),
            "contact_fn_hull": np.array([float(cw["top_fn_hull"]), float(cw["bot_fn_hull"])], dtype=float),
            "contact_fn_pin": np.array([float(cw["top_fn_pin"]), float(cw["bot_fn_pin"])], dtype=float),
            "rocket_pos": st["pos"],
            "rocket_pin_pos": st["pin_pos"],
            "rocket_vel": st["vel"],
            "rocket_euler_deg": st["euler_deg"],
            "rocket_omega": st["omega"],
            "engine_cutoff": self.thrust_model.cutoff_time is not None,
            "fz_total": fz_total,
        }
        return state_dict, st, cw

    def _compute_max_bending_moment(self) -> float:
        if not self.assets.flexible:
            return 0.0
        m_max = 0.0
        qpos = self.data.qpos
        qvel = self.data.qvel
        for s_idx in range(2):
            qz = qpos[self._flex_z_qadr[s_idx]]
            qdz = qvel[self._flex_z_vadr[s_idx]]
            qy = qpos[self._flex_y_qadr[s_idx]]
            qdy = qvel[self._flex_y_vadr[s_idx]]
            mz = self._kz_arr * qz + self._bz_arr * qdz
            my = self._ky_arr * qy + self._by_arr * qdy
            m_arm = float(np.max(np.hypot(mz, my)))
            if m_arm > m_max:
                m_max = m_arm
        return m_max

    def reset(
        self,
        ic: CatchInitialCondition | None = None,
        dr_scale: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset MuJoCo simulation and return initial 27-D observation."""
        scale = self.dr_scale if dr_scale is None else float(dr_scale)
        self._current_ic = (
            ic
            if ic is not None
            else sample_random_ic(self.rng, self.params, dr_scale=scale, open_angle_deg=self.cfg.open_angle_deg)
        )
        set_initial_3d_capture_state(self.model, self.data, self.params, self._current_ic)
        self.controller.reset()
        self.thrust_model.reset()

        self._t_now = 0.0
        self._step_idx = 0
        self._prev_action[:] = 0.0
        self._filt_action[:] = 0.0
        k_d0, b_d0, bias0 = decode_vic_action(self._filt_action, self.cfg.action_map)
        self.controller.set_impedance(k_d0, b_d0, bias0)
        self._ep_return = 0.0
        self._ep_peak_pin_fn = 0.0
        self._ep_peak_hull_fn = 0.0
        self._ep_peak_moment = 0.0

        state_dict, _, cw = self._build_state_and_metrics()
        target_dict = self.trajectory.sample(0.0)
        obs = compute_observation(
            state=state_dict,
            target=target_dict,
            params=self.params,
            t_now=0.0,
            episode_duration_s=self.cfg.obs_time_scale_s,
            engine_cutoff=False,
            fz_total_kN=float(cw["top_fz"] + cw["bot_fz"]),
        )
        return obs, {"ic": self._current_ic}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance environment by one 50 Hz RL control step (10 x 0.002 s physics substeps)."""
        a_clip = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        alpha = float(np.clip(self.cfg.action_map.action_lpf_alpha, 0.05, 1.0))
        self._filt_action = (1.0 - alpha) * self._filt_action + alpha * a_clip
        k_d, b_d, bias = decode_vic_action(self._filt_action, self.cfg.action_map)
        self.controller.set_impedance(k_d, b_d, bias)

        dt = self.params.contact.sim_dt
        step_peak_pin = 0.0
        step_peak_hull = 0.0
        step_max_moment = 0.0
        last_tau = np.zeros(2, dtype=float)

        for _ in range(self.cfg.ctrl_substeps):
            state_dict, _, cw = self._build_state_and_metrics()
            self.thrust_model.update(
                self.model, self.data, self._t_now, float(cw["top_fn_pin"] + cw["bot_fn_pin"])
            )
            target_dict = self.trajectory.sample(self._t_now)
            last_tau = self.controller.update(target_dict, state_dict)
            self.data.ctrl[0] = float(last_tau[0])
            self.data.ctrl[1] = float(last_tau[1])

            step_peak_pin = max(step_peak_pin, float(cw["top_fn_pin"]), float(cw["bot_fn_pin"]))
            step_peak_hull = max(step_peak_hull, float(cw["top_fn_hull"]), float(cw["bot_fn_hull"]))
            step_max_moment = max(step_max_moment, self._compute_max_bending_moment())

            mujoco.mj_step(self.model, self.data)
            self._t_now += dt

        self._step_idx += 1
        # Post-step state for s_{t+1}, reward, and termination
        next_state, st, cw = self._build_state_and_metrics()
        step_peak_pin = max(step_peak_pin, float(cw["top_fn_pin"]), float(cw["bot_fn_pin"]))
        step_peak_hull = max(step_peak_hull, float(cw["top_fn_hull"]), float(cw["bot_fn_hull"]))
        step_max_moment = max(step_max_moment, self._compute_max_bending_moment())

        self._ep_peak_pin_fn = max(self._ep_peak_pin_fn, step_peak_pin)
        self._ep_peak_hull_fn = max(self._ep_peak_hull_fn, step_peak_hull)
        self._ep_peak_moment = max(self._ep_peak_moment, step_max_moment)

        fz_total = float(cw["top_fz"] + cw["bot_fz"])
        flex_qd_norm = float(np.linalg.norm(next_state["arm_flex_qd"][:, 0]))

        reward, terms = compute_step_reward(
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
            action=self._filt_action,
            prev_action=self._prev_action,
            params=self.params,
            weights=self.cfg.rewards,
            engine_cutoff=self.thrust_model.cutoff_time is not None,
            arm_q=next_state["arm_q"],
            fn_pin_pair=next_state["contact_fn_pin"],
        )

        terminated, truncated, reason = check_termination(
            pin_pos=st["pin_pos"],
            tilt_deg=float(st["tilt_deg"]),
            max_moment_kNm=step_max_moment,
            t_now=self._t_now,
            cfg=self.cfg,
        )

        caught = False
        safe = False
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

        # Guard against any numerical divergence
        if not math.isfinite(reward):
            reward = -self.cfg.rewards.failure_terminal_penalty
            terminated = True
            reason = "numerical_nan"

        self._ep_return += reward
        self._prev_action = self._filt_action.copy()

        next_target = self.trajectory.sample(self._t_now)
        obs = compute_observation(
            state=next_state,
            target=next_target,
            params=self.params,
            t_now=self._t_now,
            episode_duration_s=self.cfg.obs_time_scale_s,
            engine_cutoff=self.thrust_model.cutoff_time is not None,
            fz_total_kN=fz_total,
        )
        obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

        info: dict[str, Any] = {
            "t": self._t_now,
            "reason": reason,
            "k_d": k_d,
            "b_d": b_d,
            "terms": terms,
        }
        if terminated or truncated:
            info["episode"] = {
                "return": float(self._ep_return),
                "length": int(self._step_idx),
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


class DummyVecEnv:
    """In-process vectorized wrapper for ``num_envs == 1`` or debugging."""

    def __init__(self, cfg: CatchVICEnvCfg, num_envs: int = 1, base_seed: int = 0) -> None:
        self.num_envs = int(num_envs)
        self.obs_dim = OBS_DIM
        self.act_dim = ACT_DIM
        self.envs = [CatchVICEnv(cfg=cfg, seed=base_seed + i) for i in range(self.num_envs)]

    def set_dr_scale(self, scale: float) -> None:
        for e in self.envs:
            e.set_dr_scale(scale)

    def reset(self) -> np.ndarray:
        return np.stack([e.reset()[0] for e in self.envs], axis=0)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        obs_list, rew_list, term_list, trunc_list, infos = [], [], [], [], []
        for i, env in enumerate(self.envs):
            obs, rew, term, trunc, info = env.step(actions[i])
            if term or trunc:
                info["final_observation"] = obs.copy()
                obs, _ = env.reset()
            obs_list.append(obs)
            rew_list.append(rew)
            term_list.append(term)
            trunc_list.append(trunc)
            infos.append(info)
        return (
            np.stack(obs_list, axis=0),
            np.asarray(rew_list, dtype=np.float32),
            np.asarray(term_list, dtype=bool),
            np.asarray(trunc_list, dtype=bool),
            infos,
        )

    def close(self) -> None:
        pass


def _worker_loop(
    remote: Connection,
    parent_remote: Connection,
    cfg: CatchVICEnvCfg,
    seed: int,
) -> None:
    """Top-level spawn-safe worker loop for parallel MuJoCo rollouts on Windows/Linux."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    parent_remote.close()
    env = CatchVICEnv(cfg=cfg, seed=seed)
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


class SubprocVecEnv:
    """Spawn-safe multiprocessing vectorized MuJoCo environment for fast CPU PPO."""

    def __init__(self, cfg: CatchVICEnvCfg, num_envs: int, base_seed: int = 0) -> None:
        self.num_envs = int(num_envs)
        self.obs_dim = OBS_DIM
        self.act_dim = ACT_DIM
        self._closed = False

        ctx = mp.get_context("spawn")
        self._remotes, self._work_remotes = zip(*[ctx.Pipe() for _ in range(self.num_envs)], strict=True)
        self._procs = []
        for idx, (work_remote, remote) in enumerate(zip(self._work_remotes, self._remotes, strict=True)):
            proc = ctx.Process(
                target=_worker_loop,
                args=(work_remote, remote, cfg, base_seed + idx),
                daemon=True,
            )
            proc.start()
            work_remote.close()
            self._procs.append(proc)

    def set_dr_scale(self, scale: float) -> None:
        for remote in self._remotes:
            remote.send(("set_dr_scale", float(scale)))
        for remote in self._remotes:
            remote.recv()

    def reset(self) -> np.ndarray:
        for remote in self._remotes:
            remote.send(("reset", None))
        return np.stack([remote.recv() for remote in self._remotes], axis=0)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        for remote, act in zip(self._remotes, actions, strict=True):
            remote.send(("step", act))
        results = [remote.recv() for remote in self._remotes]
        obs_list, rew_list, term_list, trunc_list, infos = zip(*results, strict=True)
        return (
            np.stack(obs_list, axis=0),
            np.asarray(rew_list, dtype=np.float32),
            np.asarray(term_list, dtype=bool),
            np.asarray(trunc_list, dtype=bool),
            list(infos),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for remote in self._remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()


def make_vec_env(cfg: CatchVICEnvCfg, num_envs: int, base_seed: int = 0) -> DummyVecEnv | SubprocVecEnv:
    """Create ``DummyVecEnv`` for 1 env or ``SubprocVecEnv`` for parallel rollouts."""
    if num_envs <= 1:
        return DummyVecEnv(cfg=cfg, num_envs=1, base_seed=base_seed)
    return SubprocVecEnv(cfg=cfg, num_envs=num_envs, base_seed=base_seed)
