"""Stabilized PyTorch PPO trainer with return normalization, separate optimizers & KL early-stop."""

from __future__ import annotations

import csv
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rocket_catch.controllers.impedance import AdmittanceImpedanceController
from rocket_catch.controllers.pd import RootPDController
from rocket_catch.runner.mujoco_sim import CatchInitialCondition, run_catch_episode
from rocket_catch.tasks.mujoco_rl.catch_vic.cfg import CatchVICEnvCfg, PPOCfg
from rocket_catch.tasks.mujoco_rl.catch_vic.env import CatchVICEnv, make_vec_env
from rocket_catch.tasks.mujoco_rl.catch_vic.mdp import ACT_DIM, OBS_DIM
from rocket_catch.tasks.mujoco_rl.ppo.network import ActorCritic, ReturnScaler, RunningMeanStd
from rocket_catch.trajectories.arm_close import QuinticCloseTrajectory

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_validation_suite() -> list[tuple[str, CatchInitialCondition]]:
    """Return a fixed 9-case 3D 6-DOF test suite for deterministic PPO validation."""
    return [
        ("nominal", CatchInitialCondition((7.5, 0.00), 1.20, (0.0, 0.00, -1.20), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))),
        ("off_nom_std", CatchInitialCondition((7.5, 0.35), 1.20, (0.0, 0.60, -1.30), (2.0, -1.5, 3.0), (0.02, -0.02, 0.03))),
        ("pos_y_high", CatchInitialCondition((7.5, 0.65), 1.20, (0.0, 0.50, -1.35), (2.5, 1.0, 4.0), (0.03, 0.01, 0.02))),
        ("neg_y_high", CatchInitialCondition((7.5, -0.65), 1.20, (0.0, -0.50, -1.35), (-2.5, -1.0, -4.0), (-0.03, -0.01, -0.02))),
        ("fast_vy_pos", CatchInitialCondition((7.3, 0.25), 1.25, (0.4, 1.05, -1.40), (3.0, 1.5, 5.0), (0.04, 0.02, 0.04))),
        ("fast_vy_neg", CatchInitialCondition((7.7, -0.25), 1.15, (-0.4, -1.05, -1.40), (-3.0, -1.5, -5.0), (-0.04, -0.02, -0.04))),
        ("steep_vz", CatchInitialCondition((7.5, 0.20), 1.20, (0.2, 0.35, -1.85), (1.5, -2.0, 2.0), (0.02, -0.03, 0.02))),
        ("fwd_dx_tilt", CatchInitialCondition((8.1, 0.30), 1.15, (0.6, 0.45, -1.50), (3.5, 3.0, 6.0), (0.04, 0.04, 0.05))),
        ("aft_dx_tilt", CatchInitialCondition((6.9, -0.30), 1.25, (-0.6, -0.45, -1.50), (-3.5, -3.0, -6.0), (-0.04, -0.04, -0.05))),
    ]


@torch.no_grad()
def evaluate_policy_suite(
    model: ActorCritic,
    obs_rms: RunningMeanStd,
    env_cfg: CatchVICEnvCfg,
    device: torch.device,
    cases: list[tuple[str, CatchInitialCondition]] | None = None,
) -> dict[str, Any]:
    """Deterministically evaluate the current PPO policy on the fixed 9-case 3D suite."""
    eval_cfg = replace(env_cfg, episode_duration_s=env_cfg.eval_episode_duration_s)
    eval_env = CatchVICEnv(cfg=eval_cfg, seed=999)
    suite = cases or build_validation_suite()
    model.eval()

    returns, peak_forces, peak_pins, peak_hulls, peak_moments = [], [], [], [], []
    caught_count, safe_count = 0, 0
    per_case: list[dict[str, Any]] = []

    for name, ic in suite:
        obs, _ = eval_env.reset(ic=ic, dr_scale=0.0)
        done = False
        ep_info: dict[str, Any] = {}
        while not done:
            obs_norm = obs_rms.normalize(obs)
            obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=device).unsqueeze(0)
            act = model.act_deterministic(obs_t).squeeze(0).cpu().numpy()
            obs, _, term, trunc, info = eval_env.step(act)
            done = term or trunc
            if done and "episode" in info:
                ep_info = info["episode"]

        caught = bool(ep_info.get("caught", False))
        safe = bool(ep_info.get("safe", False))
        caught_count += int(caught)
        safe_count += int(safe)
        returns.append(float(ep_info.get("return", 0.0)))
        peak_forces.append(float(ep_info.get("peak_force_kN", 0.0)))
        peak_pins.append(float(ep_info.get("peak_pin_fn_kN", 0.0)))
        peak_hulls.append(float(ep_info.get("peak_hull_fn_kN", 0.0)))
        peak_moments.append(float(ep_info.get("peak_moment_kNm", 0.0)))
        per_case.append({"case": name, **ep_info})

    model.train()
    n = max(len(suite), 1)
    return {
        "eval_mean_return": float(np.mean(returns)),
        "eval_catch_rate": float(caught_count / n),
        "eval_safe_rate": float(safe_count / n),
        "eval_mean_peak_force_kN": float(np.mean(peak_forces)),
        "eval_max_peak_force_kN": float(np.max(peak_forces)),
        "eval_mean_peak_pin_kN": float(np.mean(peak_pins)),
        "eval_mean_peak_hull_kN": float(np.mean(peak_hulls)),
        "eval_mean_peak_moment_kNm": float(np.mean(peak_moments)),
        "per_case": per_case,
    }


def _evaluate_classical_baseline(
    ctrl_name: str,
    env_cfg: CatchVICEnvCfg,
    cases: list[tuple[str, CatchInitialCondition]],
) -> dict[str, float]:
    """Quickly benchmark Level 1 PD or Level 2 Impedance on the identical 9-case suite."""
    eval_cfg = replace(env_cfg, episode_duration_s=env_cfg.eval_episode_duration_s)
    eval_env = CatchVICEnv(cfg=eval_cfg, seed=999)
    assets = eval_env.assets
    params = assets.params
    traj = QuinticCloseTrajectory.from_degrees(
        open_angle_deg=env_cfg.open_angle_deg,
        nominal_close_angle_rad=params.arm.nominal_close_angle_rad,
        corridor_clearance_deg=env_cfg.corridor_clearance_deg,
        duration_s=env_cfg.close_duration_s,
    )
    ctrl = RootPDController(params) if ctrl_name == "pd" else AdmittanceImpedanceController(params)

    caught, safe = 0, 0
    peaks = []
    for _, ic in cases:
        res = run_catch_episode(assets, ctrl, traj, ic=ic, duration_s=env_cfg.eval_episode_duration_s)
        m = res["metrics"]
        pf = max(float(m["peak_pin_fn_kN"]), float(m["peak_hull_fn_kN"]))
        pm = float(m["max_combined_moment_kNm"])
        c = bool(m["catch_success"])
        s = c and (pf <= params.contact.allowable_contact_force) and (pm <= params.contact.yield_root_moment)
        caught += int(c)
        safe += int(s)
        peaks.append(pf)

    n = max(len(cases), 1)
    return {
        "catch_rate": float(caught / n),
        "safe_rate": float(safe / n),
        "mean_peak_force_kN": float(np.mean(peaks)),
        "max_peak_force_kN": float(np.max(peaks)),
    }


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _plot_training_curves(history: list[dict[str, float]], out_path: Path) -> None:
    if not history:
        return
    steps = [h["global_step"] / 1000.0 for h in history]
    train_ret = [h["train_mean_return"] for h in history]
    train_safe = [h["train_safe_rate"] * 100.0 for h in history]
    train_force = [h["train_mean_peak_force_kN"] for h in history]
    vf_loss = [h["vf_loss"] for h in history]
    ent = [h["entropy"] for h in history]

    eval_pts = [h for h in history if not math.isnan(h.get("eval_safe_rate", float("nan")))]
    eval_steps = [h["global_step"] / 1000.0 for h in eval_pts]
    eval_ret = [h["eval_mean_return"] for h in eval_pts]
    eval_safe = [h["eval_safe_rate"] * 100.0 for h in eval_pts]
    eval_force = [h["eval_mean_peak_force_kN"] for h in eval_pts]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=140)
    fig.suptitle("PPO 三维 6-DOF 变阻抗柔顺捕获训练曲线", fontsize=13.5, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(steps, train_ret, color="#2563eb", lw=1.8, alpha=0.85, label="训练均值回报")
    if eval_pts:
        ax.plot(eval_steps, eval_ret, "o-", color="#ea580c", lw=2.0, ms=4.5, label="9-工况验证回报")
    ax.set_xlabel("环境控制步数 (k steps)")
    ax.set_ylabel("回合累计回报")
    ax.set_title("(a) 回合回报收敛曲线")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=9)

    ax = axes[0, 1]
    ax.plot(steps, train_safe, color="#16a34a", lw=1.8, alpha=0.85, label="训练安全捕获率")
    if eval_pts:
        ax.plot(eval_steps, eval_safe, "s-", color="#15803d", lw=2.0, ms=4.5, label="9-工况验证安全率")
    ax.set_ylim(-5.0, 105.0)
    ax.set_xlabel("环境控制步数 (k steps)")
    ax.set_ylabel("安全捕获率 (%)")
    ax.set_title("(b) 满足 ≤600 kN 红线的安全捕获率")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=9)

    ax = axes[1, 0]
    ax.plot(steps, train_force, color="#dc2626", lw=1.8, alpha=0.85, label="训练均值峰值力")
    if eval_pts:
        ax.plot(eval_steps, eval_force, "^-", color="#7c3aed", lw=2.0, ms=4.5, label="9-工况验证均值峰值力")
    ax.axhline(600.0, color="k", ls=":", lw=1.3, label="许用接触力红线 (600 kN)")
    ax.set_xlabel("环境控制步数 (k steps)")
    ax.set_ylabel("单臂峰值接触力 (kN)")
    ax.set_title("(c) 峰值碰撞力削减过程")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    ax.plot(steps, vf_loss, color="#d97706", lw=1.6, label="Value Loss (归一化)")
    ax.set_xlabel("环境控制步数 (k steps)")
    ax.set_ylabel("Value Loss", color="#d97706")
    ax.set_title("(d) 归一化价值损失与策略熵收敛")
    ax.grid(True, ls="--", alpha=0.4)
    ax2 = ax.twinx()
    ax2.plot(steps, ent, "--", color="#0284c7", lw=1.6, label="Policy Entropy")
    ax2.set_ylabel("Entropy", color="#0284c7")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8.5)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


class PPOTrainer:
    """Stabilized self-contained PyTorch PPO trainer for 3D Variable-Impedance Control.

    Key stability upgrades over naive PPO:
        1. Tanh-squashed Gaussian policy with exact change-of-variables log-prob.
        2. Running discounted-return scaling (:class:`ReturnScaler`) keeping ``vf_loss`` O(0.1).
        3. Separate Actor & Critic Adam optimizers with independent gradient-norm clipping.
        4. Smooth-L1 critic loss (no mismatched ``vf_clip_eps`` on raw returns).
        5. Minibatch KL early stopping (``approx_kl > 1.5 * target_kl``) to prevent collapse.
    """

    def __init__(
        self,
        env_cfg: CatchVICEnvCfg | None = None,
        ppo_cfg: PPOCfg | None = None,
        curriculum_warmup_frac: float = 0.25,
    ) -> None:
        self.env_cfg = env_cfg or CatchVICEnvCfg()
        self.ppo_cfg = ppo_cfg or PPOCfg()
        self.curriculum_warmup_frac = float(np.clip(curriculum_warmup_frac, 0.0, 0.8))

        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        self.device = _resolve_device(self.ppo_cfg.device)
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 1))

        self.save_dir = Path(self.ppo_cfg.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        np.random.seed(self.ppo_cfg.seed)
        torch.manual_seed(self.ppo_cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.ppo_cfg.seed)

        self.model = ActorCritic(
            obs_dim=OBS_DIM,
            act_dim=ACT_DIM,
            hidden_dims=self.ppo_cfg.hidden_dims,
            init_log_std=self.ppo_cfg.init_log_std,
            use_tanh_action=True,
        ).to(self.device)
        self.actor_optimizer = torch.optim.Adam(
            self.model.actor_parameters(), lr=self.ppo_cfg.actor_lr, eps=1e-5
        )
        self.critic_optimizer = torch.optim.Adam(
            self.model.critic_parameters(), lr=self.ppo_cfg.critic_lr, eps=1e-5
        )
        self.obs_rms = RunningMeanStd(OBS_DIM)
        self.ret_scaler = ReturnScaler(num_envs=self.ppo_cfg.num_envs, gamma=self.ppo_cfg.gamma)

        self.global_step = 0
        self.best_score: tuple[float, float, float, float] = (-1.0, -1.0, -1e9, -1e9)
        self.history: list[dict[str, float]] = []

    def save_checkpoint(self, path: Path, eval_metrics: dict[str, Any] | None = None) -> Path:
        """Save policy weights, normalizers, and full configuration."""
        payload = {
            "actor_critic": self.model.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "obs_rms": self.obs_rms.state_dict(),
            "ret_rms": self.ret_scaler.state_dict(),
            "use_tanh_action": bool(self.model.use_tanh_action),
            "env_cfg": asdict(self.env_cfg),
            "ppo_cfg": asdict(self.ppo_cfg),
            "global_step": int(self.global_step),
            "eval_metrics": eval_metrics or {},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
        return path

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Resume model, optimizers, and normalizers from a saved checkpoint."""
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["actor_critic"])
        if "actor_optimizer" in ckpt:
            self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        if "critic_optimizer" in ckpt:
            self.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
        if "obs_rms" in ckpt:
            self.obs_rms.load_state_dict(ckpt["obs_rms"])
        if "ret_rms" in ckpt:
            self.ret_scaler.load_state_dict(ckpt["ret_rms"])
        self.global_step = int(ckpt.get("global_step", 0))
        return ckpt

    def train(self, resume_path: str | Path | None = None, run_baseline_check: bool = True) -> Path:
        """Execute full stabilized PPO training loop and return path to ``best_policy.pt``."""
        if resume_path is not None:
            self.load_checkpoint(resume_path)
            print(f"[PPO] Resumed from {resume_path} at global_step={self.global_step}")

        cfg = self.ppo_cfg
        batch_size = cfg.num_envs * cfg.rollout_steps
        num_updates = max(1, math.ceil(cfg.total_timesteps / batch_size))
        minibatch_size = min(cfg.minibatch_size, batch_size)

        eval_cases = build_validation_suite()
        print(
            f"[PPO] Device={self.device} | num_envs={cfg.num_envs} | rollout_steps={cfg.rollout_steps} "
            f"| batch={batch_size} | updates={num_updates} | target_steps={num_updates * batch_size:,} "
            f"| tanh_action=True | ret_norm={cfg.normalize_returns} | target_kl={cfg.target_kl}"
        )

        baselines: dict[str, dict[str, float]] = {}
        if run_baseline_check:
            for b_name in ("pd", "impedance"):
                baselines[b_name] = _evaluate_classical_baseline(b_name, self.env_cfg, eval_cases)
                b = baselines[b_name]
                print(
                    f"[Baseline {b_name:9s}] 9-case suite: "
                    f"catch={b['catch_rate']*100:5.1f}% | safe(<=600kN)={b['safe_rate']*100:5.1f}% "
                    f"| mean_peak={b['mean_peak_force_kN']:6.1f} kN | max_peak={b['max_peak_force_kN']:6.1f} kN"
                )

        vec_env = make_vec_env(self.env_cfg, num_envs=cfg.num_envs, base_seed=cfg.seed)
        best_path = self.save_dir / "best_policy.pt"
        latest_path = self.save_dir / "latest_policy.pt"
        csv_path = self.save_dir / "training_log.csv"
        plot_path = self.save_dir / "fig_ppo_training_curves.png"

        try:
            init_dr = (
                self.env_cfg.dr_scale * 0.6
                if (self.curriculum_warmup_frac > 0.0 and num_updates >= 4 and self.env_cfg.dr_scale > 0.0)
                else self.env_cfg.dr_scale
            )
            vec_env.set_dr_scale(init_dr)
            raw_obs = vec_env.reset()
            self.obs_rms.update(raw_obs)

            obs_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs, OBS_DIM), dtype=torch.float32, device=self.device)
            act_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs, ACT_DIM), dtype=torch.float32, device=self.device)
            logp_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=self.device)
            rew_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=self.device)
            val_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=self.device)
            term_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=self.device)
            trunc_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=self.device)
            trunc_val_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=self.device)

            t_start = time.perf_counter()
            recent_ep_returns: list[float] = []
            recent_ep_safe: list[float] = []
            recent_ep_caught: list[float] = []
            recent_ep_peak: list[float] = []

            for update in range(1, num_updates + 1):
                # 1. Smooth LR annealing + gentle curriculum DR ramp
                frac = (update - 1) / max(num_updates - 1, 1)
                lr_scale = 1.0 - frac * (1.0 - cfg.lr_end_ratio)
                actor_lr_now = cfg.actor_lr * lr_scale
                critic_lr_now = cfg.critic_lr * lr_scale
                for pg in self.actor_optimizer.param_groups:
                    pg["lr"] = actor_lr_now
                for pg in self.critic_optimizer.param_groups:
                    pg["lr"] = critic_lr_now

                if self.curriculum_warmup_frac > 0.0 and num_updates >= 4 and self.env_cfg.dr_scale > 0.0:
                    dr_frac = min(1.0, (update - 1) / max(self.curriculum_warmup_frac * num_updates, 1.0))
                    dr_now = self.env_cfg.dr_scale * (0.6 + 0.4 * dr_frac)
                    vec_env.set_dr_scale(dr_now)
                else:
                    dr_now = self.env_cfg.dr_scale

                # 2. Parallel rollout collection
                self.model.eval()
                update_ep_returns: list[float] = []
                update_ep_safe: list[float] = []
                update_ep_caught: list[float] = []
                update_ep_peak: list[float] = []

                for step in range(cfg.rollout_steps):
                    obs_norm = self.obs_rms.normalize(raw_obs)
                    obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=self.device)
                    obs_buf[step] = obs_t

                    with torch.no_grad():
                        act_t, logp_t, _, val_t = self.model.get_action_and_value(obs_t)

                    act_buf[step] = act_t
                    logp_buf[step] = logp_t
                    val_buf[step] = val_t

                    next_raw_obs, rewards, terms, truncs, infos = vec_env.step(act_t.cpu().numpy())
                    self.obs_rms.update(next_raw_obs)

                    dones_np = np.logical_or(terms, truncs)
                    if cfg.normalize_returns:
                        scaled_rewards = self.ret_scaler.scale(rewards, dones_np)
                    else:
                        scaled_rewards = rewards

                    rew_buf[step] = torch.as_tensor(scaled_rewards, dtype=torch.float32, device=self.device)
                    term_buf[step] = torch.as_tensor(terms.astype(np.float32), device=self.device)
                    trunc_buf[step] = torch.as_tensor(truncs.astype(np.float32), device=self.device)
                    trunc_val_buf[step].zero_()

                    for env_i, info in enumerate(infos):
                        if truncs[env_i] and (not terms[env_i]) and ("final_observation" in info):
                            f_obs = self.obs_rms.normalize(info["final_observation"])
                            with torch.no_grad():
                                f_val = self.model.get_value(
                                    torch.as_tensor(f_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                                ).squeeze(0)
                            trunc_val_buf[step, env_i] = f_val

                        if "episode" in info:
                            ep = info["episode"]
                            update_ep_returns.append(float(ep["return"]))
                            update_ep_safe.append(1.0 if ep["safe"] else 0.0)
                            update_ep_caught.append(1.0 if ep["caught"] else 0.0)
                            update_ep_peak.append(float(ep["peak_force_kN"]))

                    raw_obs = next_raw_obs
                    self.global_step += cfg.num_envs

                recent_ep_returns = (recent_ep_returns + update_ep_returns)[-64:]
                recent_ep_safe = (recent_ep_safe + update_ep_safe)[-64:]
                recent_ep_caught = (recent_ep_caught + update_ep_caught)[-64:]
                recent_ep_peak = (recent_ep_peak + update_ep_peak)[-64:]

                # 3. GAE(lambda) advantage estimation with exact truncation bootstrapping
                with torch.no_grad():
                    next_obs_t = torch.as_tensor(
                        self.obs_rms.normalize(raw_obs), dtype=torch.float32, device=self.device
                    )
                    last_val = self.model.get_value(next_obs_t)

                    advantages = torch.zeros_like(rew_buf)
                    last_gae = torch.zeros(cfg.num_envs, dtype=torch.float32, device=self.device)
                    for t in reversed(range(cfg.rollout_steps)):
                        done_t = torch.clamp(term_buf[t] + trunc_buf[t], 0.0, 1.0)
                        next_nonterminal = 1.0 - done_t
                        raw_next_val = last_val if t == cfg.rollout_steps - 1 else val_buf[t + 1]
                        bootstrap_val = raw_next_val * next_nonterminal + trunc_val_buf[t] * trunc_buf[t] * (1.0 - term_buf[t])
                        delta = rew_buf[t] + cfg.gamma * bootstrap_val - val_buf[t]
                        last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
                        advantages[t] = last_gae
                    returns_t = advantages + val_buf

                # 4. Separate Actor & Critic PPO updates with KL early-stopping
                self.model.train()
                b_obs = obs_buf.reshape(-1, OBS_DIM)
                b_act = act_buf.reshape(-1, ACT_DIM)
                b_logp = logp_buf.reshape(-1)
                b_adv = advantages.reshape(-1)
                b_ret = returns_t.reshape(-1)

                b_inds = np.arange(batch_size)
                pg_losses, vf_losses, ent_losses, approx_kls = [], [], [], []
                stop_early = False

                for _ in range(cfg.update_epochs):
                    np.random.shuffle(b_inds)
                    epoch_kls = []
                    for start in range(0, batch_size, minibatch_size):
                        mb_inds = b_inds[start : start + minibatch_size]
                        _, new_logp, entropy, new_val = self.model.get_action_and_value(
                            b_obs[mb_inds], b_act[mb_inds]
                        )
                        log_ratio = torch.clamp(new_logp - b_logp[mb_inds], -20.0, 20.0)
                        ratio = torch.exp(log_ratio)

                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                            approx_kls.append(approx_kl)
                            epoch_kls.append(approx_kl)

                        mb_adv = b_adv[mb_inds]
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                        pg_loss1 = -mb_adv * ratio
                        pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                        ent_loss = entropy.mean()
                        actor_loss = pg_loss - cfg.ent_coef * ent_loss

                        # Smooth-L1 critic loss on normalized returns: immune to outlier gradient bombs
                        vf_loss = F.smooth_l1_loss(new_val, b_ret[mb_inds], beta=1.0)

                        self.actor_optimizer.zero_grad(set_to_none=True)
                        actor_loss.backward()
                        nn.utils.clip_grad_norm_(self.model.actor_parameters(), cfg.max_grad_norm)
                        self.actor_optimizer.step()

                        self.critic_optimizer.zero_grad(set_to_none=True)
                        (cfg.vf_coef * vf_loss).backward()
                        nn.utils.clip_grad_norm_(self.model.critic_parameters(), cfg.max_grad_norm)
                        self.critic_optimizer.step()

                        pg_losses.append(float(pg_loss.item()))
                        vf_losses.append(float(vf_loss.item()))
                        ent_losses.append(float(ent_loss.item()))

                    if cfg.target_kl > 0.0 and epoch_kls and (float(np.mean(epoch_kls)) > 1.5 * cfg.target_kl):
                        stop_early = True
                        break

                # 5. Logging, periodic deterministic validation & checkpointing
                elapsed = max(time.perf_counter() - t_start, 1e-6)
                sps = self.global_step / elapsed

                row: dict[str, float] = {
                    "update": float(update),
                    "global_step": float(self.global_step),
                    "sps": float(sps),
                    "lr": float(actor_lr_now),
                    "dr_scale": float(dr_now),
                    "train_mean_return": float(np.mean(recent_ep_returns)) if recent_ep_returns else 0.0,
                    "train_catch_rate": float(np.mean(recent_ep_caught)) if recent_ep_caught else 0.0,
                    "train_safe_rate": float(np.mean(recent_ep_safe)) if recent_ep_safe else 0.0,
                    "train_mean_peak_force_kN": float(np.mean(recent_ep_peak)) if recent_ep_peak else 0.0,
                    "pg_loss": float(np.mean(pg_losses)),
                    "vf_loss": float(np.mean(vf_losses)),
                    "entropy": float(np.mean(ent_losses)),
                    "approx_kl": float(np.mean(approx_kls)),
                    "eval_mean_return": float("nan"),
                    "eval_catch_rate": float("nan"),
                    "eval_safe_rate": float("nan"),
                    "eval_mean_peak_force_kN": float("nan"),
                }

                do_eval = (update == 1) or (update % cfg.eval_every_updates == 0) or (update == num_updates)
                eval_metrics: dict[str, Any] | None = None
                if do_eval:
                    eval_metrics = evaluate_policy_suite(
                        self.model, self.obs_rms, self.env_cfg, self.device, cases=eval_cases
                    )
                    row["eval_mean_return"] = eval_metrics["eval_mean_return"]
                    row["eval_catch_rate"] = eval_metrics["eval_catch_rate"]
                    row["eval_safe_rate"] = eval_metrics["eval_safe_rate"]
                    row["eval_mean_peak_force_kN"] = eval_metrics["eval_mean_peak_force_kN"]

                    score = (
                        eval_metrics["eval_safe_rate"],
                        eval_metrics["eval_catch_rate"],
                        -eval_metrics["eval_mean_peak_force_kN"],
                        eval_metrics["eval_mean_return"],
                    )
                    is_best = score > self.best_score
                    if is_best:
                        self.best_score = score
                        self.save_checkpoint(best_path, eval_metrics=eval_metrics)
                    print(
                        f"[Upd {update:3d}/{num_updates} | step {self.global_step:7d} | {sps:6.0f} sps | DR={dr_now:.2f}] "
                        f"Train ret={row['train_mean_return']:6.1f} safe={row['train_safe_rate']*100:4.0f}% "
                        f"| Eval catch={eval_metrics['eval_catch_rate']*100:5.1f}% "
                        f"safe={eval_metrics['eval_safe_rate']*100:5.1f}% "
                        f"peak={eval_metrics['eval_mean_peak_force_kN']:5.1f} kN "
                        f"ret={eval_metrics['eval_mean_return']:6.1f} "
                        f"| vf={row['vf_loss']:.3f} ent={row['entropy']:.2f}"
                        + ("  <-- BEST" if is_best else "")
                    )
                else:
                    kl_tag = " [KL-stop]" if stop_early else ""
                    print(
                        f"[Upd {update:3d}/{num_updates} | step {self.global_step:7d} | {sps:6.0f} sps | DR={dr_now:.2f}] "
                        f"Train ret={row['train_mean_return']:6.1f} safe={row['train_safe_rate']*100:4.0f}% "
                        f"peak={row['train_mean_peak_force_kN']:5.1f} kN "
                        f"| vf={row['vf_loss']:.3f} ent={row['entropy']:.2f} kl={row['approx_kl']:.4f}{kl_tag}"
                    )

                self.history.append(row)
                if (update % cfg.save_every_updates == 0) or (update == num_updates):
                    self.save_checkpoint(latest_path, eval_metrics=eval_metrics)
                    self._write_csv(csv_path)
                    _plot_training_curves(self.history, plot_path)

            if not best_path.exists():
                self.save_checkpoint(best_path)
            self._write_csv(csv_path)
            _plot_training_curves(self.history, plot_path)
            summary = {
                "best_checkpoint": str(best_path.resolve()),
                "latest_checkpoint": str(latest_path.resolve()),
                "total_steps": int(self.global_step),
                "baselines": baselines,
                "best_eval_score": {
                    "safe_rate": self.best_score[0],
                    "catch_rate": self.best_score[1],
                    "mean_peak_force_kN": -self.best_score[2],
                    "mean_return": self.best_score[3],
                },
            }
            (self.save_dir / "training_summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"[PPO] Training finished! Best checkpoint -> {best_path.resolve()}")
            return best_path
        finally:
            vec_env.close()

    def _write_csv(self, csv_path: Path) -> None:
        if not self.history:
            return
        fieldnames = list(self.history[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.history)
