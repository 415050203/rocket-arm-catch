"""Stabilized 10-D Joint Coupled Rocket (TVC/RCS) + Catch-Arm (VIC) PPO Trainer."""

from __future__ import annotations

import csv
from dataclasses import asdict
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

from rocket_catch.controllers.coupled import CoupledCatchController
from rocket_catch.controllers.impedance import AdmittanceImpedanceController
from rocket_catch.runner.mujoco_sim import CatchInitialCondition, run_catch_episode
from rocket_catch.tasks.mujoco_rl.coupled_catch.cfg import CoupledCatchEnvCfg, CoupledPPOCfg
from rocket_catch.tasks.mujoco_rl.coupled_catch.env import CoupledCatchEnv, make_coupled_vec_env
from rocket_catch.tasks.mujoco_rl.coupled_catch.mdp import COUPLED_ACT_DIM, COUPLED_OBS_DIM
from rocket_catch.tasks.mujoco_rl.ppo.network import ActorCritic, ReturnScaler, RunningMeanStd
from rocket_catch.trajectories.arm_close import QuinticCloseTrajectory

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_dual_window_validation_suite() -> list[tuple[str, str, float, CatchInitialCondition]]:
    """Return 24 challenging deterministic 3D test cases: 12 terminal (1.2 m) + 12 approach (6~10 m)."""
    return [
        # --- Window 1: Standard Terminal 1.2 m (4.0 s eval, full error-envelope corners) ---
        ("term_off_nom", "terminal", 4.0, CatchInitialCondition((7.5, 0.35), 1.20, (0.0, 0.60, -1.30), (2.0, -1.5, 3.0), (0.02, -0.02, 0.03))),
        ("term_pos_y", "terminal", 4.0, CatchInitialCondition((7.5, 0.65), 1.20, (0.0, 0.50, -1.35), (2.5, 1.0, 4.0), (0.03, 0.01, 0.02))),
        ("term_neg_y", "terminal", 4.0, CatchInitialCondition((7.3, -0.72), 1.15, (0.3, -0.65, -1.35), (-3.5, 2.0, -4.0), (-0.03, 0.02, -0.03))),
        ("term_vy_neg", "terminal", 4.0, CatchInitialCondition((7.7, -0.25), 1.15, (-0.4, -1.05, -1.40), (-3.0, -1.5, -5.0), (-0.04, -0.02, -0.04))),
        ("term_vy_pos", "terminal", 4.0, CatchInitialCondition((7.2, 0.50), 1.10, (0.5, 1.10, -1.55), (4.0, -2.5, 6.0), (0.05, -0.03, 0.04))),
        ("term_steep_vz", "terminal", 4.0, CatchInitialCondition((7.5, 0.20), 1.20, (0.2, 0.35, -1.85), (1.5, -2.0, 2.0), (0.02, -0.03, 0.02))),
        ("term_drop_hard", "terminal", 4.0, CatchInitialCondition((7.6, -0.45), 1.00, (-0.3, -0.75, -1.95), (-4.0, 3.0, -6.0), (-0.04, 0.03, -0.05))),
        ("term_fwd_dx", "terminal", 4.0, CatchInitialCondition((8.1, 0.30), 1.15, (0.6, 0.45, -1.50), (3.5, 3.0, 6.0), (0.04, 0.04, 0.05))),
        ("term_aft_dx", "terminal", 4.0, CatchInitialCondition((6.8, -0.35), 1.25, (-0.7, 0.80, -1.45), (-3.5, -3.5, 7.0), (-0.05, -0.03, 0.06))),
        ("term_big_roll", "terminal", 4.0, CatchInitialCondition((7.4, 0.55), 1.30, (-0.5, 0.70, -1.60), (5.0, -3.5, -8.0), (0.06, -0.04, -0.06))),
        ("term_corner_1", "terminal", 4.0, CatchInitialCondition((8.2, 0.70), 1.10, (0.7, 0.90, -1.75), (4.5, 4.0, 8.0), (0.05, 0.05, 0.06))),
        ("term_corner_2", "terminal", 4.0, CatchInitialCondition((6.7, -0.68), 1.05, (-0.6, -0.95, -1.70), (-4.8, -3.8, -8.0), (-0.06, -0.04, -0.06))),
        # --- Window 2: High-Altitude Large-Dispersion Approach 6~10 m (8.0 s eval, 22 deg wide wait) ---
        ("app_lat_pos", "approach", 8.0, CatchInitialCondition((8.5, 1.60), 7.50, (-0.8, 1.20, -2.40), (5.5, -4.0, 8.0), (0.05, -0.04, 0.06), open_angle_deg=22.0)),
        ("app_lat_neg", "approach", 8.0, CatchInitialCondition((6.4, -1.65), 7.50, (0.9, -1.30, -2.60), (-6.0, 4.5, -9.0), (-0.06, 0.04, -0.06), open_angle_deg=22.0)),
        ("app_low_fast", "approach", 8.0, CatchInitialCondition((8.2, 1.30), 6.20, (-0.9, 1.15, -3.10), (5.0, -4.5, 9.0), (0.06, -0.05, 0.05), open_angle_deg=22.0)),
        ("app_low_neg", "approach", 8.0, CatchInitialCondition((6.5, -1.45), 6.40, (1.1, -1.25, -2.90), (-6.5, 5.0, -10.0), (-0.06, 0.05, -0.07), open_angle_deg=22.0)),
        ("app_fast_vz", "approach", 8.0, CatchInitialCondition((7.9, 1.10), 8.00, (0.6, 0.90, -3.20), (4.5, -5.0, 10.0), (0.04, -0.05, 0.05), open_angle_deg=22.0)),
        ("app_big_tilt", "approach", 8.0, CatchInitialCondition((6.8, 1.35), 7.00, (-1.0, -1.40, -2.20), (7.5, 6.5, -12.0), (0.08, 0.06, -0.08), open_angle_deg=22.0)),
        ("app_extreme", "approach", 8.0, CatchInitialCondition((9.1, -1.80), 8.50, (-1.4, 1.50, -2.80), (-7.0, -6.0, 12.0), (-0.07, -0.06, 0.08), open_angle_deg=22.0)),
        ("app_high_9p5", "approach", 8.0, CatchInitialCondition((8.8, 1.75), 9.50, (-1.2, 1.10, -2.50), (6.0, -5.5, 11.0), (0.05, -0.05, 0.07), open_angle_deg=22.0)),
        ("app_high_10m", "approach", 8.0, CatchInitialCondition((6.0, -1.85), 9.90, (1.3, -1.35, -2.30), (-7.2, 6.0, -12.0), (-0.07, 0.06, -0.08), open_angle_deg=22.0)),
        ("app_drift_out", "approach", 8.0, CatchInitialCondition((8.9, 1.90), 8.80, (1.1, 1.40, -2.70), (7.0, 5.5, 13.0), (0.07, 0.05, 0.08), open_angle_deg=22.0)),
        ("app_drift_in", "approach", 8.0, CatchInitialCondition((5.9, -1.95), 9.20, (-1.2, -1.45, -2.90), (-7.5, -6.5, -14.0), (-0.08, -0.06, -0.08), open_angle_deg=22.0)),
        ("app_steep_9m", "approach", 8.0, CatchInitialCondition((7.4, 1.50), 9.00, (0.8, -1.50, -3.40), (6.5, -7.0, 10.0), (0.06, -0.07, 0.06), open_angle_deg=22.0)),
    ]


@torch.no_grad()
def evaluate_coupled_suite(
    model: ActorCritic,
    obs_rms: RunningMeanStd,
    env_cfg: CoupledCatchEnvCfg,
    device: torch.device,
    cases: list[tuple[str, str, float, CatchInitialCondition]] | None = None,
) -> dict[str, Any]:
    eval_env = CoupledCatchEnv(cfg=env_cfg, seed=999)
    suite = cases or build_dual_window_validation_suite()
    model.eval()

    returns, peaks, term_safe, app_safe, caught_all = [], [], [], [], []
    per_case: list[dict[str, Any]] = []

    for name, wtag, dur_s, ic in suite:
        obs, _ = eval_env.reset(ic=ic, dr_scale=0.0, episode_duration_s=dur_s)
        done = False
        ep_info: dict[str, Any] = {}
        while not done:
            obs_t = torch.as_tensor(obs_rms.normalize(obs), dtype=torch.float32, device=device).unsqueeze(0)
            act = model.act_deterministic(obs_t).squeeze(0).cpu().numpy()
            obs, _, term, trunc, info = eval_env.step(act)
            done = term or trunc
            if done and "episode" in info:
                ep_info = info["episode"]

        caught = bool(ep_info.get("caught", False))
        safe = bool(ep_info.get("safe", False))
        caught_all.append(int(caught))
        if wtag == "terminal":
            term_safe.append(int(safe))
        else:
            app_safe.append(int(safe))
        returns.append(float(ep_info.get("return", 0.0)))
        peaks.append(float(ep_info.get("peak_force_kN", 0.0)))
        per_case.append({"case": name, "window": wtag, **ep_info})

    model.train()
    all_safe = term_safe + app_safe
    return {
        "eval_mean_return": float(np.mean(returns)),
        "eval_catch_rate": float(np.mean(caught_all)),
        "eval_safe_rate": float(np.mean(all_safe)),
        "eval_term_safe_rate": float(np.mean(term_safe)) if term_safe else 0.0,
        "eval_app_safe_rate": float(np.mean(app_safe)) if app_safe else 0.0,
        "eval_mean_peak_force_kN": float(np.mean(peaks)),
        "eval_p95_peak_force_kN": float(np.percentile(peaks, 95)),
        "eval_max_peak_force_kN": float(np.max(peaks)),
        "per_case": per_case,
    }


def _evaluate_coupled_cascade_baseline(
    env_cfg: CoupledCatchEnvCfg,
    cases: list[tuple[str, str, float, CatchInitialCondition]],
) -> dict[str, float]:
    env = CoupledCatchEnv(cfg=env_cfg, seed=999)
    assets = env.assets
    params = assets.params
    traj = QuinticCloseTrajectory.from_degrees(
        open_angle_deg=env_cfg.open_angle_deg,
        nominal_close_angle_rad=params.arm.nominal_close_angle_rad,
        corridor_clearance_deg=env_cfg.corridor_clearance_deg,
        duration_s=env_cfg.close_duration_s,
    )
    ctrl = CoupledCatchController(
        params=params,
        arm_controller=AdmittanceImpedanceController(params, m_d=220.0, k_d=14000.0, b_d=2600.0, flex_damp_gain=0.0),
        rocket_cfg=env_cfg.rocket_cascade,
        coupled_corridor=True,
        close_trigger_clearance_m=env_cfg.close_trigger_clearance_m,
    )
    caught_l, term_s, app_s, peaks = [], [], [], []
    for _, wtag, dur_s, ic in cases:
        res = run_catch_episode(assets, ctrl, traj, ic=ic, duration_s=dur_s, model=env.model)
        m = res["metrics"]
        pf = max(float(m["peak_pin_fn_kN"]), float(m["peak_hull_fn_kN"]))
        pm = float(m["max_combined_moment_kNm"])
        c = bool(m["catch_success"])
        s = c and pf <= params.contact.allowable_contact_force and pm <= params.contact.yield_root_moment
        caught_l.append(int(c))
        (term_s if wtag == "terminal" else app_s).append(int(s))
        peaks.append(pf)
    return {
        "catch_rate": float(np.mean(caught_l)),
        "safe_rate": float(np.mean(term_s + app_s)),
        "term_safe_rate": float(np.mean(term_s)),
        "app_safe_rate": float(np.mean(app_s)),
        "mean_peak_force_kN": float(np.mean(peaks)),
        "p95_peak_force_kN": float(np.percentile(peaks, 95)),
        "max_peak_force_kN": float(np.max(peaks)),
    }


def _plot_coupled_training(history: list[dict[str, float]], out_path: Path) -> None:
    if not history:
        return
    steps = [h["global_step"] / 1000.0 for h in history]
    eval_pts = [h for h in history if not math.isnan(h.get("eval_safe_rate", float("nan")))]
    e_steps = [h["global_step"] / 1000.0 for h in eval_pts]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=140)
    fig.suptitle("10-D 箭–塔联合耦合 PPO（火箭 TVC/RCS + 柔性抱臂变阻抗）训练曲线", fontsize=13.0, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(steps, [h["train_mean_return"] for h in history], color="#2563eb", lw=1.8, label="训练均值回报")
    if eval_pts:
        ax.plot(e_steps, [h["eval_mean_return"] for h in eval_pts], "o-", color="#ea580c", lw=2.0, ms=4.5, label="24-工况双窗口验证回报")
    ax.set_xlabel("控制步数 (k steps)")
    ax.set_ylabel("回合累计回报")
    ax.set_title("(a) 回合回报收敛曲线")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    ax = axes[0, 1]
    ax.plot(steps, [h["train_safe_rate"] * 100.0 for h in history], color="#16a34a", lw=1.6, alpha=0.75, label="训练安全捕获率")
    if eval_pts:
        ax.plot(e_steps, [h["eval_term_safe_rate"] * 100.0 for h in eval_pts], "s-", color="#2563eb", lw=1.9, ms=4.5, label="验证: 1.2m 终端窗口 (12例)")
        ax.plot(e_steps, [h["eval_app_safe_rate"] * 100.0 for h in eval_pts], "^-", color="#15803d", lw=2.0, ms=4.8, label="验证: 6~10m 进近窗口 (12例)")
    ax.set_ylim(-5.0, 105.0)
    ax.set_xlabel("控制步数 (k steps)")
    ax.set_ylabel("安全捕获率 ≤600 kN (%)")
    ax.set_title("(b) 双窗口安全捕获率")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.2)

    ax = axes[1, 0]
    ax.plot(steps, [h["train_mean_peak_force_kN"] for h in history], color="#dc2626", lw=1.7, alpha=0.8, label="训练均值峰值力")
    if eval_pts:
        ax.plot(e_steps, [h["eval_mean_peak_force_kN"] for h in eval_pts], "o-", color="#7c3aed", lw=2.0, ms=4.5, label="24-工况验证均值峰值力")
        if "eval_p95_peak_force_kN" in eval_pts[0]:
            ax.plot(e_steps, [h["eval_p95_peak_force_kN"] for h in eval_pts], "s--", color="#0f766e", lw=1.6, ms=4.0, label="24-工况验证 P95 峰值力")
    ax.axhline(600.0, color="k", ls=":", lw=1.3, label="许用接触力红线 (600 kN)")
    ax.set_xlabel("控制步数 (k steps)")
    ax.set_ylabel("单臂峰值接触力 (kN)")
    ax.set_title("(c) 箭–塔协同碰撞峰值力削减")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    ax.plot(steps, [h["vf_loss"] for h in history], color="#d97706", lw=1.6, label="Value Loss (归一化)")
    ax.set_xlabel("控制步数 (k steps)")
    ax.set_ylabel("Value Loss", color="#d97706")
    ax.set_title("(d) 价值损失与 10-D 策略熵")
    ax.grid(True, ls="--", alpha=0.4)
    ax2 = ax.twinx()
    ax2.plot(steps, [h["entropy"] for h in history], "--", color="#0284c7", lw=1.6, label="Policy Entropy")
    ax2.set_ylabel("Entropy", color="#0284c7")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8.5)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


class CoupledPPOTrainer:
    """Stabilized 10-D Joint Coupled Rocket + Arm PPO trainer."""

    def __init__(
        self,
        env_cfg: CoupledCatchEnvCfg | None = None,
        ppo_cfg: CoupledPPOCfg | None = None,
        curriculum_warmup_frac: float = 0.25,
    ) -> None:
        self.env_cfg = env_cfg or CoupledCatchEnvCfg()
        self.ppo_cfg = ppo_cfg or CoupledPPOCfg()
        self.curriculum_warmup_frac = float(np.clip(curriculum_warmup_frac, 0.0, 0.8))

        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if self.ppo_cfg.device == "auto" else self.ppo_cfg.device
        )
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 1))

        self.save_dir = Path(self.ppo_cfg.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        np.random.seed(self.ppo_cfg.seed)
        torch.manual_seed(self.ppo_cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.ppo_cfg.seed)

        self.model = ActorCritic(
            obs_dim=COUPLED_OBS_DIM,
            act_dim=COUPLED_ACT_DIM,
            hidden_dims=self.ppo_cfg.hidden_dims,
            init_log_std=self.ppo_cfg.init_log_std,
            use_tanh_action=True,
        ).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.model.actor_parameters(), lr=self.ppo_cfg.actor_lr, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(self.model.critic_parameters(), lr=self.ppo_cfg.critic_lr, eps=1e-5)
        self.obs_rms = RunningMeanStd(COUPLED_OBS_DIM)
        self.ret_scaler = ReturnScaler(num_envs=self.ppo_cfg.num_envs, gamma=self.ppo_cfg.gamma)

        self.global_step = 0
        self.best_score: tuple[float, float, float, float, float] = (-1.0, -1.0, -1.0, -1e9, -1e9)
        self.history: list[dict[str, float]] = []

    def load_checkpoint(self, path: str | Path) -> None:
        """Resume training cleanly from a saved 10-D coupled PPO checkpoint."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {p}")
        ckpt = torch.load(p, map_location=self.device, weights_only=False)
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
        print(f"[Coupled-PPO] Resumed checkpoint <- {p.resolve()} (global_step={self.global_step:,})")

    def save_checkpoint(self, path: Path, eval_metrics: dict[str, Any] | None = None) -> Path:
        payload = {
            "actor_critic": self.model.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "obs_rms": self.obs_rms.state_dict(),
            "ret_rms": self.ret_scaler.state_dict(),
            "use_tanh_action": True,
            "obs_dim": COUPLED_OBS_DIM,
            "act_dim": COUPLED_ACT_DIM,
            "env_cfg": asdict(self.env_cfg),
            "ppo_cfg": asdict(self.ppo_cfg),
            "global_step": int(self.global_step),
            "eval_metrics": eval_metrics or {},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
        return path

    def train(self, run_baseline_check: bool = True) -> Path:
        cfg = self.ppo_cfg
        batch_size = cfg.num_envs * cfg.rollout_steps
        num_updates = max(1, math.ceil(cfg.total_timesteps / batch_size))
        minibatch_size = min(cfg.minibatch_size, batch_size)
        eval_cases = build_dual_window_validation_suite()

        print(
            f"[Coupled-PPO 10-D] Device={self.device} | window={self.env_cfg.window_mode} "
            f"| envs={cfg.num_envs} | rollout={cfg.rollout_steps} | updates={num_updates} "
            f"| target_steps={num_updates * batch_size:,}"
        )

        baseline: dict[str, float] = {}
        if run_baseline_check:
            baseline = _evaluate_coupled_cascade_baseline(self.env_cfg, eval_cases)
            print(
                f"[Baseline Coupled-Cascade+Imp] {len(eval_cases)}-case dual-window: "
                f"catch={baseline['catch_rate']*100:5.1f}% | safe={baseline['safe_rate']*100:5.1f}% "
                f"(term={baseline['term_safe_rate']*100:4.0f}%, app={baseline['app_safe_rate']*100:4.0f}%) "
                f"| mean_peak={baseline['mean_peak_force_kN']:5.1f} kN "
                f"| P95={baseline['p95_peak_force_kN']:5.1f} kN | max={baseline['max_peak_force_kN']:5.1f} kN"
            )

        vec_env = make_coupled_vec_env(self.env_cfg, num_envs=cfg.num_envs, base_seed=cfg.seed)
        best_path = self.save_dir / "best_policy.pt"
        latest_path = self.save_dir / "latest_policy.pt"
        csv_path = self.save_dir / "training_log.csv"
        plot_path = self.save_dir / "fig_coupled_ppo_training.png"

        try:
            init_dr = (
                self.env_cfg.dr_scale * 0.6
                if (self.curriculum_warmup_frac > 0.0 and num_updates >= 4 and self.env_cfg.dr_scale > 0.0)
                else self.env_cfg.dr_scale
            )
            vec_env.set_dr_scale(init_dr)
            raw_obs = vec_env.reset()
            self.obs_rms.update(raw_obs)

            obs_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs, COUPLED_OBS_DIM), dtype=torch.float32, device=self.device)
            act_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs, COUPLED_ACT_DIM), dtype=torch.float32, device=self.device)
            logp_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=self.device)
            rew_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=self.device)
            val_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=self.device)
            term_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=self.device)
            trunc_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=self.device)
            trunc_val_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), dtype=torch.float32, device=self.device)

            t_start = time.perf_counter()
            recent_ret, recent_safe, recent_caught, recent_peak = [], [], [], []

            for update in range(1, num_updates + 1):
                frac = (update - 1) / max(num_updates - 1, 1)
                lr_scale = 1.0 - frac * (1.0 - cfg.lr_end_ratio)
                for pg in self.actor_optimizer.param_groups:
                    pg["lr"] = cfg.actor_lr * lr_scale
                for pg in self.critic_optimizer.param_groups:
                    pg["lr"] = cfg.critic_lr * lr_scale

                if self.curriculum_warmup_frac > 0.0 and num_updates >= 4 and self.env_cfg.dr_scale > 0.0:
                    dr_frac = min(1.0, (update - 1) / max(self.curriculum_warmup_frac * num_updates, 1.0))
                    dr_now = self.env_cfg.dr_scale * (0.6 + 0.4 * dr_frac)
                    vec_env.set_dr_scale(dr_now)
                else:
                    dr_now = self.env_cfg.dr_scale

                self.model.eval()
                u_ret, u_safe, u_caught, u_peak = [], [], [], []
                for step in range(cfg.rollout_steps):
                    obs_t = torch.as_tensor(self.obs_rms.normalize(raw_obs), dtype=torch.float32, device=self.device)
                    obs_buf[step] = obs_t
                    with torch.no_grad():
                        act_t, logp_t, _, val_t = self.model.get_action_and_value(obs_t)
                    act_buf[step] = act_t
                    logp_buf[step] = logp_t
                    val_buf[step] = val_t

                    next_raw_obs, rewards, terms, truncs, infos = vec_env.step(act_t.cpu().numpy())
                    self.obs_rms.update(next_raw_obs)

                    dones_np = np.logical_or(terms, truncs)
                    scaled_r = self.ret_scaler.scale(rewards, dones_np) if cfg.normalize_returns else rewards
                    rew_buf[step] = torch.as_tensor(scaled_r, dtype=torch.float32, device=self.device)
                    term_buf[step] = torch.as_tensor(terms.astype(np.float32), device=self.device)
                    trunc_buf[step] = torch.as_tensor(truncs.astype(np.float32), device=self.device)
                    trunc_val_buf[step].zero_()

                    for ei, info in enumerate(infos):
                        if truncs[ei] and (not terms[ei]) and ("final_observation" in info):
                            f_obs = self.obs_rms.normalize(info["final_observation"])
                            with torch.no_grad():
                                f_v = self.model.get_value(
                                    torch.as_tensor(f_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                                ).squeeze(0)
                            trunc_val_buf[step, ei] = f_v
                        if "episode" in info:
                            ep = info["episode"]
                            u_ret.append(float(ep["return"]))
                            u_safe.append(1.0 if ep["safe"] else 0.0)
                            u_caught.append(1.0 if ep["caught"] else 0.0)
                            u_peak.append(float(ep["peak_force_kN"]))

                    raw_obs = next_raw_obs
                    self.global_step += cfg.num_envs

                recent_ret = (recent_ret + u_ret)[-64:]
                recent_safe = (recent_safe + u_safe)[-64:]
                recent_caught = (recent_caught + u_caught)[-64:]
                recent_peak = (recent_peak + u_peak)[-64:]

                with torch.no_grad():
                    last_val = self.model.get_value(
                        torch.as_tensor(self.obs_rms.normalize(raw_obs), dtype=torch.float32, device=self.device)
                    )
                    advantages = torch.zeros_like(rew_buf)
                    last_gae = torch.zeros(cfg.num_envs, dtype=torch.float32, device=self.device)
                    for t in reversed(range(cfg.rollout_steps)):
                        done_t = torch.clamp(term_buf[t] + trunc_buf[t], 0.0, 1.0)
                        next_nt = 1.0 - done_t
                        raw_nv = last_val if t == cfg.rollout_steps - 1 else val_buf[t + 1]
                        boot_v = raw_nv * next_nt + trunc_val_buf[t] * trunc_buf[t] * (1.0 - term_buf[t])
                        delta = rew_buf[t] + cfg.gamma * boot_v - val_buf[t]
                        last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nt * last_gae
                        advantages[t] = last_gae
                    returns_t = advantages + val_buf

                self.model.train()
                b_obs = obs_buf.reshape(-1, COUPLED_OBS_DIM)
                b_act = act_buf.reshape(-1, COUPLED_ACT_DIM)
                b_logp = logp_buf.reshape(-1)
                b_adv = advantages.reshape(-1)
                b_ret = returns_t.reshape(-1)
                b_inds = np.arange(batch_size)
                pg_l, vf_l, ent_l, kl_l = [], [], [], []
                stop_early = False

                for _ in range(cfg.update_epochs):
                    np.random.shuffle(b_inds)
                    ep_kls = []
                    for start in range(0, batch_size, minibatch_size):
                        mb = b_inds[start : start + minibatch_size]
                        _, new_logp, entropy, new_val = self.model.get_action_and_value(b_obs[mb], b_act[mb])
                        log_ratio = torch.clamp(new_logp - b_logp[mb], -20.0, 20.0)
                        ratio = torch.exp(log_ratio)
                        with torch.no_grad():
                            kl = ((ratio - 1.0) - log_ratio).mean().item()
                            kl_l.append(kl)
                            ep_kls.append(kl)

                        mb_adv = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)
                        pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)).mean()
                        ent_loss = entropy.mean()
                        vf_loss = F.smooth_l1_loss(new_val, b_ret[mb], beta=1.0)

                        self.actor_optimizer.zero_grad(set_to_none=True)
                        (pg_loss - cfg.ent_coef * ent_loss).backward()
                        nn.utils.clip_grad_norm_(self.model.actor_parameters(), cfg.max_grad_norm)
                        self.actor_optimizer.step()

                        self.critic_optimizer.zero_grad(set_to_none=True)
                        (cfg.vf_coef * vf_loss).backward()
                        nn.utils.clip_grad_norm_(self.model.critic_parameters(), cfg.max_grad_norm)
                        self.critic_optimizer.step()

                        pg_l.append(float(pg_loss.item()))
                        vf_l.append(float(vf_loss.item()))
                        ent_l.append(float(ent_loss.item()))

                    if cfg.target_kl > 0.0 and ep_kls and (float(np.mean(ep_kls)) > 1.5 * cfg.target_kl):
                        stop_early = True
                        break

                sps = self.global_step / max(time.perf_counter() - t_start, 1e-6)
                row: dict[str, float] = {
                    "update": float(update),
                    "global_step": float(self.global_step),
                    "sps": float(sps),
                    "dr_scale": float(dr_now),
                    "train_mean_return": float(np.mean(recent_ret)) if recent_ret else 0.0,
                    "train_catch_rate": float(np.mean(recent_caught)) if recent_caught else 0.0,
                    "train_safe_rate": float(np.mean(recent_safe)) if recent_safe else 0.0,
                    "train_mean_peak_force_kN": float(np.mean(recent_peak)) if recent_peak else 0.0,
                    "pg_loss": float(np.mean(pg_l)),
                    "vf_loss": float(np.mean(vf_l)),
                    "entropy": float(np.mean(ent_l)),
                    "approx_kl": float(np.mean(kl_l)),
                    "eval_mean_return": float("nan"),
                    "eval_catch_rate": float("nan"),
                    "eval_safe_rate": float("nan"),
                    "eval_term_safe_rate": float("nan"),
                    "eval_app_safe_rate": float("nan"),
                    "eval_mean_peak_force_kN": float("nan"),
                    "eval_p95_peak_force_kN": float("nan"),
                }

                do_eval = (update == 1) or (update % cfg.eval_every_updates == 0) or (update == num_updates)
                eval_m: dict[str, Any] | None = None
                if do_eval:
                    eval_m = evaluate_coupled_suite(self.model, self.obs_rms, self.env_cfg, self.device, cases=eval_cases)
                    row["eval_mean_return"] = eval_m["eval_mean_return"]
                    row["eval_catch_rate"] = eval_m["eval_catch_rate"]
                    row["eval_safe_rate"] = eval_m["eval_safe_rate"]
                    row["eval_term_safe_rate"] = eval_m["eval_term_safe_rate"]
                    row["eval_app_safe_rate"] = eval_m["eval_app_safe_rate"]
                    row["eval_mean_peak_force_kN"] = eval_m["eval_mean_peak_force_kN"]
                    row["eval_p95_peak_force_kN"] = eval_m["eval_p95_peak_force_kN"]

                    # Select best by overall safety, worst-window balance, catch rate, and blended mean+P95 force
                    force_obj = 0.6 * eval_m["eval_mean_peak_force_kN"] + 0.4 * eval_m["eval_p95_peak_force_kN"]
                    score = (
                        eval_m["eval_safe_rate"],
                        min(eval_m["eval_term_safe_rate"], eval_m["eval_app_safe_rate"]),
                        eval_m["eval_catch_rate"],
                        -force_obj,
                        eval_m["eval_mean_return"],
                    )
                    is_best = score > self.best_score
                    if is_best:
                        self.best_score = score
                        self.save_checkpoint(best_path, eval_metrics=eval_m)
                    print(
                        f"[Upd {update:3d}/{num_updates} | step {self.global_step:7d} | {sps:5.0f} sps | DR={dr_now:.2f}] "
                        f"Train safe={row['train_safe_rate']*100:4.0f}% peak={row['train_mean_peak_force_kN']:5.1f} "
                        f"| Eval safe={eval_m['eval_safe_rate']*100:5.1f}% "
                        f"(T={eval_m['eval_term_safe_rate']*100:3.0f}% A={eval_m['eval_app_safe_rate']*100:3.0f}%) "
                        f"mean={eval_m['eval_mean_peak_force_kN']:5.1f} P95={eval_m['eval_p95_peak_force_kN']:5.1f} kN "
                        f"| vf={row['vf_loss']:.3f} ent={row['entropy']:.2f}"
                        + ("  <-- BEST" if is_best else "")
                    )
                else:
                    kt = " [KL-stop]" if stop_early else ""
                    print(
                        f"[Upd {update:3d}/{num_updates} | step {self.global_step:7d} | {sps:5.0f} sps | DR={dr_now:.2f}] "
                        f"Train ret={row['train_mean_return']:6.1f} safe={row['train_safe_rate']*100:4.0f}% "
                        f"peak={row['train_mean_peak_force_kN']:5.1f} kN | vf={row['vf_loss']:.3f} ent={row['entropy']:.2f} kl={row['approx_kl']:.4f}{kt}"
                    )

                self.history.append(row)
                if (update % cfg.save_every_updates == 0) or (update == num_updates):
                    self.save_checkpoint(latest_path, eval_metrics=eval_m)
                    self._write_csv(csv_path)
                    _plot_coupled_training(self.history, plot_path)

            if not best_path.exists():
                self.save_checkpoint(best_path)
            self._write_csv(csv_path)
            _plot_coupled_training(self.history, plot_path)
            summary = {
                "best_checkpoint": str(best_path.resolve()),
                "latest_checkpoint": str(latest_path.resolve()),
                "total_steps": int(self.global_step),
                "baseline_coupled_cascade": baseline,
                "best_eval_score": {
                    "safe_rate": self.best_score[0],
                    "min_window_safe_rate": self.best_score[1],
                    "catch_rate": self.best_score[2],
                    "blended_peak_force_kN": -self.best_score[3],
                    "mean_return": self.best_score[4],
                },
            }
            (self.save_dir / "training_summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"[Coupled-PPO] Finished! Best checkpoint -> {best_path.resolve()}")
            return best_path
        finally:
            vec_env.close()

    def _write_csv(self, csv_path: Path) -> None:
        if not self.history:
            return
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.history[0].keys()))
            writer.writeheader()
            writer.writerows(self.history)
