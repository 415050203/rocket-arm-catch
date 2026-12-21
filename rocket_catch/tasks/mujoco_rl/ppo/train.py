"""CLI entry point for stabilized PPO Variable-Impedance Control training."""

from __future__ import annotations

import argparse

from rocket_catch.tasks.mujoco_rl.catch_vic.cfg import CatchVICEnvCfg, PPOCfg
from rocket_catch.tasks.mujoco_rl.ppo.trainer import PPOTrainer


def main(argv: list[str] | None = None) -> None:
    """Launch stabilized PyTorch PPO training for 3D 6-DOF rocket capture."""
    parser = argparse.ArgumentParser(
        description="Train Level-3 PPO Variable-Impedance Controller for 3D 6-DOF Rocket Catch"
    )
    parser.add_argument("--num-envs", type=int, default=16, help="Number of parallel MuJoCo workers.")
    parser.add_argument("--rollout-steps", type=int, default=150, help="Control steps per env per update (150 = 3.0 s).")
    parser.add_argument("--total-steps", type=int, default=360_000, help="Total environment control steps.")
    parser.add_argument("--actor-lr", type=float, default=3.0e-4, help="Initial Actor Adam learning rate.")
    parser.add_argument("--critic-lr", type=float, default=5.0e-4, help="Initial Critic Adam learning rate.")
    parser.add_argument("--ent-coef", type=float, default=0.0, help="Entropy regularization coefficient.")
    parser.add_argument("--target-kl", type=float, default=0.025, help="KL early-stopping threshold.")
    parser.add_argument("--dr-scale", type=float, default=1.0, help="Domain randomization scale [0.0, 1.0].")
    parser.add_argument("--curriculum-frac", type=float, default=0.25, help="Fraction of updates for DR warmup.")
    parser.add_argument("--eval-every", type=int, default=10, help="Evaluate on 9-case suite every N updates.")
    parser.add_argument("--save-every", type=int, default=20, help="Save latest checkpoint & plots every N updates.")
    parser.add_argument("--save-dir", type=str, default="results/week3_rl", help="Output directory for checkpoints & logs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="PyTorch compute device.")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path to resume training.")
    parser.add_argument("--skip-baseline", action="store_true", help="Skip startup Level 1/2 baseline check.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a tiny 2-update smoke test (2 envs, 40 steps) to verify the pipeline end-to-end.",
    )
    args = parser.parse_args(argv)

    env_cfg = CatchVICEnvCfg(dr_scale=args.dr_scale)

    if args.smoke_test:
        ppo_cfg = PPOCfg(
            num_envs=2,
            rollout_steps=40,
            total_timesteps=160,
            update_epochs=2,
            minibatch_size=32,
            eval_every_updates=1,
            save_every_updates=1,
            seed=args.seed,
            device=args.device,
            save_dir=args.save_dir,
        )
    else:
        ppo_cfg = PPOCfg(
            num_envs=args.num_envs,
            rollout_steps=args.rollout_steps,
            total_timesteps=args.total_steps,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
            ent_coef=args.ent_coef,
            target_kl=args.target_kl,
            eval_every_updates=args.eval_every,
            save_every_updates=args.save_every,
            seed=args.seed,
            device=args.device,
            save_dir=args.save_dir,
        )

    trainer = PPOTrainer(
        env_cfg=env_cfg,
        ppo_cfg=ppo_cfg,
        curriculum_warmup_frac=0.0 if args.smoke_test else args.curriculum_frac,
    )
    trainer.train(resume_path=args.resume, run_baseline_check=not args.skip_baseline)


if __name__ == "__main__":
    main()
