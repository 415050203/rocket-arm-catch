"""CLI entry point for 10-D Joint Coupled Rocket + Catch-Arm PPO training."""

from __future__ import annotations

import argparse

from rocket_catch.tasks.mujoco_rl.coupled_catch.cfg import CoupledCatchEnvCfg, CoupledPPOCfg
from rocket_catch.tasks.mujoco_rl.coupled_catch.trainer import CoupledPPOTrainer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train 10-D Joint Coupled Rocket (TVC/RCS) + Flexible Catch-Arm (VIC) PPO"
    )
    parser.add_argument("--window", choices=["mixed", "terminal", "approach"], default="mixed")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--rollout-steps", type=int, default=230)
    parser.add_argument("--total-steps", type=int, default=368_000)
    parser.add_argument("--dr-scale", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--save-dir", type=str, default="results/week5_coupled_rl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    env_cfg = CoupledCatchEnvCfg(window_mode=args.window, dr_scale=args.dr_scale)
    if args.smoke_test:
        ppo_cfg = CoupledPPOCfg(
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
        ppo_cfg = CoupledPPOCfg(
            num_envs=args.num_envs,
            rollout_steps=args.rollout_steps,
            total_timesteps=args.total_steps,
            eval_every_updates=args.eval_every,
            save_every_updates=args.save_every,
            seed=args.seed,
            device=args.device,
            save_dir=args.save_dir,
        )

    trainer = CoupledPPOTrainer(
        env_cfg=env_cfg,
        ppo_cfg=ppo_cfg,
        curriculum_warmup_frac=0.0 if args.smoke_test else 0.25,
    )
    trainer.train(run_baseline_check=not args.skip_baseline)


if __name__ == "__main__":
    main()
