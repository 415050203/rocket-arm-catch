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
    parser.add_argument("--rollout-steps", type=int, default=400)
    parser.add_argument("--total-steps", type=int, default=409_600)
    parser.add_argument("--dr-scale", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=16)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path to resume training.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    env_cfg = CoupledCatchEnvCfg(window_mode=args.window, dr_scale=args.dr_scale)
    if args.smoke_test:
        # Never overwrite formal results directory when running a smoke test without explicit --save-dir
        save_dir = args.save_dir or "results/week5_coupled_smoke"
        ppo_cfg = CoupledPPOCfg(
            num_envs=2,
            rollout_steps=200,
            total_timesteps=400,
            update_epochs=2,
            minibatch_size=64,
            eval_every_updates=1,
            save_every_updates=1,
            seed=args.seed,
            device=args.device,
            save_dir=save_dir,
        )
    else:
        save_dir = args.save_dir or "results/week5_coupled_rl"
        ppo_cfg = CoupledPPOCfg(
            num_envs=args.num_envs,
            rollout_steps=args.rollout_steps,
            total_timesteps=args.total_steps,
            eval_every_updates=args.eval_every,
            save_every_updates=args.save_every,
            seed=args.seed,
            device=args.device,
            save_dir=save_dir,
        )

    trainer = CoupledPPOTrainer(
        env_cfg=env_cfg,
        ppo_cfg=ppo_cfg,
        curriculum_warmup_frac=0.0 if args.smoke_test else 0.25,
    )
    if args.resume:
        trainer.load_checkpoint(args.resume)
    trainer.train(run_baseline_check=not args.skip_baseline)


if __name__ == "__main__":
    main()
