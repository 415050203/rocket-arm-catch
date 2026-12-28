"""Unified CLI benchmark runner: ``python -m benchmarks --suite <name>``."""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> None:
    """Run one or more verification, control-comparison, or Week-4 envelope suites."""
    parser = argparse.ArgumentParser(description="Rocket-Catch Benchmark Harness")
    parser.add_argument(
        "--suite",
        choices=[
            "qem",
            "fsm",
            "steel_align",
            "contact",
            "rigid_vs_flex",
            "impedance",
            "eval_ctrl",
            "sweep",
            "monte_carlo",
            "coupled",
            "all",
            "all_post_train",
        ],
        default="steel_align",
        help="Benchmark suite to execute ('all' = Week 1-2 physics; 'all_post_train' = Week 3-4 control & envelope).",
    )
    parser.add_argument("--checkpoint", type=str, default="results/week3_rl/best_policy.pt", help="Arm PPO checkpoint path.")
    parser.add_argument("--joint-checkpoint", type=str, default="results/week5_coupled_rl/best_policy.pt", help="10-D Joint Coupled PPO checkpoint path.")
    parser.add_argument("--n-trials", type=int, default=None, help="Trials per controller (default: 500 for monte_carlo, 200 for coupled).")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke mode for 'sweep'.")
    parser.add_argument("--no-gif", action="store_true", help="Skip 3D GIF rendering in 'eval_ctrl'.")
    args = parser.parse_args(argv)

    if args.suite == "all":
        suites = ["qem", "fsm", "steel_align", "contact", "rigid_vs_flex"]
    elif args.suite == "all_post_train":
        suites = ["impedance", "eval_ctrl", "sweep", "monte_carlo"]
    else:
        suites = [args.suite]

    for s in suites:
        print(f"\n================ Running benchmark suite: {s} ================")
        if s == "qem":
            from benchmarks.qem_verify import main as run_qem

            run_qem()
        elif s == "fsm":
            from benchmarks.fsm_calibrate import main as run_fsm

            run_fsm()
        elif s == "steel_align":
            from benchmarks.steel_beam_align import main as run_align

            run_align()
        elif s == "contact":
            from benchmarks.contact_validate import main as run_contact

            run_contact()
        elif s == "rigid_vs_flex":
            from benchmarks.rigid_vs_flex import main as run_rvf

            run_rvf()
        elif s == "impedance":
            from benchmarks.impedance_tuning import main as run_imp

            run_imp(["--workers", str(args.workers)])
        elif s == "eval_ctrl":
            from benchmarks.eval_controllers import main as run_eval

            eval_args = ["--checkpoint", args.checkpoint]
            if args.no_gif:
                eval_args.append("--no-gif")
            run_eval(eval_args)
        elif s == "sweep":
            from benchmarks.single_factor_sweep import main as run_sweep

            sweep_args = ["--checkpoint", args.checkpoint, "--workers", str(args.workers)]
            if args.quick:
                sweep_args.append("--quick")
            run_sweep(sweep_args)
        elif s == "monte_carlo":
            from benchmarks.monte_carlo_envelope import main as run_mc

            n_mc = 500 if args.n_trials is None else args.n_trials
            run_mc(
                [
                    "--n-trials",
                    str(n_mc),
                    "--checkpoint",
                    args.checkpoint,
                    "--workers",
                    str(args.workers),
                ]
            )
        elif s == "coupled":
            from benchmarks.eval_coupled import main as run_coupled

            n_cpl = 200 if args.n_trials is None else args.n_trials
            c_args = [
                "--arm-ckpt",
                args.checkpoint,
                "--joint-ckpt",
                args.joint_checkpoint,
                "--n-trials",
                str(n_cpl),
                "--workers",
                str(args.workers),
            ]
            if args.no_gif:
                c_args.append("--no-gif")
            run_coupled(c_args)


if __name__ == "__main__":
    main()
