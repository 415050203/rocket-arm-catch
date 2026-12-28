"""Unified CLI runner for 3D 6-DOF rocket catch simulation (arm-only & rocket-arm coupled)."""

from __future__ import annotations

import argparse
from pathlib import Path

from rocket_catch.assets import get_system, list_systems
from rocket_catch.controllers.coupled import CoupledCatchController
from rocket_catch.controllers.impedance import AdmittanceImpedanceController
from rocket_catch.controllers.pd import RootPDController
from rocket_catch.controllers.rl_vic import RLVariableImpedanceController
from rocket_catch.runner.mujoco_sim import CatchInitialCondition, render_3d_catch_gif, run_catch_episode
from rocket_catch.trajectories.arm_close import QuinticCloseTrajectory


def main(argv: list[str] | None = None) -> None:
    """Run a 3D 6-DOF rocket catch episode via CLI."""
    parser = argparse.ArgumentParser(description="Rocket-Catch 3D 6-DOF MuJoCo Simulation Runner")
    parser.add_argument(
        "-s",
        "--system",
        choices=list_systems(),
        default="TRUSS_3D",
        help="Registered catch-arm asset system.",
    )
    parser.add_argument(
        "-c",
        "--control",
        choices=["pd", "impedance", "rl_vic", "coupled_imp", "coupled_arm_ppo", "coupled_joint_ppo"],
        default="pd",
        help="Controller mode: arm-only ('pd', 'impedance', 'rl_vic') or coupled rocket+arm.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="results/week3_rl/best_policy.pt",
        help="6-D Arm PPO checkpoint path.",
    )
    parser.add_argument(
        "--joint-checkpoint",
        type=str,
        default="results/week5_coupled_rl/best_policy.pt",
        help="10-D Joint Coupled PPO checkpoint path.",
    )
    parser.add_argument(
        "-m",
        "--mode",
        choices=["headless", "render"],
        default="headless",
        help="Execution mode: headless metrics or render 3D multi-view GIF.",
    )
    parser.add_argument("--dx", type=float, default=0.0, help="Initial rocket longitudinal offset dx (m).")
    parser.add_argument("--dy", type=float, default=0.35, help="Initial rocket lateral offset dy (m).")
    parser.add_argument("--pin-clearance", type=float, default=1.20, help="Initial catch-pin altitude clearance (m).")
    parser.add_argument("--vx", type=float, default=0.0, help="Initial rocket longitudinal velocity vx (m/s).")
    parser.add_argument("--vy", type=float, default=0.60, help="Initial rocket lateral velocity vy (m/s).")
    parser.add_argument("--vz", type=float, default=-1.30, help="Initial rocket vertical descent vz (m/s).")
    parser.add_argument("--roll", type=float, default=2.0, help="Initial rocket roll error (deg).")
    parser.add_argument("--pitch", type=float, default=-1.5, help="Initial rocket pitch error (deg).")
    parser.add_argument("--yaw", type=float, default=3.0, help="Initial rocket yaw error (deg).")
    parser.add_argument("--duration", type=float, default=4.0, help="Simulation duration (s).")
    parser.add_argument("--out-gif", type=str, default="results/demo_3d_catch.gif", help="Output GIF path in render mode.")
    args = parser.parse_args(argv)

    assets = get_system(args.system)
    params = assets.params
    if args.system == "STEEL_BEAM_S355":
        raise ValueError("STEEL_BEAM_S355 is a single-beam benchmark asset; run `python -m benchmarks --suite steel_align`.")

    if args.control == "pd":
        ctrl = RootPDController(params)
    elif args.control == "impedance":
        ctrl = AdmittanceImpedanceController(params)
    elif args.control == "rl_vic":
        ckpt_path = Path(args.checkpoint)
        ctrl = RLVariableImpedanceController(
            params, checkpoint_path=ckpt_path if ckpt_path.exists() else None
        )
        if not ctrl.is_trained:
            print(f"[WARN] Checkpoint '{ckpt_path}' not found; running Level-3 VIC at zero-action baseline.")
    elif args.control == "coupled_imp":
        ctrl = CoupledCatchController(params, coupled_corridor=True)
    elif args.control == "coupled_arm_ppo":
        ckpt_path = Path(args.checkpoint)
        arm_c = RLVariableImpedanceController(params, checkpoint_path=ckpt_path if ckpt_path.exists() else None)
        ctrl = CoupledCatchController(params, arm_controller=arm_c, coupled_corridor=True)
    else:
        j_path = Path(args.joint_checkpoint)
        ctrl = CoupledCatchController(
            params,
            joint_checkpoint_path=j_path if j_path.exists() else None,
            coupled_corridor=True,
        )
        if not ctrl.is_joint_rl:
            print(f"[WARN] Joint checkpoint '{j_path}' not found; running Coupled Cascade + Impedance baseline.")

    traj = QuinticCloseTrajectory.from_degrees(
        open_angle_deg=14.0,
        nominal_close_angle_rad=params.arm.nominal_close_angle_rad,
        corridor_clearance_deg=0.80,
        duration_s=1.10,
    )
    ic = CatchInitialCondition(
        rocket_pos_xy=(params.rocket.nominal_x + args.dx, args.dy),
        pin_clearance_z=args.pin_clearance,
        rocket_vel_xyz=(args.vx, args.vy, args.vz),
        rocket_euler_deg=(args.roll, args.pitch, args.yaw),
        rocket_omega_xyz=(0.02, -0.02, 0.03),
    )

    res = run_catch_episode(
        assets=assets,
        controller=ctrl,
        trajectory=traj,
        ic=ic,
        duration_s=args.duration,
        render_3d_every=30 if args.mode == "render" else 0,
    )
    m = res["metrics"]
    print(f"=== Rocket-Catch Episode [{args.system} | {args.control}] ===")
    for k, v in m.items():
        print(f"  {k:26s}: {v}")

    if args.mode == "render":
        out_path = Path(args.out_gif)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        render_3d_catch_gif(res, out_path)
        print(f"Saved 3D animation -> {out_path.resolve()}")


if __name__ == "__main__":
    main()
