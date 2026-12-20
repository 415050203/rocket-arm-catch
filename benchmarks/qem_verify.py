"""Week 1 QEM Verification Benchmark: Xiao (2011) full circle & catch-arm static curves."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rocket_catch.dynamics.params import TrussCatch3DParams
from rocket_catch.dynamics.qem import PlanarGEBQuadratureSolver

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_xiao_2011_circle_benchmark(out_dir: Path) -> dict:
    """Reproduce Table 2-1 & Fig. 2-4 from Xiao Naijia (2011) Section 2.3.1."""
    L, EA, ksGA, EI = 10.0, 1.0e4, 1.0e4, 1.0e2
    m_full = 2.0 * math.pi * EI / L

    print("=== [1] Reproducing Xiao Naijia (2011) Table 2-1 (Cantilever Full Circle) ===")
    print(f"{'n':>4s} | {'Iters':>5s} | {'u_f':>12s} | {'v_f':>12s} | {'beta_f':>12s} | {'Err_u':>10s}")
    print("-" * 68)

    rows = []
    for n in range(5, 16):
        solver = PlanarGEBQuadratureSolver([L], n, EA=EA, ksGA=ksGA, EI=EI)
        tip = solver.n_global_nodes - 1
        res = solver.solve_static({tip: (0.0, 0.0, m_full)}, n_load_steps=1, tol=1e-6, max_iter=60)
        uf, vf, bf = float(res.u[-1]), float(res.v[-1]), float(res.beta[-1])
        err_u = abs(uf + 10.0)
        print(f"{n:4d} | {res.last_step_iterations:5d} | {uf:12.6f} | {vf:12.6f} | {bf:12.6f} | {err_u:10.2e}")
        rows.append({"n": n, "iters": res.last_step_iterations, "u_f": uf, "v_f": vf, "beta_f": bf, "err_u": err_u})

    solver11 = PlanarGEBQuadratureSolver([L], 11, EA=EA, ksGA=ksGA, EI=EI)
    tip = solver11.n_global_nodes - 1
    levels = [0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi, 2.0 * math.pi]
    labels = [r"$\tilde{M}=0$", r"$\tilde{M}=0.5\pi$", r"$\tilde{M}=\pi$", r"$\tilde{M}=1.5\pi$", r"$\tilde{M}=2\pi$"]
    markers = ["o", "s", "^", "v", "D"]

    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=180)
    for mt, lbl, mk in zip(levels, labels, markers):
        res = solver11.solve_static({tip: (0.0, 0.0, mt * EI / L)}, n_load_steps=1, tol=1e-8)
        ax.plot(res.x_def, res.y_def, marker=mk, markersize=5, lw=1.6, label=lbl)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("平面几何精确梁弱形式求积元验证（复现肖乃佳 2011 图2-4，n=11）")
    ax.grid(True, ls="--", alpha=0.45)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_qem_circle_verification.png")
    plt.close(fig)

    return {"exact": {"u_f": -10.0, "v_f": 0.0, "beta_f": 2.0 * math.pi}, "table_2_1": rows}


def run_catch_arm_static_benchmark(out_dir: Path) -> dict:
    """Compute large-deflection static benchmark for the 12 m catch arm."""
    params = TrussCatch3DParams()
    arm = params.arm
    L = arm.length
    s_c = arm.nominal_contact_arc_length_for(params.rocket)
    EA, ksGA, EI = arm.EA, arm.ksGA, arm.EI

    solver = PlanarGEBQuadratureSolver([s_c, L - s_c], 11, EA=EA, ksGA=ksGA, EI=EI)
    c_node = solver.interface_nodes[1]
    t_node = solver.interface_nodes[2]
    forces = [0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 800.0]

    tip_case, contact_case, contact_profiles = [], [], {}
    for F in forces:
        rt = solver.solve_static({t_node: (0.0, F, 0.0)}, n_load_steps=10, tol=1e-9)
        tip_case.append(
            {
                "F_kN": F,
                "v_tip_qem_m": float(rt.v[-1]),
                "v_tip_linear_eb_m": F * (L ** 3) / (3.0 * EI),
                "u_tip_qem_m": float(rt.u[-1]),
                "beta_tip_deg": math.degrees(float(rt.beta[-1])),
                "v_contact_qem_m": float(rt.v[c_node]),
            }
        )
        rc = solver.solve_static({c_node: (0.0, F, 0.0)}, n_load_steps=10, tol=1e-9)
        contact_case.append(
            {
                "F_kN": F,
                "v_contact_qem_m": float(rc.v[c_node]),
                "v_contact_linear_eb_m": F * (s_c ** 3) / (3.0 * EI),
                "v_tip_qem_m": float(rc.v[-1]),
                "u_tip_qem_m": float(rc.u[-1]),
                "beta_contact_deg": math.degrees(float(rc.beta[c_node])),
                "root_moment_kNm": F * s_c,
            }
        )
        if F in (0.0, 200.0, 400.0, 600.0, 800.0):
            contact_profiles[F] = (rc.x_def.tolist(), rc.y_def.tolist())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=180)
    F_arr = np.array(forces)
    ax1.plot(F_arr, [r["v_tip_qem_m"] for r in tip_case], "o-", lw=2, label="端部加载 QEM (几何精确梁)")
    ax1.plot(F_arr, [r["v_tip_linear_eb_m"] for r in tip_case], "--", lw=1.5, label="端部加载 线性 Euler-Bernoulli")
    ax1.plot(F_arr, [r["v_contact_qem_m"] for r in contact_case], "s-", lw=2, label=f"接触点加载(s={s_c:.2f}m) QEM")
    ax1.plot(F_arr, [r["v_contact_linear_eb_m"] for r in contact_case], ":", lw=1.5, label="接触点加载 线性 Euler-Bernoulli")
    ax1.axvline(params.contact.allowable_contact_force, color="r", ls="-.", alpha=0.7, label="许用接触力 600 kN")
    ax1.set_xlabel("横向接触载荷 F (kN)")
    ax1.set_ylabel("横向挠度 v (m)")
    ax1.set_title("抱臂载荷-挠度基准曲线（QEM 精确解 vs 线性理论）")
    ax1.grid(True, ls="--", alpha=0.45)
    ax1.legend(fontsize=8.5)

    for F, (xs, ys) in contact_profiles.items():
        ax2.plot(xs, ys, lw=2, label=f"F = {F:.0f} kN")
    ax2.axvline(s_c, color="gray", ls=":", alpha=0.8, label=f"标称接触位置 s={s_c:.2f} m")
    ax2.set_xlabel("沿臂轴向坐标 x (m)")
    ax2.set_ylabel("横向弯曲挠度 y (m)")
    ax2.set_title("标称接触点受载时的抱臂静力变形位形（QEM）")
    ax2.grid(True, ls="--", alpha=0.45)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_arm_qem_static_benchmark.png")
    plt.close(fig)

    return {
        "arm_params": {
            "length_m": L,
            "mass_t": arm.mass,
            "EI_kNm2": EI,
            "EA_kN": EA,
            "ksGA_kN": ksGA,
            "s_contact_m": s_c,
            "analytical_f1_hz": arm.first_cantilever_freq_hz,
        },
        "tip_load_benchmark": tip_case,
        "contact_load_benchmark": contact_case,
    }


def main() -> None:
    out_dir = PROJECT_ROOT / "results" / "week1_qem"
    out_dir.mkdir(parents=True, exist_ok=True)
    circle = run_xiao_2011_circle_benchmark(out_dir)
    arm_data = run_catch_arm_static_benchmark(out_dir)
    summary = out_dir / "qem_benchmark_data.json"
    with open(summary, "w", encoding="utf-8") as f:
        json.dump({"xiao_2011_circle": circle, "catch_arm": arm_data}, f, indent=2, ensure_ascii=False)
    print(f"Saved QEM benchmark dataset -> {summary}")


if __name__ == "__main__":
    main()
