"""Cross-verification benchmark aligning with teammate repo ``Rocket-Capture-Dynamics``.

Evaluates our ``rocket_catch`` package implementations of:
  1. Planar Geometrically Exact Beam QEM (11 nodes, horizontal & vertical axes)
  2. Extended FSM (eFSM6 / eFSM12 / eFSM24 in MuJoCo, midpoint bend+axial+shear joints)
on the EXACT S355 solid rectangular steel beam parameters (L=12 m, b=0.6 m, h=1.5 m,
E=210 GPa, nu=0.30, rho=7850 kg/m³, kappa=5/6) and compares directly against the
published Abaqus B31 FEM96 reference values from
``Rocket-Capture-Dynamics/建模方法对比/01_结论与总表/比较指标数据.json``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.linalg import eigh

from rocket_catch.assets import get_system
from rocket_catch.dynamics.params import SolidSteelBeamParams
from rocket_catch.dynamics.qem import PlanarGEBQuadratureSolver

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Published Abaqus B31 FEM96 reference values from Rocket-Capture-Dynamics (branch: research/model-method-comparison)
FEM96_STATIC_NL_M: dict[tuple[str, float], float] = {
    ("H", 10.0): 0.001017848,
    ("H", 100.0): 0.010178472,
    ("H", 400.0): 0.040713437,
    ("V", 10.0): 0.000164520,
    ("V", 100.0): 0.001645197,
    ("V", 400.0): 0.006580784,
}

FEM96_MODAL_HZ: dict[str, list[float]] = {
    "H": [3.474400, 21.521000, 59.175000],
    "V": [8.597200, 50.368000, 129.070000],
}


def solve_efsm_modal_hz(
    params: SolidSteelBeamParams, n_joints: int, plane: str, n_modes: int = 3
) -> np.ndarray:
    """Compute linearized bending natural frequencies (Hz) of MuJoCo eFSM via M0 & K0."""
    assets = get_system("STEEL_BEAM_S355")
    model = assets.load_model(n_joints=n_joints, plane=plane, damping_scale=0.0)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    m_mat = np.zeros((model.nv, model.nv), dtype=float)
    mujoco.mj_fullM(model, m_mat, data.qM)
    k_mat = np.diag(model.jnt_stiffness[: model.nv])

    eigvals, eigvecs = eigh(k_mat, m_mat)
    freqs = np.sqrt(np.maximum(eigvals, 0.0)) / (2.0 * math.pi)

    # Filter out axial stretching modes (axial joints are at indices 1, 4, 7, ...)
    axial_mask = (np.arange(model.nv) % 3) == 1
    bend_shear_mask = ~axial_mask
    bending: list[float] = []
    for idx in range(len(freqs)):
        v = eigvecs[:, idx]
        if float(np.sum(v[bend_shear_mask] ** 2)) > float(np.sum(v[axial_mask] ** 2)):
            bending.append(float(freqs[idx]))
        if len(bending) >= n_modes:
            break
    return np.asarray(bending, dtype=float)


def solve_efsm_static_tip_m(
    params: SolidSteelBeamParams, n_joints: int, plane: str, force_kN: float
) -> float:
    """Solve nonlinear static tip deflection (m) of MuJoCo eFSM under tip force F (kN)."""
    assets = get_system("STEEL_BEAM_S355")
    # High artificial damping + implicitfast dt=0.002 s settles exact static equilibrium rapidly
    model = assets.load_model(n_joints=n_joints, plane=plane, damping_scale=0.04)
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)

    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    tip_bid = int(model.site_bodyid[tip_sid])
    f_vec = np.array([0.0, force_kN, 0.0] if plane == "H" else [0.0, 0.0, force_kN], dtype=float)
    zero_trq = np.zeros(3, dtype=float)
    qfrc = np.zeros(model.nv, dtype=float)

    for step in range(3000):
        mujoco.mj_forward(model, data)
        qfrc[:] = 0.0
        mujoco.mj_applyFT(model, data, f_vec, zero_trq, data.site_xpos[tip_sid], tip_bid, qfrc)
        data.qfrc_applied[:] = qfrc
        mujoco.mj_step(model, data)
        if step > 100 and np.max(np.abs(data.qvel)) < 1e-10:
            break

    mujoco.mj_forward(model, data)
    return float(data.site_xpos[tip_sid, 1 if plane == "H" else 2])


def main() -> None:
    out_dir = PROJECT_ROOT / "results" / "alignment"
    out_dir.mkdir(parents=True, exist_ok=True)

    params = SolidSteelBeamParams()
    arm = params.arm
    rho_t_m3 = params.rho_kg_m3 / 1000.0  # t/m³

    print("=== Teammate Alignment Benchmark: S355 Solid Steel Beam vs Abaqus B31 FEM96 ===")
    print(f"Beam: L={arm.length} m, b={2*arm.half_width} m, h={2*arm.half_height} m, mass={arm.mass:.2f} t")
    print(f"      EI_H={arm.EI:.4e} kN·m², EI_V={arm.EI_vert:.4e} kN·m², EA={arm.EA:.4e} kN, kGA={arm.ksGA:.4e} kN")

    static_rows = []
    modal_rows = []

    print("\n--- [1] Nonlinear Static Tip Deflection vs Abaqus FEM96 ---")
    print(f"{'Plane':>5s} | {'F(kN)':>6s} | {'FEM96 (mm)':>11s} | {'QEM11 (mm)':>11s} | {'QEM Err%':>9s} | {'eFSM6 (mm)':>11s} | {'eFSM6 Err%':>10s} | {'eFSM12 Err%':>11s}")
    print("-" * 92)

    for plane in ("H", "V"):
        ei_val = arm.EI if plane == "H" else arm.EI_vert
        qem = PlanarGEBQuadratureSolver([arm.length], 11, EA=arm.EA, ksGA=arm.ksGA, EI=ei_val)
        tip_node = qem.n_global_nodes - 1

        for force_kN in (10.0, 100.0, 400.0):
            ref = FEM96_STATIC_NL_M[(plane, force_kN)]
            res_qem = qem.solve_static({tip_node: (0.0, force_kN, 0.0)}, n_load_steps=5, tol=1e-10)
            v_qem = float(res_qem.v[-1])
            v_efsm6 = solve_efsm_static_tip_m(params, 6, plane, force_kN)
            v_efsm12 = solve_efsm_static_tip_m(params, 12, plane, force_kN)

            e_qem = (v_qem - ref) / ref * 100.0
            e_f6 = (v_efsm6 - ref) / ref * 100.0
            e_f12 = (v_efsm12 - ref) / ref * 100.0
            print(
                f"{plane:>5s} | {force_kN:6.0f} | {ref*1e3:11.5f} | {v_qem*1e3:11.5f} | {e_qem:+8.4f}% | "
                f"{v_efsm6*1e3:11.5f} | {e_f6:+9.4f}% | {e_f12:+10.4f}%"
            )
            static_rows.append(
                {
                    "plane": plane,
                    "force_kN": force_kN,
                    "fem96_m": ref,
                    "qem11_m": v_qem,
                    "qem11_err_pct": e_qem,
                    "efsm6_m": v_efsm6,
                    "efsm6_err_pct": e_f6,
                    "efsm12_m": v_efsm12,
                    "efsm12_err_pct": e_f12,
                }
            )

    print("\n--- [2] Bending Modal Frequencies (Modes 1-3) vs Abaqus FEM96 ---")
    print(f"{'Plane':>5s} | {'Mode':>4s} | {'FEM96 (Hz)':>10s} | {'QEM11 (Hz)':>10s} | {'QEM Err%':>9s} | {'eFSM6 Err%':>10s} | {'eFSM12 Err%':>11s} | {'eFSM24 Err%':>11s}")
    print("-" * 88)

    for plane in ("H", "V"):
        ei_val = arm.EI if plane == "H" else arm.EI_vert
        i_sec = params.Iz_m4 if plane == "H" else params.Iy_m4
        qem = PlanarGEBQuadratureSolver([arm.length], 11, EA=arm.EA, ksGA=arm.ksGA, EI=ei_val)
        f_qem = qem.solve_modal(rho_A=arm.linear_mass, rho_I=rho_t_m3 * i_sec, n_bending_modes=3)
        f_e6 = solve_efsm_modal_hz(params, 6, plane, 3)
        f_e12 = solve_efsm_modal_hz(params, 12, plane, 3)
        f_e24 = solve_efsm_modal_hz(params, 24, plane, 3)

        for mode_idx in range(3):
            ref = FEM96_MODAL_HZ[plane][mode_idx]
            eq = (f_qem[mode_idx] - ref) / ref * 100.0
            e6 = (f_e6[mode_idx] - ref) / ref * 100.0
            e12 = (f_e12[mode_idx] - ref) / ref * 100.0
            e24 = (f_e24[mode_idx] - ref) / ref * 100.0
            print(
                f"{plane:>5s} | {mode_idx+1:4d} | {ref:10.4f} | {f_qem[mode_idx]:10.4f} | {eq:+8.4f}% | "
                f"{e6:+9.4f}% | {e12:+10.4f}% | {e24:+10.4f}%"
            )
            modal_rows.append(
                {
                    "plane": plane,
                    "mode": mode_idx + 1,
                    "fem96_hz": ref,
                    "qem11_hz": float(f_qem[mode_idx]),
                    "qem11_err_pct": float(eq),
                    "efsm6_hz": float(f_e6[mode_idx]),
                    "efsm6_err_pct": float(e6),
                    "efsm12_hz": float(f_e12[mode_idx]),
                    "efsm12_err_pct": float(e12),
                    "efsm24_hz": float(f_e24[mode_idx]),
                    "efsm24_err_pct": float(e24),
                }
            )

    out_json = out_dir / "steel_beam_alignment.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "reference_repo": "zzhe80647-web/Rocket-Capture-Dynamics (research/model-method-comparison)",
                "reference_benchmark": "Abaqus B31 FEM96 (S355 12x0.6x1.5 m solid steel beam)",
                "static": static_rows,
                "modal": modal_rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved teammate alignment report -> {out_json}")

    # Plot 2-panel alignment figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=180)
    labels_m = ["H-1阶", "H-2阶", "H-3阶", "V-1阶", "V-2阶", "V-3阶"]
    x = np.arange(len(labels_m))
    w = 0.20
    ax1.bar(x - 1.5 * w, [abs(r["efsm6_err_pct"]) for r in modal_rows], w, label="eFSM-6 (MuJoCo)", color="#ef4444")
    ax1.bar(x - 0.5 * w, [abs(r["efsm12_err_pct"]) for r in modal_rows], w, label="eFSM-12 (MuJoCo)", color="#f59e0b")
    ax1.bar(x + 0.5 * w, [abs(r["efsm24_err_pct"]) for r in modal_rows], w, label="eFSM-24 (MuJoCo)", color="#3b82f6")
    ax1.bar(x + 1.5 * w, [abs(r["qem11_err_pct"]) for r in modal_rows], w, label="QEM-11 (Python)", color="#10b981")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_m)
    ax1.set_ylabel("相对 Abaqus FEM96 频率误差绝对值 (%)")
    ax1.set_title("(a) S355 实心钢梁 H/V 前三阶模态对标")
    ax1.grid(True, axis="y", ls="--", alpha=0.45)
    ax1.legend(fontsize=8.5)

    # Panel 2: Static error bar comparison at 400 kN H & V
    st_400 = [r for r in static_rows if r["force_kN"] == 400.0]
    x2 = np.arange(2)
    ax2.bar(x2 - 0.22, [abs(r["efsm6_err_pct"]) for r in st_400], 0.22, label="eFSM-6", color="#ef4444")
    ax2.bar(x2, [abs(r["efsm12_err_pct"]) for r in st_400], 0.22, label="eFSM-12", color="#f59e0b")
    ax2.bar(x2 + 0.22, [abs(r["qem11_err_pct"]) for r in st_400], 0.22, label="QEM-11", color="#10b981")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["水平 400 kN 端载 (H)", "竖向 400 kN 端载 (V)"])
    ax2.set_ylabel("相对 Abaqus FEM96 非线性静挠度误差 (%)")
    ax2.set_title("(b) S355 实心钢梁几何非线性静力对标")
    ax2.grid(True, axis="y", ls="--", alpha=0.45)
    ax2.legend(fontsize=8.5)

    fig.suptitle("与队友仓库 Rocket-Capture-Dynamics（Abaqus FEM96 基准）统一参数对标验证", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig_path = out_dir / "fig_steel_beam_alignment.png"
    fig.savefig(fig_path)
    plt.close(fig)
    print(f"Saved alignment figure -> {fig_path}")


if __name__ == "__main__":
    main()
