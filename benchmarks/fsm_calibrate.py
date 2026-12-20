"""Dual-Axis (Horizontal + Vertical) FSM Stiffness & Damping Calibration Benchmark."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from rocket_catch.assets.mjcf_builder import build_single_arm_mjcf
from rocket_catch.dynamics.fsm import compute_trapezoidal_fsm_params
from rocket_catch.dynamics.params import TrussCatch3DParams
from rocket_catch.dynamics.qem import PlanarGEBQuadratureSolver
from rocket_catch.runner.mujoco_sim import get_arm_centerline

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def solve_mujoco_static_deflection(
    params: TrussCatch3DParams,
    stiffness_scale: float,
    force_kN: float,
    load_site: str = "arm_tip_site",
    axis: str = "z",
) -> dict[str, object]:
    """Find exact nonlinear static equilibrium of the clamped MuJoCo FSM arm."""
    p = replace(params, fsm_stiffness_scale=stiffness_scale)
    model = mujoco.MjModel.from_xml_string(build_single_arm_mjcf(p, axis=axis, damping_beta_override=0.05))
    data = mujoco.MjData(model)

    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, load_site)
    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "arm_tip_site")
    con_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "arm_contact_site")
    bid = int(model.site_bodyid[sid])

    f_vec = np.array([0.0, force_kN, 0.0] if axis == "z" else [0.0, 0.0, -force_kN], dtype=float)
    zero_trq = np.zeros(3, dtype=float)
    qfrc = np.zeros(model.nv, dtype=float)

    mujoco.mj_forward(model, data)
    x_tip_0 = float(data.site_xpos[tip_sid, 0])

    if abs(force_kN) > 0.0:
        for step in range(4000):
            mujoco.mj_forward(model, data)
            qfrc[:] = 0.0
            mujoco.mj_applyFT(model, data, f_vec, zero_trq, data.site_xpos[sid], bid, qfrc)
            data.qfrc_applied[:] = qfrc
            mujoco.mj_step(model, data)
            if step > 100 and np.max(np.abs(data.qvel)) < 1e-8:
                break

    mujoco.mj_forward(model, data)
    disp_idx = 1 if axis == "z" else 2
    sign = 1.0 if axis == "z" else -1.0
    return {
        "v_tip": sign * float(data.site_xpos[tip_sid, disp_idx]),
        "u_tip": float(data.site_xpos[tip_sid, 0] - x_tip_0),
        "v_contact": sign * float(data.site_xpos[con_sid, disp_idx]),
        "qpos": data.qpos.copy(),
        "centerline": get_arm_centerline(model, data, prefix="arm", n_segments=p.arm.n_segments),
    }


def compute_linearized_modal_frequencies(
    params: TrussCatch3DParams, stiffness_scale: float, axis: str = "z"
) -> np.ndarray:
    """Compute linearized natural frequencies (Hz) from MuJoCo M(0) and K."""
    p = replace(params, fsm_stiffness_scale=stiffness_scale)
    model = mujoco.MjModel.from_xml_string(build_single_arm_mjcf(p, axis=axis))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    m_mat = np.zeros((model.nv, model.nv), dtype=float)
    mujoco.mj_fullM(model, m_mat, data.qM)
    k_list, _ = compute_trapezoidal_fsm_params(
        p.arm, axis="horiz" if axis == "z" else "vert", stiffness_scale=stiffness_scale
    )
    eigvals = eigh(np.diag(k_list), m_mat, eigvals_only=True)
    return np.sqrt(np.maximum(eigvals, 0.0)) / (2.0 * math.pi)


def run_free_vibration_test(
    params: TrussCatch3DParams,
    stiffness_scale: float,
    damping_beta: float,
    release_force_kN: float = 400.0,
    duration_s: float = 4.0,
) -> dict[str, object]:
    """Free-release tip vibration FFT & logarithmic decrement verification."""
    eq = solve_mujoco_static_deflection(params, stiffness_scale, release_force_kN, "arm_tip_site", axis="z")
    p = replace(params, fsm_stiffness_scale=stiffness_scale, fsm_damping_beta_horiz=damping_beta)
    model = mujoco.MjModel.from_xml_string(build_single_arm_mjcf(p, axis="z", damping_beta_override=damping_beta))
    data = mujoco.MjData(model)
    data.qpos[:] = eq["qpos"]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "arm_tip_site")
    dt = p.contact.sim_dt
    n_steps = int(round(duration_s / dt))
    t_arr = np.zeros(n_steps + 1)
    v_tip = np.zeros(n_steps + 1)
    v_tip[0] = float(data.site_xpos[tip_sid, 1])

    for i in range(1, n_steps + 1):
        mujoco.mj_step(model, data)
        t_arr[i] = i * dt
        v_tip[i] = float(data.site_xpos[tip_sid, 1])

    sig = v_tip - np.mean(v_tip)
    n_fft = 1 << 16
    spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)), n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    f1_fft = float(freqs[int(np.argmax(spec))])

    peaks, _ = find_peaks(v_tip, distance=int(0.20 / dt), height=0.02 * v_tip[0])
    peak_times = np.concatenate([[0.0], t_arr[peaks]])
    peak_vals = np.concatenate([[v_tip[0]], v_tip[peaks]])
    n_use = min(len(peak_times), 9)
    slope, _ = np.polyfit(peak_times[:n_use], np.log(peak_vals[:n_use]), 1)
    zeta_meas = float(-slope / (2.0 * math.pi * f1_fft))

    return {
        "t": t_arr,
        "v_tip": v_tip,
        "freqs": freqs,
        "spec": spec / (np.max(spec) + 1e-12),
        "f1_fft_hz": f1_fft,
        "zeta_meas": zeta_meas,
    }


def main() -> None:
    params = TrussCatch3DParams()
    arm = params.arm
    qem_path = PROJECT_ROOT / "results" / "week1_qem" / "qem_benchmark_data.json"
    with open(qem_path, "r", encoding="utf-8") as f:
        qem_data = json.load(f)

    out_dir = PROJECT_ROOT / "results" / "week2_mujoco"
    out_dir.mkdir(parents=True, exist_ok=True)

    f1_exact = arm.first_cantilever_freq_hz
    f1_vert_exact = arm.first_vertical_freq_hz
    s_c = arm.nominal_contact_arc_length_for(params.rocket)

    tip_ref_600 = next(r["v_tip_qem_m"] for r in qem_data["catch_arm"]["tip_load_benchmark"] if r["F_kN"] == 600.0)
    con_ref_600 = next(r["v_contact_qem_m"] for r in qem_data["catch_arm"]["contact_load_benchmark"] if r["F_kN"] == 600.0)

    def loss_alpha(alpha: float) -> float:
        rt = solve_mujoco_static_deflection(params, alpha, 600.0, "arm_tip_site", "z")
        rc = solve_mujoco_static_deflection(params, alpha, 600.0, "arm_contact_site", "z")
        f1_lin = float(compute_linearized_modal_frequencies(params, alpha, "z")[0])
        return ((rt["v_tip"] - tip_ref_600) / tip_ref_600) ** 2 + ((rc["v_contact"] - con_ref_600) / con_ref_600) ** 2 + ((f1_lin - f1_exact) / f1_exact) ** 2

    alpha_opt = float(minimize_scalar(loss_alpha, bounds=(0.90, 1.15), method="bounded", options={"xatol": 1e-4}).x)
    omega1 = 2.0 * math.pi * float(compute_linearized_modal_frequencies(params, alpha_opt, "z")[0])
    beta_init = 2.0 * arm.damping_ratio / omega1
    beta_opt = float(
        minimize_scalar(
            lambda b: (run_free_vibration_test(params, alpha_opt, b, 400.0, 3.0)["zeta_meas"] - arm.damping_ratio) ** 2,
            bounds=(0.5 * beta_init, 1.5 * beta_init),
            method="bounded",
            options={"xatol": 1e-5},
        ).x
    )
    beta_vert = beta_opt * (f1_exact / f1_vert_exact)

    kz_list, bz_list = compute_trapezoidal_fsm_params(arm, "horiz", alpha_opt, beta_opt)
    ky_list, by_list = compute_trapezoidal_fsm_params(arm, "vert", alpha_opt, beta_vert)
    freqs_h = compute_linearized_modal_frequencies(params, alpha_opt, "z")
    freqs_v = compute_linearized_modal_frequencies(params, alpha_opt, "y")

    tip_results, con_results = [], []
    max_tip_err = max_con_err = 0.0
    fsm_shape_600 = None

    for row in qem_data["catch_arm"]["tip_load_benchmark"]:
        F, v_qem = float(row["F_kN"]), float(row["v_tip_qem_m"])
        res = solve_mujoco_static_deflection(params, alpha_opt, F, "arm_tip_site", "z")
        err = 0.0 if F == 0.0 else abs(res["v_tip"] - v_qem) / v_qem * 100.0
        max_tip_err = max(max_tip_err, err)
        tip_results.append({"F_kN": F, "v_qem": v_qem, "v_fsm": res["v_tip"], "err_pct": err})

    for row in qem_data["catch_arm"]["contact_load_benchmark"]:
        F, v_qem = float(row["F_kN"]), float(row["v_contact_qem_m"])
        res = solve_mujoco_static_deflection(params, alpha_opt, F, "arm_contact_site", "z")
        err = 0.0 if F == 0.0 else abs(res["v_contact"] - v_qem) / v_qem * 100.0
        max_con_err = max(max_con_err, err)
        con_results.append({"F_kN": F, "v_qem": v_qem, "v_fsm": res["v_contact"], "err_pct": err})
        if F == 600.0:
            fsm_shape_600 = res["centerline"]

    # Vertical axis 400 kN contact check vs QEM
    qem_v = PlanarGEBQuadratureSolver([s_c, arm.length - s_c], 11, EA=arm.EA, ksGA=arm.ksGA, EI=arm.EI_vert)
    vz_qem_400 = float(qem_v.solve_static({qem_v.interface_nodes[1]: (0.0, 400.0, 0.0)}, n_load_steps=10).v[qem_v.interface_nodes[1]])
    vz_fsm_400 = float(solve_mujoco_static_deflection(params, alpha_opt, 400.0, "arm_contact_site", "y")["v_contact"])
    vert_static_err = abs(vz_fsm_400 - vz_qem_400) / vz_qem_400 * 100.0
    f1_v_err = abs(float(freqs_v[0]) - f1_vert_exact) / f1_vert_exact * 100.0

    vib = run_free_vibration_test(params, alpha_opt, beta_opt, 400.0, 4.0)
    f1_h_err = abs(vib["f1_fft_hz"] - f1_exact) / f1_exact * 100.0
    passed = all(e < 5.0 for e in (max_tip_err, max_con_err, f1_h_err, f1_v_err, vert_static_err))

    print(f"Calibrated alpha_k={alpha_opt:.5f}, beta_h={beta_opt:.6f} s, beta_v={beta_vert:.6f} s")
    print(f"Horizontal max static err: tip={max_tip_err:.3f}%, contact={max_con_err:.3f}%, f1_FFT err={f1_h_err:.3f}%, zeta={vib['zeta_meas']:.4f}")
    print(f"Vertical 400 kN static err: {vert_static_err:.3f}%, f1_v err={f1_v_err:.3f}% -> PASSED={passed}")

    with open(out_dir / "fsm_calibration.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_segments": arm.n_segments,
                "stiffness_scale": alpha_opt,
                "damping_beta": beta_opt,
                "damping_beta_horiz": beta_opt,
                "damping_beta_vert": beta_vert,
                "k_list_kNm_per_rad": kz_list,
                "b_list_kNms_per_rad": bz_list,
                "ky_list_kNm_per_rad": ky_list,
                "by_list_kNms_per_rad": by_list,
                "linearized_freqs_hz": freqs_h.tolist(),
                "linearized_vert_freqs_hz": freqs_v.tolist(),
                "analytical_f1_hz": f1_exact,
                "analytical_f1_vert_hz": f1_vert_exact,
                "fft_f1_hz": vib["f1_fft_hz"],
                "f1_error_pct": f1_h_err,
                "f1_vert_error_pct": f1_v_err,
                "vert_400kN_static_error_pct": vert_static_err,
                "target_zeta1": arm.damping_ratio,
                "measured_zeta1": vib["zeta_meas"],
                "max_tip_static_error_pct": max_tip_err,
                "max_contact_static_error_pct": max_con_err,
                "acceptance_passed": passed,
                "tip_comparison": tip_results,
                "contact_comparison": con_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    qem_h = PlanarGEBQuadratureSolver([s_c, arm.length - s_c], 11, EA=arm.EA, ksGA=arm.ksGA, EI=arm.EI)
    qem_600 = qem_h.solve_static({qem_h.interface_nodes[1]: (0.0, 600.0, 0.0)}, n_load_steps=10)

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), dpi=180)
    ax1, ax2, ax3, ax4 = axes.flat
    F_arr = [r["F_kN"] for r in tip_results]
    ax1.plot(F_arr, [r["v_qem"] for r in tip_results], "-", lw=2.2, color="#1f77b4", label="端部加载 QEM 精确解")
    ax1.plot(F_arr, [r["v_fsm"] for r in tip_results], "o", ms=6, mfc="none", mew=1.8, color="#d62728", label=f"端部加载 MuJoCo FSM (最大误差 {max_tip_err:.2f}%)")
    ax1.plot(F_arr, [r["v_qem"] for r in con_results], "-", lw=2.2, color="#2ca02c", label="接触点加载 QEM 精确解")
    ax1.plot(F_arr, [r["v_fsm"] for r in con_results], "s", ms=6, mfc="none", mew=1.8, color="#ff7f0e", label=f"接触点加载 MuJoCo FSM (最大误差 {max_con_err:.2f}%)")
    ax1.axvline(params.contact.allowable_contact_force, color="gray", ls="--", alpha=0.7, label="许用接触力 600 kN")
    ax1.set_xlabel("横向集中载荷 F (kN)")
    ax1.set_ylabel("横向静挠度 v (m)")
    ax1.set_title("(a) 静力载荷-挠度曲线对标（QEM vs 6段 FSM）")
    ax1.grid(True, ls="--", alpha=0.45)
    ax1.legend(fontsize=8.5, loc="upper left")

    ax2.plot(qem_600.x_def, qem_600.y_def, "-", lw=2.4, color="#1f77b4", label="QEM 几何精确梁位形 (600 kN)")
    ax2.plot(fsm_shape_600[:, 0], fsm_shape_600[:, 1], "o--", lw=1.8, ms=6, color="#d62728", label="MuJoCo 6段有限段节点位形 (600 kN)")
    ax2.axvline(s_c, color="gray", ls=":", label=f"标称接触位置 s={s_c:.2f} m")
    ax2.set_xlabel("轴向坐标 x (m)")
    ax2.set_ylabel("横向挠度 y (m)")
    ax2.set_title("(b) 600 kN 接触载荷下抱臂变形位形对比")
    ax2.grid(True, ls="--", alpha=0.45)
    ax2.legend(fontsize=8.5, loc="upper left")

    t = vib["t"]
    ax3.plot(t, vib["v_tip"], lw=1.5, color="#1f77b4", label="MuJoCo 臂端自由衰减振动")
    env = vib["v_tip"][0] * np.exp(-vib["zeta_meas"] * 2.0 * math.pi * vib["f1_fft_hz"] * t)
    ax3.plot(t, env, "--", lw=1.6, color="#d62728", label=f"对数衰减包络 ($\\zeta_1={vib['zeta_meas']:.4f}$, 目标 0.020)")
    ax3.plot(t, -env, "--", lw=1.6, color="#d62728", alpha=0.6)
    ax3.set_xlim(0.0, 3.0)
    ax3.set_xlabel("时间 t (s)")
    ax3.set_ylabel("臂端横向位移 $v_{\\mathrm{tip}}$ (m)")
    ax3.set_title("(c) 悬臂抱臂自由释放振动与阻尼比标定")
    ax3.grid(True, ls="--", alpha=0.45)
    ax3.legend(fontsize=8.5, loc="upper right")

    ax4.plot(vib["freqs"], vib["spec"], lw=1.8, color="#1f77b4", label="MuJoCo 自由振动 FFT 幅值谱")
    ax4.axvline(f1_exact, color="#2ca02c", ls="--", lw=1.8, label=f"Euler-Bernoulli 解析解 $f_1={f1_exact:.3f}$ Hz")
    ax4.axvline(vib["f1_fft_hz"], color="#d62728", ls=":", lw=1.8, label=f"FSM 仿真主频 $f_{{1,\\mathrm{{FFT}}}}={vib['f1_fft_hz']:.3f}$ Hz (误差 {f1_h_err:.2f}%)")
    ax4.set_xlim(0.0, 12.0)
    ax4.set_xlabel("频率 f (Hz)")
    ax4.set_ylabel("归一化幅值")
    ax4.set_title("(d) 一阶弯曲固有频率 FFT 频谱对标")
    ax4.grid(True, ls="--", alpha=0.45)
    ax4.legend(fontsize=8.5, loc="upper right")

    fig.suptitle(f"有限段柔性抱臂（N=6）静/动力学标定验证（$\\alpha_k={alpha_opt:.4f}$, $\\beta_d={beta_opt:.5f}$ s）", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig1_fsm_vs_qem_calibration.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
