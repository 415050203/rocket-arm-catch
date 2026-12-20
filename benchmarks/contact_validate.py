"""Contact Dynamics Benchmark: Analytical Circle-Polyline + Hunt-Crossley vs MuJoCo."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from rocket_catch.assets.mjcf_builder import build_single_arm_impact_mjcf
from rocket_catch.dynamics.contact import (
    circle_polyline_closest_contact,
    default_hertz_stiffness,
    extract_contact_wrenches,
    hunt_crossley_normal_force,
)
from rocket_catch.dynamics.fsm import compute_trapezoidal_fsm_params
from rocket_catch.dynamics.params import TrussCatch3DParams
from rocket_catch.runner.mujoco_sim import get_arm_bending_moments, get_arm_centerline

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_analytical_hc_impact(
    params: TrussCatch3DParams, v_impact: float, duration_s: float = 0.80, dt: float = 0.0005
) -> dict[str, np.ndarray]:
    """Single-arm impact driven purely by independent analytical circle-polyline Hunt-Crossley."""
    k_hertz = default_hertz_stiffness(params.contact)
    model = mujoco.MjModel.from_xml_string(build_single_arm_impact_mjcf(params, sim_dt=dt))
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    data = mujoco.MjData(model)

    k_list, b_list = compute_trapezoidal_fsm_params(
        params.arm, "horiz", params.fsm_stiffness_scale, params.fsm_damping_beta_horiz
    )
    s_c = params.arm.nominal_contact_arc_length_for(params.rocket)
    r_eff = params.rocket.radius + params.arm.half_width

    rx_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rocket_x")
    ry_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rocket_y")
    rocket_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rocket")
    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "arm_tip_site")
    seg_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"arm_seg_{j}") for j in range(params.arm.n_segments)]

    data.qpos[model.jnt_qposadr[rx_jid]] = s_c
    data.qpos[model.jnt_qposadr[ry_jid]] = r_eff + 0.04
    data.qvel[model.jnt_dofadr[ry_jid]] = -abs(v_impact)
    mujoco.mj_forward(model, data)

    stride = max(1, int(round(params.contact.sim_dt / dt)))
    n_steps = int(round(duration_s / dt))
    n_out = n_steps // stride + 1

    t_arr, fn_arr, pen_arr, vy_arr, tip_arr, m0_arr = (np.zeros(n_out) for _ in range(6))
    in_contact = False
    v_entry = abs(v_impact)
    zero_trq = np.zeros(3)
    qfrc_buf = np.zeros(model.nv)
    seg_vel6 = np.zeros(6)
    out_idx = 0

    for step in range(n_steps + 1):
        mujoco.mj_forward(model, data)
        c_xy = np.array([data.qpos[model.jnt_qposadr[rx_jid]], data.qpos[model.jnt_qposadr[ry_jid]]])
        v_r = np.array([data.qvel[model.jnt_dofadr[rx_jid]], data.qvel[model.jnt_dofadr[ry_jid]]])
        poly = get_arm_centerline(model, data, "arm", params.arm.n_segments)
        geo = circle_polyline_closest_contact(c_xy, poly, params.rocket.radius, params.arm.half_width)
        pen = float(geo["penetration"])
        fn = 0.0
        qfrc_buf[:] = 0.0

        if pen > 0.0:
            seg_bid = seg_bids[int(geo["seg_idx"])]
            q_pt, normal = geo["closest_pt"], geo["normal"]
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, seg_bid, seg_vel6, 0)
            r_arm = q_pt - data.xipos[seg_bid, :2]
            v_arm_q = seg_vel6[3:5] + np.array([-seg_vel6[2] * r_arm[1], seg_vel6[2] * r_arm[0]])
            pen_rate = float(np.dot(v_arm_q - v_r, normal))
            if not in_contact:
                in_contact = True
                v_entry = max(pen_rate, 0.10)
            fn = hunt_crossley_normal_force(pen, pen_rate, v_entry, k_hertz, params.contact.restitution, params.contact.hertz_exponent)
            f_vec = np.array([fn * normal[0], fn * normal[1], 0.0])
            pt_w = np.array([q_pt[0], q_pt[1], 0.0])
            mujoco.mj_applyFT(model, data, f_vec, zero_trq, pt_w, rocket_bid, qfrc_buf)
            mujoco.mj_applyFT(model, data, -f_vec, zero_trq, pt_w, seg_bid, qfrc_buf)
        else:
            in_contact = False

        if step % stride == 0 and out_idx < n_out:
            t_arr[out_idx] = step * dt
            fn_arr[out_idx] = fn
            pen_arr[out_idx] = pen
            vy_arr[out_idx] = v_r[1]
            tip_arr[out_idx] = float(data.site_xpos[tip_sid, 1])
            m0_arr[out_idx] = float(get_arm_bending_moments(model, data, "arm", k_list, b_list)[0])
            out_idx += 1

        if step < n_steps:
            data.qfrc_applied[:] = qfrc_buf
            mujoco.mj_step(model, data)

    return {"t": t_arr[:out_idx], "fn": fn_arr[:out_idx], "pen": pen_arr[:out_idx], "vy": vy_arr[:out_idx], "tip": tip_arr[:out_idx], "m0": m0_arr[:out_idx]}


def run_mujoco_native_impact(params: TrussCatch3DParams, v_impact: float, duration_s: float = 0.80) -> dict[str, np.ndarray]:
    """Single-arm impact using MuJoCo's calibrated native contact solver."""
    model = mujoco.MjModel.from_xml_string(build_single_arm_impact_mjcf(params))
    data = mujoco.MjData(model)
    k_list, b_list = compute_trapezoidal_fsm_params(
        params.arm, "horiz", params.fsm_stiffness_scale, params.fsm_damping_beta_horiz
    )
    s_c = params.arm.nominal_contact_arc_length_for(params.rocket)
    r_eff = params.rocket.radius + params.arm.half_width

    rx_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rocket_x")
    ry_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rocket_y")
    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "arm_tip_site")
    data.qpos[model.jnt_qposadr[rx_jid]] = s_c
    data.qpos[model.jnt_qposadr[ry_jid]] = r_eff + 0.04
    data.qvel[model.jnt_dofadr[ry_jid]] = -abs(v_impact)
    mujoco.mj_forward(model, data)

    dt = params.contact.sim_dt
    n_steps = int(round(duration_s / dt))
    t_arr, fn_arr, pen_arr, vy_arr, tip_arr, m0_arr = (np.zeros(n_steps + 1) for _ in range(6))

    for i in range(n_steps + 1):
        cw = extract_contact_wrenches(model, data, params.arm)
        t_arr[i] = i * dt
        fn_arr[i] = float(cw["arm_fn"])
        pen_arr[i] = float(cw["arm_pen"])
        vy_arr[i] = float(data.qvel[model.jnt_dofadr[ry_jid]])
        tip_arr[i] = float(data.site_xpos[tip_sid, 1])
        m0_arr[i] = float(get_arm_bending_moments(model, data, "arm", k_list, b_list)[0])
        if i < n_steps:
            mujoco.mj_step(model, data)

    return {"t": t_arr, "fn": fn_arr, "pen": pen_arr, "vy": vy_arr, "tip": tip_arr, "m0": m0_arr}


def main() -> None:
    params = TrussCatch3DParams()
    out_dir = PROJECT_ROOT / "results" / "week2_mujoco"
    out_dir.mkdir(parents=True, exist_ok=True)

    velocities = [0.8, 1.5, 2.2]
    hc_runs, mj_runs, summary = {}, {}, []
    print("=== Contact Validation: Analytical Hunt-Crossley vs Calibrated MuJoCo ===")
    for v0 in velocities:
        hc = run_analytical_hc_impact(params, v0)
        mj = run_mujoco_native_impact(params, v0)
        hc_runs[v0], mj_runs[v0] = hc, mj
        pk_hc, pk_mj = float(np.max(hc["fn"])), float(np.max(mj["fn"]))
        err = (pk_mj - pk_hc) / pk_hc * 100.0
        print(f"  v0={v0:.1f} m/s | HC peak={pk_hc:6.2f} kN | MJ peak={pk_mj:6.2f} kN | err={err:+.2f}% | vy_r=({hc['vy'][-1]:.3f}/{mj['vy'][-1]:.3f})")
        summary.append({"v0_mps": v0, "hc_peak_kN": pk_hc, "mj_peak_kN": pk_mj, "peak_error_pct": err})

    with open(out_dir / "contact_calibration.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "mujoco_solref": list(params.contact.mujoco_solref),
                "mujoco_solimp": list(params.contact.mujoco_solimp),
                "single_arm_validation": summary,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), dpi=180)
    ax1, ax2, ax3, ax4 = axes.flat
    colors = {0.8: "#2ca02c", 1.5: "#1f77b4", 2.2: "#d62728"}
    for v0 in velocities:
        c = colors[v0]
        ax1.plot(hc_runs[v0]["t"], hc_runs[v0]["fn"], "-", lw=2.2, color=c, label=f"解析 Hunt-Crossley ($v_0={v0}$ m/s)")
        ax1.plot(mj_runs[v0]["t"], mj_runs[v0]["fn"], "--", lw=1.9, color=c, alpha=0.85, label=f"MuJoCo 接触求解 ($v_0={v0}$ m/s)")
    ax1.axhline(params.contact.allowable_contact_force, color="k", ls=":", lw=1.2, alpha=0.7, label="许用接触力 600 kN")
    ax1.set_xlim(0.0, 0.50)
    ax1.set_ylim(0.0, 740.0)
    ax1.set_xlabel("时间 t (s)")
    ax1.set_ylabel("法向接触力 $F_n$ (kN)")
    ax1.set_title("(a) 不同撞击速度下法向接触力时程对标")
    ax1.grid(True, ls="--", alpha=0.45)
    ax1.legend(fontsize=7.8, ncol=2, loc="upper right")

    ax2.plot(hc_runs[1.5]["pen"] * 1000.0, hc_runs[1.5]["fn"], "-", lw=2.3, color="#1f77b4", label="解析 Hunt-Crossley 滞回环")
    ax2.plot(mj_runs[1.5]["pen"] * 1000.0, mj_runs[1.5]["fn"], "--", lw=2.0, color="#d62728", label="MuJoCo 标定接触滞回环")
    ax2.set_xlabel("法向嵌入深度 $\\delta$ (mm)")
    ax2.set_ylabel("法向接触力 $F_n$ (kN)")
    ax2.set_title("(b) 接触力-嵌入深度滞回曲线 ($v_0 = 1.5$ m/s)")
    ax2.grid(True, ls="--", alpha=0.45)
    ax2.legend(fontsize=8.8)

    for v0 in velocities:
        c = colors[v0]
        ax3.plot(hc_runs[v0]["t"], hc_runs[v0]["vy"], "-", lw=2.1, color=c, label=f"Hunt-Crossley ($v_0={v0}$ m/s)")
        ax3.plot(mj_runs[v0]["t"], mj_runs[v0]["vy"], "--", lw=1.8, color=c, alpha=0.85, label=f"MuJoCo ($v_0={v0}$ m/s)")
    ax3.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax3.set_xlim(0.0, 0.55)
    ax3.set_xlabel("时间 t (s)")
    ax3.set_ylabel("箭体法向速度 $v_y$ (m/s)")
    ax3.set_title("(c) 碰撞过程中箭体速度变化与反弹对比")
    ax3.grid(True, ls="--", alpha=0.45)
    ax3.legend(fontsize=7.8, ncol=2, loc="lower right")

    ax4_r = ax4.twinx()
    l1 = ax4.plot(hc_runs[1.5]["t"], hc_runs[1.5]["tip"], "-", lw=2.2, color="#1f77b4", label="臂端挠度 (Hunt-Crossley)")
    l2 = ax4.plot(mj_runs[1.5]["t"], mj_runs[1.5]["tip"], "--", lw=1.9, color="#1f77b4", alpha=0.75, label="臂端挠度 (MuJoCo)")
    l3 = ax4_r.plot(hc_runs[1.5]["t"], hc_runs[1.5]["m0"], "-", lw=2.0, color="#d62728", label="根部弯矩 (Hunt-Crossley)")
    l4 = ax4_r.plot(mj_runs[1.5]["t"], mj_runs[1.5]["m0"], "--", lw=1.8, color="#d62728", alpha=0.75, label="根部弯矩 (MuJoCo)")
    ax4.set_xlim(0.0, 0.80)
    ax4.set_xlabel("时间 t (s)")
    ax4.set_ylabel("臂端弹性挠度 $v_{\\mathrm{tip}}$ (m)", color="#1f77b4")
    ax4_r.set_ylabel("抱臂根部弯矩 $M_0$ (kN·m)", color="#d62728")
    ax4.set_title("(d) 单臂受撞弹性挠度与根部弯矩响应 ($v_0 = 1.5$ m/s)")
    ax4.grid(True, ls="--", alpha=0.45)
    lines = l1 + l2 + l3 + l4
    ax4.legend(lines, [l.get_label() for l in lines], fontsize=8.0, loc="lower right")

    fig.suptitle("单臂-箭体法向撞击验证：解析几何 + Hunt-Crossley 模型 vs MuJoCo 接触求解器", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig2_contact_mujoco_vs_hunt_crossley.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
