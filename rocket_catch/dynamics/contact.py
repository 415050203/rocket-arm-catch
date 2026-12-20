"""Analytical circle-to-polyline contact geometry, Hunt-Crossley law, and MuJoCo extraction."""

from __future__ import annotations

import mujoco
import numpy as np

from rocket_catch.dynamics.params import CatchArmParams, ContactSafetyParams, RocketParams


def circle_polyline_closest_contact(
    circle_center: np.ndarray,
    polyline_pts: np.ndarray,
    rocket_radius: float = 2.0,
    arm_half_width: float = 0.30,
) -> dict[str, object]:
    """Compute exact shortest distance between a planar circle and an N-segment polyline."""
    best_dist = float("inf")
    best_seg = 0
    best_t = 0.0
    best_q = polyline_pts[0].copy()

    for j in range(len(polyline_pts) - 1):
        a = polyline_pts[j]
        b = polyline_pts[j + 1]
        ab = b - a
        ab_sq = float(np.dot(ab, ab))
        t = 0.0 if ab_sq < 1e-12 else float(np.clip(np.dot(circle_center - a, ab) / ab_sq, 0.0, 1.0))
        q = a + t * ab
        d = float(np.linalg.norm(circle_center - q))
        if d < best_dist:
            best_dist = d
            best_seg = j
            best_t = t
            best_q = q

    r_eff = rocket_radius + arm_half_width
    pen = max(0.0, r_eff - best_dist)
    normal = (circle_center - best_q) / best_dist if best_dist > 1e-12 else np.array([0.0, 1.0])

    return {
        "seg_idx": best_seg,
        "s_frac": best_t,
        "closest_pt": best_q,
        "normal": normal,
        "dist_centerline": best_dist,
        "penetration": pen,
    }


def default_hertz_stiffness(contact: ContactSafetyParams | None = None) -> float:
    """Match Hertz secant stiffness at ``delta_ref = 0.10 m`` to ``contact.stiffness_kN_per_m``."""
    c = contact or ContactSafetyParams()
    delta_ref = 0.10
    return float(c.stiffness_kN_per_m / (delta_ref ** (c.hertz_exponent - 1.0)))


def hunt_crossley_normal_force(
    penetration: float,
    pen_rate: float,
    v_impact_entry: float,
    k_hertz: float,
    restitution: float = 0.35,
    exponent: float = 1.5,
) -> float:
    """Evaluate unilateral Hunt-Crossley nonlinear normal contact force (kN)."""
    if penetration <= 0.0:
        return 0.0
    v_ref = max(abs(v_impact_entry), 0.10)
    damp_factor = 1.0 + (1.5 * (1.0 - restitution) / v_ref) * pen_rate
    return float(max(0.0, k_hertz * (penetration ** exponent) * damp_factor))


def extract_contact_wrenches(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm: CatchArmParams | None = None,
) -> dict[str, object]:
    """Extract 3D/2D contact forces separated by arm side and hull-vs-pin contact type."""
    arm_p = arm or CatchArmParams()
    y_root = arm_p.root_half_spacing

    res: dict[str, object] = {
        "n_contacts": int(data.ncon),
        "top_fn": 0.0,
        "bot_fn": 0.0,
        "arm_fn": 0.0,
        "top_fn_hull": 0.0,
        "bot_fn_hull": 0.0,
        "top_fn_pin": 0.0,
        "bot_fn_pin": 0.0,
        "top_fz": 0.0,
        "bot_fz": 0.0,
        "top_force_xyz": np.zeros(3, dtype=float),
        "bot_force_xyz": np.zeros(3, dtype=float),
        "arm_force_xy": np.zeros(2, dtype=float),
        "top_force_xy": np.zeros(2, dtype=float),
        "bot_force_xy": np.zeros(2, dtype=float),
        "top_pen": 0.0,
        "bot_pen": 0.0,
        "arm_pen": 0.0,
        "top_torque_root_z": 0.0,
        "bot_torque_root_z": 0.0,
        "top_torque_root_y": 0.0,
        "bot_torque_root_y": 0.0,
        "contacts": [],
    }

    cforce = np.zeros(6, dtype=float)
    for i in range(data.ncon):
        con = data.contact[i]
        g1, g2 = int(con.geom1), int(con.geom2)
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1) or ""
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2) or ""

        is_r1 = n1.startswith("rocket_")
        is_r2 = n2.startswith("rocket_")
        if not (is_r1 ^ is_r2):
            continue

        rocket_name = n1 if is_r1 else n2
        arm_name = n2 if is_r1 else n1

        mujoco.mj_contactForce(model, data, i, cforce)
        frame = con.frame.reshape(3, 3)
        f_world_on_g2 = frame.T @ cforce[:3]
        f_on_rocket = f_world_on_g2 if is_r2 else -f_world_on_g2
        fn = float(max(cforce[0], 0.0))
        pen = float(max(-con.dist, 0.0))
        pos = con.pos.copy()
        is_pin = "pin" in rocket_name

        res["contacts"].append(
            {
                "rocket_geom": rocket_name,
                "arm_geom": arm_name,
                "is_pin": is_pin,
                "fn": fn,
                "pen": pen,
                "pos": pos,
                "f_on_rocket": f_on_rocket.copy(),
            }
        )

        if arm_name.startswith("top_"):
            res["top_fn"] += fn
            if is_pin:
                res["top_fn_pin"] += fn
            else:
                res["top_fn_hull"] += fn
            res["top_force_xyz"] += f_on_rocket
            res["top_force_xy"] += f_on_rocket[:2]
            res["top_fz"] += float(f_on_rocket[2])
            res["top_pen"] = max(res["top_pen"], pen)
            r_vec = pos - np.array([0.0, y_root, 0.0])
            trq = np.cross(r_vec, -f_on_rocket)
            res["top_torque_root_y"] += float(trq[1])
            res["top_torque_root_z"] += float(trq[2])
        elif arm_name.startswith("bot_"):
            res["bot_fn"] += fn
            if is_pin:
                res["bot_fn_pin"] += fn
            else:
                res["bot_fn_hull"] += fn
            res["bot_force_xyz"] += f_on_rocket
            res["bot_force_xy"] += f_on_rocket[:2]
            res["bot_fz"] += float(f_on_rocket[2])
            res["bot_pen"] = max(res["bot_pen"], pen)
            r_vec = pos - np.array([0.0, -y_root, 0.0])
            trq = np.cross(r_vec, -f_on_rocket)
            res["bot_torque_root_y"] += float(trq[1])
            res["bot_torque_root_z"] += float(trq[2])
        elif arm_name.startswith("arm_"):
            res["arm_fn"] += fn
            res["arm_force_xy"] += f_on_rocket[:2]
            res["arm_pen"] = max(res["arm_pen"], pen)

    return res


def nominal_pin_touchdown_com_z(
    rocket: RocketParams | None = None,
    arm: CatchArmParams | None = None,
) -> float:
    """World Z coordinate of booster CoM when catch pins kiss the arm top rail."""
    r = rocket or RocketParams()
    a = arm or CatchArmParams()
    return a.half_height + r.pin_radius - r.com_below_pin
