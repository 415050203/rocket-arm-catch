"""Parametric MJCF generators for 3D 6-DOF capture, single-arm calibration, and eFSM alignment.

Unifies:
  * ``build_capture_3d_mjcf``: Full 3D 6-DOF booster (top catch pins, grid fins,
    dynamic exhaust plume) + dual tapered space-truss 6-segment flexible catch arms.
  * ``build_single_arm_mjcf``: Clamped single-arm trapezoidal FSM cantilever (H/V).
  * ``build_efsm_beam_mjcf``: Teammate-aligned Extended FSM (``Rocket-Capture-Dynamics``
    V2–V4: N midpoint compliant joints with bending + axial + shear springs and
    half-length end pieces).
  * ``build_single_arm_impact_mjcf``: Single clamped arm + planar rocket for
    analytical Hunt-Crossley contact verification.
"""

from __future__ import annotations

import math
from typing import Literal

from rocket_catch.dynamics.fsm import (
    compute_efsm_joint_stiffnesses,
    compute_trapezoidal_fsm_params,
)
from rocket_catch.dynamics.params import RocketParams, SystemParams, TrussCatch3DParams


def _fmt(vals: tuple[float, ...]) -> str:
    return " ".join(f"{v:.6g}" for v in vals)


def _build_arm_segments_xml(
    prefix: str,
    params: SystemParams,
    flexible: bool = True,
    is_3d: bool = True,
    enable_horiz_flex: bool = True,
    enable_vert_flex: bool = False,
    indent: str = "      ",
    rgba: str = "0.20 0.45 0.72 1",
    condim: int | None = None,
    friction: tuple[float, float, float] | None = None,
    solref: tuple[float, float] | None = None,
    solimp: tuple[float, float, float, float, float] | None = None,
    damping_beta_override: float | None = None,
) -> str:
    """Recursively build nested XML body chain for one trapezoidal-FSM catch arm."""
    arm = params.arm
    contact = params.contact
    n = arm.n_segments
    ell = arm.length / n
    seg_mass = arm.mass / n
    hw = arm.half_width
    hz = arm.half_height

    kz_list, bz_list = compute_trapezoidal_fsm_params(
        arm,
        axis="horiz",
        stiffness_scale=params.fsm_stiffness_scale,
        damping_beta=damping_beta_override if damping_beta_override is not None else params.fsm_damping_beta_horiz,
    )
    ky_list, by_list = compute_trapezoidal_fsm_params(
        arm,
        axis="vert",
        stiffness_scale=params.fsm_stiffness_scale,
        damping_beta=damping_beta_override if damping_beta_override is not None else params.fsm_damping_beta_vert,
    )

    ixx = seg_mass * ((2.0 * hw) ** 2 + (2.0 * hz) ** 2) / 12.0
    iyy = seg_mass * (ell ** 2 + (2.0 * hz) ** 2) / 12.0
    izz = seg_mass * (ell ** 2 + (2.0 * hw) ** 2) / 12.0

    s_contact = arm.nominal_contact_arc_length_for(params.rocket)
    contact_seg_idx = min(int(s_contact // ell), n - 1)
    contact_local_x = s_contact - contact_seg_idx * ell

    c_dim = (3 if is_3d else 1) if condim is None else condim
    fric_str = _fmt(friction if friction is not None else (contact.friction_mu if is_3d else 0.0, 0.005, 0.0001))
    solref_str = _fmt(solref if solref is not None else contact.mujoco_solref)
    solimp_str = _fmt(solimp if solimp is not None else contact.mujoco_solimp)

    lines: list[str] = []
    for j in range(n):
        pad = indent + "  " * j
        pos_str = "0 0 0" if j == 0 else f"{ell:.6f} 0 0"
        lines.append(f'{pad}<body name="{prefix}_seg_{j}" pos="{pos_str}">')
        lines.append(
            f'{pad}  <inertial pos="{0.5 * ell:.6f} 0 0" mass="{seg_mass:.6f}" '
            f'diaginertia="{ixx:.6f} {iyy:.6f} {izz:.6f}"/>'
        )
        if flexible and enable_horiz_flex:
            jname_z = f"{prefix}_flex_z_{j}" if enable_vert_flex else f"{prefix}_flex_{j}"
            lines.append(
                f'{pad}  <joint name="{jname_z}" type="hinge" axis="0 0 1" '
                f'pos="0 0 0" stiffness="{kz_list[j]:.6f}" damping="{bz_list[j]:.6f}" '
                f'limited="true" range="-0.6 0.6"/>'
            )
        if flexible and enable_vert_flex:
            jname_y = f"{prefix}_flex_y_{j}" if enable_horiz_flex else f"{prefix}_flex_{j}"
            lines.append(
                f'{pad}  <joint name="{jname_y}" type="hinge" axis="0 1 0" '
                f'pos="0 0 0" stiffness="{ky_list[j]:.6f}" damping="{by_list[j]:.6f}" '
                f'limited="true" range="-0.6 0.6"/>'
            )

        col_rgba = "0 0 0 0" if is_3d else rgba
        lines.append(
            f'{pad}  <geom name="{prefix}_geom_{j}" type="box" '
            f'pos="{0.5 * ell:.6f} 0 0" size="{0.5 * ell:.6f} {hw:.6f} {hz:.6f}" '
            f'contype="2" conaffinity="1" condim="{c_dim}" '
            f'friction="{fric_str}" solref="{solref_str}" solimp="{solimp_str}" '
            f'rgba="{col_rgba}"/>'
        )

        if is_3d:
            # Mechazilla-style tapered 3D Warren space-truss visual + amber cushioned top rail
            z_top = hz - 0.08
            z_bot_root, z_bot_tip = -1.65, -0.35
            zb0 = z_bot_root + (z_bot_tip - z_bot_root) * (j / n)
            zb1 = z_bot_root + (z_bot_tip - z_bot_root) * ((j + 1) / n)
            y_ch = hw - 0.055
            r_ch, r_br = 0.065, 0.042
            steel_col = "0.24 0.30 0.38 1" if prefix == "top" else "0.22 0.32 0.38 1"
            brace_col = "0.34 0.40 0.48 1"

            lines.append(
                f'{pad}  <geom name="{prefix}_rail_pad_{j}" type="box" '
                f'pos="{0.5 * ell:.5f} 0 {hz - 0.045:.5f}" size="{0.495 * ell:.5f} {0.92 * hw:.5f} 0.048" '
                f'contype="0" conaffinity="0" rgba="0.93 0.62 0.12 1"/>'
            )
            y_inner = -hw + 0.03 if prefix == "top" else hw - 0.03
            lines.append(
                f'{pad}  <geom name="{prefix}_bumper_{j}" type="box" '
                f'pos="{0.5 * ell:.5f} {y_inner:.5f} {0.25 * hz:.5f}" size="{0.49 * ell:.5f} 0.035 {0.42 * hz:.5f}" '
                f'contype="0" conaffinity="0" rgba="0.14 0.16 0.19 1"/>'
            )
            for ys_idx, yc in enumerate((-y_ch, y_ch)):
                lines.append(
                    f'{pad}  <geom name="{prefix}_tch_{j}_{ys_idx}" type="capsule" '
                    f'fromto="0 {yc:.4f} {z_top:.4f} {ell:.4f} {yc:.4f} {z_top:.4f}" size="{r_ch}" '
                    f'contype="0" conaffinity="0" rgba="{steel_col}"/>'
                )
                lines.append(
                    f'{pad}  <geom name="{prefix}_bch_{j}_{ys_idx}" type="capsule" '
                    f'fromto="0 {yc:.4f} {zb0:.4f} {ell:.4f} {yc:.4f} {zb1:.4f}" size="{r_ch}" '
                    f'contype="0" conaffinity="0" rgba="{steel_col}"/>'
                )
                lines.append(
                    f'{pad}  <geom name="{prefix}_vpost_{j}_{ys_idx}" type="capsule" '
                    f'fromto="0 {yc:.4f} {zb0:.4f} 0 {yc:.4f} {z_top:.4f}" size="{r_br}" '
                    f'contype="0" conaffinity="0" rgba="{brace_col}"/>'
                )
                d_from = f"0 {yc:.4f} {zb0:.4f}" if j % 2 == 0 else f"0 {yc:.4f} {z_top:.4f}"
                d_to = f"{ell:.4f} {yc:.4f} {z_top:.4f}" if j % 2 == 0 else f"{ell:.4f} {yc:.4f} {zb1:.4f}"
                lines.append(
                    f'{pad}  <geom name="{prefix}_diag_{j}_{ys_idx}" type="capsule" '
                    f'fromto="{d_from} {d_to}" size="{r_br}" '
                    f'contype="0" conaffinity="0" rgba="{brace_col}"/>'
                )
                if j == n - 1:
                    lines.append(
                        f'{pad}  <geom name="{prefix}_tippost_{ys_idx}" type="capsule" '
                        f'fromto="{ell:.4f} {yc:.4f} {zb1:.4f} {ell:.4f} {yc:.4f} {z_top:.4f}" size="{r_br}" '
                        f'contype="0" conaffinity="0" rgba="{brace_col}"/>'
                    )
            lines.append(
                f'{pad}  <geom name="{prefix}_xbot_{j}" type="capsule" '
                f'fromto="0 {-y_ch:.4f} {zb0:.4f} 0 {y_ch:.4f} {zb0:.4f}" size="{r_br}" '
                f'contype="0" conaffinity="0" rgba="{brace_col}"/>'
            )
            lines.append(
                f'{pad}  <geom name="{prefix}_xtop_{j}" type="capsule" '
                f'fromto="{0.5 * ell:.4f} {-y_ch:.4f} {z_top:.4f} {0.5 * ell:.4f} {y_ch:.4f} {z_top:.4f}" size="{r_br}" '
                f'contype="0" conaffinity="0" rgba="{brace_col}"/>'
            )
            if j == 0:
                y_ram = hw + 0.15 if prefix == "top" else -(hw + 0.15)
                lines.append(
                    f'{pad}  <geom name="{prefix}_hyd_ram_vis" type="capsule" '
                    f'fromto="-0.85 {y_ram * 1.6:.4f} -0.20 1.65 {y_ram * 0.9:.4f} -0.20" size="0.13" '
                    f'contype="0" conaffinity="0" rgba="0.78 0.80 0.83 1"/>'
                )

        lines.append(f'{pad}  <site name="{prefix}_node_{j}" pos="0 0 0" size="0.06" rgba="0.9 0.8 0.1 0"/>')
        if j == contact_seg_idx:
            lines.append(
                f'{pad}  <site name="{prefix}_contact_site" pos="{contact_local_x:.6f} 0 0" '
                f'size="0.10" rgba="0.95 0.25 0.15 0"/>'
            )
        if j == n - 1:
            lines.append(
                f'{pad}  <site name="{prefix}_tip_site" pos="{ell:.6f} 0 0" '
                f'size="0.10" rgba="0.15 0.85 0.35 0"/>'
            )

    for j in reversed(range(n)):
        pad = indent + "  " * j
        lines.append(f"{pad}</body>")

    return "\n".join(lines)


def _build_gridfin_waffle_xml(idx: int, angle_rad: float, radius: float, z_fin: float) -> str:
    """Build an open-lattice titanium/steel waffle grid fin + hull actuator housing."""
    ca = math.cos(angle_rad)
    sa = math.sin(angle_rad)
    fin_len = 1.18
    fin_w = 0.92
    bar_t = 0.042
    fin_h = 0.13
    col_fin = "0.26 0.29 0.34 1"
    col_hub = "0.18 0.20 0.24 1"

    def _pt(r_local: float, t_local: float, dz: float = 0.0) -> str:
        x = r_local * ca - t_local * sa
        y = r_local * sa + t_local * ca
        return f"{x:.4f} {y:.4f} {z_fin + dz:.4f}"

    r0 = radius + 0.16
    r1 = r0 + fin_len
    hw = 0.5 * fin_w
    lines: list[str] = []
    # Cylindrical actuator pivot housing embedded on the booster wall
    lines.append(
        f'      <geom name="gridfin_{idx}_hub" type="cylinder" '
        f'fromto="{_pt(radius - 0.12, 0.0)} {_pt(r0 + 0.04, 0.0)}" size="0.22" '
        f'contype="0" conaffinity="0" rgba="{col_hub}"/>'
    )
    # Outer perimeter frame (root, tip, +side, -side)
    lines.append(
        f'      <geom name="gridfin_{idx}_root" type="box" pos="{_pt(r0, 0.0)}" '
        f'euler="0 0 {angle_rad:.4f}" size="{bar_t:.4f} {hw:.4f} {fin_h:.4f}" '
        f'contype="0" conaffinity="0" rgba="{col_fin}"/>'
    )
    lines.append(
        f'      <geom name="gridfin_{idx}_tip" type="box" pos="{_pt(r1, 0.0)}" '
        f'euler="0 0 {angle_rad:.4f}" size="{bar_t:.4f} {hw:.4f} {fin_h:.4f}" '
        f'contype="0" conaffinity="0" rgba="{col_fin}"/>'
    )
    for sgn, tag in ((1.0, "p"), (-1.0, "n")):
        lines.append(
            f'      <geom name="gridfin_{idx}_side_{tag}" type="box" pos="{_pt(0.5*(r0+r1), sgn*hw)}" '
            f'euler="0 0 {angle_rad:.4f}" size="{0.5*fin_len:.4f} {bar_t:.4f} {fin_h:.4f}" '
            f'contype="0" conaffinity="0" rgba="{col_fin}"/>'
        )
    # Internal waffle ribs (2 radial + 2 transverse)
    for k, frac in enumerate((-0.34, 0.34)):
        lines.append(
            f'      <geom name="gridfin_{idx}_rad_{k}" type="box" pos="{_pt(0.5*(r0+r1), frac*hw)}" '
            f'euler="0 0 {angle_rad:.4f}" size="{0.5*fin_len:.4f} {0.024:.4f} {fin_h*0.88:.4f}" '
            f'contype="0" conaffinity="0" rgba="{col_fin}"/>'
        )
    for k, frac in enumerate((0.33, 0.67)):
        lines.append(
            f'      <geom name="gridfin_{idx}_tr_{k}" type="box" pos="{_pt(r0 + frac*fin_len, 0.0)}" '
            f'euler="0 0 {angle_rad:.4f}" size="{0.024:.4f} {hw:.4f} {fin_h*0.88:.4f}" '
            f'contype="0" conaffinity="0" rgba="{col_fin}"/>'
        )
    return "\n".join(lines)


def _build_b12_pin_assembly_xml(side_tag: str, sign_y: float, r: RocketParams, z_pin: float, z_fin: float) -> str:
    """Build detailed SpaceX Super Heavy B12 forged-steel catch pin + tapered chine fairing visuals."""
    R = r.radius
    y_tip = R + r.pin_overhang  # exact outer extent (2.60 m, cleanly inside 2.705 m rail outer edge)
    y_shank_end = y_tip - 0.12  # 2.48 m
    y_collar = y_tip - 0.10     # 2.50 m
    y_ball = y_tip - 0.11       # 2.49 m (sphere r=0.11 -> reaches 2.60 m exactly)

    col_chine = "0.20 0.22 0.26 1"
    col_steel_dark = "0.34 0.38 0.44 1"
    col_steel_bright = "0.76 0.80 0.85 1"
    col_bronze = "0.70 0.52 0.24 1"

    s = sign_y
    lines = [
        # 1. Tall vertical tapered aerodynamic chine fairing (outer face 2.08 m < 2.105 m rail inner edge -> zero clipping)
        f'      <geom name="pin_chine_main_{side_tag}" type="box" '
        f'pos="0 {s*(R - 0.01):.4f} {z_pin - 0.50:.4f}" size="0.30 0.09 1.45" '
        f'contype="0" conaffinity="0" rgba="{col_chine}"/>',
        f'      <geom name="pin_chine_upper_{side_tag}" type="box" '
        f'pos="0 {s*(R - 0.03):.4f} {z_fin - 0.05:.4f}" euler="{s*0.18:.4f} 0 0" size="0.26 0.08 0.52" '
        f'contype="0" conaffinity="0" rgba="{col_chine}"/>',
        f'      <geom name="pin_chine_lower_{side_tag}" type="box" '
        f'pos="0 {s*(R - 0.05):.4f} {z_pin - 2.30:.4f}" euler="{-s*0.20:.4f} 0 0" size="0.24 0.08 0.55" '
        f'contype="0" conaffinity="0" rgba="{col_chine}"/>',
        # 2. Reinforced bolted circular root boss & upper structural gusset
        f'      <geom name="pin_boss_{side_tag}" type="cylinder" '
        f'fromto="0 {s*(R - 0.06):.4f} {z_pin:.4f}  0 {s*(R + 0.13):.4f} {z_pin:.4f}" size="0.21" '
        f'contype="0" conaffinity="0" rgba="{col_steel_dark}"/>',
        f'      <geom name="pin_gusset_top_{side_tag}" type="box" '
        f'pos="0 {s*(R + 0.17):.4f} {z_pin + 0.22:.4f}" euler="{s*0.62:.4f} 0 0" size="0.15 0.06 0.24" '
        f'contype="0" conaffinity="0" rgba="{col_steel_dark}"/>',
        # 3. Heavy forged-steel cylindrical catch trunnion shank
        f'      <geom name="pin_shank_{side_tag}" type="cylinder" '
        f'fromto="0 {s*(R + 0.08):.4f} {z_pin:.4f}  0 {s*y_shank_end:.4f} {z_pin:.4f}" size="0.148" '
        f'contype="0" conaffinity="0" rgba="{col_steel_dark}"/>',
        # 4. Machined bright-steel outer retaining collar / anti-slip shoulder lip (flush with pin_radius=0.19)
        f'      <geom name="pin_retainer_lip_{side_tag}" type="cylinder" '
        f'fromto="0 {s*(y_collar - 0.045):.4f} {z_pin:.4f}  0 {s*(y_collar + 0.035):.4f} {z_pin:.4f}" size="0.190" '
        f'contype="0" conaffinity="0" rgba="{col_steel_bright}"/>',
        # 5. Rounded dark-titanium ball-joint swivel end cap
        f'      <geom name="pin_ball_head_{side_tag}" type="sphere" '
        f'pos="0 {s*y_ball:.4f} {z_pin:.4f}" size="0.115" '
        f'contype="0" conaffinity="0" rgba="0.24 0.27 0.32 1"/>',
        # 6. Lower hardened bronze-steel flat bearing wear shoe (sits flush on catch arm rail at z_pin - pin_radius)
        f'      <geom name="pin_bearing_shoe_{side_tag}" type="box" '
        f'pos="0 {s*(R + 0.31):.4f} {z_pin - r.pin_radius + 0.032:.4f}" size="0.14 0.16 0.032" '
        f'contype="0" conaffinity="0" rgba="{col_bronze}"/>',
        # 7. Sloped upper aerodynamic thermal cap fairing shielding the catch pin top
        f'      <geom name="pin_top_hood_{side_tag}" type="box" '
        f'pos="0 {s*(R + 0.28):.4f} {z_pin + 0.165:.4f}" euler="{s*0.28:.4f} 0 0" size="0.16 0.18 0.045" '
        f'contype="0" conaffinity="0" rgba="{col_chine}"/>',
    ]
    return "\n".join(lines)


def _build_hotstage_ring_xml(r: RocketParams) -> str:
    """Build SpaceX Super Heavy vented hot-staging ring at the top of the booster."""
    z_top = r.hull_z_top
    R = r.radius
    lines = [
        f'      <geom name="hotstage_core" type="cylinder" pos="0 0 {z_top - 0.70:.4f}" size="{R - 0.12:.4f} 0.68" '
        f'contype="0" conaffinity="0" rgba="0.11 0.12 0.15 1"/>',
        f'      <geom name="hotstage_rim_top" type="cylinder" pos="0 0 {z_top - 0.08:.4f}" size="{R + 0.03:.4f} 0.10" '
        f'contype="0" conaffinity="0" rgba="0.34 0.37 0.42 1"/>',
        f'      <geom name="hotstage_rim_bot" type="cylinder" pos="0 0 {z_top - 1.32:.4f}" size="{R + 0.03:.4f} 0.12" '
        f'contype="0" conaffinity="0" rgba="0.30 0.33 0.38 1"/>',
    ]
    n_struts = 12
    for k in range(n_struts):
        ang = 2.0 * math.pi * k / n_struts
        x = (R - 0.01) * math.cos(ang)
        y = (R - 0.01) * math.sin(ang)
        lines.append(
            f'      <geom name="hotstage_strut_{k}" type="box" pos="{x:.4f} {y:.4f} {z_top - 0.70:.4f}" '
            f'euler="0 0 {ang:.4f}" size="0.06 0.07 0.56" '
            f'contype="0" conaffinity="0" rgba="0.38 0.41 0.46 1"/>'
        )
    return "\n".join(lines)


def _build_rocket_3d_xml(params: SystemParams) -> str:
    r = params.rocket
    c = params.contact
    solref_hull = _fmt((c.mujoco_solref[0] / c.hull_multipoint_scale, c.mujoco_solref[1] / c.hull_multipoint_scale))
    solref_pin = _fmt((c.mujoco_solref[0] / c.pin_multipoint_scale, c.mujoco_solref[1] / c.pin_multipoint_scale))
    solimp_str = _fmt(c.mujoco_solimp)
    fric_str = _fmt((c.friction_mu, 0.005, 0.0001))

    z_pin = r.com_below_pin
    # Exact capsule endpoints so outer tip = R + pin_overhang (accounting for capsule radius endcap)
    y_pin_in = r.radius - 0.04
    y_pin_out = max(r.radius + 0.10, r.radius + r.pin_overhang - r.pin_radius)
    z_mid = 0.5 * (r.hull_z_bottom + (r.hull_z_top - 1.35))
    half_h = 0.5 * ((r.hull_z_top - 1.35) - r.hull_z_bottom)
    z_fin = min(r.hull_z_top - 1.95, z_pin + 1.05)

    hotstage_xml = _build_hotstage_ring_xml(r)
    pin_pos_vis = _build_b12_pin_assembly_xml("pos", +1.0, r, z_pin, z_fin)
    pin_neg_vis = _build_b12_pin_assembly_xml("neg", -1.0, r, z_pin, z_fin)
    gridfins_xml = "\n".join(
        _build_gridfin_waffle_xml(i + 1, ang, r.radius, z_fin)
        for i, ang in enumerate((0.25 * math.pi, 0.75 * math.pi, -0.75 * math.pi, -0.25 * math.pi))
    )

    return f"""    <body name="rocket" pos="0 0 0">
      <freejoint name="rocket_free"/>
      <inertial pos="0 0 0" mass="{r.mass:.6f}"
                diaginertia="{r.inertia_xy:.6f} {r.inertia_xy:.6f} {r.inertia_z:.6f}"/>

      <!-- Cylindrical stainless-steel booster barrel (stops below vented hot-stage ring) -->
      <geom name="rocket_hull_col" type="cylinder" pos="0 0 {z_mid:.6f}" size="{r.radius:.6f} {half_h:.6f}"
            contype="1" conaffinity="2" condim="3" priority="1"
            friction="{fric_str}" solref="{solref_hull}" solimp="{solimp_str}"
            rgba="0.82 0.85 0.89 1"/>

      <!-- Smooth invisible collision proxies matching exact B12 catch-pin envelope (outer tip = R + pin_overhang) -->
      <geom name="rocket_pin_pos_y" type="capsule"
            fromto="0 {y_pin_in:.6f} {z_pin:.6f}  0 {y_pin_out:.6f} {z_pin:.6f}" size="{r.pin_radius:.6f}"
            contype="1" conaffinity="2" condim="3" priority="1"
            friction="{fric_str}" solref="{solref_pin}" solimp="{solimp_str}"
            rgba="0 0 0 0"/>
      <geom name="rocket_pin_neg_y" type="capsule"
            fromto="0 {-y_pin_in:.6f} {z_pin:.6f}  0 {-y_pin_out:.6f} {z_pin:.6f}" size="{r.pin_radius:.6f}"
            contype="1" conaffinity="2" condim="3" priority="1"
            friction="{fric_str}" solref="{solref_pin}" solimp="{solimp_str}"
            rgba="0 0 0 0"/>

      <!-- Structural upper load ring at catch-pin plane -->
      <geom name="catch_ring_frame" type="cylinder" pos="0 0 {z_pin:.4f}" size="{r.radius + 0.025:.4f} 0.30"
            contype="0" conaffinity="0" rgba="0.24 0.27 0.32 1"/>

      <!-- SpaceX Super Heavy B12 forged-steel catch pins, retaining collars, bearing shoes & vertical chine fairings -->
{pin_pos_vis}
{pin_neg_vis}

      <!-- Vented hot-staging ring -->
{hotstage_xml}

      <!-- High-visibility orientation stripe for 3D roll tracking -->
      <geom name="fuselage_stripe" type="cylinder" pos="0 0 {z_pin - 3.6:.4f}" size="{r.radius + 0.012:.4f} 0.36"
            contype="0" conaffinity="0" rgba="0.72 0.16 0.16 1"/>
      <geom name="orientation_bar" type="box" pos="{r.radius + 0.025:.4f} 0 {z_pin - 6.4:.4f}" size="0.035 0.18 2.0"
            contype="0" conaffinity="0" rgba="0.72 0.16 0.16 1"/>

      <!-- 4 open-lattice waffle steel grid fins immediately above catch-pin plane -->
{gridfins_xml}

      <geom name="engine_skirt" type="cylinder" pos="0 0 {r.hull_z_bottom - 0.55:.4f}" size="{r.radius * 0.94:.4f} 0.55"
            contype="0" conaffinity="0" rgba="0.18 0.20 0.24 1"/>
      <geom name="engine_nozzle" type="cylinder" pos="0 0 {r.hull_z_bottom - 1.55:.4f}" size="0.68 0.72"
            contype="0" conaffinity="0" rgba="0.12 0.13 0.15 1"/>
      <geom name="rocket_plume" type="capsule" fromto="0 0 {r.hull_z_bottom - 2.3:.4f} 0 0 {r.hull_z_bottom - 6.8:.4f}"
            size="0.62" contype="0" conaffinity="0" rgba="1.0 0.55 0.10 0.0"/>

      <site name="rocket_com" pos="0 0 0" size="0.15" rgba="1 1 0 0"/>
      <site name="rocket_pin_center" pos="0 0 {z_pin:.6f}" size="0.15" rgba="1 0.5 0 0"/>
      <site name="rocket_engine_site" pos="0 0 {r.hull_z_bottom:.6f}" size="0.15" rgba="1 0.2 0 0"/>
    </body>"""


def build_capture_3d_mjcf(
    params: SystemParams | None = None,
    flexible: bool = True,
    lock_root_angles: tuple[float, float] | None = None,
) -> str:
    """Build the full 3D 6-DOF reusable-rocket + dual tapered-truss catch-arm MJCF."""
    p = params or TrussCatch3DParams()
    y_root = p.arm.root_half_spacing
    tau_lim = p.arm.torque_limit

    top_arm_xml = _build_arm_segments_xml(
        "top", p, flexible=flexible, is_3d=True, enable_horiz_flex=True, enable_vert_flex=True, indent="      "
    )
    bot_arm_xml = _build_arm_segments_xml(
        "bot", p, flexible=flexible, is_3d=True, enable_horiz_flex=True, enable_vert_flex=True, indent="      "
    )
    rocket_xml = _build_rocket_3d_xml(p)

    if lock_root_angles is not None:
        top_jnt = (
            f'<joint name="top_root_drive" type="hinge" axis="0 0 1" pos="0 0 0" '
            f'stiffness="5e7" damping="5e5" springref="{lock_root_angles[0]:.6f}"/>'
        )
        bot_jnt = (
            f'<joint name="bot_root_drive" type="hinge" axis="0 0 1" pos="0 0 0" '
            f'stiffness="5e7" damping="5e5" springref="{lock_root_angles[1]:.6f}"/>'
        )
    else:
        top_jnt = (
            f'<joint name="top_root_drive" type="hinge" axis="0 0 1" pos="0 0 0" '
            f'damping="{p.root_drive_damping:.6f}" limited="true" range="-0.8 0.8"/>'
        )
        bot_jnt = (
            f'<joint name="bot_root_drive" type="hinge" axis="0 0 1" pos="0 0 0" '
            f'damping="{p.root_drive_damping:.6f}" limited="true" range="-0.8 0.8"/>'
        )

    return f"""<mujoco model="rocket_dual_arm_catch_3d">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{p.contact.sim_dt:.6f}" gravity="0 0 {p.contact.gravity_z:.6f}" integrator="implicitfast"
          cone="pyramidal" iterations="100" tolerance="1e-10"/>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.72 0.84 0.96" rgb2="0.95 0.97 1.0" width="512" height="512"/>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.82 0.84 0.86" rgb2="0.74 0.77 0.80" width="256" height="256"/>
    <material name="ground_mat" texture="grid_tex" texrepeat="16 16" reflectance="0.08"/>
  </asset>

  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.42 0.44 0.48" diffuse="0.72 0.72 0.70" specular="0.25 0.25 0.25"/>
  </visual>

  <worldbody>
    <light pos="18 -16 32" dir="-0.45 0.35 -0.82" diffuse="0.85 0.85 0.82"/>
    <light pos="-10 20 25" dir="0.3 -0.5 -0.8" diffuse="0.45 0.45 0.50"/>

    <camera name="iso_view" pos="22 -24 12" xyaxes="0.74 0.67 0 -0.25 0.28 0.93"/>
    <camera name="closeup_pins" pos="15 -13 6.5" xyaxes="0.68 0.73 0 -0.24 0.22 0.94"/>
    <camera name="top_view" pos="6.5 0 28" quat="1 0 0 0"/>
    <camera name="front_view" pos="28 0 -4" xyaxes="0 1 0 0 0 1"/>

    <geom name="launch_pad" type="plane" pos="0 0 -24" size="60 60 1"
          contype="0" conaffinity="0" material="ground_mat"/>

    <!-- Open steel lattice launch/catch tower -->
    <geom name="twr_col_1" type="capsule" fromto="-4.6 -3.1 -24 -4.6 -3.1 17" size="0.26" contype="0" conaffinity="0" rgba="0.28 0.31 0.36 1"/>
    <geom name="twr_col_2" type="capsule" fromto="-4.6  3.1 -24 -4.6  3.1 17" size="0.26" contype="0" conaffinity="0" rgba="0.28 0.31 0.36 1"/>
    <geom name="twr_col_3" type="capsule" fromto="-1.0 -3.1 -24 -1.0 -3.1 17" size="0.26" contype="0" conaffinity="0" rgba="0.28 0.31 0.36 1"/>
    <geom name="twr_col_4" type="capsule" fromto="-1.0  3.1 -24 -1.0  3.1 17" size="0.26" contype="0" conaffinity="0" rgba="0.28 0.31 0.36 1"/>
    <geom name="twr_rail_1" type="box" pos="-0.82 -3.1 -3.5" size="0.12 0.16 20.5" contype="0" conaffinity="0" rgba="0.55 0.58 0.62 1"/>
    <geom name="twr_rail_2" type="box" pos="-0.82  3.1 -3.5" size="0.12 0.16 20.5" contype="0" conaffinity="0" rgba="0.55 0.58 0.62 1"/>
    <geom name="twr_b1_f" type="capsule" fromto="-1.0 -3.1 -20 -1.0 3.1 -20" size="0.14" contype="0" conaffinity="0" rgba="0.34 0.37 0.42 1"/>
    <geom name="twr_b2_f" type="capsule" fromto="-1.0 -3.1 -12 -1.0 3.1 -12" size="0.14" contype="0" conaffinity="0" rgba="0.34 0.37 0.42 1"/>
    <geom name="twr_b3_f" type="capsule" fromto="-1.0 -3.1  -4 -1.0 3.1  -4" size="0.14" contype="0" conaffinity="0" rgba="0.34 0.37 0.42 1"/>
    <geom name="twr_b4_f" type="capsule" fromto="-1.0 -3.1   4 -1.0 3.1   4" size="0.14" contype="0" conaffinity="0" rgba="0.34 0.37 0.42 1"/>
    <geom name="twr_b5_f" type="capsule" fromto="-1.0 -3.1  12 -1.0 3.1  12" size="0.14" contype="0" conaffinity="0" rgba="0.34 0.37 0.42 1"/>
    <geom name="twr_x1a"  type="capsule" fromto="-1.0 -3.1 -20 -4.6 -3.1 -12" size="0.11" contype="0" conaffinity="0" rgba="0.38 0.41 0.46 1"/>
    <geom name="twr_x1b"  type="capsule" fromto="-4.6 -3.1 -20 -1.0 -3.1 -12" size="0.11" contype="0" conaffinity="0" rgba="0.38 0.41 0.46 1"/>
    <geom name="twr_x2a"  type="capsule" fromto="-1.0 -3.1 -12 -4.6 -3.1  -4" size="0.11" contype="0" conaffinity="0" rgba="0.38 0.41 0.46 1"/>
    <geom name="twr_x2b"  type="capsule" fromto="-4.6 -3.1 -12 -1.0 -3.1  -4" size="0.11" contype="0" conaffinity="0" rgba="0.38 0.41 0.46 1"/>
    <geom name="twr_x3a"  type="capsule" fromto="-1.0 -3.1  -4 -4.6 -3.1   4" size="0.11" contype="0" conaffinity="0" rgba="0.38 0.41 0.46 1"/>
    <geom name="twr_x3b"  type="capsule" fromto="-4.6 -3.1  -4 -1.0 -3.1   4" size="0.11" contype="0" conaffinity="0" rgba="0.38 0.41 0.46 1"/>
    <geom name="twr_x4a"  type="capsule" fromto="-1.0 -3.1   4 -4.6 -3.1  12" size="0.11" contype="0" conaffinity="0" rgba="0.38 0.41 0.46 1"/>
    <geom name="twr_x4b"  type="capsule" fromto="-4.6 -3.1   4 -1.0 -3.1  12" size="0.11" contype="0" conaffinity="0" rgba="0.38 0.41 0.46 1"/>
    <geom name="twr_x5a"  type="capsule" fromto="-1.0  3.1  -4 -4.6  3.1   4" size="0.11" contype="0" conaffinity="0" rgba="0.38 0.41 0.46 1"/>
    <geom name="twr_x5b"  type="capsule" fromto="-4.6  3.1  -4 -1.0  3.1   4" size="0.11" contype="0" conaffinity="0" rgba="0.38 0.41 0.46 1"/>
    <geom name="twr_x6a"  type="capsule" fromto="-1.0  3.1 -12 -4.6  3.1  -4" size="0.11" contype="0" conaffinity="0" rgba="0.38 0.41 0.46 1"/>
    <geom name="twr_x6b"  type="capsule" fromto="-4.6  3.1 -12 -1.0  3.1  -4" size="0.11" contype="0" conaffinity="0" rgba="0.38 0.41 0.46 1"/>
    <geom name="twr_top_cap" type="box" pos="-2.8 0 17.2" size="2.2 3.5 0.35" contype="0" conaffinity="0" rgba="0.22 0.25 0.30 1"/>
    <geom name="tower_carriage" type="box" pos="-0.65 0 -0.45" size="0.72 {y_root + 0.95:.3f} 1.55"
          contype="0" conaffinity="0" rgba="0.20 0.23 0.28 1"/>
    <geom name="top_hinge_pin" type="cylinder" pos="0 {y_root:.6f} -0.45" size="0.46 1.45"
          contype="0" conaffinity="0" rgba="0.74 0.76 0.80 1"/>
    <geom name="bot_hinge_pin" type="cylinder" pos="0 {-y_root:.6f} -0.45" size="0.46 1.45"
          contype="0" conaffinity="0" rgba="0.74 0.76 0.80 1"/>

    <body name="top_root_hub" pos="0 {y_root:.6f} 0">
      <inertial pos="0 0 0" mass="{p.root_hub_mass:.6f}"
                diaginertia="{p.root_hub_inertia_z:.6f} {p.root_hub_inertia_z:.6f} {p.root_hub_inertia_z:.6f}"/>
      {top_jnt}
      <site name="top_root_site" pos="0 0 0" size="0.10" rgba="1 0.5 0 0"/>
{top_arm_xml}
    </body>

    <body name="bot_root_hub" pos="0 {-y_root:.6f} 0">
      <inertial pos="0 0 0" mass="{p.root_hub_mass:.6f}"
                diaginertia="{p.root_hub_inertia_z:.6f} {p.root_hub_inertia_z:.6f} {p.root_hub_inertia_z:.6f}"/>
      {bot_jnt}
      <site name="bot_root_site" pos="0 0 0" size="0.10" rgba="1 0.5 0 0"/>
{bot_arm_xml}
    </body>

{rocket_xml}
  </worldbody>

  <actuator>
    <motor name="top_motor" joint="top_root_drive" gear="1"
           ctrllimited="true" ctrlrange="{-tau_lim:.3f} {tau_lim:.3f}"/>
    <motor name="bot_motor" joint="bot_root_drive" gear="1"
           ctrllimited="true" ctrlrange="{-tau_lim:.3f} {tau_lim:.3f}"/>
  </actuator>
</mujoco>
"""


def build_single_arm_mjcf(
    params: SystemParams | None = None,
    axis: Literal["z", "y"] = "z",
    damping_beta_override: float | None = None,
) -> str:
    """Build a clamped single-arm trapezoidal-FSM cantilever (H: ``axis='z'``, V: ``axis='y'``)."""
    p = params or TrussCatch3DParams()
    arm_xml = _build_arm_segments_xml(
        "arm",
        p,
        flexible=True,
        is_3d=False,
        enable_horiz_flex=(axis == "z"),
        enable_vert_flex=(axis == "y"),
        indent="    ",
        damping_beta_override=damping_beta_override,
    )
    return f"""<mujoco model="single_cantilever_arm_fsm_{axis}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{p.contact.sim_dt:.6f}" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
    <light pos="6 0 15" dir="0 0 -1"/>
    <geom name="tower_clamp" type="box" pos="-0.4 0 0" size="0.4 0.8 0.8"
          contype="0" conaffinity="0" rgba="0.35 0.35 0.38 1"/>
{arm_xml}
  </worldbody>
</mujoco>
"""


def build_single_arm_impact_mjcf(
    params: SystemParams | None = None,
    flexible: bool = True,
    solref: tuple[float, float] | None = None,
    solimp: tuple[float, float, float, float, float] | None = None,
    sim_dt: float | None = None,
) -> str:
    """Build a single clamped arm + planar 3-DOF rocket for Hunt-Crossley contact verification."""
    p = params or TrussCatch3DParams()
    c = p.contact
    r = p.rocket
    dt = c.sim_dt if sim_dt is None else sim_dt
    sr = c.mujoco_solref if solref is None else solref
    si = c.mujoco_solimp if solimp is None else solimp

    arm_xml = _build_arm_segments_xml(
        "arm",
        p,
        flexible=flexible,
        is_3d=False,
        enable_horiz_flex=True,
        enable_vert_flex=False,
        indent="    ",
        condim=1,
        friction=(0.0, 0.005, 0.0001),
        solref=sr,
        solimp=si,
    )
    return f"""<mujoco model="single_arm_impact_benchmark">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{dt:.6f}" gravity="0 0 0" integrator="implicitfast"
          cone="pyramidal" iterations="80" tolerance="1e-10"/>
  <worldbody>
    <light pos="6 0 20" dir="0 0 -1"/>
    <geom name="tower_clamp" type="box" pos="-0.4 0 0" size="0.4 0.8 0.8"
          contype="0" conaffinity="0" rgba="0.35 0.35 0.38 1"/>
{arm_xml}
    <body name="rocket" pos="0 0 0">
      <inertial pos="0 0 0" mass="{r.mass:.6f}" diaginertia="{r.inertia_z:.6f} {r.inertia_z:.6f} {r.inertia_z:.6f}"/>
      <joint name="rocket_x" type="slide" axis="1 0 0" damping="0"/>
      <joint name="rocket_y" type="slide" axis="0 1 0" damping="0"/>
      <joint name="rocket_rz" type="hinge" axis="0 0 1" damping="0"/>
      <geom name="rocket_col" type="sphere" pos="0 0 0" size="{r.radius:.6f}"
            contype="1" conaffinity="2" condim="1"
            friction="0 0.005 0.0001" solref="{_fmt(sr)}" solimp="{_fmt(si)}"
            rgba="0.88 0.30 0.22 0.88"/>
      <site name="rocket_com" pos="0 0 0" size="0.12" rgba="1 1 0 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def build_efsm_beam_mjcf(
    params: SystemParams,
    n_joints: int = 6,
    plane: Literal["H", "V"] = "H",
    damping_scale: float = 0.0,
) -> str:
    """Build teammate-aligned Extended FSM (eFSM) cantilever MJCF (``Rocket-Capture-Dynamics`` V2-V4).

    Uses ``N`` midpoint compliant joints (bending hinge + local axial & shear slides)
    joining ``N + 1`` rigid pieces (half-length ``ell/2`` root and tip pieces, full-length
    ``ell`` interior pieces), matching ``FSM_6连接_水平.xml`` exactly in ``t-m-s`` units.
    """
    arm = params.arm
    axis_key = "horiz" if plane == "H" else "vert"
    stiff = compute_efsm_joint_stiffnesses(arm, axis=axis_key, n_joints=n_joints)
    ell = stiff["ell"]
    hw = arm.half_width
    hz = arm.half_height
    rho_a = arm.linear_mass

    def _box_inertia(length: float) -> tuple[float, float, float, float]:
        m = rho_a * length
        ixx = m * ((2.0 * hw) ** 2 + (2.0 * hz) ** 2) / 12.0
        iyy = m * (length ** 2 + (2.0 * hz) ** 2) / 12.0
        izz = m * (length ** 2 + (2.0 * hw) ** 2) / 12.0
        return m, ixx, iyy, izz

    bend_axis = "0 0 1" if plane == "H" else "0 1 0"
    shear_axis = "0 1 0" if plane == "H" else "0 0 1"
    kb, ka, ks = stiff["k_bend"], stiff["k_axial"], stiff["k_shear"]
    db, da, ds = damping_scale * kb, damping_scale * ka, damping_scale * ks

    m_half, ix_h, iy_h, iz_h = _box_inertia(0.5 * ell)
    lines: list[str] = [
        f'<mujoco model="eFSM_{plane}_n{n_joints}">',
        '  <compiler angle="radian" fusestatic="false"/>',
        f'  <option gravity="0 0 0" timestep="{params.contact.sim_dt:.6f}" integrator="implicitfast"/>',
        "  <worldbody>",
        '    <body name="root_half" pos="0 0 0">',
        f'      <inertial pos="{0.25 * ell:.6f} 0 0" mass="{m_half:.6f}" diaginertia="{ix_h:.6f} {iy_h:.6f} {iz_h:.6f}"/>',
        f'      <geom name="root_half_box" type="box" pos="{0.25 * ell:.6f} 0 0" size="{0.25 * ell:.6f} {hw:.6f} {hz:.6f}" contype="0" conaffinity="0" rgba="0.28 0.52 0.76 1"/>',
        '      <site name="root" pos="0 0 0"/>',
    ]

    for j in range(n_joints):
        pad = "      " + "  " * j
        pos_x = 0.5 * ell if j == 0 else ell
        piece_len = 0.5 * ell if j == n_joints - 1 else ell
        m_p, ix_p, iy_p, iz_p = _box_inertia(piece_len)
        lines.append(f'{pad}<body name="piece{j}" pos="{pos_x:.6f} 0 0">')
        lines.append(f'{pad}  <joint name="bend{j}" type="hinge" axis="{bend_axis}" stiffness="{kb:.6f}" damping="{db:.6f}" armature="0"/>')
        lines.append(f'{pad}  <joint name="axial{j}" type="slide" axis="1 0 0" stiffness="{ka:.6f}" damping="{da:.6f}" armature="0"/>')
        lines.append(f'{pad}  <joint name="shear{j}" type="slide" axis="{shear_axis}" stiffness="{ks:.6f}" damping="{ds:.6f}" armature="0"/>')
        lines.append(
            f'{pad}  <inertial pos="{0.5 * piece_len:.6f} 0 0" mass="{m_p:.6f}" '
            f'diaginertia="{ix_p:.6f} {iy_p:.6f} {iz_p:.6f}"/>'
        )
        lines.append(
            f'{pad}  <geom name="piece{j}_box" type="box" pos="{0.5 * piece_len:.6f} 0 0" '
            f'size="{0.5 * piece_len:.6f} {hw:.6f} {hz:.6f}" contype="0" conaffinity="0" rgba="0.28 0.52 0.76 1"/>'
        )
        lines.append(f'{pad}  <site name="start{j}" pos="0 0 0"/>')
        lines.append(f'{pad}  <site name="end{j}" pos="{piece_len:.6f} 0 0"/>')
        if j == n_joints - 1:
            lines.append(f'{pad}  <site name="tip" pos="{piece_len:.6f} 0 0"/>')

    for j in reversed(range(n_joints)):
        pad = "      " + "  " * j
        lines.append(f"{pad}</body>")
    lines.extend(["    </body>", "  </worldbody>", "</mujoco>"])
    return "\n".join(lines)
