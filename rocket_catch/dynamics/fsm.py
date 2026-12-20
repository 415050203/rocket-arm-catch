"""Finite-Segment Method (FSM & Extended eFSM) structural parameter builders.

Supports BOTH discretizations used across the team:
  1. **Trapezoidal FSM** (``trapezoidal``): N equal rigid segments with N elastic
     hinges at s_j = j*ell (k_0 = 2*alpha*EI/ell, k_{1..N-1} = alpha*EI/ell),
     ideal for 3D dual-arm capture with root drive actuators and low DOF count.
  2. **Extended FSM** (``efsm``): Aligned directly with ``Rocket-Capture-Dynamics``
     V2–V4 — N midpoint compliant joints connecting N+1 rigid pieces (two half-length
     end pieces of length ell/2, N-1 interior pieces of length ell), each joint carrying
     bending hinge + axial slide + shear slide springs ``[EI/ell, EA/ell, kGA/ell]``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import eigh

from rocket_catch.dynamics.params import CatchArmParams, ContactSafetyParams


def compute_trapezoidal_fsm_params(
    arm: CatchArmParams,
    axis: str = "horiz",
    stiffness_scale: float = 1.00530,
    damping_beta: float | None = None,
) -> tuple[list[float], list[float]]:
    """Compute per-hinge stiffness k_j and Rayleigh damping b_j for trapezoidal FSM.

    Args:
        arm: Catch-arm physical parameters.
        axis: ``"horiz"`` (uses ``arm.EI``) or ``"vert"`` (uses ``arm.EI_vert``).
        stiffness_scale: Calibrated stiffness multiplier ``alpha_k``.
        damping_beta: Rayleigh stiffness-proportional damping coefficient (s).

    Returns:
        Tuple ``(k_list, b_list)`` in ``kN·m/rad`` and ``kN·m·s/rad``.
    """
    ei_val = arm.EI_vert if axis == "vert" else arm.EI
    f1_val = arm.first_vertical_freq_hz if axis == "vert" else arm.first_cantilever_freq_hz
    if damping_beta is None:
        omega1 = 2.0 * math.pi * f1_val
        damping_beta = 2.0 * arm.damping_ratio / omega1

    ell = arm.length / arm.n_segments
    k_base = stiffness_scale * ei_val / ell
    k_list = [2.0 * k_base] + [k_base] * (arm.n_segments - 1)
    b_list = [damping_beta * k for k in k_list]
    return k_list, b_list


def compute_efsm_joint_stiffnesses(
    arm: CatchArmParams,
    axis: str = "horiz",
    n_joints: int | None = None,
) -> dict[str, float]:
    """Compute midpoint compliant joint stiffnesses for teammate's Extended FSM (eFSM).

    Matches ``Rocket-Capture-Dynamics`` V2–V4 exact definition:
        ``k_bend = EI / ell``, ``k_axial = EA / ell``, ``k_shear = ksGA / ell``
    where ``ell = L / N``.
    """
    n = arm.n_segments if n_joints is None else int(n_joints)
    ell = arm.length / n
    ei_val = arm.EI_vert if axis == "vert" else arm.EI
    return {
        "n_joints": float(n),
        "ell": ell,
        "k_bend": ei_val / ell,
        "k_axial": arm.EA / ell,
        "k_shear": arm.ksGA / ell,
    }


def compute_arm_gravity_sag_qpos(
    arm: CatchArmParams,
    contact: ContactSafetyParams,
    stiffness_scale: float = 1.00530,
) -> np.ndarray:
    """Compute exact static equilibrium angles q_y (rad) under arm self-weight."""
    ky_list, _ = compute_trapezoidal_fsm_params(
        arm, axis="vert", stiffness_scale=stiffness_scale
    )
    n = arm.n_segments
    ell = arm.length / n
    seg_weight = (arm.mass / n) * abs(contact.gravity_z)
    q_y = np.zeros(n, dtype=float)
    for j in range(n):
        m_grav = sum(seg_weight * (m - j + 0.5) * ell for m in range(j, n))
        q_y[j] = m_grav / ky_list[j]
    return q_y


def build_modal_damping_matrix(
    M0: np.ndarray, K0: np.ndarray, zeta: float
) -> np.ndarray:
    """Construct full modal viscous damping ``C0 = M0 Phi diag(2*zeta*omega) Phi^T M0``.

    Matches the exact modal damping operator used in ``Rocket-Capture-Dynamics`` V4
    so zero-speed and rotating damping comparisons share identical mathematical form.
    """
    eigvals, phi = eigh(K0, M0)
    omega = np.sqrt(np.maximum(eigvals, 0.0))
    m_phi = M0 @ phi
    return m_phi @ np.diag(2.0 * zeta * omega) @ m_phi.T
