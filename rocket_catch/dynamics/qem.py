"""Weak-Form Quadrature Element Method (QEM) for planar geometrically exact beams.

Implements Xiao Naijia (2011), Chapter 1 (LGL quadrature & DQ differentiation matrix)
and Chapter 2 (Reissner-Simo geometrically exact beam static equilibrium, residual,
and exact tangent stiffness matrix), extended with LGL consistent-diagonal mass
assembly for Timoshenko/Reissner modal frequency verification against Abaqus B31 FEM96.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import Legendre
from scipy.linalg import eigh


def lobatto_nodes_weights(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute n-point Legendre-Gauss-Lobatto nodes in [-1, 1] and weights.

    Args:
        n: Number of quadrature nodes (``n >= 2``).

    Returns:
        Tuple ``(xi, w)`` of sorted nodes and quadrature weights summing to 2.0.
    """
    if n < 2:
        raise ValueError(f"Number of Lobatto nodes must be >= 2, got {n}.")

    p_nm1 = Legendre.basis(n - 1)
    if n == 2:
        xi = np.array([-1.0, 1.0], dtype=np.float64)
    else:
        interior = np.sort(p_nm1.deriv().roots().real)
        xi = np.concatenate(([-1.0], interior, [1.0])).astype(np.float64)

    p_vals = p_nm1(xi)
    w = 2.0 / (n * (n - 1) * (p_vals ** 2))
    w[0] = 2.0 / (n * (n - 1))
    w[-1] = 2.0 / (n * (n - 1))
    return xi, w


def dq_first_derivative_matrix(xi: np.ndarray) -> np.ndarray:
    """Compute the first-order Differential Quadrature weight matrix ``C^(1)``.

    Args:
        xi: Shape ``(n,)`` array of distinct node coordinates.

    Returns:
        Shape ``(n, n)`` differentiation matrix such that ``df/dxi ≈ C1 @ f``.
    """
    n = len(xi)
    diff = xi[:, None] - xi[None, :]
    np.fill_diagonal(diff, 1.0)
    theta_prime = np.prod(diff, axis=1)

    c1 = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                c1[i, j] = theta_prime[i] / ((xi[i] - xi[j]) * theta_prime[j])
        c1[i, i] = -np.sum(c1[i, :])
    return c1


@dataclass
class BeamMeshResult:
    """Solution container for a planar geometrically exact beam QEM static solve."""

    X_nodes: np.ndarray
    u: np.ndarray
    v: np.ndarray
    beta: np.ndarray
    x_def: np.ndarray
    y_def: np.ndarray
    total_iterations: int
    last_step_iterations: int
    residual_norm: float
    converged: bool


class PlanarGEBQuadratureSolver:
    """Multi-element planar geometrically exact beam QEM static & modal solver."""

    def __init__(
        self,
        element_lengths: list[float],
        n_nodes_per_elem: int,
        EA: float,
        ksGA: float,
        EI: float,
    ) -> None:
        """Initialize the multi-element QEM mesh and precompute DQ matrices."""
        self.element_lengths = [float(le) for le in element_lengths]
        self.n_elems = len(self.element_lengths)
        self.n = int(n_nodes_per_elem)
        self.D = np.diag([float(EA), float(ksGA), float(EI)])

        self.xi, self.w = lobatto_nodes_weights(self.n)
        self.C1 = dq_first_derivative_matrix(self.xi)

        self.n_global_nodes = self.n_elems * (self.n - 1) + 1
        self.n_dofs = 3 * self.n_global_nodes

        self.elem_node_ids: list[np.ndarray] = []
        self.elem_dof_ids: list[np.ndarray] = []
        self.elem_B: list[list[np.ndarray]] = []
        self.X_nodes = np.zeros(self.n_global_nodes, dtype=np.float64)

        x_cursor = 0.0
        for e, le in enumerate(self.element_lengths):
            start_node = e * (self.n - 1)
            node_ids = np.arange(start_node, start_node + self.n, dtype=int)
            dof_ids = np.empty(3 * self.n, dtype=int)
            dof_ids[0::3] = 3 * node_ids
            dof_ids[1::3] = 3 * node_ids + 1
            dof_ids[2::3] = 3 * node_ids + 2

            self.elem_node_ids.append(node_ids)
            self.elem_dof_ids.append(dof_ids)
            self.X_nodes[node_ids] = x_cursor + 0.5 * le * (self.xi + 1.0)
            x_cursor += le

            b_list: list[np.ndarray] = []
            scale = 2.0 / le
            for k in range(self.n):
                bk = np.zeros((4, 3 * self.n), dtype=np.float64)
                for i in range(self.n):
                    c = scale * self.C1[k, i]
                    bk[0, 3 * i] = c
                    bk[1, 3 * i + 1] = c
                    bk[2, 3 * i + 2] = c
                bk[3, 3 * k + 2] = 1.0
                b_list.append(bk)
            self.elem_B.append(b_list)

        self.interface_nodes = [e * (self.n - 1) for e in range(self.n_elems + 1)]

    def assemble_internal(self, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Assemble global internal force vector ``G_int`` and tangent stiffness ``K_T``."""
        g_int = np.zeros(self.n_dofs, dtype=np.float64)
        k_t = np.zeros((self.n_dofs, self.n_dofs), dtype=np.float64)

        for e, le in enumerate(self.element_lengths):
            dof_ids = self.elem_dof_ids[e]
            d_e = d[dof_ids]
            g_e = np.zeros(3 * self.n, dtype=np.float64)
            k_e = np.zeros((3 * self.n, 3 * self.n), dtype=np.float64)
            half_le = 0.5 * le

            for k in range(self.n):
                bk = self.elem_B[e][k]
                u_p, v_p, beta_p, beta_k = bk @ d_e

                r_p = np.array([1.0 + u_p, v_p], dtype=np.float64)
                cb, sb = np.cos(beta_k), np.sin(beta_k)
                lam1 = np.array([cb, sb], dtype=np.float64)
                lam2 = np.array([-sb, cb], dtype=np.float64)

                l1_rp = float(lam1 @ r_p)
                l2_rp = float(lam2 @ r_p)
                chi_k = np.array([l1_rp - 1.0, l2_rp, beta_p], dtype=np.float64)

                n_vec = self.D @ chi_k
                n_k, v_k, _ = n_vec

                gamma_k = np.array(
                    [
                        [cb, sb, 0.0, l2_rp],
                        [-sb, cb, 0.0, -l1_rp],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    dtype=np.float64,
                )

                c_vec = -v_k * lam1 + n_k * lam2
                xi_k = np.zeros((4, 4), dtype=np.float64)
                xi_k[0:2, 3] = c_vec
                xi_k[3, 0:2] = c_vec
                xi_k[3, 3] = -n_k * l1_rp - v_k * l2_rp

                weight = half_le * self.w[k]
                g_e += weight * (bk.T @ (gamma_k.T @ n_vec))
                k_e += weight * (bk.T @ (gamma_k.T @ self.D @ gamma_k + xi_k) @ bk)

            g_int[dof_ids] += g_e
            k_t[np.ix_(dof_ids, dof_ids)] += k_e

        return g_int, k_t

    def assemble_mass(self, rho_A: float, rho_I: float) -> np.ndarray:
        """Assemble the LGL quadrature mass matrix (diagonal in nodal DOFs).

        Args:
            rho_A: Linear mass density (same mass unit / m as ``EA``/``EI``).
            rho_I: Cross-sectional rotary inertia per unit length.

        Returns:
            Global ``(n_dofs, n_dofs)`` symmetric positive-definite mass matrix.
        """
        m_diag = np.zeros(self.n_dofs, dtype=np.float64)
        for e, le in enumerate(self.element_lengths):
            dof_ids = self.elem_dof_ids[e]
            half_le = 0.5 * le
            for k in range(self.n):
                wk = half_le * self.w[k]
                m_diag[dof_ids[3 * k]] += rho_A * wk
                m_diag[dof_ids[3 * k + 1]] += rho_A * wk
                m_diag[dof_ids[3 * k + 2]] += rho_I * wk
        return np.diag(m_diag)

    def solve_modal(
        self,
        rho_A: float,
        rho_I: float,
        n_bending_modes: int = 3,
        fixed_dofs: list[int] | None = None,
    ) -> np.ndarray:
        """Compute linearized bending natural frequencies (Hz) around straight state.

        Filters out pure axial stretching modes so returned frequencies correspond
        strictly to transverse bending orders 1..``n_bending_modes``.
        """
        if fixed_dofs is None:
            fixed_dofs = [0, 1, 2]

        fixed_mask = np.zeros(self.n_dofs, dtype=bool)
        fixed_mask[fixed_dofs] = True
        free_dofs = np.where(~fixed_mask)[0]

        _, k0 = self.assemble_internal(np.zeros(self.n_dofs, dtype=np.float64))
        m0 = self.assemble_mass(rho_A, rho_I)
        k_ff = k0[np.ix_(free_dofs, free_dofs)]
        m_ff = m0[np.ix_(free_dofs, free_dofs)]

        eigvals, eigvecs = eigh(k_ff, m_ff)
        freqs = np.sqrt(np.maximum(eigvals, 0.0)) / (2.0 * np.pi)

        # Classify bending vs axial modes using transverse vs axial energy fraction
        v_mask = (free_dofs % 3) == 1
        u_mask = (free_dofs % 3) == 0
        bending_freqs: list[float] = []
        for idx in range(len(freqs)):
            vec = eigvecs[:, idx]
            v_norm = float(np.sum(vec[v_mask] ** 2))
            u_norm = float(np.sum(vec[u_mask] ** 2))
            if v_norm > u_norm:
                bending_freqs.append(float(freqs[idx]))
            if len(bending_freqs) >= n_bending_modes:
                break
        return np.asarray(bending_freqs, dtype=np.float64)

    def solve_static(
        self,
        nodal_loads: dict[int, tuple[float, float, float]],
        fixed_dofs: list[int] | None = None,
        n_load_steps: int = 10,
        tol: float = 1e-8,
        max_iter: int = 40,
    ) -> BeamMeshResult:
        """Solve nonlinear static equilibrium via load increments + Newton-Raphson."""
        if fixed_dofs is None:
            fixed_dofs = [0, 1, 2]

        fixed_mask = np.zeros(self.n_dofs, dtype=bool)
        fixed_mask[fixed_dofs] = True
        free_dofs = np.where(~fixed_mask)[0]

        g_ext_full = np.zeros(self.n_dofs, dtype=np.float64)
        for node_idx, (fx, fy, mz) in nodal_loads.items():
            g_ext_full[3 * node_idx] += fx
            g_ext_full[3 * node_idx + 1] += fy
            g_ext_full[3 * node_idx + 2] += mz

        d = np.zeros(self.n_dofs, dtype=np.float64)
        total_iters = 0
        last_iters = 0
        res_norm = 0.0
        converged = True

        for step in range(1, n_load_steps + 1):
            eta = step / n_load_steps
            g_ext = eta * g_ext_full
            step_conv = False

            for it in range(1, max_iter + 1):
                g_int, k_t = self.assemble_internal(d)
                r_vec = g_int - g_ext
                r_free = r_vec[free_dofs]
                k_free = k_t[np.ix_(free_dofs, free_dofs)]

                delta_free = np.linalg.solve(k_free, -r_free)
                d[free_dofs] += delta_free
                total_iters += 1
                last_iters = it

                d_norm = float(np.linalg.norm(d[free_dofs]))
                dd_norm = float(np.linalg.norm(delta_free))
                res_norm = float(np.linalg.norm(r_free))
                g_scale = max(float(np.linalg.norm(g_ext[free_dofs])), 1.0)
                k_roundoff = 1e-13 * float(self.D[0, 0])

                if dd_norm <= tol * max(d_norm, 1.0) and res_norm <= max(tol * g_scale, k_roundoff, 1e-10):
                    step_conv = True
                    break

            if not step_conv:
                converged = False
                break

        u = d[0::3].copy()
        v = d[1::3].copy()
        beta = d[2::3].copy()

        return BeamMeshResult(
            X_nodes=self.X_nodes.copy(),
            u=u,
            v=v,
            beta=beta,
            x_def=self.X_nodes + u,
            y_def=v,
            total_iterations=total_iters,
            last_step_iterations=last_iters,
            residual_norm=res_norm,
            converged=converged,
        )
