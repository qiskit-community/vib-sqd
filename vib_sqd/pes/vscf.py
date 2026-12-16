# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Ground-state VSCF modals for a sum-of-products Hamiltonian in the oscillator basis."""

from __future__ import annotations

import numpy as np


def ho_kinetic_matrix(n_ho: int) -> np.ndarray:
    """Matrix of ``p^2 / 2`` (units of ``omega``) in the first ``n_ho`` oscillator states: ``(N + 1/2) - q^2 / 2``."""
    from vib_sqd.basis.harmonic import q_power_matrix

    return np.diag(np.arange(n_ho) + 0.5) - 0.5 * np.real(q_power_matrix(n_ho - 1, 2))


def kinetic_terms(omega_au: np.ndarray, n_ho: int) -> list[tuple[float, dict[int, np.ndarray]]]:
    """One-mode kinetic operator terms ``omega_i * p_i^2 / 2`` in the oscillator basis."""
    t = ho_kinetic_matrix(n_ho)
    return [(float(w), {i: t}) for i, w in enumerate(omega_au)]


def vscf_modals(terms, n_modes: int, n_ho: int, n_modals: int, max_iter: int = 100, tol: float = 1e-10) -> tuple[list[np.ndarray], float]:
    """Ground-state VSCF for ``H = sum_t c_t prod_{m in A_t} h_{t,m}`` with ``h`` in the oscillator basis.

    Returns the modal rotations (``n_modes`` arrays ``(n_modals, n_ho)``, rows = lowest eigenvectors of the
    mean-field one-mode Hamiltonian) and the VSCF energy ``<Phi|H|Phi>``.
    """
    phi = [np.eye(n_ho)[0].copy() for _ in range(n_modes)]
    e_old = np.inf
    modals: list[np.ndarray] = [np.eye(n_ho)[:n_modals] for _ in range(n_modes)]
    for _ in range(max_iter):
        for k in range(n_modes):
            heff = np.zeros((n_ho, n_ho))
            for c, ops in terms:
                if k not in ops:
                    continue  # constant w.r.t. the mean field of mode k
                val = c
                for m, h in ops.items():
                    if m != k:
                        val = val * (phi[m] @ h @ phi[m])
                heff += val * ops[k]
            w, v = np.linalg.eigh(0.5 * (heff + heff.T))
            modals[k] = v[:, :n_modals].T
            phi[k] = v[:, 0]
        e = 0.0
        for c, ops in terms:
            val = c
            for m, h in ops.items():
                val = val * (phi[m] @ h @ phi[m])
            e += val
        if abs(e - e_old) < tol:
            break
        e_old = e
    return modals, float(e)
