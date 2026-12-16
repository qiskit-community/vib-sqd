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

r"""Block-Krylov strength function of a transition operator.

For a Hamiltonian ``H`` (given as ``matmat``) with ground state ``|0>`` (energy ``E_0``) and a
transition operator ``A`` (dipole component or polarizability invariant part), the strength
function ``S(E) = sum_n |<n|A|0>|^2 delta(E - (E_n - E_0))`` is obtained from the Ritz pairs of the
Krylov space of ``A|0>`` (several operator components form a *block*): ``K = [v, H v, H^2 v, ...]``
orthonormalised block by block with full re-orthogonalisation; the Ritz values ``theta_j`` give the
transition energies and the projections of ``A|0>`` on the Ritz vectors the intensities.
The sum rule ``sum_n |<n|A|0>|^2 = <0|A A|0>`` holds exactly for the Ritz weights.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def block_krylov_strength(matmat: Callable[[np.ndarray], np.ndarray], start: np.ndarray, e0: float, n_steps: int = 40, drop: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Ritz transition energies and weights of the block ``start`` (``(n, p)``: columns ``A_c |0>``).

    Returns ``(energies (R,), weights (R,))`` with ``weights[j] = sum_c |<ritz_j| A_c |0>|^2`` and
    ``energies = theta - e0`` (same unit as ``H``). Zero-weight Ritz states are kept (callers may filter).
    """
    start = np.asarray(start, float)
    n, p = start.shape
    q, r = np.linalg.qr(start)
    keep = np.abs(np.diag(r)) > drop * max(np.abs(np.diag(r)).max(), 1e-300)
    q = q[:, keep]
    basis = [q]
    hb = [matmat(q)]
    for _ in range(n_steps):
        w = hb[-1].copy()
        vall = np.hstack(basis)
        for _ in range(2):
            w -= vall @ (vall.T @ w)
        qn, rn = np.linalg.qr(w)
        good = np.abs(np.diag(rn)) > drop
        if not good.any():
            break
        qn = qn[:, good]
        for _ in range(2):  # re-orthogonalise the new block against everything
            qn -= vall @ (vall.T @ qn)
        qn, _ = np.linalg.qr(qn)
        basis.append(qn)
        hb.append(matmat(qn))
    v = np.hstack(basis)
    hv = np.hstack(hb)
    h = v.T @ hv
    theta, u = np.linalg.eigh(0.5 * (h + h.T))
    proj = (v @ u).T @ start  # (R, p)
    return theta - e0, (proj**2).sum(axis=1)


def strength_to_sticks(energies: np.ndarray, weights: np.ndarray, threshold: float = 1e-12, e_min: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Drop Ritz states with negligible weight and the ground state itself (transition energy below ``e_min``)."""
    m = (weights > threshold) & (energies > e_min)
    return energies[m], weights[m]
