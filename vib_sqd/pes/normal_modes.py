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

"""Harmonic normal modes in the dimensionless coordinates used by the SQD workflow.

Conventions (atomic units): ``x = x0 + M^{-1/2} U q / sqrt(omega)`` with ``U`` the
orthonormal mass-weighted eigenvectors of the projected Hessian and ``omega`` the
harmonic frequencies. In ``q`` the harmonic Hamiltonian of mode ``i`` is
``omega_i (p_i^2 + q_i^2) / 2``, i.e. ``q = (a + a^dagger) / sqrt(2)`` in the
oscillator basis of :mod:`vib_sqd.basis.harmonic`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: electron masses per atomic mass unit
AMU_TO_ME = 1822.888486209
#: bohr per angstrom
ANGSTROM_TO_BOHR = 1.8897261246
#: wavenumbers (cm^-1) per hartree
HARTREE_TO_CM = 219474.6313632


@dataclass(frozen=True)
class NormalModes:
    """Result of :func:`harmonic_normal_modes`.

    Attributes
    ----------
    omega_au : (n_vib,) harmonic frequencies in hartree (ascending).
    vectors : (3N, n_vib) orthonormal mass-weighted eigenvectors.
    masses_me : (N,) atomic masses in electron masses.
    x0_bohr : (N, 3) reference geometry in bohr.
    """

    omega_au: np.ndarray
    vectors: np.ndarray
    masses_me: np.ndarray
    x0_bohr: np.ndarray

    @property
    def n_modes(self) -> int:
        return int(self.omega_au.size)

    @property
    def omega_cm(self) -> np.ndarray:
        return self.omega_au * HARTREE_TO_CM

    def _scale(self) -> np.ndarray:
        """(3N, n_vib) matrix ``M^{-1/2} U / sqrt(omega)``: q -> Cartesian displacement."""
        inv_sqrt_m = 1.0 / np.sqrt(np.repeat(self.masses_me, 3))
        return inv_sqrt_m[:, None] * self.vectors / np.sqrt(self.omega_au)[None, :]

    def displaced(self, q: np.ndarray) -> np.ndarray:
        """Cartesian geometries (bohr) at reduced coordinates ``q`` of shape ``(n_vib,)`` or ``(P, n_vib)``."""
        q = np.asarray(q, dtype=float)
        single = q.ndim == 1
        dx = np.atleast_2d(q) @ self._scale().T
        out = (self.x0_bohr.reshape(1, -1) + dx).reshape(dx.shape[0], -1, 3)
        return out[0] if single else out

    def reduced(self, x_bohr: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`displaced` (projection onto the vibrational modes)."""
        x = np.asarray(x_bohr, dtype=float).reshape(-1, self.x0_bohr.size)
        dx = x - self.x0_bohr.reshape(1, -1)
        mw = dx * np.sqrt(np.repeat(self.masses_me, 3))[None, :]
        return (mw @ self.vectors) * np.sqrt(self.omega_au)[None, :]


def translation_rotation_basis(masses_me: np.ndarray, x_bohr: np.ndarray) -> np.ndarray:
    """Orthonormal basis (columns) of translations and rotations in mass-weighted coordinates."""
    m = np.asarray(masses_me, dtype=float)
    x = np.asarray(x_bohr, dtype=float)
    n = len(m)
    com = (m[:, None] * x).sum(axis=0) / m.sum()
    r = x - com
    sq = np.sqrt(m)
    cols = []
    for a in range(3):
        v = np.zeros((n, 3))
        v[:, a] = sq
        cols.append(v.ravel())
    for a in range(3):
        e = np.zeros(3)
        e[a] = 1.0
        v = np.cross(e[None, :], r) * sq[:, None]
        cols.append(v.ravel())
    b = np.array(cols).T
    u, s, _ = np.linalg.svd(b, full_matrices=False)
    return u[:, s > 1e-8 * s.max()]


def harmonic_normal_modes(masses_amu, coords_bohr, hessian: np.ndarray) -> NormalModes:
    """Normal modes from a Cartesian Hessian (hartree/bohr^2).

    Translations and rotations are projected out exactly (also for linear
    molecules); the remaining ``3N - 6`` (``3N - 5``) eigenvalues must be positive.
    """
    masses = np.asarray(masses_amu, dtype=float) * AMU_TO_ME
    x0 = np.asarray(coords_bohr, dtype=float)
    h = np.asarray(hessian, dtype=float)
    if h.shape != (x0.size, x0.size):
        raise ValueError(f"hessian must have shape {(x0.size, x0.size)}, got {h.shape}")
    inv_sqrt_m = 1.0 / np.sqrt(np.repeat(masses, 3))
    hmw = 0.5 * (h + h.T) * inv_sqrt_m[:, None] * inv_sqrt_m[None, :]
    tr = translation_rotation_basis(masses, x0)
    # orthonormal complement of the translation/rotation space
    q, _ = np.linalg.qr(np.hstack([tr, np.eye(x0.size)]))
    comp = q[:, tr.shape[1]:x0.size]
    w, c = np.linalg.eigh(comp.T @ hmw @ comp)
    if np.any(w <= 0):
        raise ValueError("Hessian has non-positive vibrational eigenvalues: not a minimum")
    return NormalModes(np.sqrt(w), comp @ c, masses, x0)
