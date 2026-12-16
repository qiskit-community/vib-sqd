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

"""Model water molecule used to emulate NWChem single-point outputs in the PES tutorial.

The tutorial needs a few hundred B3LYP/aug-cc-pVDZ single points. Running them is straightforward
(see the notebook) but takes hours on a laptop, so the notebook ships tiny output files that were
*generated from this analytic model* (two Morse O-H bonds, a harmonic bend with a stretch-bend
coupling, point-charge dipole, a bond-additive polarizability) and written in the exact text format
that NWChem prints. They are not DFT numbers; the parsing, grid, compression and validation code
paths are the ones used with real outputs.
"""

import numpy as np

SYMBOLS = ("O", "H", "H")
MASSES_AMU = np.array([15.9949146, 1.00782503, 1.00782503])
ANGSTROM_TO_BOHR = 1.8897261246
#: equilibrium geometry (angstrom)
X0_ANGSTROM = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
X0_BOHR = X0_ANGSTROM * ANGSTROM_TO_BOHR
_R0 = np.linalg.norm(X0_BOHR[1] - X0_BOHR[0])
_THETA0 = np.arccos(np.dot(X0_BOHR[1] - X0_BOHR[0], X0_BOHR[2] - X0_BOHR[0]) / _R0**2)
D_E, A_M, K_BEND, K_SB = 0.18, 1.15, 0.16, -0.03
CHARGES = np.array([-0.62, 0.31, 0.31])


def energy(x_bohr: np.ndarray) -> float:
    """Model total energy (hartree, offset by -76) of a geometry ``(3, 3)`` in bohr."""
    x = np.asarray(x_bohr, float).reshape(3, 3)
    r1, r2 = np.linalg.norm(x[1] - x[0]), np.linalg.norm(x[2] - x[0])
    cos_t = np.dot(x[1] - x[0], x[2] - x[0]) / (r1 * r2)
    th = np.arccos(np.clip(cos_t, -1, 1))
    morse = sum(D_E * (1 - np.exp(-A_M * (r - _R0))) ** 2 for r in (r1, r2))
    bend = 0.5 * K_BEND * (th - _THETA0) ** 2
    sb = K_SB * (th - _THETA0) * ((r1 - _R0) + (r2 - _R0))
    return float(-76.4 + morse + bend + sb)


def dipole(x_bohr: np.ndarray) -> np.ndarray:
    """Point-charge dipole with a stretch-dependent charge (a.u.)."""
    x = np.asarray(x_bohr, float).reshape(3, 3)
    r1, r2 = np.linalg.norm(x[1] - x[0]), np.linalg.norm(x[2] - x[0])
    q = CHARGES.copy()
    q[1] *= 1 + 0.25 * (r1 - _R0)
    q[2] *= 1 + 0.25 * (r2 - _R0)
    q[0] = -(q[1] + q[2])
    return (q[:, None] * x).sum(axis=0)


def polarizability(x_bohr: np.ndarray) -> np.ndarray:
    """Bond-additive polarizability tensor (a.u.)."""
    x = np.asarray(x_bohr, float).reshape(3, 3)
    t = 1.6 * np.eye(3)
    for k in (1, 2):
        v = x[k] - x[0]
        r = np.linalg.norm(v)
        u = v / r
        t += (1.0 + 0.9 * (r - _R0)) * (2.2 * np.outer(u, u) + 0.4 * np.eye(3))
    return t


def numerical_hessian(h: float = 1e-4) -> np.ndarray:
    """Cartesian Hessian of the model at the equilibrium geometry (hartree/bohr^2)."""
    x0 = X0_BOHR.ravel()
    n = x0.size
    hes = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            e = []
            for da, db in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
                x = x0.copy()
                x[a] += da * h
                x[b] += db * h
                e.append(energy(x))
            hes[a, b] = (e[0] - e[1] - e[2] + e[3]) / (4 * h * h)
    return 0.5 * (hes + hes.T)
