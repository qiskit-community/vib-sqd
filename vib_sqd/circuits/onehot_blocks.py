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

"""One-hot block (4 qubits per mode): X on the first qubit and a chain of three XX+YY rotations.

The block holds exactly one excitation; its position is the logical modal. Probabilities are exact
(phases are irrelevant: the branches never interfere in the computational basis).
"""

from __future__ import annotations

import numpy as np

from vib_sqd.encoding.binary import positions

QUBITS_PER_MODE = 4


def onehot_mode_prep(qc, q0: int, probs) -> None:
    """Prepare ``sum_l sqrt(probs[l]) |one-hot l>`` on qubits ``q0..q0+3`` from ``|0000>``."""
    from qiskit.circuit.library import XXPlusYYGate

    p = np.asarray(probs, float)
    p = p / p.sum()
    qc.x(q0)
    rem = 1.0
    for k in range(3):
        stay = min(max(p[k] / rem if rem > 1e-15 else 1.0, 0.0), 1.0)
        theta = 2.0 * float(np.arccos(np.sqrt(stay)))
        if theta > 1e-12:
            qc.append(XXPlusYYGate(theta), [q0 + k, q0 + k + 1])
        rem -= p[k]


def build_onehot_product(logical_probs: np.ndarray, order=None):
    """Product circuit on ``4k`` qubits from logical-frame probabilities ``(k, 4)``."""
    from qiskit import QuantumCircuit

    k = len(logical_probs)
    pos = positions(k, order)
    qc = QuantumCircuit(4 * k)
    for m in range(k):
        onehot_mode_prep(qc, 4 * int(pos[m]), logical_probs[m])
    return qc


def decode_onehot(bits: np.ndarray, k: int, order=None) -> tuple[np.ndarray, np.ndarray]:
    """``(S, 4k)`` bits -> ``(logical configs (S, k), valid mask (S,))``; valid = every block has exactly one 1."""
    bits = np.asarray(bits, dtype=np.int64)
    pos = positions(k, order)
    blocks = np.stack([bits[:, 4 * pos[m]:4 * pos[m] + 4] for m in range(k)], axis=1)
    return blocks.argmax(axis=2), (blocks.sum(axis=2) == 1).all(axis=1)
