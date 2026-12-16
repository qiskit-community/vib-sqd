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

"""Product circuit on the binary encoding: one Ry-CNOT-Ry (Schmidt) block per mode.

Every mode occupies two qubits and is prepared independently in a real state whose squared
amplitudes are the target one-mode marginal in the *logical frame* of the reference
configuration (see :mod:`vib_sqd.encoding.binary`). A real two-qubit state needs one entangling
gate: ``Ry`` on the first qubit, ``CX``, then one real rotation per qubit (Schmidt decomposition).
For ``k`` modes the circuit has ``k`` two-qubit gates (24 modes: 24 CZ after compilation on a line).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

from vib_sqd.encoding.binary import modal_permutation, positions


def reference_seeded_marginals(configs: np.ndarray, weights: np.ndarray, n_modals: int = 4, floor: float = 1e-9) -> np.ndarray:
    """One-mode marginals ``(k, n_modals)`` of a CI vector (``weights`` = squared coefficients, normalised here).

    ``floor`` adds a tiny uniform weight so that no modal is excluded outright; the result is renormalised.
    """
    c = np.asarray(configs, dtype=np.int64)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    p = np.zeros((c.shape[1], n_modals))
    for m in range(c.shape[1]):
        p[m] = np.bincount(c[:, m], weights=w, minlength=n_modals)[:n_modals]
    p = p + floor
    return p / p.sum(axis=1, keepdims=True)


def logical_marginals(marginals: np.ndarray, ref) -> np.ndarray:
    """Re-order absolute-modal marginals ``(k, 4)`` into the logical frame of ``ref``."""
    perm = modal_permutation(ref)
    return np.take_along_axis(np.asarray(marginals, float), perm, axis=1)


def _orthogonal_1q(qc, o: np.ndarray, qubit: int) -> None:
    """Real 2x2 orthogonal matrix as (Z) then Ry."""
    if np.linalg.det(o) < 0:
        qc.z(qubit)
        o = o @ np.diag([1.0, -1.0])
    phi = float(np.arctan2(o[1, 0], o[0, 0]))
    if abs(phi) > 1e-12:
        qc.ry(2.0 * phi, qubit)


def schmidt_mode_prep(qc, q0: int, q1: int, amps) -> None:
    """Prepare the real two-qubit state with amplitudes ``amps`` (codes 0..3 = ``|q0 q1>`` = 00, 10, 01, 11) from ``|00>`` with one CX."""
    q = np.asarray(amps, float)
    psi = np.array([[q[0], q[2]], [q[1], q[3]]])
    u, sv, vh = np.linalg.svd(psi)
    if sv[1] > 1e-9:
        qc.ry(2.0 * float(np.arctan2(sv[1], sv[0])), q0)
        qc.cx(q0, q1)
    _orthogonal_1q(qc, u, q0)
    _orthogonal_1q(qc, vh.T, q1)


@dataclass
class ProductDesign:
    """A product circuit: reference, line order and logical-frame amplitudes ``(k, 4)``."""

    ref: list[int]
    order: list[int]
    amplitudes: list[list[float]]

    @classmethod
    def from_marginals(cls, marginals: np.ndarray, ref=None, order=None) -> ProductDesign:
        """Design from absolute-modal marginals ``(k, 4)``; amplitudes are ``sqrt`` of the logical-frame marginals."""
        k = len(marginals)
        ref = [0] * k if ref is None else [int(r) for r in ref]
        order = list(range(k)) if order is None else [int(o) for o in order]
        lm = logical_marginals(marginals, ref)
        lm = lm / lm.sum(axis=1, keepdims=True)
        return cls(ref, order, np.sqrt(lm).tolist())

    @property
    def n_modes(self) -> int:
        return len(self.ref)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> ProductDesign:
        return cls(**json.loads(text))


def build_product_circuit(design: ProductDesign, x_all: bool = False):
    """Circuit on ``2k`` qubits; ``x_all`` builds the readout-calibration circuit (X on every qubit)."""
    from qiskit import QuantumCircuit

    k = design.n_modes
    qc = QuantumCircuit(2 * k)
    if x_all:
        qc.x(range(2 * k))
        return qc
    pos = positions(k, design.order)
    for m in range(k):
        schmidt_mode_prep(qc, 2 * int(pos[m]), 2 * int(pos[m]) + 1, np.asarray(design.amplitudes[m]))
    return qc


def product_probabilities(design: ProductDesign) -> np.ndarray:
    """Exact absolute-modal probabilities ``(k, 4)`` of the product state (the target marginals)."""
    a2 = np.asarray(design.amplitudes) ** 2
    perm = modal_permutation(design.ref)
    out = np.zeros_like(a2)
    for m in range(len(a2)):
        out[m, perm[m]] = a2[m]
    return out
