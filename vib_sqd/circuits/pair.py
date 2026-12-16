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

"""Pair circuit: the product circuit plus exact joint blocks for strongly correlated mode pairs.

Two modes placed on adjacent line positions (four consecutive qubits) are prepared in the exact
joint table ``P(l_i, l_j)`` of a classical reference (real amplitudes, ``StatePreparation``);
all other modes keep their Schmidt blocks. Pairs are selected greedily by mutual information
between adjacent modes of the line.
"""

from __future__ import annotations

import numpy as np

from vib_sqd.encoding.binary import modal_permutation, positions

from .binary_product import ProductDesign, schmidt_mode_prep


def joint_table(configs: np.ndarray, weights: np.ndarray, i: int, j: int, n_modals: int = 4) -> np.ndarray:
    """Joint probability table ``P[a, b]`` of the modals of modes ``i`` and ``j``."""
    c = np.asarray(configs, dtype=np.int64)
    w = np.asarray(weights, float)
    w = w / w.sum()
    t = np.zeros((n_modals, n_modals))
    np.add.at(t, (c[:, i], c[:, j]), w)
    return t


def mutual_information(table: np.ndarray) -> float:
    """Mutual information (nats) of a joint probability table."""
    p = np.asarray(table, float)
    pi, pj = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float(np.sum(p[nz] * np.log(p[nz] / (pi @ pj)[nz])))


def select_pairs(configs: np.ndarray, weights: np.ndarray, order, n_pairs: int, n_modals: int = 4) -> list[tuple[int, int]]:
    """Greedy non-overlapping pairs of modes adjacent in ``order`` with the largest mutual information."""
    cand = []
    for a in range(len(order) - 1):
        i, j = int(order[a]), int(order[a + 1])
        cand.append((mutual_information(joint_table(configs, weights, i, j, n_modals)), i, j))
    cand.sort(reverse=True)
    used: set[int] = set()
    out = []
    for _, i, j in cand:
        if len(out) == n_pairs:
            break
        if i in used or j in used:
            continue
        out.append((i, j))
        used |= {i, j}
    return out


class PairDesign(ProductDesign):
    """A product design with joint blocks ``blocks = [(i, j, amps16)]`` (``amps16[l_i + 4 l_j]``, logical frame)."""

    def __init__(self, ref, order, amplitudes, blocks=None):
        super().__init__(list(ref), list(order), amplitudes)
        self.blocks = [] if blocks is None else [(int(i), int(j), list(map(float, a))) for i, j, a in blocks]

    @classmethod
    def from_reference(cls, marginals: np.ndarray, configs: np.ndarray, weights: np.ndarray, n_pairs: int, ref=None, order=None) -> PairDesign:
        """Product design from ``marginals`` plus ``n_pairs`` joint blocks from the weighted ``configs``."""
        base = ProductDesign.from_marginals(marginals, ref, order)
        perm = modal_permutation(base.ref)
        blocks = []
        for i, j in select_pairs(configs, weights, base.order, n_pairs):
            t = joint_table(configs, weights, i, j) + 1e-12  # absolute-modal table
            logical = t[np.ix_(perm[i], perm[j])]  # logical[l_i, l_j] = t[perm_i[l_i], perm_j[l_j]]
            amps = np.sqrt(logical / logical.sum())
            blocks.append((i, j, [float(amps[a, b]) for b in range(4) for a in range(4)]))  # index a + 4 b
        return cls(base.ref, base.order, base.amplitudes, blocks)

    def block_probabilities(self, i: int, j: int) -> np.ndarray:
        """Exact absolute-modal joint table ``P[a_i, a_j]`` of a block."""
        for bi, bj, amps in self.blocks:
            if (bi, bj) == (i, j):
                perm = modal_permutation(self.ref)
                p = (np.asarray(amps) ** 2).reshape(4, 4).T  # [l_i, l_j]
                out = np.zeros((4, 4))
                out[np.ix_(perm[i], perm[j])] = p
                return out
        raise KeyError((i, j))


def build_pair_circuit(design: PairDesign):
    """Circuit on ``2k`` qubits with the joint blocks and Schmidt blocks of the remaining modes."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation

    k = design.n_modes
    pos = positions(k, design.order)
    qc = QuantumCircuit(2 * k)
    in_block = set()
    for i, j, amps in design.blocks:
        lo, hi = (i, j) if pos[i] < pos[j] else (j, i)
        if pos[hi] != pos[lo] + 1:
            raise ValueError(f"modes {i}, {j} are not adjacent on the line")
        a = np.asarray(amps, float).reshape(4, 4)  # [l_j, l_i] with index l_i + 4 l_j
        if lo != i:
            a = a.T  # the lower line position must hold the low index
        qs = [2 * int(pos[lo]), 2 * int(pos[lo]) + 1, 2 * int(pos[hi]), 2 * int(pos[hi]) + 1]
        qc.append(StatePreparation(a.ravel() / np.linalg.norm(a)), qs)
        in_block |= {i, j}
    for m in range(k):
        if m not in in_block:
            schmidt_mode_prep(qc, 2 * int(pos[m]), 2 * int(pos[m]) + 1, np.asarray(design.amplitudes[m]))
    return qc


def count_two_qubit_gates(qc, line: bool = True, seed: int = 11) -> dict:
    """Compile to ``{cz, sx, rz, x}`` (on a line of ``qc.num_qubits`` if ``line``) and count gates."""
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap

    cmap = CouplingMap.from_line(qc.num_qubits) if line else None
    t = transpile(qc, basis_gates=["cz", "sx", "rz", "x"], coupling_map=cmap, optimization_level=1, seed_transpiler=seed)
    ops = t.count_ops()
    return {"cz": int(ops.get("cz", 0)), "depth": int(t.depth()), "n_qubits": qc.num_qubits}
