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

"""Reset verification wrapper: reset every qubit, measure it into ``cinit``, run the circuit, measure into ``cdata``.

Shots whose ``cinit`` register is not all zero started from a mis-reset qubit and are discarded
afterwards (post-selection, see :mod:`vib_sqd.hardware.postprocess`).
"""

from __future__ import annotations


def with_reset_verification(circuit, barrier: bool = False):
    """Return the circuit wrapped with the ``cinit`` / ``cdata`` registers (width ``n``, registers ``n`` each)."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    n = circuit.num_qubits
    base = circuit.remove_final_measurements(inplace=False)
    qr = QuantumRegister(n, "q")
    qc = QuantumCircuit(qr, ClassicalRegister(n, "cinit"), ClassicalRegister(n, "cdata"))
    for i in range(n):
        qc.reset(qr[i])
    qc.measure(qr, qc.cregs[0])
    if barrier:
        qc.barrier()
    qc.compose(base, qubits=list(range(n)), inplace=True)
    qc.measure(qr, qc.cregs[1])
    qc.metadata = dict(circuit.metadata or {}, reset_verification=True)
    return qc
