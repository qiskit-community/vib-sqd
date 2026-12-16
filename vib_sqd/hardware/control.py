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

"""Hardware noise-only control circuits: the routed circuit of a reference with the SAME two-qubit gates and the same reset-verification wrapper, whose ideal output is the reference state.

Why: a hardware sample of the sampling circuit mixes the content of the circuit with device noise (reset leaks, gate errors, readout flips).  The emulated circuit and the emulated noise-only
control (reference configuration + the same flips) were statistically indistinguishable; the hardware control measures the device
noise of the real gate sequence directly, so that a hardware circuit contribution can be separated from it.

Construction (on the ROUTED ISA circuit, no re-transpilation, so qubits, line, CZ sequence, layers and idle times are those of the real circuit):

* every ``cz`` is kept in place (``cz`` acts on a computational basis state as a phase only);
* between two two-qubit gates (and between the ``cinit`` measurement / the ``cdata`` measurement and the neighbouring gates) the single-qubit run of a qubit is replaced by
  ``sx`` / ``x`` gates that leave a computational basis state: the number of ``sx`` of the run is kept (one is added when it is odd), ``rz`` (virtual, noiseless, no duration) are dropped,
  so every pair of ``sx`` is one ``x`` (``sx sx = x``) and the qubit is in a basis state in front of every ``cz``;
* the bit flips of the run are tracked and undone with an ``x`` in front of the ``cdata`` measurement, so the ideal output is ``cinit = 0`` and ``cdata = 0...0`` = the reference configuration in
  the logical frame of the circuit, for every reference.

The control is a Clifford circuit (``cz``, ``sx``, ``x``), simulated exactly by the stabilizer method (:func:`ideal_output_check`) at any width.  What it does NOT reproduce: the content of the
single-qubit rotations (virtual ``rz`` angles and the sx counts of the real gates; a few percent of the single-qubit gate time) and the part of the real circuit where a qubit is in superposition or
in |1> (T1 decay acts on |1> in the real circuit; in the control the qubits are mostly in |0>, with a short |1> after each ``sx sx`` pair).  The control therefore measures the noise of the real
two-qubit gate sequence (CZ errors, crosstalk, idle dephasing under DD, readout, reset leaks) on the same physical qubits; any difference of its flip statistics from the circuit's, beyond
the weight the circuit puts on non-reference configurations, is a limitation of the control, not evidence for or against a circuit contribution.
"""
from __future__ import annotations

from qiskit import QuantumCircuit

def control_from_isa(isa: QuantumCircuit) -> QuantumCircuit:
    """Control circuit of a routed, reset-verified ISA circuit (registers ``cinit`` and ``cdata``); see the module docstring.

    The routed circuit is processed per PHYSICAL qubit in program order (a routed circuit places the ``cinit`` measurement of a logical qubit on whichever physical qubit holds it when the
    router emits it, so there is no fixed "ansatz window" per physical qubit): every maximal run of single-qubit gates is rewritten, and in front of every measurement the bit flips of the
    qubit are undone, so that every measurement of the control reads 0."""
    nq = isa.num_qubits
    out = isa.copy_empty_like()
    n_sx = [0] * nq
    n_x = [0] * nq
    flip = [0] * nq             # parity of the bit flips applied to the qubit so far (the qubit is in a basis state between runs)
    carry = [0]                 # sx added (+) / removed (-) so far: odd runs are rounded up or down alternately so that the total sx count of the circuit is kept

    def flush(q):
        n = n_sx[q]
        if n & 1:
            k = n + 1 if carry[0] <= 0 else n - 1
            carry[0] += k - n
        else:
            k = n
        for _ in range(k):
            out.sx(q)
        flip[q] = (flip[q] + k // 2 + n_x[q]) & 1
        for _ in range(n_x[q]):
            out.x(q)
        n_sx[q] = n_x[q] = 0

    for inst in isa.data:
        op, qs = inst.operation, [isa.find_bit(q).index for q in inst.qubits]
        name = op.name
        if name in ("measure", "barrier"):
            for q in qs:
                flush(q)
                if name == "measure" and flip[q]:
                    out.x(q)
                    flip[q] = 0
            out.append(op, inst.qubits, inst.clbits)
        elif name == "cz":
            for q in qs:
                flush(q)
            out.append(op, inst.qubits, inst.clbits)
        elif name == "reset":
            for q in qs:
                n_sx[q] = n_x[q] = 0
                flip[q] = 0
            out.append(op, inst.qubits, inst.clbits)
        elif name == "sx":
            n_sx[qs[0]] += 1
        elif name == "x":
            n_x[qs[0]] += 1
        elif name in ("rz", "id"):
            pass                # virtual / identity: dropped
        else:
            raise ValueError(f"control_from_isa: unsupported operation {name}")
    for q in range(nq):         # runs after the last measurement (none in the production wrapper)
        flush(q)
    out.metadata = dict(isa.metadata or {}, control=True)
    return out


def gate_counts(qc: QuantumCircuit) -> dict:
    ops = qc.count_ops()
    return {"cz": int(ops.get("cz", 0)), "sx": int(ops.get("sx", 0)), "x": int(ops.get("x", 0)), "rz": int(ops.get("rz", 0)),
            "depth": int(qc.depth()), "depth_2q": int(qc.depth(filter_function=lambda i: i.operation.num_qubits == 2))}


def ideal_output_check(ctl: QuantumCircuit, shots: int = 64, seed: int = 1) -> dict:
    """Exact (stabilizer) simulation of a control circuit: ``{'ok', 'cinit_ones', 'cdata_ones', 'shots'}``; the ideal output must be all zeros in both registers."""
    from qiskit_aer import AerSimulator

    sim = AerSimulator(method="stabilizer", seed_simulator=seed)
    res = sim.run(ctl, shots=shots).result().get_counts()
    bad_cdata = bad_cinit = 0
    for k, v in res.items():
        parts = k.split()                     # "cdata cinit" (registers in reverse order)
        d, i = parts[0], parts[1]
        bad_cdata += v * ("1" in d)
        bad_cinit += v * ("1" in i)
    return {"ok": bad_cdata == 0 and bad_cinit == 0, "cdata_ones": int(bad_cdata), "cinit_ones": int(bad_cinit), "shots": int(shots)}
