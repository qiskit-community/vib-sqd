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

"""Dry-run-first submission wrapper for reset-verified sampling on IBM Quantum hardware.

``prepare`` is pure compilation (optionally against a fake backend): it wraps the circuits with the
reset verification, transpiles them to the backend and returns the ISA circuits with their gate
counts. ``submit`` refuses to contact hardware unless ``execute=True`` is passed explicitly; otherwise
it returns the plan only. Credentials are never read here: create the backend yourself, e.g.

>>> from qiskit_ibm_runtime import QiskitRuntimeService
>>> backend = QiskitRuntimeService().backend("ibm_<name>")   # uses your saved account  # doctest: +SKIP
"""

from __future__ import annotations

from vib_sqd.circuits.reset_verify import with_reset_verification


def prepare(circuits, backend, line: list[int] | None = None, optimization_level: int = 3, seed: int = 7, barrier: bool = False) -> dict:
    """Wrap, route and compile ``circuits`` for ``backend``; returns ``{"isa", "line", "resources"}``.

    ``line`` is the list of physical qubits for the logical line (default: ``choose_best_connected_line``
    from :mod:`vib_sqd.hardware.transpilation`).
    """
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    n = circuits[0].num_qubits
    if line is None:
        from vib_sqd.hardware.transpilation import choose_best_connected_line

        line = list(choose_best_connected_line(backend, logical_width=n))
    wrapped = [with_reset_verification(c, barrier=barrier) for c in circuits]
    pm = generate_preset_pass_manager(target=backend.target, optimization_level=optimization_level, initial_layout=line, seed_transpiler=seed)
    isa = [pm.run(c) for c in wrapped]
    res = []
    for c in isa:
        ops = c.count_ops()
        res.append({"cz": int(ops.get("cz", 0)), "depth": int(c.depth()), "n_qubits": int(n)})
    return {"isa": isa, "line": line, "resources": res}


def submit(isa_circuits, backend, shots: int, execute: bool = False, use_batch: bool = True, dd: bool = False, twirling: bool = False) -> dict:
    """Submit ISA circuits as a SamplerV2 batch, **only if** ``execute=True``.

    With the default ``execute=False`` nothing is sent: the returned dictionary describes what would be
    submitted. Dynamical decoupling and twirling default to off (the validated configuration).
    """
    info = {"executed": False, "n_circuits": len(isa_circuits), "shots": int(shots), "backend": getattr(backend, "name", str(backend)),
            "mode": "batch" if use_batch else "job", "dd": dd, "twirling": twirling}
    if not execute:
        return info
    from qiskit_ibm_runtime import Batch
    from qiskit_ibm_runtime import SamplerV2 as Sampler

    from vib_sqd.hardware.suppression import RuntimeSuppressionConfig, apply_sampler_suppression_options

    handle = Batch(backend=backend) if use_batch else None
    sampler = Sampler(mode=handle if handle is not None else backend)
    apply_sampler_suppression_options(sampler, RuntimeSuppressionConfig(enable_dd=dd, enable_pauli_twirling=twirling))
    job = sampler.run([(c, None, int(shots)) for c in isa_circuits])
    info.update(executed=True, job_id=job.job_id())
    return info
