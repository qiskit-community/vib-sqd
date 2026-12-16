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

"""Operator packs: the sum-of-products Hamiltonian and property operators of one system.

A pack stores everything the subspace workflow needs: operator terms ``(coef, {mode: matrix})``
for the Hamiltonian and for the three dipole components (and optionally six polarizability
components), the modal rotations and the harmonic frequencies. It is written as one
compressed ``.npz`` file; matrices can be stored in single precision to save space.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

Terms = list[tuple[float, dict[int, np.ndarray]]]


def _pack_terms(terms: Terms, dtype) -> dict[str, np.ndarray]:
    coef = np.array([c for c, _ in terms], dtype=np.float64)
    n_act = np.array([len(o) for _, o in terms], dtype=np.int16)
    modes = np.array([m for _, o in terms for m in sorted(o)], dtype=np.int16)
    mats = [np.asarray(o[m]) for _, o in terms for m in sorted(o)]
    size = mats[0].shape[0] if mats else 0
    flat = np.array(mats, dtype=dtype).reshape(len(mats), size, size) if mats else np.zeros((0, 0, 0), dtype)
    return {"coef": coef, "n_act": n_act, "modes": modes, "mats": flat}


def _unpack_terms(d: dict[str, np.ndarray]) -> Terms:
    out: Terms = []
    pos = 0
    for c, n in zip(d["coef"], d["n_act"]):
        ops = {int(d["modes"][pos + k]): d["mats"][pos + k].astype(np.float64) for k in range(int(n))}
        out.append((float(c), ops))
        pos += int(n)
    return out


@dataclass
class OperatorPack:
    """Operator pack of one system (see module docstring)."""

    hamiltonian: Terms
    omega_cm: np.ndarray
    modals: list[np.ndarray]
    dipole: list[Terms] = field(default_factory=list)
    polarizability: list[Terms] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def n_modes(self) -> int:
        return len(self.omega_cm)

    @property
    def n_modals(self) -> int:
        return int(self.modals[0].shape[0])

    def save(self, path, single_precision: bool = False) -> None:
        import json

        dt = np.float32 if single_precision else np.float64
        arrays: dict[str, np.ndarray] = {"omega_cm": np.asarray(self.omega_cm), "modals": np.stack(self.modals).astype(dt),
                                         "meta": np.array(json.dumps({**self.meta, "labels": self.labels})),
                                         "n_dipole": np.array(len(self.dipole)), "n_pol": np.array(len(self.polarizability))}
        for name, terms in [("H", self.hamiltonian)] + [(f"D{i}", t) for i, t in enumerate(self.dipole)] + [(f"P{i}", t) for i, t in enumerate(self.polarizability)]:
            for k, v in _pack_terms(terms, dt).items():
                arrays[f"{name}_{k}"] = v
        np.savez_compressed(Path(path), **arrays)

    @classmethod
    def load(cls, path) -> OperatorPack:
        import json

        z = np.load(Path(path), allow_pickle=False)

        def terms(name):
            return _unpack_terms({k: z[f"{name}_{k}"] for k in ("coef", "n_act", "modes", "mats")})

        meta = json.loads(str(z["meta"]))
        labels = meta.pop("labels", [])
        return cls(terms("H"), z["omega_cm"], [m.astype(np.float64) for m in z["modals"]],
                   [terms(f"D{i}") for i in range(int(z["n_dipole"]))], [terms(f"P{i}") for i in range(int(z["n_pol"]))], labels, meta)
