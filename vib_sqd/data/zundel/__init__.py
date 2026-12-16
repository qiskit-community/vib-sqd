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

"""Small reproducibility data of the H5O2+ (Zundel cation) test system.

* ``zundel_h5o2plus_pack.npz`` - operator pack (Hamiltonian in 15 VSCF modal sets, dipole components),
  single precision, from the open PES60K surface (see the README next to this file).
* ``zundel_product_r00_sample.npz`` / ``zundel_product_r00_meta.json`` - 10,000 reset-verified shots of
  the 30-qubit binary-encoded product circuit of the ground-state reference, and their metadata.

The Bowman et al. HBB potential and dipole surface are not part of this repository.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parent


def pack_path() -> Path:
    return _DIR / "zundel_h5o2plus_pack.npz"


def load_pack():
    """The H5O2+ :class:`vib_sqd.pes.pack.OperatorPack`."""
    from vib_sqd.pes.pack import OperatorPack

    return OperatorPack.load(pack_path())


def load_hardware_sample() -> tuple[np.ndarray, np.ndarray, dict]:
    """``(bits (D, 30) uint8, counts (D,), metadata)`` of the reset-verified product-circuit sample.

    Row ``i`` of ``bits`` occurs ``counts[i]`` times among the 10,000 shots; character/column ``q`` is qubit ``q``.
    """
    z = np.load(_DIR / "zundel_product_r00_sample.npz")
    bits = np.unpackbits(z["packed_bits"], axis=1)[:, : int(z["n_bits"])]
    meta = json.loads((_DIR / "zundel_product_r00_meta.json").read_text())
    return bits, z["counts"], meta
