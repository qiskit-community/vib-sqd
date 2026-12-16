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

"""Regenerate ``fixtures/nwchem_outputs.tar.gz`` (emulated NWChem outputs of displaced water geometries).

Usage: ``python make_fixtures.py``. Needs ``vib_sqd`` importable; run from this directory.
"""

import io
import tarfile
from pathlib import Path

import numpy as np

import toy_water as tw
from vib_sqd.pes import nwchem
from vib_sqd.pes.nmode import mode_subsets
from vib_sqd.pes.normal_modes import harmonic_normal_modes

NODES = np.arange(-3.0, 4.0)  # reduced-coordinate grid (dimensionless), the cut point 0 included
ORDER = 3
N_RANDOM = 80
SEED = 2026


def grid_points(n_modes: int) -> list[tuple[str, np.ndarray]]:
    pts = []
    for sub in mode_subsets(n_modes, ORDER):
        mesh = np.stack(np.meshgrid(*([NODES] * len(sub)), indexing="ij"), axis=-1).reshape(-1, len(sub))
        for row in mesh:
            if not np.any(row == 0.0):
                q = np.zeros(n_modes)
                q[list(sub)] = row
                pts.append(("g_" + "_".join(f"{int(v):+d}" for v in q), q))
    pts.insert(0, ("g_ref", np.zeros(n_modes)))
    return pts


def main():
    nm = harmonic_normal_modes(tw.MASSES_AMU, tw.X0_BOHR, tw.numerical_hessian())
    rng = np.random.default_rng(SEED)
    named = grid_points(nm.n_modes)
    named += [(f"r_{i:03d}", rng.uniform(-2.5, 2.5, nm.n_modes)) for i in range(N_RANDOM)]
    out = Path(__file__).parent / "fixtures"
    out.mkdir(exist_ok=True)
    with tarfile.open(out / "nwchem_outputs.tar.gz", "w:gz") as tar:
        def add(name, text):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            tar.addfile(info, io.BytesIO(data))

        for name, q in named:
            x = nm.displaced(q)
            add(f"{name}.out", nwchem.format_single_point_output(tw.energy(x), tw.dipole(x), tw.polarizability(x)))
        buf = io.StringIO()
        np.savetxt(buf, tw.numerical_hessian(), fmt="%.12e")
        add("hessian.txt", buf.getvalue())
        buf = io.StringIO()  # reduced coordinates of the random (held-out) geometries
        np.savetxt(buf, np.array([q for n, q in named if n.startswith("r_")]), fmt="%.10f")
        add("random_q.txt", buf.getvalue())
    print(len(named), "outputs written")


if __name__ == "__main__":
    main()
