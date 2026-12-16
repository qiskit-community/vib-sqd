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

"""NWChem input generation and output parsing for displaced-geometry single points.

Only plain text is produced and read: nothing here runs NWChem. A single-point input
asks for the DFT energy, the analytic dipole moment and (optionally) the linear-response
polarizability tensor in one ``property`` task; the parsers return the last occurrence in
an output file. Run the generated inputs with, e.g., ``mpirun -np 8 nwchem job.nw > job.out``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

_F = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?"
#: order of the six independent polarizability components
POL_COMPONENTS = ("xx", "yy", "zz", "xy", "xz", "yz")
_POL_IDX = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _f(tok: str) -> float:
    return float(tok.replace("D", "E").replace("d", "e"))


@dataclass(frozen=True)
class TheoryLevel:
    """Electronic-structure settings (default: B3LYP/aug-cc-pVDZ)."""

    xc: str = "b3lyp"
    basis: str = "aug-cc-pvdz"
    grid: str = "xfine"
    energy_conv: float = 1e-10
    density_conv: float = 1e-9
    memory: str = ""
    extra_dft: tuple[str, ...] = field(default_factory=tuple)

    def describe(self) -> str:
        return f"DFT/{self.xc.upper()}/{self.basis}"


@dataclass(frozen=True)
class PolarizabilitySpec:
    """Linear-response polarizability request (``frequency_au = 0``: static)."""

    frequency_au: float = 0.0
    cphf_thresh: float = 1e-8
    cphf_maxiter: int = 100


def single_point_input(
    symbols,
    coords_angstrom,
    level: TheoryLevel = TheoryLevel(),
    name: str = "sp",
    charge: int = 0,
    polarizability: PolarizabilitySpec | None = None,
) -> str:
    """Input text for energy + dipole (+ polarizability) at one geometry (closed shell, C1, no re-orientation)."""
    xyz = np.asarray(coords_angstrom, float)
    rows = "\n".join(f" {s:2s} {x:18.12f} {y:18.12f} {z:18.12f}" for s, (x, y, z) in zip(symbols, xyz))
    lines = [f"start {name}", "echo"]
    if level.memory:
        lines.append(f"memory {level.memory}")
    lines += [
        f"charge {charge}",
        f"geometry units angstrom noautoz nocenter noautosym\n{rows}\n symmetry c1\nend",
        "basis spherical",
        f" * library {level.basis}",
        "end",
        "dft",
        f" xc {level.xc}",
        f" grid {level.grid}",
        f" convergence energy {level.energy_conv:.0e} density {level.density_conv:.0e}",
        *[f" {x}" for x in level.extra_dft],
        "end",
    ]
    if polarizability is not None:
        lines.append(f"set cphf:maxiter {polarizability.cphf_maxiter}")
    lines += ["property", " dipole", " center com"]
    if polarizability is not None:
        lines += [f" response 1 {polarizability.frequency_au:.10f}", f" convergence {polarizability.cphf_thresh:.0e}"]
    lines += ["end", "task dft property", ""]
    return "\n".join(lines)


def parse_total_energy(text: str) -> float:
    """Last ``Total DFT energy`` (hartree)."""
    vals = re.findall(rf"Total DFT energy\s*=\s*({_F})", text)
    if not vals:
        raise ValueError("no total DFT energy found in output")
    return _f(vals[-1])


def parse_dipole(text: str) -> np.ndarray:
    """Last dipole moment vector in atomic units (the ``A.U.`` block with ``DMX/DMY/DMZ`` rows)."""
    lines = text.splitlines()
    heads = [i for i, ln in enumerate(lines) if re.match(r"\s*Dipole moment\s+" + _F + r"\s+A\.U\.", ln)]
    for i in reversed(heads):
        vec = []
        for ln in lines[i + 1:i + 8]:
            m = re.match(rf"\s*DM([XYZ])\s+({_F})\s+DM[XYZ]EFC", ln)
            if m:
                vec.append(_f(m.group(2)))
        if len(vec) == 3:
            return np.array(vec)
    raise ValueError("no dipole block with DMX/DMY/DMZ found (missing 'task dft property'?)")


def parse_polarizability(text: str) -> np.ndarray:
    """Last real linear-response polarizability tensor ``(3, 3)`` in atomic units."""
    lines = text.splitlines()
    head = re.compile(r"^\s*(?:DFT|SCF|HF)?\s*Linear Response polarizability\s*/\s*au")
    idx = [i for i, ln in enumerate(lines) if head.match(ln)]
    if not idx:
        raise ValueError("no 'Linear Response polarizability' block found")
    rows = []
    for ln in lines[idx[-1] + 1:idx[-1] + 12]:
        m = re.match(rf"\s*([XYZ])\s+({_F})\s+({_F})\s+({_F})\s*$", ln)
        if m:
            rows.append([_f(m.group(k)) for k in (2, 3, 4)])
    if len(rows) != 3:
        raise ValueError("polarizability heading not followed by a 3x3 table")
    return np.array(rows)


def symmetric_components(tensor: np.ndarray) -> np.ndarray:
    """Six independent components ``(xx, yy, zz, xy, xz, yz)`` of the symmetrised tensor."""
    t = 0.5 * (np.asarray(tensor, float) + np.asarray(tensor, float).T)
    return np.array([t[i, j] for i, j in _POL_IDX])


def parse_single_point(text: str, polarizability: bool = False) -> dict:
    """Energy, dipole and optionally the polarizability components of one output file."""
    out = {"energy": parse_total_energy(text), "dipole": parse_dipole(text)}
    if polarizability:
        out["polarizability"] = symmetric_components(parse_polarizability(text))
    return out


def format_single_point_output(energy: float, dipole, polarizability=None) -> str:
    """Minimal NWChem-style output text (the lines :func:`parse_single_point` reads).

    Used to generate fixtures and in the tutorials to emulate the program without running it.
    """
    d = np.asarray(dipole, float)
    lines = [f"         Total DFT energy =     {energy:.12f}", ""]
    lines.append(f"   Dipole moment {np.linalg.norm(d):15.10f} A.U.")
    for k, c in enumerate("XYZ"):
        lines.append(f"             DM{c}  {d[k]:15.10f}   DM{c}EFC  {0.0:12.8f}")
    if polarizability is not None:
        t = np.asarray(polarizability, float)
        lines += ["", " DFT Linear Response polarizability / au", " Frequency  =       0.0000000 / au",
                  "              X              Y              Z", " " + "-" * 47]
        for k, c in enumerate("XYZ"):
            lines.append(f" {c}   {t[k, 0]:14.7f} {t[k, 1]:14.7f} {t[k, 2]:14.7f}")
    return "\n".join(lines) + "\n"
