"""Generate, and collect, the NWChem displaced-geometry jobs of the PES tutorial (water, B3LYP/aug-cc-pVDZ).

Three steps, all plain text in and out (the NWChem runs themselves are done by ``run_dft_jobs.sbatch`` or by hand):

``prepare DIR``  writes ``DIR/optfreq/input.nw`` (optimisation + frequencies; the latter writes ``optfreq.hess``);
``grid DIR``     reads the optimised geometry and Hessian, computes normal modes and writes one input per displaced
                 geometry (``DIR/jobs/<name>/input.nw``) plus ``points.json``: the n-mode grid (7 nodes per mode,
                 orders 1-3, i.e. 343 points) and 40 random held-out points;
``collect DIR OUT`` parses the finished outputs (``DIR/jobs/<name>/output.out``) into ``OUT/dft_results.json``
                 (energy, dipole, polarizability, reduced coordinates), ``OUT/optfreq_hessian.txt`` and ``OUT/water_opt.xyz``.
"""

import json
import sys
from pathlib import Path

import numpy as np

from vib_sqd.pes import nwchem
from vib_sqd.pes.nmode import mode_subsets
from vib_sqd.pes.normal_modes import ANGSTROM_TO_BOHR, harmonic_normal_modes

SYMBOLS = ["O", "H", "H"]
MASSES_AMU = np.array([15.9949146, 1.00782503, 1.00782503])
START_ANGSTROM = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
LEVEL = nwchem.TheoryLevel(xc="b3lyp", basis="aug-cc-pvdz", grid="xfine")
POL = nwchem.PolarizabilitySpec(frequency_au=0.0, cphf_thresh=1e-8)
NODES = np.arange(-3.0, 4.0)
ORDER = 3
N_RANDOM = 40
SEED = 2026


def point_name(q) -> str:
    return "g_ref" if not np.any(q) else "g_" + "_".join(f"{int(v):+d}" for v in q)


def prepare(d: Path):
    (d / "optfreq").mkdir(parents=True, exist_ok=True)
    (d / "optfreq" / "input.nw").write_text(nwchem.optimize_frequency_input(SYMBOLS, START_ANGSTROM, LEVEL, name="optfreq"))


def grid(d: Path):
    text = (d / "optfreq" / "output.out").read_text()
    sym, xyz = nwchem.parse_final_geometry(text)
    hess = nwchem.read_hessian((d / "optfreq" / "optfreq.hess").read_text(), len(sym))
    modes = harmonic_normal_modes(MASSES_AMU, xyz * ANGSTROM_TO_BOHR, hess)
    rng = np.random.default_rng(SEED)
    pts = {}
    for sub in mode_subsets(modes.n_modes, ORDER):
        mesh = np.stack(np.meshgrid(*([NODES] * len(sub)), indexing="ij"), axis=-1).reshape(-1, len(sub))
        for row in mesh:
            q = np.zeros(modes.n_modes)
            q[list(sub)] = row
            pts[point_name(q)] = q
    pts = {"g_ref": np.zeros(modes.n_modes), **pts}
    for i in range(N_RANDOM):
        pts[f"r_{i:03d}"] = rng.uniform(-2.5, 2.5, modes.n_modes)
    for name, q in pts.items():
        (d / "jobs" / name).mkdir(parents=True, exist_ok=True)
        geom = modes.displaced(q) / ANGSTROM_TO_BOHR
        (d / "jobs" / name / "input.nw").write_text(nwchem.single_point_input(sym, geom, LEVEL, name="sp", polarizability=POL))
    (d / "points.json").write_text(json.dumps({k: v.tolist() for k, v in pts.items()}))
    (d / "list.txt").write_text("\n".join(str(d / "jobs" / n) for n in pts) + "\n")
    print(len(pts), "points; omega (cm-1):", modes.omega_cm.round(1))


def collect(d: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    pts = json.loads((d / "points.json").read_text())
    res = {}
    for name, q in pts.items():
        r = nwchem.parse_single_point((d / "jobs" / name / "output.out").read_text(), polarizability=True)
        res[name] = {"q": q, "energy": r["energy"], "dipole": r["dipole"].tolist(), "polarizability": r["polarizability"].tolist()}
    (out / "dft_results.json").write_text(json.dumps(res))
    text = (d / "optfreq" / "output.out").read_text()
    sym, xyz = nwchem.parse_final_geometry(text)
    hess = nwchem.read_hessian((d / "optfreq" / "optfreq.hess").read_text(), len(sym))
    np.savetxt(out / "optfreq_hessian.txt", hess, fmt="%.12e")
    (out / "water_opt.xyz").write_text(f"{len(sym)}\noptimised B3LYP/aug-cc-pVDZ (angstrom)\n" + "\n".join(f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in zip(sym, xyz)) + "\n")
    print(len(res), "results written to", out)


if __name__ == "__main__":
    cmd, root = sys.argv[1], Path(sys.argv[2])
    {"prepare": lambda: prepare(root), "grid": lambda: grid(root), "collect": lambda: collect(root, Path(sys.argv[3]))}[cmd]()
