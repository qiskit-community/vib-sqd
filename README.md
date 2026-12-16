<div align="left">

  [![License](https://img.shields.io/github/license/qiskit-community/vib-sqd.svg)](https://opensource.org/licenses/Apache-2.0)

</div>

# vib-sqd

> [!NOTE]
> This repository is under active development and the code here should not be considered stable. This is not an officially supported IBM Quantum software.

> [!NOTE]
> This repository contains research code related to the following paper:
>
> Title: Vibrational Sample-Based Quantum Diagonalization with Unitary-Cluster-Jastrow Ansätze on IBM QPUs
>
> Authors: Kunal Kumar, Erik Lötstedt, Yuri Kobayashi, Seiji Yunoki
>
> arXiv: https://arxiv.org/abs/2610.09532

A Qiskit-native workflow for vibrational-state simulation with sample-based
quantum diagonalization (SQD). It takes a molecular force field (from
MidasCpp, or anything that can produce a MidasCpp `.mop` operator file —
Gaussian, ORCA, Molpro), extracts classical vibrational coupled-cluster (VCC)
amplitudes, uses them to warm-start a family of one-hot ansätze (UVCCSD,
VLUCJ, VIm-uCJ, Vg-uCJ, CHC), samples the resulting circuits — on a noiseless
simulator or real IBM Quantum hardware — and recovers the ground- or
excited-state energy with a self-consistent subspace-diagonalization
recovery loop.

## Overview

The workflow mirrors the structure of other Qiskit SQD examples:

1. build a Hamiltonian from a classical force field
2. prepare a warm-started circuit family
3. sample bitstrings (simulator or real hardware)
4. recover physically valid one-hot configurations and grow the sampled subspace
5. project the Hamiltonian into that subspace and diagonalize classically
6. compare against the classical VCC reference

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — the package's layer map
- [`docs/hardware_tutorial.md`](docs/hardware_tutorial.md) — the real-hardware submission path
- [`docs/nwchem_installation.md`](docs/nwchem_installation.md) — installing NWChem (PES workflow)
- [`docs/midascpp_installation.md`](docs/midascpp_installation.md) — building MidasCpp

## Installation

```bash
# Minimal install (simulator path only)
pip install -e .

# With the real-hardware path (qiskit-ibm-runtime)
pip install -e ".[hardware]"

# Full developer install
pip install -e ".[dev,hardware]"
```

## Getting started

Five worked, verified tutorials in [`examples/`](examples/README.md) — start
with [`examples/ground_state_tutorial/`](examples/ground_state_tutorial/README.md):

```bash
pip install -e ".[hardware,dev]"
cd examples/drivers
python run_h2o_sweep.py --modals 4 --basis modal --sim       # noiseless simulator, no QPU time
python run_h2o_sweep.py --modals 4 --basis modal --dry-run   # circuit cost preview, no QPU time
                                                                # (needs QISKIT_IBM_TOKEN/QISKIT_IBM_INSTANCE
                                                                #  to transpile against real calibration data)
```

**NWChem (optional external dependency).** The PES workflow (`vib_sqd.pes`) writes NWChem inputs and parses outputs; NWChem is only
needed to generate new electronic-structure data, not to run the tutorials or tests. Install it with
`conda install -c conda-forge nwchem` (or `conda env create -f environment.yml`); other routes, MPI notes, `NWCHEM_BASIS_LIBRARY`,
licence (ECL-2.0) and citation are in [`docs/nwchem_installation.md`](docs/nwchem_installation.md).

MidasCpp is a separate C++ program, distributed under its own license (see
[`docs/midascpp_installation.md`](docs/midascpp_installation.md#license)),
that this pipeline calls to solve the classical VCC equations; this
repository does not include a pure-Python alternative for that step. See
[`docs/midascpp_installation.md`](docs/midascpp_installation.md)
to build it, then point this package at your own install:

```bash
export MIDASCPP_BIN=/path/to/your/midascpp/release/bin/midascpp.x
export MIDAS_INSTALL_PREFIX=/path/to/your/midascpp/install
export MIDAS_INSTALL_DATADIR=/path/to/your/midascpp/install/data
```

## Data availability

`.mop` force-field inputs for seven systems (water, formaldehyde, CH$_2$ClF,
acetylene, ammonia, and a glycine cation active space) ship in
[`data/mop_files/`](data/mop_files/). A separate dataset — real-hardware job
ledgers, per-cell recovered energies, physical-qubit layouts, and timing for
every (molecule, modal count, basis, ansatz) setting studied — is archived on
Zenodo: **[10.5281/zenodo.23011464](https://doi.org/10.5281/zenodo.23011464)**.
This repository's own `--sim`/`--submit` runs reproduce the *method*; they do
not replay the archived numbers verbatim (hardware noise varies run to run).

## Ansätze

| Ansatz | Structure |
|---|---|
| **UVCCSD** | full unitary VCC singles-and-doubles |
| **VLUCJ** | diagonal-Jastrow-correlated, one-hot; shallowest of the five, but its correlator is provably inert on a one-hot reference (see [`examples/ansatz_physics_tutorial/`](examples/ansatz_physics_tutorial/README.md)) |
| **VIm-uCJ** | imaginary (anti-Hermitian) correlator — genuinely rotates amplitude onto the correlation tail |
| **Vg-uCJ** | fully complex correlator — adds independent relative-phase control, useful when multiple doubles interfere coherently |
| **CHC** | compact heuristic circuit: Givens singles blocks + a compact pair-correlation phase block |

## Spectra workflow with the binary encoding

Besides the one-hot ansatz family above, the package contains the tooling of a second paper (Kumar, Lötstedt, Kobayashi and
Yunoki, preprint in preparation; builds on arXiv:2610.09532): potential and property surfaces from displaced-geometry
calculations, binary-encoded (2 qubits per mode) product and pair circuits, reset-verified hardware sampling and the
subspace-based IR/Raman spectra.

| area | modules |
|---|---|
| surfaces | `vib_sqd.pes` (normal modes, n-mode expansion, sum of products, property fits, NWChem I/O, operator packs, VSCF) |
| circuits | `vib_sqd.circuits.{binary_product,pair,onehot_blocks,reset_verify}`, `vib_sqd.encoding.binary` |
| hardware | `vib_sqd.hardware.{sampling_plan,submit,postprocess,control}` (dry run by default) |
| subspace | `vib_sqd.sqd.{sparse_subspace,eigensolvers,selection,recovery,config_union}` |
| spectra | `vib_sqd.spectra` (IR km/mol, Raman invariants, block-Krylov strength function, broadening, overlap), `vib_sqd.analysis.{hole_guard,pool_statistics}` |

Two notebooks walk through it: [`examples/pes_from_scratch_tutorial`](examples/pes_from_scratch_tutorial/README.md) and
[`examples/zundel_end_to_end_tutorial`](examples/zundel_end_to_end_tutorial/README.md) (H$_5$O$_2^+$ with a 10,000-shot
hardware sample in [`vib_sqd/data/zundel/`](vib_sqd/data/zundel/README.md)). A map from the research code is in
[`docs/PORTING_MAP.md`](docs/PORTING_MAP.md). Optional extras: `pip install -e ".[notebooks]"`.

## Acknowledgements

We thank Qi Yu and Joel M. Bowman and their team for sharing the H$_5$O$_2^+$ potential and dipole moment surface used for the
comparison in the associated paper; those data are not redistributed here. The H$_5$O$_2^+$ test surface in this repository is built
from the open PES60K surface of Kotaru *et al.* (2026). Electronic-structure inputs are generated for
NWChem (E. Apra *et al.*, J. Chem. Phys. 152, 184102 (2020)); circuits and hardware access use Qiskit and
`qiskit-ibm-runtime`; the SQD method follows Robledo-Moreno *et al.*, Sci. Adv. 11, eadu9991 (2025).

## Testing

```bash
pytest test/ -q
```

One test requires a local MidasCpp install (`MIDASCPP_BIN`) and skips itself
cleanly if one isn't found.

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for setup
and development instructions. This project adheres to the
[Qiskit Code of Conduct](CODE_OF_CONDUCT.md).

## Citing this package

See [`CITATION.cff`](CITATION.cff) — GitHub renders a "Cite this repository"
button from it. The Zenodo record above is the citation for the dataset,
not the code.

## License

This project is licensed under the [Apache License 2.0](LICENSE.txt).
