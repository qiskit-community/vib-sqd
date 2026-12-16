# Installing NWChem

NWChem is the electronic-structure program used to generate the displaced-geometry energies, dipoles and polarizabilities
of the PES workflow (`vib_sqd.pes.nwchem` writes the inputs and parses the outputs). It is an **external dependency** (not on
PyPI), in the same way as MidasCpp (see [`midascpp_installation.md`](midascpp_installation.md)). It is only needed to *produce*
new electronic-structure data: the tutorials, the tests and the shipped data run without it.

## Options

| route | command |
|---|---|
| conda-forge (Linux, macOS) | `conda install -c conda-forge nwchem` or `micromamba install -c conda-forge nwchem`; package page https://anaconda.org/conda-forge/nwchem (feedstock: github.com/conda-forge/nwchem-feedstock) |
| `environment.yml` of this repository | `conda env create -f environment.yml && conda activate vib-sqd` |
| Debian/Ubuntu | `sudo apt-get install nwchem`; parallel: `mpirun.openmpi -np 4 nwchem input.nw` |
| Homebrew (macOS) | `brew install nwchem` |
| Container (Podman/Docker) | `podman run --rm --shm-size 256m --volume $PWD:/data ghcr.io/nwchemgit/nwchem-dev/amd64 input.nw` (image names from https://nwchemgit.github.io/Containers.html; Apptainer images `oras://ghcr.io/edoapra/nwchem-singularity/nwchem-dev.ompi41x`) |
| from source | https://github.com/nwchemgit/nwchem (releases and `INSTALL`), https://nwchemgit.github.io/Compiling-NWChem.html |

Check the installation: `nwchem` should print a usage error rather than "command not found", and in Python
`vib_sqd.pes.nwchem.find_nwchem()` returns its path and `nwchem_version()` the version (both return `None` if it is missing).

## Running

```bash
nwchem input.nw > output.out                    # one process
mpirun -np 8 nwchem input.nw > output.out       # MPI (one process per core; keep OMP_NUM_THREADS=1)
```

From Python: `vib_sqd.pes.nwchem.run_nwchem("input.nw", nproc=8)` (raises an error with the installation hint if NWChem is missing).
Many independent single points are most efficient as many one-core runs at the same time (see
`examples/pes_from_scratch_tutorial/run_dft_jobs.sbatch` for a Slurm example).

Notes:

* The basis-set library is found through the installation; for a source build set `NWCHEM_BASIS_LIBRARY` to the
  `src/basis/libraries/` directory (with trailing slash). `NWCHEM_EXE` tells `vib_sqd` where the executable is if it is not on `PATH`.
* Put `scratch_dir` / `permanent_dir` lines at the top of an input to keep scratch files on node-local disk; remove them afterwards.
* Frequency jobs write `<name>.hess` (Cartesian Hessian, read by `vib_sqd.pes.nwchem.read_hessian`).

## Licence and citation

NWChem is distributed under the Educational Community License 2.0 (ECL-2.0). Please cite
E. Apra *et al.*, "NWChem: Past, present, and future", J. Chem. Phys. **152**, 184102 (2020), doi:10.1063/5.0004997.
