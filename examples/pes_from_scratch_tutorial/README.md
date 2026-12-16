# Tutorial: a PES and property surfaces from scratch (notebook)

`pes_from_scratch_tutorial.ipynb` builds, for water, everything the SQD workflow needs from the electronic-structure side:
normal modes in dimensionless reduced coordinates (from a real NWChem Hessian), displaced geometries on an n-mode (cut-HDMR)
grid, NWChem inputs (B3LYP/aug-cc-pVDZ), parsing of energies, dipoles and static polarizabilities, n-mode truncation errors on
held-out geometries, sum-of-products compression (SVD/CP), dipole and polarizability fits, the hole guard, and an operator pack.

```bash
pip install -e ".[notebooks]"
cd examples/pes_from_scratch_tutorial
jupyter nbconvert --to notebook --execute pes_from_scratch_tutorial.ipynb --output /tmp/pes_executed.ipynb
```

## Data

`fixtures/` holds **real NWChem results**: the parsed energies, dipoles and polarizabilities of 383 single points
(`dft_results.json`), the Hessian and optimised geometry (`optfreq_hessian.txt`, `water_opt.xyz`) and one raw output file
(`h2o_sp_reference.out.gz`). They were produced with NWChem 7.3.1 (source build, ROQUO cluster) at B3LYP/aug-cc-pVDZ (`grid xfine`, energy convergence 1e-10, CPKS
threshold 1e-8, static polarizability, one `property` task per geometry), with

```bash
python make_dft_jobs.py prepare WORK        # optimisation + frequencies input
nwchem optfreq/input.nw > optfreq/output.out   # in WORK; keeps optfreq.hess
python make_dft_jobs.py grid WORK           # 343 grid points + 40 random held-out points
nwchem jobs/<point>/input.nw > jobs/<point>/output.out   # one core per point (run_dft_jobs.sbatch: Slurm example)
python make_dft_jobs.py collect WORK fixtures
```

The notebook needs no NWChem; with NWChem installed ([`docs/nwchem_installation.md`](../../docs/nwchem_installation.md)) one cell
recomputes a displaced point and compares it with the stored value. Runtime: seconds. No GPU, network or IBM account.

Continue with [`../zundel_end_to_end_tutorial`](../zundel_end_to_end_tutorial/README.md).
