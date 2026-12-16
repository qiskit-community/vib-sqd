# Porting map: research code (`sqd_vibrational`) -> `vib_sqd`

The research package `sqd_vibrational` (older name, ~60k lines, no common git
history) is the ancestor of this package. This page records, per module of the
research code, whether it already exists upstream (then the upstream module is
reused and only the difference is added), is new in this port, or is
research-only and stays out. Upstream APIs are not changed: all additions are
new modules or new functions.

| research module | status | decision / target in `vib_sqd` |
|---|---|---|
| `abinitio` (NWChem I/O, normal coordinates, grids, polynomial fits, screening) | new (partly) | `pes/nwchem.py` (input generation + parsers for energy, dipole, polarizability, frequencies), `pes/normal_modes.py`, `pes/property_fit.py`. Cluster runners, VPT2 screening, response-Hessian studies stay out. |
| `analysis` | upstream has `analysis/plots.py` (reuse) | new `analysis/hole_guard.py` (n-mode hole guard) and `analysis/pool_statistics.py` (Good-Turing coverage, distinct-string pools). Paper-figure scripts stay out. |
| `basis` | exists (`basis/modal.py`, `vscf_modals.py`, `harmonic.py`) | reused unchanged. |
| `circuits` | exists (ansatz family: UVCCSD, VLUCJ, VIm-uCJ, Vg-uCJ, CHC, one-hot) | reused. New: `circuits/binary_product.py`, `circuits/pair.py`, `circuits/onehot_blocks.py`, `circuits/reset_verify.py` (paper circuit families on the binary 2-qubit-per-mode code). The research `binary_ucj` deep ansatz sweep stays out. |
| `classical` | exists (MidasCpp `.mop`, VCC) | reused. |
| `coords` | research-only (curvilinear/internal coordinates, KEO) | stays out. |
| `data` | exists (`data/forcefields`) | reused; new small reproducibility data under `vib_sqd/data/zundel/`. |
| `encoding` | exists (`encoding/direct.py`) | reused; new `encoding/binary.py` (qubit order, decode, level cap). |
| `fragments` | research-only | stays out. |
| `hardware` | exists (`runtime.py`, `suppression.py`, `transpilation.py`, `shot_tiers.py`) | reused (suppression options, line search). New `hardware/sampling_plan.py`, `hardware/submit.py` (dry-run default), `hardware/postprocess.py`, `hardware/control.py`. |
| `hardware_sampling` | new | split into the four `hardware/` modules above; cluster/campaign bookkeeping, calibration-store and line-scoring scripts stay out. |
| `hpc` | exists (`hpc/solver.py`) | reused. |
| `initialization` | exists | reused. |
| `io` | exists | reused. |
| `operators` | exists (`pauli_utils`, `penalty`) | reused; SOP operator algebra lives in `pes/sop.py`. |
| `pes` | new | `pes/nmode.py` (cut-HDMR n-mode expansion, Lagrange interpolation), `pes/sop.py` (SVD/CP sum-of-products, modal-basis operator terms), `pes/pack.py` (operator pack I/O). |
| `problems` | empty | out. |
| `protonated_water` | research-only drivers; geometries are data | `vib_sqd/data/zundel/` (see below). |
| `run` | exists | reused. |
| `spectra` | new | new subpackage `spectra/`: `intensity.py` (km/mol), `raman.py` (VV, VH, total, depolarisation), `broadening.py`, `strength.py` (block-Krylov strength function), `overlap.py` (cosine score G1). Selection/GPU studies stay out. |
| `sqd` | exists (`subspace.py`, `postprocess.py`, `coverage.py`, `qsci_augment.py`, `vibrational_recovery.py`) | reused. New `sqd/sparse_subspace.py` (sparse SOP subspace operator, term-by-term and grouped by active set), `sqd/eigensolvers.py` (Davidson, block Lanczos; NumPy only: the GPU/CuPy path of the research code is not ported), `sqd/selection.py` (heat-bath CI baseline), `sqd/recovery.py` (MAP recovery with a classical prior), `sqd/config_union.py` (HCI + VSQD union at equal N). GPU builders, PT2 selection and the research-scale selection drivers stay out. |
| `utility` | exists | reused. |
| `workflow` | research-only (campaign orchestration) | stays out. |

## Function-level comparison with upstream

* `sqd.postprocess.binary_physicality_predicate` (upstream) rejects codes above
  `vmax` per mode; the new `encoding.binary.level_cap` / `apply_level_cap` cap the
  *sum* of modal indices, a different criterion (kept separate, upstream untouched).
* `hardware.suppression.apply_sampler_suppression_options` is reused by
  `hardware.submit` (dynamical decoupling, twirling).
* `hardware.transpilation.choose_best_connected_line` is reused by
  `hardware.submit` for the physical line.
* `sqd.coverage` (upstream) measures weight coverage against an exact vector;
  `analysis.pool_statistics.good_turing_coverage` is a sample-only estimator (new).

## Target layout (new files)

```
vib_sqd/pes/{__init__,normal_modes,nmode,sop,property_fit,nwchem,pack,vscf}.py
vib_sqd/circuits/{binary_product,pair,onehot_blocks,reset_verify}.py
vib_sqd/encoding/binary.py
vib_sqd/hardware/{sampling_plan,submit,postprocess,control}.py
vib_sqd/sqd/{sparse_subspace,eigensolvers,selection,recovery,config_union}.py
vib_sqd/spectra/{__init__,intensity,raman,broadening,strength,overlap}.py
vib_sqd/analysis/{hole_guard,pool_statistics}.py
vib_sqd/data/zundel/   (operator pack + 10,000-shot hardware sample, README there)
test/test_pes_*.py, test_circuits_*.py, test_binary_*.py, test_spectra_*.py, ...
examples/pes_from_scratch_tutorial/, zundel_end_to_end_tutorial/, hardware_sampling_workflow_tutorial/
```

## Licensing and data

All new files carry the upstream Apache-2.0 header. The Bowman et al. H5O2+
potential and dipole surface (HBB) are **not** included; the H5O2+ data used
here derive from the open PES60K surface (Kotaru et al., 2026).

## Not ported (research-only or deferred)

* optimised-coordinate rotation (`pes/optimized_coordinates`), curvilinear/internal coordinates, fragment methods, ab initio campaign
  runners, GPU solvers, campaign bookkeeping: research-only, stay in the research repository;
* the deep ansatz sweep on the binary encoding (`circuits/binary_ucj`) and the trained-circuit designs: upstream already ships the
  VIm-uCJ/Vg-uCJ family in the one-hot encoding; the binary deep circuits are not needed for the spectra workflow;
* line scoring from control flips (`hardware_sampling/lines.py`): upstream `choose_best_connected_line` is used instead.
