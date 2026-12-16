# H5O2+ (Zundel cation) reproducibility data

Small files used by `examples/zundel_end_to_end_tutorial` (total < 3 MB).

| file | content |
|---|---|
| `zundel_h5o2plus_pack.npz` | operator pack: 15 normal modes, 4 VSCF modals per mode, sum-of-products Hamiltonian (16,386 terms, single precision) and the three dipole components (376 terms each) |
| `zundel_product_r00_sample.npz` | 10,000 reset-verified shots (packed bits + counts) of the binary-encoded product circuit of the ground-state reference |
| `zundel_product_r00_meta.json` | design (reference, qubit order, one-mode amplitudes), shots and pass fraction, per-qubit control-circuit flip rates, calibration summary |

**Origin.** The potential is built from n-mode tables of the open PES60K surface of H5O2+ (S. Kotaru *et al.*, 2026;
QM-22 data release, Bowman group) fitted to CCSD(T)/aug-cc-pVTZ energies; the dipole is a B3LYP/aug-cc-pVTZ (NWChem)
polynomial. The hardware sample was taken on an IBM Quantum Heron-class backend with reset verification, no dynamical
decoupling and no twirling (batch mode); only a random 10,000-shot subsample of the verified shots is kept, with no job identifiers.

**NOTICE (third-party surface).** The potential-energy surface behind the n-mode terms of the pack is PES60K of H5O2+ from the
QM-22 repository of the Bowman group (https://github.com/jmbowma/QM-22, directory `H5O2+`), distributed under the
Apache License 2.0: S. Kotaru, C. Qu, P. L. Houston, Q. Yu, R. Conte, A. Nandi and J. M. Bowman (2026). The Hamiltonian terms in
`zundel_h5o2plus_pack.npz` (and the circuit marginals of the hardware sample) are **derived from that surface** (n-mode tables compressed
to sums of products) and are redistributed under the same Apache License 2.0; they were modified from the original (different form,
reduced precision). Please cite Kotaru *et al.* if you use them.

**Not included.** The H5O2+ potential and dipole moment surface of Bowman and co-workers (HBB) used for a comparison in the
associated paper were shared privately and are not redistributed here. We thank Qi Yu and Joel M. Bowman and their team for
sharing them.
