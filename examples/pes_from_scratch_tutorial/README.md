# Tutorial: a PES and property surfaces from scratch (notebook)

`pes_from_scratch_tutorial.ipynb` builds, for a small molecule, everything the SQD workflow needs from the electronic
structure side: normal modes in dimensionless reduced coordinates, displaced geometries on an n-mode (cut-HDMR) grid,
NWChem inputs (B3LYP/aug-cc-pVDZ), parsing of energies, dipoles and polarizabilities, n-mode truncation errors on held-out
geometries, sum-of-products compression (SVD/CP), dipole and polarizability fits, the hole guard, and an operator pack.

```bash
pip install -e ".[notebooks]"
cd examples/pes_from_scratch_tutorial
jupyter nbconvert --to notebook --execute pes_from_scratch_tutorial.ipynb --output /tmp/pes_executed.ipynb
```

NWChem is **not** needed: `fixtures/nwchem_outputs.tar.gz` contains 423 tiny outputs in NWChem's text format that were generated
from an analytic water model (`toy_water.py`, regenerate with `make_fixtures.py`); they are not DFT results. With NWChem installed,
run the generated inputs and read your outputs instead. Runtime: seconds; no GPU, no network, no IBM account.

Continue with [`../zundel_end_to_end_tutorial`](../zundel_end_to_end_tutorial/README.md).
