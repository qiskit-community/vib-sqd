# Tutorial: H$_5$O$_2^+$ end to end (notebook)

`zundel_end_to_end_tutorial.ipynb` runs the binary-encoded SQD spectra workflow on the Zundel cation (15 modes, 30 qubits):
operator pack and VSCF modals, heat-bath CI reference, product and pair circuits (qubits, CZ counts, drawing), a dry-run
submission plan, a 10,000-shot reset-verified hardware sample (`vib_sqd/data/zundel/`), decoding, level cap, Good-Turing coverage,
MAP recovery, equal-N diagonalisation (VSQD vs HCI vs union) and the IR spectrum against the reference.

```bash
pip install -e ".[notebooks]"
cd examples/zundel_end_to_end_tutorial
jupyter nbconvert --to notebook --execute zundel_end_to_end_tutorial.ipynb --output /tmp/zundel_executed.ipynb
```

Single thread, a few minutes on a laptop (set `OMP_NUM_THREADS=1`); no GPU, no network, no IBM account. The notebook shows, as
text, how to reproduce the sample on a real backend with your own credentials; nothing in it submits a job.

**Acknowledgements.** We thank Qi Yu and Joel M. Bowman and their team for sharing the H$_5$O$_2^+$ potential and dipole moment
surface used for the comparison in the associated paper; those data are not redistributed here. The surface used in the tutorial is
built from the open PES60K surface of Kotaru *et al.* (2026).
