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

"""Execute the tutorial notebooks end to end on their small shipped data (needs nbclient + ipykernel)."""

import os
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")
pytest.importorskip("ipykernel")

ROOT = Path(__file__).resolve().parents[1]


def run_notebook(rel: str, timeout: int) -> None:
    path = ROOT / rel
    nb = nbformat.read(path, as_version=4)
    env_old = dict(os.environ)
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        nbclient.NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
    finally:
        os.environ.clear()
        os.environ.update(env_old)
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
    assert not errors


def test_pes_from_scratch_notebook_executes():
    run_notebook("examples/pes_from_scratch_tutorial/pes_from_scratch_tutorial.ipynb", 300)


@pytest.mark.slow
def test_zundel_end_to_end_notebook_executes():
    run_notebook("examples/zundel_end_to_end_tutorial/zundel_end_to_end_tutorial.ipynb", 1500)
