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

"""Overlap scores between broadened spectra."""

from __future__ import annotations

import numpy as np

from .broadening import broaden


def cosine_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two spectra sampled on the same grid (``G1`` score: 1 = identical shape)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else 0.0


def spectral_overlap(nu_a, int_a, nu_b, int_b, nu_min: float = 0.0, nu_max: float = 4500.0, fwhm_cm: float = 30.0, shape: str = "lorentzian", n_grid: int = 4000) -> float:
    """Cosine overlap of two stick spectra after Lorentzian broadening on ``[nu_min, nu_max]`` (cm^-1)."""
    grid = np.linspace(nu_min, nu_max, n_grid)
    return cosine_overlap(broaden(nu_a, int_a, grid, fwhm_cm, shape), broaden(nu_b, int_b, grid, fwhm_cm, shape))
