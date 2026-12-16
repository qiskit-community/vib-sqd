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

"""Stick spectrum -> broadened spectrum.

Every profile is area-normalised, so integrating the broadened spectrum over the
wavenumber axis returns the sum of the stick intensities (units: km/mol per cm^-1
if the sticks are in km/mol). ``fwhm_cm`` is the full width at half maximum in cm^-1.
"""

from __future__ import annotations

import numpy as np


def lorentzian(x, x0, fwhm):
    g = 0.5 * fwhm
    return g / np.pi / ((x - x0) ** 2 + g ** 2)


def gaussian(x, x0, fwhm):
    s = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return np.exp(-0.5 * ((x - x0) / s) ** 2) / (s * np.sqrt(2.0 * np.pi))


def broaden(centers_cm, intensities, grid_cm, fwhm_cm: float = 20.0, shape: str = "lorentzian", eta: float = 0.5):
    """Sum of profiles centred on ``centers_cm`` with areas ``intensities`` evaluated on ``grid_cm``.

    ``shape``: ``lorentzian``, ``gaussian`` or ``voigt`` (pseudo-Voigt, mixing weight ``eta`` of Lorentzian).
    """
    x = np.asarray(grid_cm, float)[:, None]
    c = np.asarray(centers_cm, float)[None, :]
    a = np.asarray(intensities, float)[None, :]
    if shape == "lorentzian":
        prof = lorentzian(x, c, fwhm_cm)
    elif shape == "gaussian":
        prof = gaussian(x, c, fwhm_cm)
    elif shape == "voigt":
        prof = eta * lorentzian(x, c, fwhm_cm) + (1 - eta) * gaussian(x, c, fwhm_cm)
    else:
        raise ValueError(f"unknown line shape {shape!r}")
    return (prof * a).sum(axis=1)
