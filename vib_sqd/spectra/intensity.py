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

"""IR intensities from transition dipole moments, with the unit conversion derived.

Derivation (atomic units unless stated)
---------------------------------------
For an isotropic sample the absorption cross-section of a transition ``0 -> n`` with
angular frequency ``w = E_n - E_0`` and ``|mu|^2 = sum_a |<0|mu_a|n>|^2`` is

    sigma(w') = (4 pi^2 / (3 c)) w |mu|^2 delta(w' - w)        [4 pi eps0 = hbar = 1]

(SI form ``pi w |mu|^2 / (3 eps0 hbar c)``). Integrating over the angular frequency and converting to
wavenumber, ``w = 2 pi c nu``, gives the integrated cross-section ``int sigma d(nu~) =
2 pi w |mu|^2 / (3 c^2)`` (a.u. of area x wavenumber). The IR intensity is its molar value
``A = N_A int sigma d(nu~)`` in km/mol, so with ``alpha = 1/c`` (fine-structure constant),
the Bohr radius ``a0`` and ``w`` in hartree, ``|mu|`` in e a0:

    A [km/mol] = 1e-3 * N_A * (2 pi / 3) * alpha^2 * a0 * w * |mu|^2  = ``INTENSITY_FACTOR`` * w * |mu|^2
                 (``INTENSITY_FACTOR`` = 3.554e6 km mol^-1 hartree^-1 (e a0)^-2).

Harmonic check: for a mode with dimensionless coordinate ``Q`` and dipole ``mu = mu' Q`` we have
``|<0|Q|1>|^2 = 1/2``, so ``A = F w mu'^2 / 2``. With the mass-weighted coordinate
``x = Q / sqrt(w)`` this is ``A = (F / 2) (d mu / d x)^2 ... = N_A pi /(3 c^2 4 pi eps0) (d mu/dx)^2``,
the textbook harmonic formula (also what NWChem prints); both are tested.

Origin of the unit km/mol
-------------------------
``A`` is the *integrated napierian (base-e) absorption coefficient per mole*, ``A = N_A int sigma(nu~) d nu~`` with
``I = I0 exp(-sigma N l)`` (units m/mol, quoted as km/mol since 1 m/mol = 1e-3 km/mol). Equivalent forms:
1 km/mol = 1.6605e-19 cm/molecule (HITRAN S); = 100 L mol^-1 cm^-2 for the napierian integrated molar
absorption coefficient, or 43.43 L mol^-1 cm^-2 for the decadic one (divide by ln 10). It is a *line-integrated*
strength, so it does not depend on the line shape, but it does carry a factor ``nu~`` (``A ~ nu~ |mu|^2``).
The Einstein A coefficient ``A_E = 16 pi^3 nu~^3 |mu|^2 / (3 eps0 h)`` (:func:`einstein_a_s`) removes the sample
(pressure, temperature, path length, concentration) and is the natural quantity for comparing methods.
"""

from __future__ import annotations

import numpy as np
from scipy import constants as sc

from vib_sqd.classical.mop_forcefield import CM2AU

#: km/mol per (hartree * (e a0)^2)
INTENSITY_FACTOR: float = (1e-3 * sc.N_A * (2.0 * np.pi / 3.0) * sc.fine_structure ** 2 * sc.physical_constants["Bohr radius"][0])


def ir_intensity_km_per_mol(omega_hartree, mu2_au):
    """IR intensity (km/mol) of transitions with energy ``omega`` (hartree) and ``|mu|^2`` (a.u.)."""
    return INTENSITY_FACTOR * np.asarray(omega_hartree) * np.asarray(mu2_au)


#: seconds per atomic unit of time
AU_TIME_S: float = sc.physical_constants["atomic unit of time"][0]
#: cm per molecule for 1 km/mol (the HITRAN line-intensity unit, napierian, per molecule): 1e5 / N_A
KM_PER_MOL_TO_CM_PER_MOLECULE: float = 1e5 / sc.N_A


def einstein_a_s(omega_hartree, mu2_au):
    """Spontaneous-emission Einstein A coefficient (s^-1) of the transition ``n -> 0`` with energy ``omega`` (hartree)
    and ``|mu|^2 = sum_a |<0|mu_a|n>|^2`` (a.u.), non-degenerate states:

        A = 4 w^3 |mu|^2 / (3 c^3)   [atomic units],  = w^3 |mu|^2 / (3 pi eps0 hbar c^3)  [SI].

    It is the intrinsic transition strength: independent of pressure, temperature, path length, concentration and line shape.
    """
    w = np.asarray(omega_hartree, dtype=float)
    return 4.0 * w ** 3 * np.asarray(mu2_au) * sc.fine_structure ** 3 / 3.0 / AU_TIME_S


def einstein_a_from_km_per_mol(intensity_km_mol, nu_cm):
    """Einstein A (s^-1) from the IR intensity in km/mol at wavenumber ``nu_cm`` (non-degenerate states):
    ``A = 8 pi c nu~^2 S`` with ``S = intensity / N_A`` the napierian integrated cross-section (SI: m, nu~ in m^-1).
    Rule of thumb: 1 km/mol at 1000 cm^-1 is 0.1251 s^-1 and A scales as nu~^2 at fixed km/mol."""
    S_m = np.asarray(intensity_km_mol, dtype=float) * 1e3 / sc.N_A
    return 8.0 * np.pi * sc.c * (np.asarray(nu_cm, dtype=float) * 100.0) ** 2 * S_m


def km_per_mol_to_cm_per_molecule(intensity_km_mol):
    """HITRAN-style line intensity S (cm^-1 / (molecule cm^-2) = cm per molecule), napierian: 1 km/mol = 1.6605e-19."""
    return np.asarray(intensity_km_mol) * KM_PER_MOL_TO_CM_PER_MOLECULE


def harmonic_intensity_km_per_mol(omega_hartree, dmu_dQ_au):
    """Harmonic-limit intensity of a mode from the dipole derivative w.r.t. the dimensionless ``Q``."""
    return ir_intensity_km_per_mol(omega_hartree, 0.5 * np.asarray(dmu_dQ_au) ** 2)


def harmonic_intensity_from_mass_weighted(dmu_dx_si: float) -> float:
    """Textbook harmonic intensity (km/mol) from ``d mu/dx`` in SI (C kg^-1/2): ``N_A pi |dmu/dx|^2 / (3 c^2 4 pi eps0)``.
    Independent of :data:`INTENSITY_FACTOR`; used to validate it."""
    return 1e-3 * sc.N_A * np.pi * dmu_dx_si ** 2 / (3.0 * sc.c ** 2 * 4.0 * np.pi * sc.epsilon_0)


def wavenumber_to_hartree(nu_cm):
    """cm^-1 -> hartree."""
    return np.asarray(nu_cm) * CM2AU


def harmonic_limit_intensities(omega_hartree, dipole) -> np.ndarray:
    """Harmonic-limit intensities (km/mol) of every mode from the linear dipole coefficients.

    ``dipole`` is a :class:`~vib_sqd.spectra.dipole.DipoleSurface`; mode ``i`` gets
    ``F * w_i * sum_a (d mu_a / d Q_i)^2 / 2``. This is the quantity a harmonic ab initio code
    (e.g. NWChem) prints, and the check that the dipole surface and the unit conversion are consistent.
    """
    lin = np.array([dipole.linear_coefficients(ax) for ax in ("x", "y", "z")])  # (3, n_modes)
    return ir_intensity_km_per_mol(np.asarray(omega_hartree), 0.5 * (lin ** 2).sum(axis=0))
