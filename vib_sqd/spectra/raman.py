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


"""Raman activities, depolarisation ratios and scattering factors from transition polarizabilities.

Conventions (atomic units unless stated)
----------------------------------------
``alpha`` is the symmetric polarizability tensor, stored as the six components
``(xx, yy, zz, xy, xz, yz)`` in bohr^3 (``e^2 a0^2 / E_h``).  For a vibrational transition
``0 -> n`` the *transition polarizability* ``<0|alpha_ij|n>`` is a real symmetric tensor; with it

    a     = (xx + yy + zz) / 3                                    isotropic part
    g^2   = 1/2 [(xx-yy)^2 + (yy-zz)^2 + (zz-xx)^2 + 6 (xy^2 + xz^2 + yz^2)]   anisotropy squared
    S_inv = 45 a^2 + 7 g^2                                        (bohr^6; orientation average of the
                                                                   scattering, light polarised, 90 degrees)
    rho   = 3 g^2 / (45 a^2 + 4 g^2)                              depolarisation ratio (linear polarisation, 90 degrees)

**Raman activity.**  In the harmonic limit with a mass-weighted normal coordinate ``q`` the activity
printed by quantum-chemistry programs is ``S = 45 a'^2 + 7 g'^2`` with ``alpha' = d alpha / dq``
(Angstrom^4 / amu when ``alpha`` is in Angstrom^3 and ``q`` in Angstrom sqrt(amu)).  For the reduced
coordinate ``Q = sqrt(omega) q`` of the ``.mop`` files, ``alpha' = sqrt(omega) d alpha/dQ`` and
``<0|alpha|1> = (d alpha/dQ) <0|Q|1> = (d alpha/dQ)/sqrt 2``, so

    S_harm = omega * S_inv(d alpha/dQ) = 2 omega * S_inv(<0|alpha|1>)          [a.u.: bohr^4 / m_e]

This is taken as the *definition* of the activity of a general transition (``S_n = 2 omega_n S_inv(<0|alpha|n>)``),
exactly as ``A_n = F omega_n |<0|mu|n>|^2`` generalises the harmonic IR intensity.  The conversion to the
customary unit is ``1 bohr^4/m_e = a0^4[Angstrom] * (amu in m_e) = 142.9 Angstrom^4/amu``
(:data:`RAMAN_AU_TO_A4_AMU`).

**Scattering factor.**  The differential cross-section of a Stokes line is
``d sigma / d Omega  ~  (nu0 - nu)^4 / (nu (1 - exp(-h c nu / k T))) * S`` (:func:`scattering_factor`; ``nu0`` laser
wavenumber, cm^-1).  Only relative intensities are meaningful; the returned factor is scaled by ``1e-12`` so that
``factor * S`` is of order 1 to 100 for typical vibrations (this is the convention used by the harmonic
Raman plots of Gaussian/NWChem up to a constant).  Also the *static* polarizability derivatives are only
the zero-frequency limit of the dynamic ones (see the docs); the pipeline can evaluate alpha at a laser
frequency directly.
"""

from __future__ import annotations

import numpy as np
from scipy import constants as sc

#: component order of every ``(..., 6)`` polarizability array and of the ``pol_*.mop`` files
POL_COMPONENTS = ("xx", "yy", "zz", "xy", "xz", "yz")
_BOHR_ANG = sc.physical_constants["Bohr radius"][0] * 1e10
_AMU_ME = sc.physical_constants["atomic mass constant"][0] / sc.m_e  # amu in electron masses
#: bohr^4 / m_e  ->  Angstrom^4 / amu
RAMAN_AU_TO_A4_AMU: float = _BOHR_ANG**4 * _AMU_ME
HC_OVER_K_CM = sc.h * sc.c / sc.k * 100.0  # K per cm^-1 (hc/k = 1.4388 cm K)


def isotropic(v) -> np.ndarray:
    """``a = tr(alpha)/3`` of ``(..., 6)`` components."""
    v = np.asarray(v, float)
    return (v[..., 0] + v[..., 1] + v[..., 2]) / 3.0


def anisotropy_sq(v) -> np.ndarray:
    """``g^2 = 1/2 [(xx-yy)^2 + (yy-zz)^2 + (zz-xx)^2 + 6 (xy^2 + xz^2 + yz^2)]``."""
    v = np.asarray(v, float)
    xx, yy, zz, xy, xz, yz = (v[..., k] for k in range(6))
    return 0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2 + 6.0 * (xy**2 + xz**2 + yz**2))


def invariant_s(v) -> np.ndarray:
    """``45 a^2 + 7 g^2`` (bohr^6 for a transition tensor in bohr^3)."""
    return 45.0 * isotropic(v) ** 2 + 7.0 * anisotropy_sq(v)


def depolarization_ratio(v) -> np.ndarray:
    """``rho = 3 g^2 / (45 a^2 + 4 g^2)`` (``nan`` where both invariants vanish)."""
    a2 = isotropic(v) ** 2
    g2 = anisotropy_sq(v)
    den = 45.0 * a2 + 4.0 * g2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 3.0 * g2 / den, np.nan)


def raman_activity_au(omega_hartree, alpha_transition) -> np.ndarray:
    """``S_n = 2 omega_n (45 a^2 + 7 g^2)`` of transition polarizabilities ``(n, 6)`` (bohr^4 / m_e)."""
    return 2.0 * np.asarray(omega_hartree) * invariant_s(alpha_transition)


def raman_activity_a4_amu(omega_hartree, alpha_transition) -> np.ndarray:
    """Raman activity in Angstrom^4 / amu (harmonic limit: NWChem/Gaussian's ``S``)."""
    return RAMAN_AU_TO_A4_AMU * raman_activity_au(omega_hartree, alpha_transition)


def scattering_factor(nu_cm, laser_nm: float = 532.0, temperature: float = 298.15) -> np.ndarray:
    """``1e-12 (nu0 - nu)^4 / (nu (1 - exp(-hc nu / kT)))`` with wavenumbers in cm^-1 (Stokes line).

    Multiply a Raman activity by this factor to get the relative scattering intensity.  ``temperature <= 0``
    drops the thermal factor.
    """
    nu = np.asarray(nu_cm, float)
    nu0 = 1.0e7 / laser_nm
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        therm = 1.0 if temperature <= 0 else 1.0 - np.exp(-HC_OVER_K_CM * nu / temperature)
        f = 1e-12 * (nu0 - nu) ** 4 / (nu * therm)
    return np.where(nu > 0, f, 0.0)


def harmonic_activities(omega_hartree, alpha_linear) -> dict:
    """Harmonic-limit Raman quantities of every mode.

    ``alpha_linear`` is ``(n_modes, 6)``: ``d alpha_c / d Q_i`` (the coefficients of ``Q_i`` in the polynomials).
    Returns ``S`` (Angstrom^4/amu), ``a'``, ``g'^2`` w.r.t. the *mass-weighted* ``q`` in a.u. and ``rho``.
    """
    w = np.asarray(omega_hartree, float)
    lin = np.asarray(alpha_linear, float) * np.sqrt(w)[:, None]  # d alpha / d q (a.u.)
    s_au = invariant_s(lin)
    return {"S_a4_amu": RAMAN_AU_TO_A4_AMU * s_au, "S_au": s_au, "alpha_prime_au": isotropic(lin),
            "gamma_prime_sq_au": anisotropy_sq(lin), "depolarization": depolarization_ratio(lin)}
