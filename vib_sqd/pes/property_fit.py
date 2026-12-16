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

"""Polynomial fits of dipole and polarizability surfaces with held-out validation.

A property component is modelled as a polynomial in the reduced coordinates ``q`` with a
bounded total degree and a bounded number of active modes (the n-mode idea applied to a
monomial basis). Every monomial is a product of one-mode powers, so a fitted surface is
already a sum of products and converts exactly to operator terms in a modal basis.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from vib_sqd.basis.harmonic import q_power_matrix

Monomial = tuple[tuple[int, int], ...]  # ((mode, power), ...), modes ascending


def monomials(n_modes: int, max_degree: int, max_modes: int = 2, max_power: int | None = None) -> list[Monomial]:
    """Monomials with total degree 0..``max_degree`` in at most ``max_modes`` modes (constant first)."""
    max_power = max_degree if max_power is None else max_power
    out: list[Monomial] = [()]
    for k in range(1, max_modes + 1):
        for modes in itertools.combinations(range(n_modes), k):
            for pw in itertools.product(range(1, max_power + 1), repeat=k):
                if sum(pw) <= max_degree:
                    out.append(tuple(zip(modes, pw)))
    return out


def design_matrix(q: np.ndarray, basis: list[Monomial]) -> np.ndarray:
    """``(P, len(basis))`` matrix of monomial values."""
    q = np.atleast_2d(q)
    a = np.ones((q.shape[0], len(basis)))
    for j, mono in enumerate(basis):
        for m, p in mono:
            a[:, j] *= q[:, m] ** p
    return a


@dataclass
class PolynomialSurface:
    """Fitted polynomial ``f(q) = sum_k c_k monomial_k(q)``."""

    n_modes: int
    basis: list[Monomial]
    coeffs: np.ndarray

    def evaluate(self, q: np.ndarray) -> np.ndarray:
        return design_matrix(q, self.basis) @ self.coeffs

    def linear_coefficients(self) -> np.ndarray:
        """``df/dq_i`` at the origin (``(n_modes,)``)."""
        lin = np.zeros(self.n_modes)
        for c, mono in zip(self.coeffs, self.basis):
            if len(mono) == 1 and mono[0][1] == 1:
                lin[mono[0][0]] = c
        return lin

    def to_operator_terms(self, modals: list[np.ndarray], n_ho: int) -> list[tuple[float, dict[int, np.ndarray]]]:
        """Operator terms in the modal basis (``modals[m]``: ``(M, n_ho)`` rows in the oscillator basis)."""
        cache: dict[tuple[int, int], np.ndarray] = {}
        terms = []
        for c, mono in zip(self.coeffs, self.basis):
            if c == 0.0:
                continue
            ops = {}
            for m, p in mono:
                if (m, p) not in cache:
                    qp = np.real(q_power_matrix(n_ho - 1, p))
                    cache[(m, p)] = np.asarray(modals[m]) @ qp @ np.asarray(modals[m]).T
                ops[m] = cache[(m, p)]
            terms.append((float(c), ops))
        return terms


def fit_surface(q: np.ndarray, y: np.ndarray, basis: list[Monomial], ridge: float = 0.0) -> PolynomialSurface:
    """Least-squares (optionally ridge-regularised) fit of ``y`` at points ``q``."""
    q = np.atleast_2d(q)
    a = design_matrix(q, basis)
    if ridge > 0.0:
        a = np.vstack([a, np.sqrt(ridge) * np.eye(a.shape[1])])
        y = np.concatenate([np.asarray(y, float), np.zeros(a.shape[1])])
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    return PolynomialSurface(q.shape[1], basis, coef)


def heldout_error(surface: PolynomialSurface, q: np.ndarray, y: np.ndarray) -> dict:
    """RMS and maximum absolute error on points not used in the fit."""
    r = surface.evaluate(q) - np.asarray(y, float)
    return {"rmse": float(np.sqrt(np.mean(r**2))), "max": float(np.max(np.abs(r))), "n": int(len(r))}


def split_train_test(n: int, test_fraction: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic random split of ``range(n)`` into train and test indices."""
    idx = np.random.default_rng(seed).permutation(n)
    k = max(1, int(round(n * test_fraction)))
    return np.sort(idx[k:]), np.sort(idx[:k])
