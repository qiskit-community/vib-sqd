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

"""Sum-of-products (SOP) compression of n-mode components and conversion to operator terms.

A component ``F_S`` on the node grid is written ``sum_r c_r prod_{m in S} v_{r,m}(q_m)``
with unit one-mode vectors ``v`` on the nodes: by SVD for two modes and by CP-ALS
(canonical polyadic, alternating least squares) for three or more. The one-mode vectors
are interpolated to a fine grid and integrated against pairs of modal functions, giving
operator terms ``(coef, {mode: matrix})`` consumed by
:class:`vib_sqd.sqd.sparse_subspace.SubspaceOperator`.
"""

from __future__ import annotations

import numpy as np

from .nmode import NModeExpansion, Subset, lagrange_weights

#: a sum-of-products term: ``(coefficient, {mode: vector on the nodes})``
SopTerm = tuple[float, dict[int, np.ndarray]]


def svd_terms(f: np.ndarray, subset: Subset, tol: float = 0.0, max_rank: int | None = None) -> list[SopTerm]:
    """SVD decomposition of a two-mode component; drops singular values below ``tol``."""
    u, s, vt = np.linalg.svd(f)
    r = int(np.sum(s > tol))
    if max_rank is not None:
        r = min(r, max_rank)
    return [(float(s[k]), {subset[0]: u[:, k].copy(), subset[1]: vt[k].copy()}) for k in range(r)]


def cp_als(f: np.ndarray, rank: int, n_iter: int = 200, seed: int = 0, tol: float = 1e-12) -> tuple[np.ndarray, list[np.ndarray]]:
    """Rank-``rank`` CP decomposition of a tensor by ALS; returns weights and unit-norm factor matrices ``(n, rank)``."""
    rng = np.random.default_rng(seed)
    d = f.ndim
    fac = [rng.standard_normal((n, rank)) for n in f.shape]
    prev = np.inf
    for _ in range(n_iter):
        for m in range(d):
            others = [fac[k] for k in range(d) if k != m]
            gram = np.ones((rank, rank))
            for o in others:
                gram *= o.T @ o
            # Khatri-Rao product of the other factors, unfolding along mode m
            kr = others[0]
            for o in others[1:]:
                kr = (kr[:, None, :] * o[None, :, :]).reshape(-1, rank)
            unf = np.moveaxis(f, m, 0).reshape(f.shape[m], -1)
            fac[m] = unf @ kr @ np.linalg.pinv(gram)
        err = np.linalg.norm(f - cp_reconstruct(np.ones(rank), fac))
        if abs(prev - err) < tol * max(1.0, np.linalg.norm(f)):
            break
        prev = err
    norms = [np.linalg.norm(a, axis=0) for a in fac]
    w = np.prod(norms, axis=0)
    fac = [a / np.where(n > 0, n, 1.0) for a, n in zip(fac, norms)]
    return w, fac


def cp_reconstruct(weights: np.ndarray, factors: list[np.ndarray]) -> np.ndarray:
    """Dense tensor of a CP decomposition."""
    letters = "abcdefgh"[: len(factors)]
    spec = ",".join(c + "r" for c in letters) + ",r->" + letters
    return np.einsum(spec, *factors, weights, optimize=True)


def decompose_component(f: np.ndarray, subset: Subset, tol: float = 1e-6, max_rank: int = 12, seed: int = 0) -> tuple[list[SopTerm], float]:
    """SOP terms of one component and the max-norm reconstruction error on the grid.

    One mode: a single term (the function itself). Two modes: truncated SVD. Three or more:
    the smallest CP rank (up to ``max_rank``) whose max-norm error is below ``tol``.
    """
    k = len(subset)
    if k == 1:
        return [(1.0, {subset[0]: np.asarray(f, dtype=float)})], 0.0
    if k == 2:
        terms = svd_terms(f, subset, tol=tol * 0.1, max_rank=max_rank)
        rec = sum(c * np.outer(v[subset[0]], v[subset[1]]) for c, v in terms) if terms else np.zeros_like(f)
        return terms, float(np.max(np.abs(f - rec)))
    best: tuple[list[SopTerm], float] | None = None
    for r in range(1, max_rank + 1):
        w, fac = cp_als(f, r, seed=seed)
        err = float(np.max(np.abs(f - cp_reconstruct(w, fac))))
        terms = [(float(w[j]), {m: fac[i][:, j].copy() for i, m in enumerate(subset)}) for j in range(r)]
        best = (terms, err)
        if err < tol:
            break
    assert best is not None
    return best


def compress_expansion(exp: NModeExpansion, tol: float = 1e-6, max_rank: int = 12, seed: int = 0) -> tuple[list[tuple[Subset, list[SopTerm]]], float]:
    """SOP of every component of ``exp``; returns ``[(subset, terms)]`` and the worst grid error."""
    out, worst = [], 0.0
    for sub, f in exp.components.items():
        if np.max(np.abs(f)) < 1e-14:
            continue
        terms, err = decompose_component(f, sub, tol=tol, max_rank=max_rank, seed=seed)
        out.append((sub, terms))
        worst = max(worst, err)
    return out, worst


def evaluate_sop(groups: list[tuple[Subset, list[SopTerm]]], nodes: np.ndarray, v0: float, q: np.ndarray) -> np.ndarray:
    """Evaluate the compressed surface at points ``q`` (same interpolation as :class:`NModeExpansion`)."""
    q = np.clip(np.atleast_2d(q), nodes[0], nodes[-1])
    cache: dict[int, np.ndarray] = {}
    out = np.full(q.shape[0], float(v0))
    for _, terms in groups:
        for c, vecs in terms:
            val = np.full(q.shape[0], c)
            for m, v in vecs.items():
                if m not in cache:
                    cache[m] = lagrange_weights(nodes, q[:, m])
                val = val * (cache[m] @ v)
            out += val
    return out


def one_mode_matrix(vec: np.ndarray, nodes: np.ndarray, modal: np.ndarray, n_ho: int, extent: float = 8.0, n_quad: int = 801) -> np.ndarray:
    """Matrix ``<a| f |b>`` of a one-mode function (vector on ``nodes``) between modal functions.

    ``modal`` has shape ``(M, n_ho)``: rows are the modals in the oscillator basis. The function
    is interpolated on a uniform grid of ``n_quad`` points on ``[-extent, extent]`` and held
    constant outside the node range.
    """
    from vib_sqd.analysis.hole_guard import ho_functions

    x = np.linspace(-extent, extent, n_quad)
    f = lagrange_weights(nodes, np.clip(x, nodes[0], nodes[-1])) @ vec
    psi = ho_functions(np, x, n_ho)  # (n_quad, n_ho)
    phi = psi @ np.asarray(modal).T  # (n_quad, M)
    dx = x[1] - x[0]
    return (phi * (f * dx)[:, None]).T @ phi


def to_operator_terms(groups, v0: float, nodes: np.ndarray, modals: list[np.ndarray], n_ho: int, **kw) -> list[tuple[float, dict[int, np.ndarray]]]:
    """Operator terms ``(coef, {mode: matrix})`` of the compressed surface in a modal basis.

    The constant ``v0`` becomes a term with no active mode. Matrices are cached per vector.
    """
    terms: list[tuple[float, dict[int, np.ndarray]]] = [(float(v0), {})]
    for _, tl in groups:
        for c, vecs in tl:
            terms.append((float(c), {m: one_mode_matrix(v, nodes, modals[m], n_ho, **kw) for m, v in vecs.items()}))
    return terms
