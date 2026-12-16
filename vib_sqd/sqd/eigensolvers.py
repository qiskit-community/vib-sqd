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

"""Iterative lowest-eigenpair solvers for the SQD subspace Hamiltonian.

Dense ``eigh`` costs O(n^3) time and O(n^2) memory, which caps SQD at a few
thousand configurations. The solvers here only need the product ``H @ X`` and
the diagonal of ``H``, so the subspace matrix can stay sparse, or never be
stored at all.

The interface is deliberately the one used by selected-basis diagonalisation
libraries (for example SBD): an operator given as ``matmat(X) -> H @ X`` acting on
an (n x p) block, plus ``diag`` for the preconditioner. Nothing else from the
caller is used, so a C++/MPI backend can replace ``matmat`` without touching the
algorithms. The solvers use only NumPy.

* :func:`davidson`      block Davidson with the diagonal preconditioner (the
                        method selected-CI codes use); best for several roots.
* :func:`block_lanczos` block Lanczos with full re-orthogonalisation and
                        restarts; for a Hermitian H this is what a band Lanczos
                        reduces to when the band is a plain block.
* :func:`lanczos`       the single-vector special case.
* :func:`solve_lowest`  dispatcher returning an :class:`EigenResult`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

MatMat = Callable[[np.ndarray], np.ndarray]


@dataclass
class EigenResult:
    evals: np.ndarray  # lowest eigenvalues, ascending
    evecs: np.ndarray  # (n, n_roots) columns
    residuals: np.ndarray  # ||H v - e v|| per root
    n_matvec: int  # number of columns of H @ X evaluated
    iterations: int
    converged: bool


def _orthonormalise(V: np.ndarray, against: np.ndarray | None = None, drop: float = 1e-10) -> np.ndarray:
    """Orthonormal basis of the columns of ``V`` (after projecting out ``against``).

    Two Gram-Schmidt passes, then a QR; columns that are numerically dependent
    (norm below ``drop`` of the largest) are discarded.
    """
    V = np.array(V, copy=True)
    if against is not None and against.shape[1]:
        for _ in range(2):
            V -= against @ (against.conj().T @ V)
    if V.shape[1] == 0:
        return V
    Q, R = np.linalg.qr(V)
    keep = np.abs(np.diag(R)) > drop * max(np.abs(np.diag(R)).max(), 1e-300)
    return Q[:, keep]


def _unit_guess(diag: np.ndarray, p: int, noise: float = 5e-2) -> np.ndarray:
    """Unit vectors on the p lowest diagonal entries, plus a small random part.

    Pure unit vectors can have no overlap with an eigenvector of a different
    symmetry, and the iteration then never finds that level (it converges to the
    next one up and still reports success). The random part puts weight in every
    symmetry sector; the seed is fixed so runs are reproducible.
    """
    idx = np.argsort(diag)[:p]
    rng = np.random.default_rng(0)
    # total norm of the random part is `noise`, independent of the dimension
    G = (noise / np.sqrt(len(diag))) * rng.standard_normal((len(diag), len(idx))).astype(diag.dtype)
    G[idx, np.arange(len(idx))] += 1.0
    return G


def davidson(
    matmat: MatMat,
    diag: np.ndarray,
    n_roots: int,
    *,
    guess: np.ndarray | None = None,
    tol: float = 1e-8,
    max_iter: int = 200,
    max_space: int | None = None,
) -> EigenResult:
    """Block Davidson for the lowest ``n_roots`` eigenpairs of a Hermitian H.

    Each iteration adds, for every unconverged root, the preconditioned residual
    ``r / (theta - diag)`` to the search space and re-diagonalises the small
    projected matrix. The space is collapsed onto the current Ritz vectors when
    it exceeds ``max_space`` (default ``max(20 * n_roots, 60)``).
    """
    diag = np.asarray(diag)
    n = len(diag)
    k = min(n_roots, n)
    max_space = min(n, max_space or max(30 * k, 100))
    # Floor on |theta - diag|: relative to the spread of the spectrum, so a
    # (near-)degenerate diagonal entry cannot blow up the correction vector.
    floor = max(1e-5 * float(diag.max() - diag.min()), 1e-12)
    V = _orthonormalise(guess if guess is not None else _unit_guess(diag, min(n, max(4 * k, k + 8))))
    HV = matmat(V)
    n_mv = V.shape[1]
    res = np.full(k, np.inf)
    it = 0
    for it in range(1, max_iter + 1):
        Hs = V.conj().T @ HV
        Hs = 0.5 * (Hs + Hs.conj().T)
        w, U = np.linalg.eigh(Hs)
        theta, X = w[:k], V @ U[:, :k]
        HX = HV @ U[:, :k]
        R = HX - X * theta
        res = np.linalg.norm(R, axis=0)
        if np.all(res < tol):
            return EigenResult(theta, X, res, n_mv, it, True)
        new = []
        for j in np.nonzero(res >= tol)[0]:
            den = theta[j] - diag
            den = np.where(np.abs(den) < floor, np.where(den < 0, -floor, floor), den)
            new.append(R[:, j] / den)
        T = _orthonormalise(np.column_stack(new), against=V)
        if T.shape[1] == 0:  # stagnated: nothing new to add
            return EigenResult(theta, X, res, n_mv, it, False)
        if V.shape[1] + T.shape[1] > max_space:
            # thick restart: keep the lowest ~2k Ritz vectors, not only the k wanted
            keep = min(V.shape[1], max(2 * k, k + 4))
            V = _orthonormalise(V @ U[:, :keep])
            HV = matmat(V)
            n_mv += V.shape[1]
            T = _orthonormalise(T, against=V)
        HT = matmat(T)
        n_mv += T.shape[1]
        V, HV = np.hstack([V, T]), np.hstack([HV, HT])
    return EigenResult(theta, X, res, n_mv, it, False)


def block_lanczos(
    matmat: MatMat,
    diag: np.ndarray,
    n_roots: int,
    *,
    block: int | None = None,
    guess: np.ndarray | None = None,
    tol: float = 1e-8,
    max_restarts: int = 100,
    steps_per_restart: int = 12,
) -> EigenResult:
    """Block Lanczos, restarted from the lowest Ritz vectors.

    The Krylov basis ``[V0, H V0, H^2 V0, ...]`` is built block by block with
    full re-orthogonalisation (so no ghost eigenvalues), the projected matrix is
    diagonalised, and the next cycle restarts from the ``block`` lowest Ritz
    vectors. ``diag`` is used only to build the starting block.
    """
    diag = np.asarray(diag)
    n = len(diag)
    k = min(n_roots, n)
    p = min(n, block or max(k, 2))
    V0 = _orthonormalise(guess if guess is not None else _unit_guess(diag, p))
    n_mv = 0
    res = np.full(k, np.inf)
    theta = X = None
    for cyc in range(1, max_restarts + 1):
        basis = [V0]
        Hb = [matmat(V0)]
        n_mv += V0.shape[1]
        for _ in range(steps_per_restart):
            W = Hb[-1].copy()
            Vall = np.hstack(basis)
            for _ in range(2):  # full re-orthogonalisation
                W -= Vall @ (Vall.conj().T @ W)
            Q = _orthonormalise(W)
            if Q.shape[1] == 0:
                break
            basis.append(Q)
            Hb.append(matmat(Q))
            n_mv += Q.shape[1]
        V, HV = np.hstack(basis), np.hstack(Hb)
        Hs = V.conj().T @ HV
        Hs = 0.5 * (Hs + Hs.conj().T)
        w, U = np.linalg.eigh(Hs)
        theta, X = w[:k], V @ U[:, :k]
        R = HV @ U[:, :k] - X * theta
        res = np.linalg.norm(R, axis=0)
        if np.all(res < tol):
            return EigenResult(theta, X, res, n_mv, cyc, True)
        V0 = _orthonormalise(V @ U[:, : max(p, k)])
    return EigenResult(theta, X, res, n_mv, max_restarts, False)


def lanczos(matmat: MatMat, diag: np.ndarray, n_roots: int = 1, **kw) -> EigenResult:
    """Single-vector Lanczos (block size 1)."""
    return block_lanczos(matmat, diag, n_roots, block=1, **kw)


def solve_lowest(matmat: MatMat, diag: np.ndarray, n_roots: int, method: str = "davidson", **kw) -> EigenResult:
    """Dispatch to ``davidson`` (default), ``block_lanczos``, ``lanczos`` or ``dense``."""
    if method == "davidson":
        return davidson(matmat, diag, n_roots, **kw)
    if method == "block_lanczos":
        return block_lanczos(matmat, diag, n_roots, **kw)
    if method == "lanczos":
        return lanczos(matmat, diag, n_roots, **kw)
    if method == "dense":
        n = len(diag)
        H = matmat(np.eye(n, dtype=np.asarray(diag).dtype))
        w, U = np.linalg.eigh(0.5 * (H + H.conj().T))
        k = min(n_roots, n)
        res = np.linalg.norm(H @ U[:, :k] - U[:, :k] * w[:k], axis=0)
        return EigenResult(w[:k], U[:, :k], res, n, 1, True)
    raise ValueError(f"unknown method {method!r}")
