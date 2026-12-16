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

"""Sparse SQD subspace Hamiltonian from a term list and a configuration list.

A configuration is a tuple of one-mode function indices (HO occupations, or VSCF
modal indices). Given the sum-of-products Hamiltonian

    H = sum_t coef_t  prod_{c in act(t)} h_{t,c}        (identity elsewhere)

two configurations are coupled by term ``t`` only if they agree outside
``act(t)``. For each configuration and term we therefore enumerate the
``n_c ** |act|`` configurations reachable by changing the active modes, keep those
that are in the subspace, and record ``coef * prod h[a_c, b_c]``. Membership is
tested with a 64-bit Zobrist hash of the whole configuration, updated by
differences, so a lookup never touches the (up to 48) mode values.

The result is a CSR matrix: memory is O(nnz) instead of O(n_cfg^2), and it can be
handed to :mod:`vib_sqd.sqd.eigensolvers`. The inputs (a term list of small
per-mode matrices and an integer configuration array) are exactly what a
selected-basis diagonalisation backend needs, so this module is the reference
implementation for such a port.
"""

from __future__ import annotations

import itertools

import numpy as np
import scipy.sparse as sp


class SubspaceOperator:
    """H restricted to ``configs``; build once, apply many times."""

    def __init__(self, terms, configs, *, seed: int = 12345, chunk: int = 20000, drop: float = 1e-14):
        self.configs = np.ascontiguousarray(configs, dtype=np.int64)
        self.n, self.n_modes = self.configs.shape
        if len(np.unique(self.configs, axis=0)) != self.n:
            raise ValueError("configs must be unique")
        n_vals = int(self.configs.max()) + 1
        for _, ops in terms:
            for h in ops.values():
                n_vals = max(n_vals, h.shape[0])
        self._zob = np.random.default_rng(seed).integers(
            1, np.iinfo(np.int64).max, size=(self.n_modes, n_vals), dtype=np.int64)
        self._keys = self._key(self.configs)
        if len(np.unique(self._keys)) != self.n:
            raise RuntimeError("hash collision among configurations; change seed")
        self._order = np.argsort(self._keys)
        self._sorted = self._keys[self._order]
        self.terms = terms
        self._chunk, self._drop = chunk, drop
        self._csr: sp.csr_matrix | None = None

    def _key(self, cfg: np.ndarray) -> np.ndarray:
        return self._zob[np.arange(self.n_modes), cfg].sum(axis=1)  # wraps mod 2**64

    def _lookup(self, keys: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(self._sorted, keys)
        pos = np.minimum(pos, self.n - 1)
        hit = self._sorted[pos] == keys
        return np.where(hit, self._order[pos], -1)

    def matrix(self) -> sp.csr_matrix:
        if self._csr is None:
            self._csr = self._assemble()
        return self._csr

    def _assemble(self) -> sp.csr_matrix:
        rows, cols, vals = [], [], []
        diag = np.zeros(self.n)
        cfg, base = self.configs, self._keys
        for coef, ops in self.terms:
            act = sorted(ops)
            if not act:
                diag += coef
                continue
            mats = [np.asarray(ops[c]) for c in act]
            sizes = [m.shape[0] for m in mats]
            for lo in range(0, self.n, self._chunk):
                a = np.arange(lo, min(lo + self._chunk, self.n))
                a_val = cfg[a][:, act]  # (m, |act|)
                k_rm = base[a] - self._zob[act, a_val].sum(axis=1)
                for combo in itertools.product(*[range(s) for s in sizes]):
                    b_val = np.array(combo)
                    v = np.full(len(a), coef)
                    for j, m in enumerate(mats):
                        v = v * m[a_val[:, j], b_val[j]]
                    live = np.abs(v) > self._drop
                    if not live.any():
                        continue
                    a_l, v_l = a[live], v[live]
                    key_b = k_rm[live] + self._zob[act, b_val].sum()
                    b = self._lookup(key_b)
                    ok = b >= 0
                    rows.append(a_l[ok])
                    cols.append(b[ok])
                    vals.append(v_l[ok])
        rows.append(np.arange(self.n))
        cols.append(np.arange(self.n))
        vals.append(diag)
        return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(self.n, self.n)).tocsr()

    def matmat(self, X: np.ndarray) -> np.ndarray:
        return self.matrix() @ X

    def diagonal(self) -> np.ndarray:
        return self.matrix().diagonal()
