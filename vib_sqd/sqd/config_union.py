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

"""Combining configuration sources before one diagonalisation.

The subspace Hamiltonian only needs a list of configurations, so a classically
selected set (RRBPM beam search) can be enlarged with quantum samples, with
cheap classical neighbours, or with more beam configurations, and every variant
is diagonalised by the same code. The helpers here build and compare such sets:

* ``unique_rows`` / ``union`` keep the first occurrence, so the order of the
  arguments sets the priority (beam first, additions after) and a fixed
  addition budget can be taken from the front of the new configurations;
* ``neighbours`` returns single (and double) modal changes of seed
  configurations, the classical baseline an extra quantum sample must beat;
* ``novel`` returns the rows of one set that are not in another.
"""
from __future__ import annotations

import numpy as np


def _keys(configs: np.ndarray, n_vals: int) -> np.ndarray:
    """One integer-like key per row (exact for D*log2(M) <= 63, else a 64-bit hash)."""
    c = np.asarray(configs, dtype=np.int64)
    d = c.shape[1]
    if d * np.log2(max(n_vals, 2)) <= 62:
        return c @ (n_vals ** np.arange(d - 1, -1, -1, dtype=np.int64))
    rng = np.random.default_rng(12345)
    w = rng.integers(1, 2**61, size=d, dtype=np.int64)
    return (c * w).sum(axis=1)  # wraps modulo 2**64: collisions negligible for <1e9 rows


def unique_rows(configs: np.ndarray, n_vals: int) -> np.ndarray:
    """Rows without duplicates, first occurrence kept, order preserved."""
    configs = np.asarray(configs, dtype=np.int64)
    _, first = np.unique(_keys(configs, n_vals), return_index=True)
    return configs[np.sort(first)]


def union(parts, n_vals: int) -> np.ndarray:
    """Concatenate and deduplicate (earlier parts take priority)."""
    return unique_rows(np.concatenate([np.asarray(p, dtype=np.int64) for p in parts if len(p)]), n_vals)


def novel(configs: np.ndarray, known: np.ndarray, n_vals: int) -> np.ndarray:
    """Rows of ``configs`` (deduplicated) that do not occur in ``known``."""
    configs = unique_rows(configs, n_vals)
    if not len(known):
        return configs
    return configs[~np.isin(_keys(configs, n_vals), _keys(known, n_vals))]


def neighbours(seeds: np.ndarray, n_vals: int, order: int = 1, limit: int | None = None) -> np.ndarray:
    """Configurations that differ from a seed in one (``order=1``) or one or two (``order=2``) modes.

    Seeds are expanded in the order given, so with seeds sorted by weight the
    first ``limit`` rows are the neighbours of the heaviest configurations.
    """
    seeds = np.asarray(seeds, dtype=np.int64)
    d = seeds.shape[1]
    out = []
    n = 0
    for s in seeds:
        rows = []
        for i in range(d):
            for a in range(n_vals):
                if a != s[i]:
                    r = s.copy()
                    r[i] = a
                    rows.append(r)
                    if order >= 2:
                        for j in range(i + 1, d):
                            for b in range(n_vals):
                                if b != s[j]:
                                    r2 = r.copy()
                                    r2[j] = b
                                    rows.append(r2)
        out.append(np.array(rows))
        n += len(rows)
        if limit is not None and n >= 4 * limit:
            break
    res = unique_rows(np.concatenate(out), n_vals) if out else np.empty((0, d), dtype=np.int64)
    return res[:limit] if limit is not None else res


def equal_n_union(first: np.ndarray, second: np.ndarray, n: int, n_vals: int = 4, ratio: tuple[int, int] = (1, 1)) -> np.ndarray:
    """Union of two ranked configuration lists with exactly ``n`` rows (or fewer if the lists are exhausted).

    ``first`` and ``second`` are ordered by priority (e.g. heat-bath rank and sample count). The target
    split follows ``ratio`` (default 1:1); configurations already taken are skipped, and a list that
    runs out of new rows hands its unused share to the other one. Used for equal-``N`` comparisons of
    a classical selection, a quantum sample and their union.
    """
    first, second = unique_rows(first, n_vals), unique_rows(second, n_vals)
    n1 = int(round(n * ratio[0] / (ratio[0] + ratio[1])))
    take1 = first[:n1]
    rest2 = novel(second, take1, n_vals)
    take2 = rest2[: n - len(take1)]
    out = np.vstack([take1, take2]) if len(take2) else take1
    if len(out) < n:  # the second list is short: top up from the first
        extra = novel(first, out, n_vals)[: n - len(out)]
        out = np.vstack([out, extra]) if len(extra) else out
    return out
