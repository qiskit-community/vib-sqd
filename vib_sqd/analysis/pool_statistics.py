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

"""Statistics of sampled configuration pools.

* :func:`good_turing_coverage` - the Good-Turing estimate of the probability mass already seen,
  ``1 - n_1 / n`` with ``n_1`` the number of configurations observed exactly once (sample-only,
  no reference vector needed).
* :func:`pool_summary` - shots, distinct configurations, singleton fraction, coverage, level histogram.
* :func:`weight_coverage` - the weight of a reference vector inside a pool (needs the reference).
"""

from __future__ import annotations

import numpy as np

from vib_sqd.encoding.binary import config_keys, config_levels


def good_turing_coverage(counts: np.ndarray) -> float:
    """Good-Turing sample coverage ``1 - n_1 / n`` of integer ``counts`` of distinct species."""
    c = np.asarray(counts, dtype=float)
    n = c.sum()
    return float(1.0 - np.sum(c == 1) / n) if n > 0 else 0.0


def pool_summary(configs: np.ndarray, counts: np.ndarray) -> dict:
    """Summary of a distinct pool."""
    c = np.asarray(counts, float)
    lv = config_levels(configs)
    return {"shots": float(c.sum()), "distinct": int(len(c)), "singleton_fraction": float(np.mean(c == 1)) if len(c) else 0.0,
            "good_turing": good_turing_coverage(c), "level_hist": np.bincount(lv, weights=c).tolist() if len(c) else []}


def weight_coverage(pool_configs: np.ndarray, ref_configs: np.ndarray, ref_weights: np.ndarray) -> float:
    """Fraction of the reference weight (``|c|^2``) carried by configurations that are in the pool."""
    w = np.asarray(ref_weights, float)
    inside = np.isin(config_keys(ref_configs), config_keys(pool_configs))
    return float(w[inside].sum() / w.sum())
