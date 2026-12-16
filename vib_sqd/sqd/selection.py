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

"""Heat-bath configuration interaction (HCI) selection for sum-of-products Hamiltonians.

Starting from a seed configuration, the subspace is grown in rounds: the ground state of the
current subspace is computed, the candidates (single and double modal changes of the heaviest
configurations) are scored by the first-order amplitude ``|sum_a H_{b a} c_a|`` and the best
ones are added. The subspace of a given size ``n`` is the classical baseline that a sampled
subspace of the same size is compared with.
"""

from __future__ import annotations

import numpy as np

from .config_union import neighbours, novel, unique_rows
from .eigensolvers import solve_lowest
from .sparse_subspace import GroupedSubspaceOperator, merge_by_active_set


def ground_state(terms, configs: np.ndarray, tol: float = 1e-8, merged=None):
    """Lowest eigenpair ``(energy, vector, operator)`` of the Hamiltonian restricted to ``configs``."""
    op = GroupedSubspaceOperator(terms, configs, merged=merged)
    r = solve_lowest(op.matmat, op.diagonal(), 1, tol=tol)
    return float(r.evals[0]), r.evecs[:, 0], op


def candidate_scores(terms, configs: np.ndarray, vec: np.ndarray, candidates: np.ndarray, n_vals: int = 4, merged=None) -> np.ndarray:
    """First-order amplitudes ``|sum_a H_{b a} c_a|`` of ``candidates`` (not in ``configs``)."""
    allc = np.vstack([configs, candidates])
    h = GroupedSubspaceOperator(terms, allc, merged=merged).matrix()
    n = len(configs)
    return np.abs(h[n:, :n] @ vec)


def heat_bath_select(terms, n_target: int, n_modes: int, n_vals: int = 4, seed: np.ndarray | None = None, growth: float = 2.0,
                     n_seeds_for_singles: int = 150, n_seeds_for_doubles: int = 5, max_candidates: int = 6000) -> tuple[np.ndarray, np.ndarray]:
    """Grow a subspace to ``n_target`` configurations; returns ``(configs ordered by selection, ground vector)``.

    The returned configuration order is the order of insertion (a prefix of length ``n`` is itself the
    subspace of size ``n`` reached on the way). ``growth`` is the factor by which the subspace grows per round.
    The candidates of a round are the single changes of the ``n_seeds_for_singles`` heaviest configurations and the double
    changes of the ``n_seeds_for_doubles`` heaviest ones (at most ``max_candidates``): scoring cost grows with the subspace
    plus the candidates, so the defaults suit subspaces up to a few thousand configurations on a laptop.
    """
    merged = merge_by_active_set(terms)
    cfg = np.zeros((1, n_modes), dtype=np.int64) if seed is None else np.atleast_2d(np.asarray(seed, dtype=np.int64))
    while True:
        e, vec, _ = ground_state(terms, cfg, merged=merged)
        if len(cfg) >= n_target:
            return cfg[:n_target], vec[:n_target] if len(vec) >= n_target else vec
        top = cfg[np.argsort(-np.abs(vec))]
        singles = neighbours(top[:n_seeds_for_singles], n_vals, order=1)
        doubles = neighbours(top[:n_seeds_for_doubles], n_vals, order=2)
        cand = novel(np.vstack([singles, doubles]), cfg, n_vals)
        if len(cand) > max_candidates:  # keep the candidates closest to the heaviest configurations (generation order)
            cand = cand[:max_candidates]
        if not len(cand):
            return cfg, vec
        sc = candidate_scores(terms, cfg, vec, cand, n_vals, merged=merged)
        k = min(max(int(len(cfg) * (growth - 1.0)), 1), n_target - len(cfg), len(cand))
        cfg = np.vstack([cfg, cand[np.argsort(-sc)[:k]]])
