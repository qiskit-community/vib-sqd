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

"""n-mode (cut-HDMR) expansion of a surface on a tensor grid of one-mode nodes.

``V(q) = V0 + sum_i V_i(q_i) + sum_{i<j} V_ij(q_i, q_j) + ...`` up to order ``n``, where
every component is the surface cut through the reference point ``q = 0`` minus all
lower-order components. Components are stored on the product grid of the nodes and
interpolated with tensor-product Lagrange polynomials, so a surface made of at most
``n``-body polynomial terms of degree below the number of nodes is reproduced
exactly at any point (up to round-off).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence

import numpy as np

Subset = tuple[int, ...]


def mode_subsets(n_modes: int, order: int) -> list[Subset]:
    """All subsets of modes with 1 .. ``order`` members, ordered by size, then lexicographically."""
    out: list[Subset] = []
    for k in range(1, order + 1):
        out.extend(itertools.combinations(range(n_modes), k))
    return out


def n_grid_points(n_modes: int, order: int, n_nodes: int) -> int:
    """Number of surface evaluations of an n-mode expansion (reference point included once)."""
    from math import comb

    return 1 + sum(comb(n_modes, k) * (n_nodes - 1) ** k for k in range(1, order + 1))


def lagrange_weights(nodes: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``(len(x), n)`` matrix ``W`` with ``f(x) = W @ f(nodes)`` for the interpolating polynomial."""
    z = np.asarray(nodes, dtype=float)
    x = np.asarray(x, dtype=float)
    n = z.size
    w = np.ones((x.size, n))
    for j in range(n):
        for k in range(n):
            if k != j:
                w[:, j] *= (x - z[k]) / (z[j] - z[k])
    return w


def _embed(arr: np.ndarray, sub_pos: Sequence[int], ndim: int) -> np.ndarray:
    """View ``arr`` (axes = ``sub_pos`` of a ``ndim``-dimensional grid) broadcastable to the full grid."""
    shape = [1] * ndim
    for ax, p in enumerate(sub_pos):
        shape[p] = arr.shape[ax]
    return arr.reshape(shape)


class NModeExpansion:
    """Cut-HDMR expansion on a common grid of ``nodes`` (the node ``0`` must be a grid node: the cut point).

    Parameters
    ----------
    n_modes, order : number of modes and highest coupling order.
    nodes : 1D array of grid nodes shared by all modes (must contain 0.0).
    components : mapping ``subset -> array`` of shape ``(len(nodes),) * len(subset)``.
    v0 : value at the reference point.
    """

    def __init__(self, n_modes: int, order: int, nodes: np.ndarray, components: dict[Subset, np.ndarray], v0: float):
        self.n_modes, self.order = int(n_modes), int(order)
        self.nodes = np.asarray(nodes, dtype=float)
        self.components = components
        self.v0 = float(v0)

    @classmethod
    def from_function(cls, func: Callable[[np.ndarray], np.ndarray], n_modes: int, order: int, nodes: np.ndarray) -> NModeExpansion:
        """Build the expansion by evaluating ``func`` (vectorised: ``(P, n_modes) -> (P,)``) on the cut grids."""
        nodes = np.asarray(nodes, dtype=float)
        i0 = int(np.argmin(np.abs(nodes)))
        if abs(nodes[i0]) > 1e-12:
            raise ValueError("nodes must contain 0.0 (the reference point of the cuts)")
        v0 = float(func(np.zeros((1, n_modes)))[0])
        comps: dict[Subset, np.ndarray] = {}
        for sub in mode_subsets(n_modes, order):
            k = len(sub)
            mesh = np.stack(np.meshgrid(*([nodes] * k), indexing="ij"), axis=-1).reshape(-1, k)
            q = np.zeros((mesh.shape[0], n_modes))
            q[:, list(sub)] = mesh
            f = np.asarray(func(q), dtype=float).reshape((nodes.size,) * k) - v0
            for r in range(1, k):
                for t in itertools.combinations(range(k), r):
                    f = f - _embed(comps[tuple(sub[p] for p in t)], t, k)
            comps[sub] = f
        return cls(n_modes, order, nodes, comps, v0)

    def evaluate(self, q: np.ndarray, subsets: Sequence[Subset] | None = None) -> np.ndarray:
        """Surface values at ``q`` of shape ``(P, n_modes)``; coordinates outside the node range are clipped to it."""
        q = np.atleast_2d(np.asarray(q, dtype=float))
        qc = np.clip(q, self.nodes[0], self.nodes[-1])
        w = [lagrange_weights(self.nodes, qc[:, m]) for m in range(self.n_modes)]
        out = np.full(q.shape[0], self.v0)
        letters = "abcdefgh"
        for sub in (subsets if subsets is not None else self.components):
            k = len(sub)
            spec = ",".join("p" + letters[i] for i in range(k)) + "," + letters[:k] + "->p"
            out += np.einsum(spec, *[w[m] for m in sub], self.components[sub], optimize=True)
        return out

    def order_error(self, func: Callable[[np.ndarray], np.ndarray], q: np.ndarray, max_order: int | None = None) -> float:
        """RMS deviation of the expansion truncated at ``max_order`` from ``func`` at the points ``q``."""
        subs = [s for s in self.components if max_order is None or len(s) <= max_order]
        return float(np.sqrt(np.mean((self.evaluate(q, subs) - func(q)) ** 2)))

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Flat ``npz``-friendly dictionary (``comp_i_j_k`` keys)."""
        d = {"nodes": self.nodes, "v0": np.array(self.v0), "order": np.array(self.order), "n_modes": np.array(self.n_modes)}
        for s, a in self.components.items():
            d["comp_" + "_".join(map(str, s))] = a
        return d

    @classmethod
    def from_arrays(cls, d) -> NModeExpansion:
        comps = {tuple(int(x) for x in k[5:].split("_")): np.asarray(d[k]) for k in d if k.startswith("comp_")}
        return cls(int(d["n_modes"]), int(d["order"]), np.asarray(d["nodes"]), comps, float(d["v0"]))
