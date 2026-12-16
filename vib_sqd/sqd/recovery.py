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

r"""Recovering configurations from noisy binary-encoded samples.

With the compact binary encoding every bitstring is a valid configuration, so the one-hot validity filter and the
particle-number repair of electronic SQD (Robledo-Moreno et al., Sci. Adv. 2025) have nothing to detect. Two
remedies are implemented here, and tested in ``emulate_hardware_sampling`` / ``recovery_study``:

* ``map_decode``: Bayesian (maximum a posteriori) decoding. For an observed configuration ``x`` and a bit-flip rate
  ``p`` per register qubit, the likelihood of a true configuration ``c`` that differs from ``x`` in register ``m`` is
  ``(p/(1-p))^d`` with ``d`` the Hamming distance of the two register codes. Combined with a classical prior on how
  plausible ``c`` is (here the weight of the RRBPM vector), ``x`` is replaced by the most probable ``c`` among ``x`` and
  its single-register changes.
* ``erasure_map_decode``: for a dual-rail register (each bit stored as two qubits, valid if they differ; Park et al.,
  arXiv:2607.10227) a violated pair marks *which* bit is wrong but not its value; the value is chosen by the prior.

Both take the prior as a function ``prior(configs) -> weights``.
"""
from __future__ import annotations

import numpy as np


def popcount(x):
    x = np.asarray(x)
    out = np.zeros(x.shape, dtype=np.int64)
    while x.any():
        out += x & 1
        x = x >> 1
    return out


def map_decode(configs, prior, p_flip, registers, n_vals: int = 4):
    """Replace every configuration by the most probable true configuration among itself and its single-register changes."""
    cfgs = np.asarray(configs, dtype=np.int64)
    if not len(cfgs):
        return cfgs
    best = cfgs.copy()
    best_score = np.maximum(np.asarray(prior(cfgs), dtype=float), 1e-300)
    r = p_flip / (1.0 - p_flip)
    for m in registers:
        for b in range(n_vals):
            mask = cfgs[:, m] != b
            if not mask.any():
                continue
            cand = cfgs[mask].copy()
            cand[:, m] = b
            d = popcount(b ^ cfgs[mask, m])
            sc = np.maximum(np.asarray(prior(cand), dtype=float), 1e-300) * r ** d
            idx = np.flatnonzero(mask)
            better = sc > best_score[idx]
            best[idx[better]] = cand[better]
            best_score[idx[better]] = sc[better]
    return best


def erasure_map_decode(configs, erased, prior):
    """Fill the erased bits of each configuration (``erased``: (n, D, 2) booleans) with the values the prior prefers.

    Handles up to two erased bits per configuration (``2**2`` candidate fills); the caller drops the rest.
    """
    cfgs = np.asarray(configs, dtype=np.int64).copy()
    erased = np.asarray(erased, dtype=bool)
    n, d, _ = erased.shape
    flat = erased.reshape(n, d * 2)
    n_er = flat.sum(axis=1)
    todo = np.flatnonzero((n_er >= 1) & (n_er <= 2))
    if not len(todo):
        return cfgs
    # positions of the first and second erased bit of each shot to repair
    order = np.argsort(~flat[todo], axis=1, kind="stable")      # erased positions first
    p1, p2 = order[:, 0], order[:, 1]
    has2 = n_er[todo] == 2
    best = None
    best_score = np.full(len(todo), -1.0)
    for t in range(4):
        v1, v2 = t & 1, (t >> 1) & 1
        cand = cfgs[todo].copy()
        for pos, val, ok in ((p1, v1, np.ones(len(todo), bool)), (p2, v2, has2)):
            reg, bit = pos // 2, pos % 2
            rows = np.flatnonzero(ok)
            cur = cand[rows, reg[rows]]
            cand[rows, reg[rows]] = (cur & ~(1 << bit[rows])) | (val << bit[rows])
        sc = np.maximum(np.asarray(prior(cand), dtype=float), 1e-300)
        if best is None:
            best, best_score = cand.copy(), sc
        else:
            better = sc > best_score
            best[better] = cand[better]
            best_score[better] = sc[better]
    cfgs[todo] = best
    return cfgs


def prior_from_vector(ref_configs, ref_weights, floor: float = 1e-12):
    """Prior ``prior(configs) -> weights`` from a classical reference vector (weights = ``|c|^2``).

    Configurations absent from the reference receive ``floor``. Keys are base-4 integers, so at most
    31 modes are supported.
    """
    from vib_sqd.encoding.binary import config_keys

    keys = config_keys(np.asarray(ref_configs))
    order = np.argsort(keys)
    sk, sw = keys[order], np.asarray(ref_weights, float)[order]

    def prior(cfgs):
        k = config_keys(np.asarray(cfgs))
        pos = np.minimum(np.searchsorted(sk, k), len(sk) - 1)
        return np.where(sk[pos] == k, sw[pos], floor)

    return prior


def recover_pool(configs, counts, prior, p_flip: float, n_vals: int = 4):
    """MAP-recover a distinct pool: decode every configuration, merge duplicates, keep the counts.

    Returns ``(configs, counts)`` of the recovered distinct pool.
    """
    from vib_sqd.encoding.binary import config_keys, keys_to_configs

    cfg = np.asarray(configs, dtype=np.int64)
    rec = map_decode(cfg, prior, p_flip, range(cfg.shape[1]), n_vals)
    keys = config_keys(rec)
    u, inv = np.unique(keys, return_inverse=True)
    return keys_to_configs(u, cfg.shape[1]), np.bincount(inv, weights=np.asarray(counts, float))
