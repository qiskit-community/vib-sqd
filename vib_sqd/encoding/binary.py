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

"""Binary (2 qubits per mode) encoding of modal configurations.

A mode with four modals ``0..3`` is stored in two qubits as the *logical code*
``code = b0 + 2 b1`` (``b0`` on the even qubit of the mode, little endian). The circuit starts in
the logical frame of a reference configuration ``ref``: logical modal 0 is the absolute modal
``ref[m]`` (modals 0 and ``ref[m]`` are exchanged). Every bit string is a valid configuration, so
there is no one-hot validity filter; instead a *level cap* ``sum_m modal_m <= cap`` removes
strongly excited configurations that are unlikely to be real.

Bit strings follow the Qiskit-Runtime pool convention used throughout: character ``q`` is qubit ``q``
(qubit 0 first). ``order[n]`` is the mode placed at line position ``n`` (default: identity).
"""

from __future__ import annotations

import numpy as np

N_MODALS = 4
QUBITS_PER_MODE = 2


def n_qubits(n_modes: int) -> int:
    """Circuit width of ``n_modes`` modes."""
    return QUBITS_PER_MODE * int(n_modes)


def positions(n_modes: int, order=None) -> np.ndarray:
    """``pos[m]`` = line position of mode ``m``."""
    if order is None:
        return np.arange(n_modes)
    pos = np.empty(n_modes, dtype=int)
    pos[np.asarray(order, dtype=int)] = np.arange(n_modes)
    return pos


def modal_permutation(ref) -> np.ndarray:
    """``perm[m, l]`` = absolute modal of logical modal ``l`` of mode ``m`` (modals 0 and ``ref[m]`` exchanged)."""
    ref = np.asarray(ref, dtype=np.int64)
    perm = np.tile(np.arange(N_MODALS), (len(ref), 1))
    for m, r in enumerate(ref):
        if r:
            perm[m, 0], perm[m, r] = r, 0
    return perm


def bitstrings_to_array(strings) -> np.ndarray:
    """List of ``'0101...'`` strings -> ``(S, n)`` uint8 array (column ``q`` = qubit ``q``)."""
    return np.array([[c == "1" for c in s] for s in strings], dtype=np.uint8)


def array_to_bitstrings(bits: np.ndarray) -> list[str]:
    """Inverse of :func:`bitstrings_to_array`."""
    return ["".join("1" if b else "0" for b in row) for row in np.asarray(bits)]


def decode_bits(bits: np.ndarray, ref, order=None) -> np.ndarray:
    """``(S, 2k)`` bit array -> ``(S, k)`` absolute modal configurations."""
    bits = np.asarray(bits, dtype=np.int64)
    k = len(ref)
    pos = positions(k, order)
    perm = modal_permutation(ref)
    out = np.empty((bits.shape[0], k), dtype=np.int64)
    for m in range(k):
        logical = bits[:, 2 * pos[m]] + 2 * bits[:, 2 * pos[m] + 1]
        out[:, m] = perm[m][logical]
    return out


def encode_configs(configs: np.ndarray, ref, order=None) -> np.ndarray:
    """``(S, k)`` absolute modal configurations -> ``(S, 2k)`` bit array (inverse of :func:`decode_bits`)."""
    configs = np.asarray(configs, dtype=np.int64)
    k = len(ref)
    pos = positions(k, order)
    perm = modal_permutation(ref)
    inv = np.argsort(perm, axis=1)  # absolute -> logical (the exchange is an involution)
    bits = np.zeros((configs.shape[0], 2 * k), dtype=np.uint8)
    for m in range(k):
        logical = inv[m][configs[:, m]]
        bits[:, 2 * pos[m]] = logical & 1
        bits[:, 2 * pos[m] + 1] = (logical >> 1) & 1
    return bits


def config_levels(configs: np.ndarray) -> np.ndarray:
    """Excitation level ``sum_m modal_m`` of every configuration."""
    return np.asarray(configs).sum(axis=1)


def level_cap_mask(configs: np.ndarray, cap: int) -> np.ndarray:
    """Boolean mask of configurations with level ``<= cap``."""
    return config_levels(configs) <= cap


def apply_level_cap(configs: np.ndarray, counts: np.ndarray, cap: int) -> tuple[np.ndarray, np.ndarray]:
    """Drop configurations above the level cap (counts follow)."""
    keep = level_cap_mask(configs, cap)
    return np.asarray(configs)[keep], np.asarray(counts)[keep]


def config_keys(configs: np.ndarray) -> np.ndarray:
    """Base-4 integer key of every configuration (mode 0 most significant); needs ``k <= 31``."""
    configs = np.asarray(configs, dtype=np.int64)
    key = np.zeros(configs.shape[0], dtype=np.int64)
    for m in range(configs.shape[1]):
        key = key * N_MODALS + configs[:, m]
    return key


def keys_to_configs(keys: np.ndarray, n_modes: int) -> np.ndarray:
    """Inverse of :func:`config_keys`."""
    keys = np.asarray(keys, dtype=np.int64).copy()
    out = np.empty((len(keys), n_modes), dtype=np.int64)
    for m in range(n_modes - 1, -1, -1):
        out[:, m] = keys % N_MODALS
        keys //= N_MODALS
    return out


def decode_counts(counts: dict, ref, order=None) -> tuple[np.ndarray, np.ndarray]:
    """``{bitstring: n}`` -> ``(configs (D, k), weights (D,))`` merged over identical configurations."""
    strs = list(counts)
    cfg = decode_bits(bitstrings_to_array(strs), ref, order)
    w = np.array([counts[s] for s in strs], dtype=float)
    keys = config_keys(cfg)
    u, inv = np.unique(keys, return_inverse=True)
    return keys_to_configs(u, len(ref)), np.bincount(inv, weights=w)
