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

"""Post-processing of reset-verified binary-encoded hardware samples.

Pipeline: (1) reset verification keeps the shots whose ``cinit`` register is all zero,
(2) the surviving ``cdata`` strings are decoded to modal configurations
(:func:`vib_sqd.encoding.binary.decode_bits`), (3) a level cap removes strongly excited
configurations, (4) distinct configurations and their counts form the pool. The control
circuit (same two-qubit gates, ideal output = reference) measures the per-bit flip rate of the
device, which feeds the MAP recovery of :mod:`vib_sqd.sqd.recovery`.
"""

from __future__ import annotations

import numpy as np

from vib_sqd.encoding import binary


def reset_verified(cinit: np.ndarray, cdata: np.ndarray) -> tuple[np.ndarray, dict]:
    """Keep the shots with ``cinit == 0`` everywhere; returns ``(cdata kept, meta)``.

    ``cinit`` and ``cdata`` are ``(shots, n)`` bit arrays. ``meta`` has ``shots``, ``n_pass``,
    ``pass_fraction`` and the per-qubit rate of ones in ``cinit`` (``cinit_flip``).
    """
    cinit = np.asarray(cinit)
    ok = ~cinit.astype(bool).any(axis=1)
    meta = {"shots": int(len(ok)), "n_pass": int(ok.sum()), "pass_fraction": float(ok.mean()) if len(ok) else 0.0,
            "cinit_flip": cinit.mean(axis=0).tolist() if len(ok) else []}
    return np.asarray(cdata)[ok], meta


def distinct_pool(configs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct configurations of a shot list and their counts (descending count, then key)."""
    keys = binary.config_keys(configs)
    u, cnt = np.unique(keys, return_counts=True)
    order = np.lexsort((u, -cnt))
    return binary.keys_to_configs(u[order], configs.shape[1]), cnt[order].astype(float)


def pool_from_bits(bits: np.ndarray, ref, order=None, level_cap: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Decode verified bit strings and return the distinct pool ``(configs, counts)``; optional level cap."""
    cfg = binary.decode_bits(bits, ref, order)
    if level_cap is not None:
        cfg = cfg[binary.level_cap_mask(cfg, level_cap)]
    return distinct_pool(cfg)


def control_flip_rates(control_bits: np.ndarray, expected: np.ndarray | None = None) -> dict:
    """Per-qubit deviation of control-circuit shots from their ideal output (all zeros by default).

    Returns per-qubit ``rates``, their mean ``p_flip`` (the per-bit flip probability used by the MAP
    recovery), a binomial standard error of that mean over qubits and the fraction of shots equal to
    the ideal string (``exact_fraction``).
    """
    b = np.asarray(control_bits, dtype=np.uint8)
    exp = np.zeros(b.shape[1], dtype=np.uint8) if expected is None else np.asarray(expected, dtype=np.uint8)
    dev = b ^ exp[None, :]
    rates = dev.mean(axis=0)
    n = b.shape[0]
    p = float(rates.mean())
    return {"rates": rates.tolist(), "p_flip": p, "se": float(np.sqrt(p * (1 - p) / max(n * b.shape[1], 1))),
            "exact_fraction": float((~dev.astype(bool).any(axis=1)).mean()), "shots": int(n)}


def expected_exact_fraction(p_flip: float, n_qubits: int) -> float:
    """Probability that independent flips leave an ``n_qubits`` string untouched: ``(1 - p)^n``."""
    return float((1.0 - p_flip) ** n_qubits)
