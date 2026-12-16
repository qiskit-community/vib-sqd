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

r"""Guard against n-mode truncation holes.

A truncated n-mode surface ``V_n`` can fall far below the full surface ``V`` (or become
negative) in regions the expansion was never fitted. A configuration-interaction (CI) vector
that finds such a hole collapses into it and gives unphysical energies. The guard samples
``|Psi(Q)|^2`` of a CI vector in the product basis of modals,

``Psi(Q) = sum_I c_I prod_k phi_{I_k}^{(k)}(Q_k)``,   ``phi_j^{(k)} = sum_n R^{(k)}_{jn} psi_n``,

by Metropolis sampling, evaluates ``V_n`` and ``V`` there and reports a verdict
``PASS`` / ``WARN`` / ``FAIL`` per state from

* ``P(V_n < 0)`` and the mean ``<V_n - V>`` with its standard error (spread of the chain means),
* optionally the lowest excitation against the lowest harmonic frequency and the ground-state drop between
  successive subspace sizes.

The surfaces are passed as callables so that the guard has no dependency on a particular
potential: ``v_model(Q) -> (P,)`` (the surface of the Hamiltonian) and ``v_full(Q) -> (P,)``
(the reference surface, or ``None``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

#: thresholds (energies in cm^-1)
THRESHOLDS = {"fail_P": 1e-3, "fail_dV": -200.0, "warn_dV": -100.0, "warn_dE0": 60.0}
#: sampler settings (chains, burn-in sweeps, kept samples per chain, thinning)
MODES = {
    "toy": {"chains": 8, "burn": 50, "keep": 20, "thin": 2},
    "cheap": {"chains": 32, "burn": 100, "keep": 25, "thin": 4},
    "full": {"chains": 128, "burn": 500, "keep": 400, "thin": 10},
}
_ORDER = {"PASS": 0, "WARN": 1, "FAIL": 2}


def ho_functions(xp, q, nmax: int):
    """Harmonic-oscillator eigenfunctions ``psi_0 .. psi_{nmax-1}`` at ``q``; shape ``q.shape + (nmax,)``.

    Dimensionless coordinate ``q = (a + a^dagger) / sqrt(2)``; recurrence
    ``psi_{n+1} = sqrt(2/(n+1)) q psi_n - sqrt(n/(n+1)) psi_{n-1}``.
    """
    q = xp.asarray(q, dtype=xp.float64)
    out = [xp.exp(-0.5 * q * q) * np.pi**-0.25]
    if nmax > 1:
        out.append(np.sqrt(2.0) * q * out[0])
    for n in range(1, nmax - 1):
        out.append(np.sqrt(2.0 / (n + 1)) * q * out[n] - np.sqrt(n / (n + 1.0)) * out[n - 1])
    return xp.stack(out, axis=-1)


class Wavefunction:
    """CI wavefunction ``Psi(Q)`` for configurations ``cfgs`` (``(N, D)`` modal indices), coefficients ``c``
    and modal rotations ``rots`` (``D`` arrays ``(M, n_ho)``), evaluated as a coherent sum.

    ``xp`` is ``numpy`` (default) or ``cupy`` (optional; imported by the caller, never here).
    """

    def __init__(self, cfgs, c, rots, xp=np, max_elements: int = int(5e7)):
        cfgs = np.asarray(cfgs)
        n, d = cfgs.shape
        m = int(rots[0].shape[0])
        self.D, self.M, self.N, self.xp = d, m, n, xp
        nz = cfgs > 0
        k = max(int(nz.sum(1).max()) if n else 0, 1)
        self.K = k
        order = np.argsort(~nz, axis=1, kind="stable")[:, :k]
        lv = np.take_along_axis(cfgs, order, axis=1).astype(np.int64)
        has = np.take_along_axis(nz, order, axis=1)
        self.idx = xp.asarray(np.where(has, order * m + lv, d * m).astype(np.int32))  # d*m: constant-one column
        self.c = xp.asarray(np.asarray(c, dtype=np.float64))
        self.rots = xp.asarray(np.stack([np.asarray(r, float) for r in rots]))
        self.n_ho = int(rots[0].shape[1])
        self.max_elements = max_elements

    def amplitude(self, q):
        """``(log|prod phi_0|, S)`` with ``Psi = sign * prod_k phi_0(Q_k) * S`` (``S`` the CI sum of ratios)."""
        xp = self.xp
        q = xp.asarray(q, dtype=xp.float64)
        b = q.shape[0]
        phi = xp.einsum("kjn,bkn->bkj", self.rots, ho_functions(xp, q, self.n_ho))
        p0 = phi[:, :, 0]
        ok = (xp.abs(p0) > 1e-300).all(axis=1)
        p0s = xp.where(xp.abs(p0) > 1e-300, p0, 1.0)
        ratio = (phi / p0s[:, :, None]).reshape(b, self.D * self.M)
        ratio = xp.concatenate([ratio, xp.ones((b, 1))], axis=1)
        step = max(1, self.max_elements // (b * self.K))
        s = xp.zeros(b)
        for lo in range(0, self.N, step):
            s += ratio[:, self.idx[lo:lo + step]].prod(axis=2) @ self.c[lo:lo + step]
        lp0 = xp.where(ok, xp.log(xp.abs(p0s)).sum(axis=1), -xp.inf)
        return lp0, s

    def log_prob(self, q):
        """``log |Psi(Q)|^2``."""
        xp = self.xp
        lp0, s = self.amplitude(q)
        with np.errstate(divide="ignore"):
            lg = 2.0 * (lp0 + xp.log(xp.abs(s)))
        return xp.where(xp.isfinite(lg), lg, -xp.inf)


def metropolis(wf: Wavefunction, n_chains: int, n_burn: int, n_keep: int, thin: int, seed: int = 0, step0: float = 0.45, target: float = 0.3):
    """Random-walk Metropolis for ``|Psi|^2`` with all chains in parallel and one global step adapted during burn-in.

    Returns ``(Q, info)`` with ``Q`` of shape ``(n_chains, n_keep, D)``.
    """
    xp = wf.xp
    rng = np.random.default_rng(seed)
    q = xp.asarray(rng.normal(scale=np.sqrt(0.5), size=(n_chains, wf.D)))
    lg = wf.log_prob(q)
    for _ in range(50):  # every chain must start at non-zero weight
        bad = ~xp.isfinite(lg)
        if not bool(bad.any()):
            break
        q[bad] = xp.asarray(rng.normal(scale=np.sqrt(0.5), size=(int(bad.sum()), wf.D)))
        lg = wf.log_prob(q)

    def sweep(step):
        nonlocal q, lg
        qp = q + step * xp.asarray(rng.normal(size=q.shape))
        lgp = wf.log_prob(qp)
        u = xp.asarray(np.log(rng.random(n_chains)))
        acc = xp.isfinite(lgp) & (u < lgp - lg)
        q = xp.where(acc[:, None], qp, q)
        lg = xp.where(acc, lgp, lg)
        return float(acc.mean())

    step, done = step0, 0
    while done < n_burn:
        blk = min(25, n_burn - done)
        acc = float(np.mean([sweep(step) for _ in range(blk)]))
        done += blk
        step = float(np.clip(step * np.exp(0.8 * (acc - target)), 1e-3, 3.0))
    out = np.empty((n_chains, n_keep, wf.D))
    accs = []
    for t in range(n_keep):
        for _ in range(thin):
            accs.append(sweep(step))
        out[:, t] = np.asarray(q.get() if hasattr(q, "get") else q)
    return out, {"step": step, "acc": float(np.mean(accs)) if accs else None, "seed": seed}


def chain_stats(x: np.ndarray) -> tuple[float, float]:
    """Mean and standard error from the spread of per-chain means (``x``: ``(chains, samples)``)."""
    m = np.asarray(x, float).mean(axis=1)
    se = float(m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else float("nan")
    return float(m.mean()), se


def verdict_state(r: dict, harmonic_min_cm: float | None = None, prev_e0: float | None = None) -> tuple[str, list[str]]:
    """Verdict and reasons of one sampled state ``r`` (keys of :func:`guard_vectors`)."""
    th = THRESHOLDS
    v, why = "PASS", []

    def up(level: str, msg: str):
        nonlocal v
        if _ORDER[level] > _ORDER[v]:
            v = level
        why.append(msg)

    p, dv, se = r["P_neg"], r["dV_mean"], r["dV_se"]
    if p > th["fail_P"]:
        up("FAIL", f"P(V_n<0)={p:.2g}>{th['fail_P']:g}")
    if dv + 3 * se < th["fail_dV"]:
        up("FAIL", f"<V_n-V>={dv:.0f}+-{se:.0f} < {th['fail_dV']:.0f}")
    elif dv + 3 * se < th["warn_dV"]:
        up("WARN", f"<V_n-V>={dv:.0f}+-{se:.0f} < {th['warn_dV']:.0f}")
    if r["n_neg"] > 0 and p <= th["fail_P"]:
        up("WARN", f"{r['n_neg']} sample(s) with V_n<0")
    if r.get("n_full_neg", 0) > 0:
        up("WARN", "V_full<0 at samples (test not meaningful)")
    if harmonic_min_cm and r.get("kind") == "root" and r.get("n") == 1 and r.get("nu_cm", np.inf) < harmonic_min_cm:
        up("WARN", f"lowest root {r['nu_cm']:.0f} < lowest harmonic {harmonic_min_cm:.0f}")
    if prev_e0 is not None and r.get("n") == 0 and r.get("kind") == "root" and r["E_cm"] - prev_e0 < -th["warn_dE0"]:
        up("WARN", f"E0 dropped {r['E_cm'] - prev_e0:.0f} cm-1 since the previous subspace")
    return v, why


def guard_vectors(
    cfgs: np.ndarray,
    vectors: np.ndarray,
    rots: Sequence[np.ndarray],
    v_model: Callable[[np.ndarray], np.ndarray],
    v_full: Callable[[np.ndarray], np.ndarray] | None = None,
    states: Sequence[int] = (0,),
    table: Sequence[dict] | None = None,
    mode: str = "cheap",
    harmonic_min_cm: float | None = None,
    prev_e0: float | None = None,
    seed: int = 7,
) -> dict:
    """Run the guard for the columns ``states`` of ``vectors`` (``(N, S)``, orthonormal CI vectors).

    ``table[j]`` optionally describes column ``j`` (keys ``kind``, ``n``, ``nu_cm``, ``E_cm``) for the
    harmonic-frequency and ground-state-drop checks. Energies ``V`` are in cm^-1.
    Returns ``{"verdict", "states": [...], "sampler", "N"}``.
    """
    cfg = MODES[mode]
    res = []
    for j in states:
        c = vectors[:, j] / np.linalg.norm(vectors[:, j])
        wf = Wavefunction(cfgs, c, list(rots))
        q, info = metropolis(wf, cfg["chains"], cfg["burn"], cfg["keep"], cfg["thin"], seed=seed + 1000 * j)
        flat = q.reshape(-1, q.shape[-1])
        vm = np.asarray(v_model(flat), float)
        vf = np.asarray(v_full(flat), float) if v_full is not None else vm
        dv = vm - vf
        sh = q.shape[:2]
        m, se = chain_stats(dv.reshape(sh))
        p, pse = chain_stats((vm < 0).astype(float).reshape(sh))
        r = {"state": int(j), "dV_mean": m, "dV_se": se, "P_neg": p, "P_neg_se": pse, "n_neg": int((vm < 0).sum()),
             "n_full_neg": int((vf < 0).sum()), "n_samples": int(len(vm)), "min_V_model": float(vm.min()), "acc": info["acc"]}
        if table is not None:
            r.update(table[j])
        r["verdict"], r["reasons"] = verdict_state(r, harmonic_min_cm, prev_e0)
        res.append(r)
    overall = max((r["verdict"] for r in res), key=_ORDER.get)
    return {"verdict": overall, "states": res, "sampler": cfg, "N": int(len(cfgs))}
