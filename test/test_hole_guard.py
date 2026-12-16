"""n-mode hole guard: sampling |Psi|^2 of a CI vector and the PASS / WARN / FAIL verdict (vib_sqd.analysis.hole_guard)."""

import numpy as np
import pytest

from vib_sqd.analysis.hole_guard import Wavefunction, guard_vectors, ho_functions, metropolis, verdict_state

N_HO = 6
RIGHT = [np.eye(N_HO)[:3] for _ in range(2)]


def test_ho_functions_are_orthonormal():
    x = np.linspace(-9, 9, 4001)
    psi = ho_functions(np, x, 6)
    gram = psi.T @ psi * (x[1] - x[0])
    assert np.allclose(gram, np.eye(6), atol=1e-8)


def test_wavefunction_matches_direct_evaluation():
    cfgs = np.array([[0, 0], [1, 0], [0, 2]])
    c = np.array([0.8, 0.5, np.sqrt(1 - 0.89)])
    wf = Wavefunction(cfgs, c, RIGHT)
    q = np.array([[0.3, -0.4], [1.1, 0.2]])
    direct = np.zeros(2)
    for cfg, ci in zip(cfgs, c):
        direct += ci * ho_functions(np, q[:, 0], N_HO)[:, cfg[0]] * ho_functions(np, q[:, 1], N_HO)[:, cfg[1]]
    assert np.allclose(wf.log_prob(q), np.log(direct**2))


def test_sampler_reproduces_ground_state_moments():
    wf = Wavefunction(np.zeros((1, 2), dtype=int), np.array([1.0]), RIGHT)
    q, _ = metropolis(wf, 16, 100, 60, 3, seed=2)
    assert q.reshape(-1, 2).var(axis=0) == pytest.approx([0.5, 0.5], rel=0.15)


def v_full(q):
    return 1000.0 + 100.0 * (q**2).sum(axis=1)


def test_bounded_surface_passes_and_hole_fails():
    cfgs = np.zeros((1, 2), dtype=int)
    vec = np.ones((1, 1))
    ok = guard_vectors(cfgs, vec, RIGHT, v_full, v_full, mode="toy")
    assert ok["verdict"] == "PASS"
    hole = guard_vectors(cfgs, vec, RIGHT, lambda q: v_full(q) - 500.0, v_full, mode="toy")
    assert hole["verdict"] == "FAIL" and any("<V_n-V>" in r for r in hole["states"][0]["reasons"])
    neg = guard_vectors(cfgs, vec, RIGHT, lambda q: v_full(q) - 1500.0, v_full, mode="toy")
    assert neg["verdict"] == "FAIL" and neg["states"][0]["P_neg"] > 1e-3


def test_verdict_levels():
    base = {"P_neg": 0.0, "dV_mean": 10.0, "dV_se": 1.0, "n_neg": 0, "n_full_neg": 0}
    assert verdict_state(base)[0] == "PASS"
    assert verdict_state({**base, "n_neg": 1})[0] == "WARN"
    assert verdict_state({**base, "dV_mean": -120.0})[0] == "WARN"
    assert verdict_state({**base, "P_neg": 0.01})[0] == "FAIL"
    assert verdict_state({**base, "kind": "root", "n": 1, "nu_cm": 100.0}, harmonic_min_cm=200.0)[0] == "WARN"
