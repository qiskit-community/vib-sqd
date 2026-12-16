"""Normal modes, n-mode (cut-HDMR) expansion and sum-of-products compression of a surface (vib_sqd.pes)."""

import itertools

import numpy as np
import pytest

from vib_sqd.pes.nmode import NModeExpansion, lagrange_weights, mode_subsets, n_grid_points
from vib_sqd.pes.normal_modes import ANGSTROM_TO_BOHR, HARTREE_TO_CM, harmonic_normal_modes
from vib_sqd.pes.sop import cp_als, cp_reconstruct, compress_expansion, evaluate_sop, one_mode_matrix, to_operator_terms
from vib_sqd.pes.vscf import kinetic_terms, vscf_modals

# ---------------------------------------------------------------- toy molecule (water-like springs)
MASSES = np.array([15.9949, 1.00783, 1.00783])
X0 = ANGSTROM_TO_BOHR * np.array([[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]])
_PAIRS = [(0, 1, 0.45), (0, 2, 0.45), (1, 2, 0.10)]
_R0 = {(i, j): np.linalg.norm(X0[i] - X0[j]) for i, j, _ in _PAIRS}


def toy_energy(x):
    x = x.reshape(3, 3)
    return sum(0.5 * k * (np.linalg.norm(x[i] - x[j]) - _R0[(i, j)]) ** 2 for i, j, k in _PAIRS)


def numerical_hessian(f, x0, h=1e-4):
    n = x0.size
    hes = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            e = np.zeros((4, n))
            for s, (da, db) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
                e[s, a] += da * h
                e[s, b] += db * h
            v = [f(x0.ravel() + e[s]) for s in range(4)]
            hes[a, b] = (v[0] - v[1] - v[2] + v[3]) / (4 * h * h)
    return hes


@pytest.fixture(scope="module")
def modes():
    return harmonic_normal_modes(MASSES, X0, numerical_hessian(toy_energy, X0))


def test_translations_and_rotations_removed(modes):
    assert modes.n_modes == 3
    assert np.all(modes.omega_cm > 100.0)
    assert modes.vectors.shape == (9, 3)
    assert np.allclose(modes.vectors.T @ modes.vectors, np.eye(3), atol=1e-10)


def test_reduced_coordinate_round_trip_and_harmonic_energy(modes):
    q = np.array([[0.3, -0.2, 0.1], [0.0, 0.0, 0.0]])
    x = modes.displaced(q)
    assert x.shape == (2, 3, 3)
    assert np.allclose(modes.reduced(x.reshape(2, -1)), q, atol=1e-9)
    # V ~ sum omega q^2 / 2 for small displacements
    small = 0.05 * q[0]
    e = toy_energy(modes.displaced(small))
    assert e == pytest.approx(0.5 * np.sum(modes.omega_au * small**2), rel=2e-2)


def test_non_minimum_is_rejected():
    h = numerical_hessian(toy_energy, X0)
    h[0, 0] = -1.0
    with pytest.raises(ValueError):
        harmonic_normal_modes(MASSES, X0, h - 0.5 * np.eye(9))


# ---------------------------------------------------------------- n-mode expansion
NODES = np.linspace(-1.5, 1.5, 7)  # contains 0.0


def poly_two_body(q):
    return (0.3 + q[:, 0] ** 2 + 0.5 * q[:, 1] ** 3 + 0.7 * q[:, 0] * q[:, 2] - 0.4 * q[:, 1] ** 2 * q[:, 3]
            + 0.2 * q[:, 2] ** 4 + 0.9 * q[:, 3] * q[:, 1] ** 2)


def poly_three_body(q):
    return poly_two_body(q) + 0.8 * q[:, 0] * q[:, 1] * q[:, 3] + 0.5 * q[:, 0] ** 2 * q[:, 2] * q[:, 3] ** 2


@pytest.fixture(scope="module")
def points():
    return np.random.default_rng(3).uniform(-1.4, 1.4, size=(40, 4))


def test_lagrange_weights_reproduce_polynomials():
    x = np.array([-1.1, 0.2, 1.3])
    w = lagrange_weights(NODES, x)
    assert np.allclose(w.sum(axis=1), 1.0)
    assert np.allclose(w @ NODES**5, x**5, atol=1e-10)


def test_order_n_reproduces_n_body_polynomial_exactly(points):
    for order, func in [(2, poly_two_body), (3, poly_three_body)]:
        exp = NModeExpansion.from_function(func, 4, order, NODES)
        assert np.max(np.abs(exp.evaluate(points) - func(points))) < 1e-10


def test_truncation_error_decreases_with_order(points):
    exp = NModeExpansion.from_function(poly_three_body, 4, 3, NODES)
    errs = [exp.order_error(poly_three_body, points, max_order=n) for n in (1, 2, 3)]
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 1e-10


def test_grid_size_and_subsets_and_serialisation():
    assert len(mode_subsets(4, 3)) == 4 + 6 + 4
    assert n_grid_points(4, 2, 7) == 1 + 4 * 6 + 6 * 36
    exp = NModeExpansion.from_function(poly_two_body, 4, 2, NODES)
    back = NModeExpansion.from_arrays(exp.to_arrays())
    q = np.random.default_rng(1).uniform(-1, 1, (5, 4))
    assert np.allclose(back.evaluate(q), exp.evaluate(q))


def test_nodes_must_contain_the_cut_point():
    with pytest.raises(ValueError):
        NModeExpansion.from_function(poly_two_body, 4, 1, np.linspace(0.1, 1, 5))


# ---------------------------------------------------------------- sum-of-products compression
def test_cp_als_recovers_a_rank_two_tensor():
    rng = np.random.default_rng(0)
    f = [rng.standard_normal((6, 2)) for _ in range(3)]
    t = cp_reconstruct(np.array([2.0, 1.0]), f)
    w, fac = cp_als(t, 2, n_iter=500, seed=1)
    assert np.max(np.abs(cp_reconstruct(w, fac) - t)) < 1e-8


def test_sop_compression_error_within_tolerance(points):
    exp = NModeExpansion.from_function(poly_three_body, 4, 3, NODES)
    groups, err = compress_expansion(exp, tol=1e-8, max_rank=8)
    assert err < 1e-8
    sop = evaluate_sop(groups, NODES, exp.v0, points)
    assert np.max(np.abs(sop - exp.evaluate(points))) < 1e-6


def test_operator_terms_match_gaussian_average():
    """<0|q^2|0> = 1/2 for the oscillator ground state: the one-mode matrix of f = q^2 on the nodes."""
    nodes = np.linspace(-6, 6, 25)
    modal = np.eye(6)[:3]
    m = one_mode_matrix(nodes**2, nodes, modal, n_ho=6)
    assert m[0, 0] == pytest.approx(0.5, abs=1e-6)
    assert m[1, 1] == pytest.approx(1.5, abs=1e-6)
    assert m[0, 2] == pytest.approx(np.sqrt(2) / 2, abs=1e-6)


def test_operator_pack_energy_of_a_harmonic_surface():
    """V = sum_i w_i q_i^2 / 2 as 1-mode components: VSCF with a harmonic H gives sum w_i / 2 and oscillator modals."""
    omega = np.array([0.01, 0.02])
    nodes = np.linspace(-6, 6, 25)
    n_ho, m_modals = 8, 3
    modals = [np.eye(n_ho)[:m_modals] for _ in range(2)]

    def pot(q):
        return 0.5 * (omega * q**2).sum(axis=1)

    exp = NModeExpansion.from_function(pot, 2, 1, nodes)
    groups, _ = compress_expansion(exp)
    terms = to_operator_terms(groups, exp.v0, nodes, modals=[np.eye(n_ho)] * 2, n_ho=n_ho) + kinetic_terms(omega, n_ho)
    vm, e = vscf_modals(terms, 2, n_ho, m_modals)
    assert e == pytest.approx(0.5 * omega.sum(), rel=1e-6)
    for m in vm:
        assert abs(m[0, 0]) == pytest.approx(1.0, abs=1e-6)
