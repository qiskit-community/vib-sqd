"""Spectra (IR, Raman, strength function, overlap) and the matrix-free subspace operator (vib_sqd.spectra, vib_sqd.sqd)."""

import itertools

import numpy as np
import pytest

from vib_sqd.basis.harmonic import q_power_matrix
from vib_sqd.spectra import intensity, raman
from vib_sqd.spectra.broadening import broaden
from vib_sqd.spectra.overlap import cosine_overlap, spectral_overlap
from vib_sqd.spectra.strength import block_krylov_strength, strength_to_sticks
from vib_sqd.sqd.eigensolvers import davidson, solve_lowest
from vib_sqd.sqd.sparse_subspace import SubspaceOperator

CM2AU = 4.556335252912e-06


def dense_terms(terms, n_modes, n):
    h = np.zeros((n**n_modes, n**n_modes))
    for c, ops in terms:
        m = np.array([[1.0]])
        for k in range(n_modes):
            m = np.kron(m, ops.get(k, np.eye(n)))
        h += c * m
    return h


def toy_terms(n=4, seed=0):
    rng = np.random.default_rng(seed)
    q = np.real(q_power_matrix(n - 1, 1))
    q2 = np.real(q_power_matrix(n - 1, 2))
    num = np.diag(np.arange(n) + 0.5)
    t = [(0.010, {0: num}), (0.013, {1: num}), (0.006, {2: num}), (0.0004, {0: q2}), (0.0003, {1: np.real(q_power_matrix(n - 1, 3))}),
         (0.0007, {0: q, 1: q}), (0.0005, {1: q, 2: q2}), (0.0002, {0: q, 1: q, 2: q})]
    return t + [(0.1, {})]


def test_subspace_operator_matches_dense_construction():
    n, nm = 4, 3
    terms = toy_terms(n)
    full = np.array(list(itertools.product(range(n), repeat=nm)))
    op = SubspaceOperator(terms, full)
    # configuration order of itertools.product equals the Kronecker order
    assert np.allclose(op.matrix().toarray(), dense_terms(terms, nm, n), atol=1e-12)
    sub = full[np.random.default_rng(1).choice(len(full), 30, replace=False)]
    idx = [int(np.ravel_multi_index(c, (n,) * nm)) for c in sub]
    assert np.allclose(SubspaceOperator(terms, sub).matrix().toarray(), dense_terms(terms, nm, n)[np.ix_(idx, idx)], atol=1e-12)


def test_davidson_and_lanczos_agree_with_dense():
    n, nm = 4, 3
    terms = toy_terms(n)
    full = np.array(list(itertools.product(range(n), repeat=nm)))
    op = SubspaceOperator(terms, full)
    w = np.linalg.eigvalsh(op.matrix().toarray())[:3]
    for method in ("davidson", "block_lanczos"):
        r = solve_lowest(op.matmat, op.diagonal(), 3, method=method, tol=1e-5)
        assert r.converged, (method, r.residuals)
        assert np.allclose(r.evals, w, atol=1e-8)


def test_krylov_strength_reproduces_exact_transitions():
    """Two coupled modes (dimension 16): the Krylov space becomes invariant, so every transition is exact."""
    n, nm = 4, 2
    terms = [t for t in toy_terms(n) if all(m < nm for m in t[1])]
    full = np.array(list(itertools.product(range(n), repeat=nm)))
    op = SubspaceOperator(terms, full)
    w, v = np.linalg.eigh(op.matrix().toarray())
    q = np.real(q_power_matrix(n - 1, 1))
    mu = dense_terms([(1.0, {0: q}), (0.4, {1: q})], nm, n)
    start = (mu @ v[:, 0])[:, None]
    exact_w = (v.T @ start)[:, 0] ** 2
    e, wt = block_krylov_strength(op.matmat, start, w[0], n_steps=40)
    assert wt.sum() == pytest.approx(exact_w.sum(), rel=1e-12)  # sum rule
    ee, ww = strength_to_sticks(e, wt, 1e-10)
    strong = [j for j in range(1, 16) if exact_w[j] > 1e-10]
    assert len(strong) >= 4
    for j in strong:
        k = np.argmin(np.abs(ee - (w[j] - w[0])))
        assert ee[k] == pytest.approx(w[j] - w[0], abs=1e-9)
        assert ww[k] == pytest.approx(exact_w[j], abs=1e-9)


def test_harmonic_oscillator_ir_intensity_through_the_krylov_path():
    omega = 1700.0 * CM2AU
    n = 12
    h = np.diag(omega * (np.arange(n) + 0.5))
    q = np.real(q_power_matrix(n - 1, 1))
    dmu = 0.05  # e a0 per unit q
    start = (dmu * q[:, 0])[:, None]
    e, wt = block_krylov_strength(lambda x: h @ x, start, h[0, 0], n_steps=5)
    e, wt = strength_to_sticks(e, wt)
    assert len(e) == 1 and e[0] == pytest.approx(omega)
    ir = intensity.ir_intensity_km_per_mol(e, wt)
    assert ir[0] == pytest.approx(intensity.harmonic_intensity_km_per_mol(omega, dmu), rel=1e-10)
    # textbook check of the conversion: d mu / dx in SI from dmu/dq
    assert intensity.INTENSITY_FACTOR == pytest.approx(3.554e6, rel=2e-3)


def test_raman_invariants_formulas():
    iso = np.array([2.0, 2.0, 2.0, 0, 0, 0])
    assert raman.isotropic(iso) == 2.0 and raman.anisotropy_sq(iso) == 0.0
    assert raman.depolarization_ratio(iso) == 0.0
    xx = np.array([3.0, 0, 0, 0, 0, 0])
    a, g2 = 1.0, 9.0  # a = xx/3, g^2 = xx^2
    assert raman.isotropic(xx) == pytest.approx(a) and raman.anisotropy_sq(xx) == pytest.approx(g2)
    assert raman.invariant_s(xx) == pytest.approx(45 * a**2 + 7 * g2)
    assert raman.depolarization_ratio(xx) == pytest.approx(3 * g2 / (45 * a**2 + 4 * g2))
    off = np.array([0, 0, 0, 1.0, 0, 0])  # pure xy: g^2 = 3
    assert raman.anisotropy_sq(off) == pytest.approx(3.0) and raman.depolarization_ratio(off) == pytest.approx(0.75)
    assert raman.raman_activity_au(0.01, xx) == pytest.approx(2 * 0.01 * (45 + 63))
    assert np.isnan(raman.depolarization_ratio(np.zeros(6)))


def test_broadening_conserves_area_and_overlap_score():
    grid = np.linspace(0, 4000, 40001)
    y = broaden([1000.0], [2.0], grid, 20.0)
    assert np.trapz(y, grid) == pytest.approx(2.0, rel=2e-2)
    a = np.array([1.0, 0.0, 2.0])
    assert cosine_overlap(a, 3 * a) == pytest.approx(1.0)
    assert cosine_overlap(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.0
    same = spectral_overlap([500, 1500], [1, 2], [500, 1500], [1, 2])
    far = spectral_overlap([500], [1], [3500], [1], fwhm_cm=10)
    assert same == pytest.approx(1.0) and far < 0.01


def test_grouped_operator_equals_term_by_term_operator():
    from vib_sqd.sqd.sparse_subspace import GroupedSubspaceOperator

    n, nm = 4, 3
    terms = toy_terms(n) + [(0.0003, {1: np.real(q_power_matrix(n - 1, 2))})]  # two terms with the same active set
    full = np.array(list(itertools.product(range(n), repeat=nm)))
    sub = full[np.random.default_rng(2).choice(len(full), 40, replace=False)]
    for cfg in (full, sub):
        a = SubspaceOperator(terms, cfg).matrix().toarray()
        b = GroupedSubspaceOperator(terms, cfg).matrix().toarray()
        assert np.allclose(a, b, atol=1e-13)


def test_heat_bath_selection_converges_to_the_full_ground_state():
    from vib_sqd.sqd.selection import heat_bath_select

    n, nm = 4, 3
    terms = toy_terms(n)
    full = np.array(list(itertools.product(range(n), repeat=nm)))
    e_full = np.linalg.eigvalsh(SubspaceOperator(terms, full).matrix().toarray())[0]
    errs = []
    for target in (4, 12, 40, 64):
        cfg, _ = heat_bath_select(terms, target, nm)
        assert len(cfg) == min(target, 64) and len(np.unique(cfg, axis=0)) == len(cfg)
        e = np.linalg.eigvalsh(SubspaceOperator(terms, cfg).matrix().toarray())[0]
        errs.append(e - e_full)
    assert all(x >= -1e-12 for x in errs) and errs[0] > errs[2] and errs[3] < 1e-10  # variational and converging
