"""Property fits (dipole/polarizability) and NWChem input/output handling (vib_sqd.pes)."""

from pathlib import Path

import numpy as np
import pytest

from vib_sqd.pes import nwchem
from vib_sqd.pes.property_fit import PolynomialSurface, fit_surface, heldout_error, monomials, split_train_test

FIX = Path(__file__).parent / "fixtures" / "nwchem"


def test_dipole_fit_recovers_known_surface_and_heldout_error_is_small():
    rng = np.random.default_rng(5)
    q = rng.uniform(-1, 1, (300, 3))
    mu = 0.2 + 1.5 * q[:, 0] - 0.7 * q[:, 1] + 0.4 * q[:, 0] * q[:, 2] + 0.1 * q[:, 1] ** 3
    basis = monomials(3, 3, max_modes=2)
    tr, te = split_train_test(len(q), 0.2, seed=1)
    surf = fit_surface(q[tr], mu[tr], basis)
    assert heldout_error(surf, q[te], mu[te])["max"] < 1e-8
    assert np.allclose(surf.linear_coefficients(), [1.5, -0.7, 0.0], atol=1e-8)


def test_polarizability_fit_with_noise_is_within_noise():
    rng = np.random.default_rng(6)
    q = rng.uniform(-1, 1, (400, 2))
    y = 9.0 + 0.8 * q[:, 0] + 0.3 * q[:, 0] ** 2 + 0.2 * q[:, 0] * q[:, 1]
    surf = fit_surface(q[:300], y[:300] + 1e-4 * rng.standard_normal(300), monomials(2, 2))
    assert heldout_error(surf, q[300:], y[300:])["rmse"] < 5e-4


def test_polynomial_operator_terms_match_matrix_powers():
    from vib_sqd.basis.harmonic import q_power_matrix

    surf = PolynomialSurface(2, [(), ((0, 2),), ((0, 1), (1, 1))], np.array([1.0, 2.0, 3.0]))
    modals = [np.eye(6)[:4]] * 2
    terms = surf.to_operator_terms(modals, 6)
    assert len(terms) == 3
    q2 = np.real(q_power_matrix(5, 2))[:4, :4]
    assert np.allclose(terms[1][1][0], q2)
    assert terms[1][0] == 2.0


def test_input_generation_contains_the_requested_blocks():
    txt = nwchem.single_point_input(["O", "H", "H"], [[0, 0, 0.1], [0, 0.75, -0.47], [0, -0.75, -0.47]],
                                    polarizability=nwchem.PolarizabilitySpec())
    assert "xc b3lyp" in txt and "* library aug-cc-pvdz" in txt
    assert "task dft property" in txt and "response 1 0.0000000000" in txt and "dipole" in txt
    assert nwchem.single_point_input(["H"], [[0, 0, 0]], name="x").count("response") == 0


def test_parse_real_nwchem_excerpt():
    text = (FIX / "h2o_property_excerpt.out").read_text()
    assert nwchem.parse_total_energy(text) == pytest.approx(-76.466100541932)
    d = nwchem.parse_dipole(text)
    assert d == pytest.approx([0.0, 0.0, -0.7344181799], abs=1e-9)
    t = nwchem.parse_polarizability(text)
    assert t[0, 0] == pytest.approx(6.9020660) and np.trace(t) / 3 == pytest.approx(5.6400741, abs=1e-6)
    comps = nwchem.symmetric_components(t)
    assert comps.shape == (6,) and comps[2] == pytest.approx(6.1244180)


def test_format_and_parse_round_trip():
    t = np.array([[5.0, 0.1, 0.0], [0.1, 6.0, 0.2], [0.0, 0.2, 7.0]])
    text = nwchem.format_single_point_output(-76.0123456789, [0.1, -0.2, 0.3], t)
    out = nwchem.parse_single_point(text, polarizability=True)
    assert out["energy"] == pytest.approx(-76.0123456789, abs=1e-11)
    assert out["dipole"] == pytest.approx([0.1, -0.2, 0.3], abs=1e-9)
    assert out["polarizability"] == pytest.approx(nwchem.symmetric_components(t), abs=1e-6)


def test_missing_blocks_raise():
    with pytest.raises(ValueError):
        nwchem.parse_dipole("nothing here")
    with pytest.raises(ValueError):
        nwchem.parse_total_energy("nothing here")


# ---------------------------------------------------------------- executable lookup and wrapper
def test_find_nwchem_uses_env_then_path(monkeypatch, tmp_path):
    fake = tmp_path / "nwchem"
    fake.write_text("#!/bin/sh\necho hi\n")
    fake.chmod(0o755)
    monkeypatch.setenv("NWCHEM_EXE", str(fake))
    assert nwchem.find_nwchem() == str(fake)
    monkeypatch.setenv("NWCHEM_EXE", str(tmp_path / "missing"))
    assert nwchem.find_nwchem() is None
    monkeypatch.delenv("NWCHEM_EXE")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert nwchem.find_nwchem() == str(fake)


def test_missing_nwchem_returns_none_and_run_raises_with_hint(monkeypatch, tmp_path):
    monkeypatch.delenv("NWCHEM_EXE", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert nwchem.find_nwchem() is None and nwchem.nwchem_version() is None
    inp = tmp_path / "a.nw"
    inp.write_text("start a\n")
    with pytest.raises(RuntimeError, match="conda install -c conda-forge nwchem"):
        nwchem.run_nwchem(inp)


def test_version_parsing_and_mocked_run(monkeypatch, tmp_path):
    assert nwchem.parse_version(" Northwest Computational Chemistry Package (NWChem) 7.2.3\n") == "7.2.3"
    assert nwchem.parse_version("nothing") is None
    fake = tmp_path / "nwchem"
    fake.write_text("#!/bin/sh\necho ' Northwest Computational Chemistry Package (NWChem) 7.2.3'\necho '         Total DFT energy =      -1.0'\n")
    fake.chmod(0o755)
    monkeypatch.setenv("NWCHEM_EXE", str(fake))
    assert nwchem.nwchem_version() == "7.2.3"
    inp = tmp_path / "job.nw"
    inp.write_text("start job\n")
    out = nwchem.run_nwchem(inp)
    assert nwchem.parse_total_energy(out) == -1.0 and (tmp_path / "job.out").exists()


def test_optimization_input_hessian_and_geometry_parsers():
    txt = nwchem.optimize_frequency_input(["O", "H", "H"], [[0, 0, 0.1], [0, 0.7, -0.5], [0, -0.7, -0.5]])
    assert "task dft optimize" in txt and "task dft freq" in txt and "tight" in txt
    n = 3
    low = np.arange(1, 3 * n * (3 * n + 1) // 2 + 1, dtype=float)
    h = nwchem.read_hessian("\n".join(f"{v:.6e}" for v in low), n)
    assert h.shape == (9, 9) and np.allclose(h, h.T) and h[1, 0] == 2.0 and h[8, 8] == low[-1]
    out = ("  Output coordinates in angstroms (scale by  1.889725989 to convert to a.u.)\n\n  No.       Tag          Charge          X              Y              Z\n"
           " ---- ---------------- ---------- -------------- -------------- --------------\n"
           "    1 O                    8.0000     0.00000000     0.00000000     0.11000000\n"
           "    2 H                    1.0000     0.00000000     0.76000000    -0.47000000\n\n")
    sym, xyz = nwchem.parse_final_geometry(out)
    assert sym == ["O", "H"] and xyz[1].tolist() == [0.0, 0.76, -0.47]


@pytest.mark.nwchem
def test_real_nwchem_single_point_integration(tmp_path):
    if nwchem.find_nwchem() is None:
        pytest.skip("NWChem is not installed (see docs/nwchem_installation.md)")
    inp = tmp_path / "h2.nw"
    inp.write_text(nwchem.single_point_input(["H", "H"], [[0, 0, 0], [0, 0, 0.74]], nwchem.TheoryLevel(basis="cc-pvdz"), name="h2"))
    out = nwchem.run_nwchem(inp)
    assert nwchem.parse_total_energy(out) == pytest.approx(-1.17, abs=0.02)
    assert nwchem.nwchem_version() is not None


def test_parse_real_b3lyp_augccpvdz_output_of_the_tutorial():
    import gzip

    path = Path(__file__).parents[1] / "examples" / "pes_from_scratch_tutorial" / "fixtures" / "h2o_sp_reference.out.gz"
    text = gzip.open(path, "rt").read()
    out = nwchem.parse_single_point(text, polarizability=True)
    assert -76.5 < out["energy"] < -76.3
    assert out["polarizability"].shape == (6,) and out["polarizability"][:3].min() > 4.0
    assert abs(out["dipole"][0]) < 1e-6 and abs(out["dipole"][2]) > 0.5
    assert nwchem.parse_version(text) is not None
