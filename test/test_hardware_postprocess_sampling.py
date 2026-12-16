"""Reset verification, control flips, pools, MAP recovery, union and the sampling plan (vib_sqd.hardware / sqd / analysis)."""

import json

import numpy as np
import pytest

from vib_sqd.analysis.pool_statistics import good_turing_coverage, pool_summary, weight_coverage
from vib_sqd.encoding import binary
from vib_sqd.hardware import postprocess as pp
from vib_sqd.hardware import sampling_plan as sp
from vib_sqd.sqd.config_union import equal_n_union
from vib_sqd.sqd.recovery import map_decode, prior_from_vector, recover_pool


# ---------------------------------------------------------------- reset verification
def test_reset_filter_keeps_exactly_the_clean_shots():
    rng = np.random.default_rng(1)
    n = 12
    cinit = np.zeros((1000, n), dtype=np.uint8)
    bad = rng.choice(1000, 130, replace=False)
    cinit[bad, rng.integers(0, n, 130)] = 1
    cdata = rng.integers(0, 2, (1000, n)).astype(np.uint8)
    kept, meta = pp.reset_verified(cinit, cdata)
    assert meta["n_pass"] == 870 and meta["pass_fraction"] == pytest.approx(0.87)
    assert np.array_equal(kept, np.delete(cdata, bad, axis=0))
    assert meta["cinit_flip"] and len(meta["cinit_flip"]) == n


def test_control_flip_estimator_recovers_injected_rate():
    rng = np.random.default_rng(2)
    ctrl = (rng.random((20000, 30)) < 0.007).astype(np.uint8)
    r = pp.control_flip_rates(ctrl)
    assert r["p_flip"] == pytest.approx(0.007, abs=4 * r["se"] + 1e-4)
    assert r["exact_fraction"] == pytest.approx(pp.expected_exact_fraction(0.007, 30), abs=0.02)
    exp = (rng.random(30) < 0.5).astype(np.uint8)
    r2 = pp.control_flip_rates(ctrl ^ exp[None, :], expected=exp)
    assert r2["p_flip"] == pytest.approx(r["p_flip"])


def test_pool_from_bits_applies_level_cap_and_counts():
    cfg = np.array([[0, 0, 0]] * 5 + [[1, 0, 0]] * 3 + [[3, 3, 3]] * 2)
    bits = binary.encode_configs(cfg, [0, 0, 0])
    c, n = pp.pool_from_bits(bits, [0, 0, 0], level_cap=8)
    assert c.tolist() == [[0, 0, 0], [1, 0, 0]] and n.tolist() == [5.0, 3.0]
    c2, n2 = pp.pool_from_bits(bits, [0, 0, 0])
    assert len(c2) == 3 and n2.sum() == 10


# ---------------------------------------------------------------- pool statistics
def test_good_turing_matches_true_unseen_mass():
    rng = np.random.default_rng(3)
    p = 1.0 / np.arange(1, 3001) ** 1.2
    p /= p.sum()
    sample = rng.choice(len(p), 4000, p=p)
    u, cnt = np.unique(sample, return_counts=True)
    est = good_turing_coverage(cnt)
    assert est == pytest.approx(p[u].sum(), abs=0.03)
    assert good_turing_coverage(np.array([5, 5, 5])) == 1.0


def test_pool_summary_and_weight_coverage():
    cfg = np.array([[0, 0], [1, 0], [2, 3]])
    s = pool_summary(cfg, np.array([4.0, 1.0, 1.0]))
    assert s["distinct"] == 3 and s["good_turing"] == pytest.approx(1 - 2 / 6) and s["level_hist"][0] == 4.0
    assert weight_coverage(cfg[:2], cfg, np.array([0.6, 0.3, 0.1])) == pytest.approx(0.9)


# ---------------------------------------------------------------- MAP recovery with a prior
def test_map_recovery_moves_noisy_samples_back_to_the_support():
    rng = np.random.default_rng(4)
    k = 8
    support = rng.integers(0, 4, (30, k))
    support[0] = 0
    w = np.exp(-np.arange(30) / 5.0)
    w /= w.sum()
    prior = prior_from_vector(support, w, floor=1e-9)
    truth = support[rng.choice(30, 3000, p=w)]
    noisy = truth.copy()
    for m in range(k):  # independent bit flips with p = 0.02
        for b in range(2):
            flip = rng.random(len(noisy)) < 0.02
            noisy[flip, m] ^= 1 << b
    fixed = map_decode(noisy, prior, p_flip=0.02, registers=range(k))
    err_before = np.mean(np.any(noisy != truth, axis=1))
    err_after = np.mean(np.any(fixed != truth, axis=1))
    assert err_after < 0.6 * err_before
    cfg, cnt = recover_pool(*binary_pool(noisy), prior, 0.02)
    assert cnt.sum() == len(noisy) and len(cfg) <= len(np.unique(noisy, axis=0))


def binary_pool(cfg):
    keys = binary.config_keys(cfg)
    u, c = np.unique(keys, return_counts=True)
    return binary.keys_to_configs(u, cfg.shape[1]), c.astype(float)


def test_equal_n_union_ratio_and_top_up():
    a = np.array([[i, 0] for i in range(4)] + [[0, 1], [0, 2]])
    b = np.array([[2, 0], [3, 0], [0, 3], [1, 1], [2, 2], [3, 3]])
    u = equal_n_union(a, b, 6)
    assert len(u) == 6 and len({tuple(r) for r in u.tolist()}) == 6
    assert u[:3].tolist() == a[:3].tolist()  # first half from the first list
    u2 = equal_n_union(a, b[:1], 5)  # second list too short: topped up from the first
    assert len(u2) == 5


# ---------------------------------------------------------------- sampling plan and CLI
def test_sampling_plan_counts():
    assert sp.raw_shots_for(200_000, 0.89) == 224_720
    s = sp.plan_summary([f"r{i}" for i in range(16)], 200_000, 0.89, controls=True)
    assert s["circuits"] == 32 and s["total_raw_shots"] == 32 * 224_720
    assert all(j["shots"] <= sp.MAX_SHOTS_PER_JOB for j in s["job_plan"])
    assert sum(len(j["units"]) for j in s["job_plan"]) >= 32
    with pytest.raises(ValueError):
        sp.raw_shots_for(10, 0.0)


def test_large_circuit_is_split_across_jobs():
    jobs = sp.pack_jobs(["a"], 2_500_000, circuits_per_job=3)
    assert [j.shots for j in jobs] == [1_000_000, 1_000_000, 500_000]


def test_cli_dry_run_smoke(capsys):
    assert sp.main(["--circuits", "4", "--useful-shots", "1000", "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["jobs"] == 2 and out["raw_shots_per_circuit"] == 1124


def test_submit_never_contacts_hardware_without_execute():
    from vib_sqd.hardware.submit import submit

    info = submit([], backend=None, shots=100)
    assert info["executed"] is False and info["mode"] == "batch"


def test_control_circuit_has_ideal_output_zero_and_same_cz_count():
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap

    from vib_sqd.circuits.binary_product import ProductDesign, build_product_circuit
    from vib_sqd.circuits.reset_verify import with_reset_verification
    from vib_sqd.hardware.control import control_from_isa, gate_counts, ideal_output_check

    d = ProductDesign.from_marginals(np.random.default_rng(1).dirichlet(np.ones(4) * 0.5, size=3), [0, 1, 0])
    isa = transpile(with_reset_verification(build_product_circuit(d)), basis_gates=["cz", "sx", "rz", "x", "reset", "measure"],
                    coupling_map=CouplingMap.from_line(6), optimization_level=1, seed_transpiler=3)
    ctl = control_from_isa(isa)
    assert gate_counts(ctl)["cz"] == gate_counts(isa)["cz"] == 3
    assert ideal_output_check(ctl)["ok"]
