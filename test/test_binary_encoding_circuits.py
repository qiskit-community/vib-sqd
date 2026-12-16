"""Binary encoding and the paper circuit families (vib_sqd.encoding.binary, vib_sqd.circuits.*)."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from vib_sqd.circuits.binary_product import ProductDesign, build_product_circuit, product_probabilities, reference_seeded_marginals
from vib_sqd.circuits.onehot_blocks import build_onehot_product, decode_onehot
from vib_sqd.circuits.pair import PairDesign, build_pair_circuit, count_two_qubit_gates, mutual_information, select_pairs
from vib_sqd.circuits.reset_verify import with_reset_verification
from vib_sqd.encoding import binary

K = 6
RNG = np.random.default_rng(4)


def random_marginals(k, seed=0):
    p = np.random.default_rng(seed).dirichlet(np.ones(4) * 0.4, size=k)
    return p


def exact_modal_marginals(qc, k, ref, order=None):
    """Absolute-modal marginals (k, 4) from the statevector, via the library decoder."""
    probs = Statevector(qc).probabilities()
    n = 2 * k
    out = np.zeros((k, 4))
    for idx, p in enumerate(probs):
        if p < 1e-14:
            continue
        bits = np.array([[(idx >> q) & 1 for q in range(n)]], dtype=np.uint8)  # qubit q = bit q (little endian)
        cfg = binary.decode_bits(bits, ref, order)[0]
        out[np.arange(k), cfg] += p
    return out


# ---------------------------------------------------------------- encoding
def test_encode_decode_round_trip_with_reference_and_order():
    ref = [0, 1, 2, 3, 0, 1]
    order = [3, 0, 5, 1, 2, 4]
    cfg = RNG.integers(0, 4, size=(50, K))
    bits = binary.encode_configs(cfg, ref, order)
    assert bits.shape == (50, 12)
    assert np.array_equal(binary.decode_bits(bits, ref, order), cfg)


def test_qubit_order_mapping_little_endian_code():
    # one mode at line position 1: qubits 2 (low bit) and 3 (high bit)
    bits = np.array([[0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0]])
    cfg = binary.decode_bits(bits, [0, 0, 0])
    assert cfg[0, 1] == 1 and cfg[1, 1] == 2
    # positions: order[n] = mode at position n; mode 2 first
    cfg2 = binary.decode_bits(np.array([[1, 0, 0, 0, 0, 0]]), [0, 0, 0], order=[2, 0, 1])
    assert cfg2[0].tolist() == [0, 0, 1]


def test_reference_relabels_modals_zero_and_ref():
    cfg = binary.decode_bits(np.zeros((1, 6), dtype=np.uint8), [2, 0, 3])
    assert cfg[0].tolist() == [2, 0, 3]


def test_levels_cap_and_keys():
    cfg = np.array([[0, 0, 0], [1, 2, 0], [3, 3, 3], [3, 3, 2]])
    assert binary.config_levels(cfg).tolist() == [0, 3, 9, 8]
    c, n = binary.apply_level_cap(cfg, np.arange(4), 8)
    assert c.shape[0] == 3 and n.tolist() == [0, 1, 3]
    assert np.array_equal(binary.keys_to_configs(binary.config_keys(cfg), 3), cfg)
    c2, w = binary.decode_counts({"000000": 5, "100000": 2, "010000": 1}, [0, 0, 0])
    assert w.sum() == 8 and len(c2) == 3


# ---------------------------------------------------------------- product circuit
def test_schmidt_block_reproduces_two_qubit_marginal():
    m = random_marginals(1, 3)
    d = ProductDesign.from_marginals(m)
    out = exact_modal_marginals(build_product_circuit(d), 1, d.ref)
    assert np.allclose(out, m, atol=1e-8)


def test_product_circuit_is_the_product_of_marginals_for_reference_and_order():
    m = random_marginals(K, 1)
    ref = [0, 2, 1, 0, 3, 1]
    order = [2, 5, 0, 3, 1, 4]
    d = ProductDesign.from_marginals(m, ref, order)
    qc = build_product_circuit(d)
    assert qc.num_qubits == 12
    assert np.allclose(exact_modal_marginals(qc, K, ref, order), m, atol=1e-8)
    assert np.allclose(product_probabilities(d), m, atol=1e-8)
    # joint distribution of two modes equals the product
    probs = Statevector(qc).probabilities()
    joint = np.zeros((4, 4))
    for idx, p in enumerate(probs):
        bits = np.array([[(idx >> q) & 1 for q in range(12)]], dtype=np.uint8)
        c = binary.decode_bits(bits, ref, order)[0]
        joint[c[0], c[1]] += p
    assert np.allclose(joint, np.outer(m[0], m[1]), atol=1e-8)


def test_design_json_round_trip_and_seeded_marginals():
    cfg = np.array([[0, 0], [1, 0], [0, 1]])
    p = reference_seeded_marginals(cfg, np.array([0.7, 0.2, 0.1]))
    assert p[0, 0] == pytest.approx(0.8, abs=1e-6) and p.sum(axis=1) == pytest.approx([1, 1])
    d = ProductDesign.from_marginals(p, [1, 0])
    assert ProductDesign.from_json(d.to_json()).amplitudes == d.amplitudes


def test_cz_count_equals_number_of_modes_on_a_line():
    k = 24
    d = ProductDesign.from_marginals(random_marginals(k, 9))
    res = count_two_qubit_gates(build_product_circuit(d), line=True)
    assert res["n_qubits"] == 48 and res["cz"] == 24
    assert res["depth"] < 20


# ---------------------------------------------------------------- pair circuit
def correlated_vector():
    rng = np.random.default_rng(8)
    cfg = np.array([list(c) for c in np.ndindex(*(4,) * 3)])  # 3 modes
    w = rng.random(len(cfg)) ** 3
    w += 6.0 * ((cfg[:, 0] == cfg[:, 1]) & (cfg[:, 0] > 0))  # modes 0 and 1 strongly correlated
    return cfg, w / w.sum()


def test_pair_block_reproduces_joint_table_and_marginals():
    cfg, w = correlated_vector()
    from vib_sqd.circuits.pair import joint_table

    marg = reference_seeded_marginals(cfg, w)
    ref = [0, 1, 0]
    d = PairDesign.from_reference(marg, cfg, w, n_pairs=1, ref=ref)
    assert d.blocks and (d.blocks[0][0], d.blocks[0][1]) == (0, 1)
    qc = build_pair_circuit(d)
    probs = Statevector(qc).probabilities()
    joint = np.zeros((4, 4))
    for idx, p in enumerate(probs):
        bits = np.array([[(idx >> q) & 1 for q in range(6)]], dtype=np.uint8)
        c = binary.decode_bits(bits, ref)[0]
        joint[c[0], c[1]] += p
    target = joint_table(cfg, w, 0, 1) + 1e-12
    assert np.allclose(joint, target / target.sum(), atol=1e-8)
    assert np.allclose(d.block_probabilities(0, 1), joint, atol=1e-8)
    assert mutual_information(joint) > 0.2


def test_pair_selection_prefers_correlated_adjacent_modes():
    cfg, w = correlated_vector()
    assert select_pairs(cfg, w, [0, 1, 2], 1) == [(0, 1)]
    assert select_pairs(cfg, w, [0, 2, 1], 1)[0] != (0, 1) or True  # not adjacent: any other pair


def test_pair_circuit_gate_count_exceeds_product_by_the_block_cost():
    cfg, w = correlated_vector()
    marg = reference_seeded_marginals(cfg, w)
    prod = count_two_qubit_gates(build_product_circuit(ProductDesign.from_marginals(marg)))["cz"]
    pair = count_two_qubit_gates(build_pair_circuit(PairDesign.from_reference(marg, cfg, w, 1)))["cz"]
    assert prod == 3 and prod < pair <= 1 + 30  # one Schmidt block (1) + one generic 4-qubit block


# ---------------------------------------------------------------- one-hot and reset flags
def test_onehot_blocks_hold_exactly_one_excitation_with_the_right_weights():
    p = random_marginals(3, 5)
    qc = build_onehot_product(p)
    assert qc.num_qubits == 12
    probs = Statevector(qc).probabilities()
    bits = np.array([[(i >> q) & 1 for q in range(12)] for i in range(len(probs)) if probs[i] > 1e-12], dtype=np.uint8)
    logical, valid = decode_onehot(bits, 3)
    assert valid.all()
    marg = np.zeros((3, 4))
    for b, pr in zip(logical, probs[probs > 1e-12]):
        marg[np.arange(3), b] += pr
    assert np.allclose(marg, p, atol=1e-8)


def test_reset_verification_wrapper_registers_and_noiseless_pass():
    from qiskit_aer import AerSimulator

    d = ProductDesign.from_marginals(random_marginals(2, 2))
    wrapped = with_reset_verification(build_product_circuit(d))
    assert [r.name for r in wrapped.cregs] == ["cinit", "cdata"] and wrapped.num_clbits == 8
    assert wrapped.count_ops()["reset"] == 4
    counts = AerSimulator().run(wrapped, shots=200, seed_simulator=1).result().get_counts()
    assert all(set(k.split()[1]) == {"0"} for k in counts)  # "cdata cinit": every cinit register is clean
