"""Logical circuits of the multi-copy protocol (article, eq. augmented / thm:vandermonde) for rho_ico, and their ISA forms.

Encoding as in the BE experiment: 2 qutrits = 4 logical qubits [a0, a1, b0, b1]; level a = bit0 + 2 bit1; code
{0,1,2}^2. A member / reference |x> (Schmidt rank 2) is prepared by mux_obwody.schmidt2_circuit (RY, CX(a0 -> b0),
U_A on (a0, a1), U_B on (b0, b1)).

1 copy  (4 qubits):  prep(x) | U_a^dag (x) U_b^dag | measure 4 qubits.  P(0000) = |<ab|x>|^2.
2 copies (9 qubits): qubit 0 = ancilla, 1..4 = copy 1, 5..8 = copy 2.
         prep(x) on copy 1, prep(y) on copy 2 | barrier | H(anc), CSWAP(anc, copy1_q, copy2_q) q = 0..3, H(anc) |
         U_a^dag (x) U_b^dag on copy 1 | measure anc -> c0, copy 1 -> c1..c4.
         Estimator X = Z_anc * 1[copy 1 = 0000]; E X = Re Tr[(|ab><ab| (x) I) SWAP (rho_1 (x) rho_2)] = Re <ab|x><x|y><y|ab>.
         For the ensemble (x, y independent uniform over the 4 members) E X = Tr[rho^2 |ab><ab|] = m_2.
         (No probe register: |ab><ab| is measured on copy 1 after the controlled swap, one CSWAP layer fewer than the
         formulation with a probe register; checked exactly in tests below.)"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector
from common import import_mux_obwody

MO = import_mux_obwody()


def unit_with_first(v):
    M = np.column_stack([v, np.eye(3, dtype=complex)])
    Q, _ = np.linalg.qr(M)
    Q = Q[:, :3]
    ph = np.vdot(Q[:, 0], v)
    Q[:, 0] *= ph / abs(ph)
    assert np.allclose(Q[:, 0], v, atol=1e-10)
    return Q


def comp4(U3):
    W = np.eye(4, dtype=complex); W[:3, :3] = U3
    return W


def prep(v9, name="prep"):
    return MO.schmidt2_circuit(np.asarray(v9, complex), name)


def rotation(a, b):
    qc = QuantumCircuit(4, name="sonda")
    qc.append(UnitaryGate(comp4(unit_with_first(a).conj().T)), [0, 1])
    qc.append(UnitaryGate(comp4(unit_with_first(b).conj().T)), [2, 3])
    return qc


def circ1(x9, a, b, name="k1"):
    qc = QuantumCircuit(4, 4, name=name)
    qc.compose(prep(x9), range(4), inplace=True)
    qc.barrier()
    qc.compose(rotation(a, b), range(4), inplace=True)
    qc.measure(range(4), range(4))
    return qc


def core2(a, b, flip=False):
    """CSWAP test + probe rotation (no preparation), 9 qubits, 5 clbits.
    flip=True: X on the ancilla after the final H (measures -Z; estimator sign reversed in the analysis). Half of the
    2-copy slots use it, so a bias of the ancilla towards |0> (T1 after the final H, read-out) enters with both signs."""
    qc = QuantumCircuit(9, 5, name="rdzen2")
    qc.h(0)
    for q in range(4):
        qc.cswap(0, 1 + q, 5 + q)
    qc.h(0)
    if flip:
        qc.x(0)
    qc.compose(rotation(a, b), [1, 2, 3, 4], inplace=True)
    qc.measure(0, 0)
    for q in range(4):
        qc.measure(1 + q, 1 + q)
    return qc


def circ2(x9, y9, a, b, name="k2", flip=False):
    qc = QuantumCircuit(9, 5, name=name)
    qc.compose(prep(x9), [1, 2, 3, 4], inplace=True)
    qc.compose(prep(y9), [5, 6, 7, 8], inplace=True)
    qc.barrier()
    qc.compose(core2(a, b, flip), range(9), range(5), inplace=True)
    return qc


# ------------------------------------------------------------------------------------------------ ideal values
def emb16(v9):
    return MO.emb9(np.asarray(v9, complex))


def trunc2(v9):
    """What schmidt2_circuit prepares exactly (truncation to Schmidt rank 2, s3 < 1e-7)."""
    U, s, Vh = np.linalg.svd(np.asarray(v9, complex).reshape(3, 3))
    w = (U[:, :2] * s[:2]) @ Vh[:2]
    return (w / np.linalg.norm(w)).reshape(9)


def ideal_value1(x9, a, b):
    return float(abs(np.vdot(np.kron(a, b), trunc2(x9))) ** 2)


def ideal_value2(x9, y9, a, b):
    pr = np.kron(a, b); x = trunc2(x9); y = trunc2(y9)
    return float(np.real(np.vdot(pr, x) * np.vdot(x, y) * np.vdot(y, pr)))


def probs_logical(qc):
    """Exact distribution over the clbits of a logical circuit with final measurements only
    (index = sum_c bit_c 2^c)."""
    body = qc.remove_final_measurements(inplace=False)
    meas = {qc.find_bit(i.clbits[0]).index: qc.find_bit(i.qubits[0]).index for i in qc.data if i.operation.name == "measure"}
    p = Statevector(body).probabilities()
    n = body.num_qubits
    out = np.zeros(2 ** len(meas))
    idx = np.arange(2 ** n)
    key = np.zeros_like(idx)
    for c, q in meas.items():
        key |= ((idx >> q) & 1) << c
    np.add.at(out, key, p)
    return out


def estimator_from_probs(p, k, flip=False):
    """E X from a clbit distribution: k = 1: P(c0..c3 = 0); k = 2: E[Z(c0) 1(c1..c4 = 0)] (sign reversed if flip)."""
    if k == 1:
        return float(p[0])
    return float(p[0] - p[1]) * (-1 if flip else 1)


if __name__ == "__main__":
    # synthetic checks: exact statevector of the logical circuits reproduces the ideal values
    import itertools
    from common import MUX
    import probes
    S = probes.load()
    V = np.load(MUX / "data" / "ensemble4.npz")["V"].astype(complex)
    worst = 0.0
    for name, P in S["probes"].items():
        a, b = P["a"], P["b"]
        for i in range(4):
            e = estimator_from_probs(probs_logical(circ1(V[:, i], a, b)), 1)
            worst = max(worst, abs(e - ideal_value1(V[:, i], a, b)))
            assert abs(e - P["p_members"][i]) < 1e-7                 # member truncation s3 < 1e-8
        for (i, j), fl in itertools.product(itertools.product(range(4), repeat=2), (False, True)):
            e = estimator_from_probs(probs_logical(circ2(V[:, i], V[:, j], a, b, flip=fl)), 2, flip=fl)
            worst = max(worst, abs(e - ideal_value2(V[:, i], V[:, j], a, b)))
            assert abs(e - P["m2_pairs"][i][j]) < 1e-7
        for k, v in P["ref1"].items():
            worst = max(worst, abs(estimator_from_probs(probs_logical(circ1(P["chi"][k], a, b)), 1) - v))
        for k, v in P["ref2"].items():
            x, y = k.split(",")
            for fl in (False, True):
                e = estimator_from_probs(probs_logical(circ2(P["chi"][x], P["chi"][y], a, b, flip=fl)), 2, flip=fl)
                worst = max(worst, abs(e - v))
        m1 = np.mean(P["p_members"]); m2 = np.mean(P["m2_pairs"])
        print(f"{name}: F from exact circuit values = {1 - m1 ** 2 / m2:.12f} (ideal {P['F']:.12f})")
    print(f"max |circuit - ideal| = {worst:.2e}")
    assert worst < 1e-12
