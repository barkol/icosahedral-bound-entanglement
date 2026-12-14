"""BE experiment circuits (2 qutrits = 4 qubits per copy; code |0>=00, |1>=01, |2>=10, |11> outside code).
16-dimensional index: a + 4 b (A on local qubits 0,1; B on 2,3), a,b in {0,1,2}; ket9 index 3a + b.
 - preparation of own states (StatePreparation -> ISA, opt. 3, seed 20261003)
 - one copy: 81 Paulio settings (tomography / CCNR witness), 5 UPB witness settings (qutrit rotations)
 - many copies: destructive measurement Sigma_{2m} (Bell pairs matched A: (01)(23).., B: (12)(34)..(2m-1 0))"""
import itertools
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation, UnitaryGate

SEED = 20261003
CODE = [0, 1, 2]           # level -> 2-bit number


def emb9(v9):
    v = np.zeros(16, complex)
    for a in range(3):
        for b in range(3):
            v[a + 4 * b] = v9[3 * a + b]
    return v


def emb_rho(r9):
    P = np.zeros((16, 9))
    for a in range(3):
        for b in range(3):
            P[a + 4 * b, 3 * a + b] = 1
    return P @ r9 @ P.T


def rho16_to_AB(r16):
    """16x16 (index a+4b) -> matrix in order (A,B) with older A: index 4a + b, a,b in 0..3."""
    perm = [a + 4 * b for a in range(4) for b in range(4)]
    return r16[np.ix_(perm, perm)]


def prep_circuit(v9, name):
    qc = QuantumCircuit(4, name=name)
    qc.append(StatePreparation(emb9(v9) / np.linalg.norm(v9)), [0, 1, 2, 3])
    return qc


def qutrit_unitary16(U3):
    """Unitary qutrit on 2 qubits (level |11> unentangled)."""
    U = np.eye(4, dtype=complex)
    U[:3, :3] = U3
    return U


def pauli_setting(prep, basis):
    """basis: 4-letter tuple X/Y/Z for local qubits 0..3."""
    qc = prep.copy(name=prep.name + "_" + "".join(basis))
    for q, b in enumerate(basis):
        if b == "X":
            qc.h(q)
        elif b == "Y":
            qc.sdg(q); qc.h(q)
    qc.measure_all()
    return qc


def upb_setting(prep, a_vec, b_vec, tag):
    """Rotation: |a> -> |0>_A, |b> -> |0>_B (real orthogonal completion), then measurement in computational basis."""
    def rot(v):
        v = v / np.linalg.norm(v)
        Q, _ = np.linalg.qr(np.column_stack([v, np.eye(3)[:, :2]]))
        Q[:, 0] *= np.sign(Q[:, 0] @ v)
        return Q.conj().T            # Q^dag v = e0
    qc = prep.copy(name=prep.name + "_upb" + tag)
    qc.append(UnitaryGate(qutrit_unitary16(rot(a_vec))), [0, 1])
    qc.append(UnitaryGate(qutrit_unitary16(rot(b_vec))), [2, 3])
    qc.measure_all()
    return qc


def multicopy_circuit(vecs9, m, name):
    """2m copies (4 qubits each: copy c -> qubits 4c..4c+3), Bell pairs: A qubits (0,1) as (01)(23)..,
    B qubits (2,3) as (12)(34)..(2m-1,0). Result = product (-1)^{x_i y_i} over pairs (destructive SWAP)."""
    k = 2 * m
    assert len(vecs9) == k
    qc = QuantumCircuit(4 * k, 4 * k, name=name)
    for c, v in enumerate(vecs9):
        qc.append(StatePreparation(emb9(v) / np.linalg.norm(v)), list(range(4 * c, 4 * c + 4)))
    pairs = []
    for c in range(0, k, 2):                      # A: (c, c+1)
        for j in (0, 1):
            pairs.append((4 * c + j, 4 * (c + 1) + j))
    for c in range(1, k, 2):                      # B: (c, c+1 mod k)
        d = (c + 1) % k
        for j in (2, 3):
            pairs.append((4 * c + j, 4 * d + j))
    for (x, y) in pairs:
        qc.cx(x, y); qc.h(x)
    # measurement: pairs -> clbity (2i, 2i+1)
    for i, (x, y) in enumerate(pairs):
        qc.measure(x, 2 * i); qc.measure(y, 2 * i + 1)
    return qc, pairs


def parity_from_counts(counts):
    n = sum(counts.values()); s = 0.0
    for key, v in counts.items():
        bits = key[::-1]
        par = sum(int(bits[2 * i]) * int(bits[2 * i + 1]) for i in range(len(bits) // 2)) % 2
        s += v * (1 - 2 * par)
    return s / n


def to_isa(qc, backend, seed=SEED, layout=None):
    return transpile(qc, backend=backend, optimization_level=3, seed_transpiler=seed, initial_layout=layout)


def n2q(qc):
    return sum(1 for i in qc.data if len(i.qubits) == 2 and i.operation.name not in ("barrier",))


def d2q(qc):
    return qc.depth(lambda i: len(i.qubits) == 2 and i.operation.name != "barrier")
