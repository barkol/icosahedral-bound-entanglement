"""Experiment BE circuits with multiplexing (ibm_aachen).
Encoding as in feasibility study: 2 qubits = 4 logical qubits; A = (0, 1), B = (2, 3); level a = bit0 + 2*bit1;
16-dimensional index x = a + 4*b (little-endian over logical qubits), code = {0,1,2}^2 (|11> outside code).
Tile = physical path (a1, a0, b0, b1); logical 0..3 -> physical [a0, a1, b0, b1].
States: 0..3 = ensemble members (ensemble4.npz, weights 1/4, Schmidt rank 2, 7 CZ); 4..12 = code states |a b> (same X).
Settings: 81 = {X,Y,Z}^4 (letter for logical qubit 0..3); measurement rotation in ISA: X -> rz(pi/2), sx; Y -> sx; Z -> none.
Readout: logical qubit k of tile t -> clbit 4*t + k."""
import itertools
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector

SEED = 20261003
SETTINGS = list(itertools.product("XYZ", repeat=4))
CODE9 = [a + 4 * b for a in range(3) for b in range(3)]
N_STATES = 13
NATIVE = {"rz", "sx", "x", "cz", "measure", "barrier", "delay"}


def emb9(v9):
    v = np.zeros(16, complex)
    for a in range(3):
        for b in range(3):
            v[a + 4 * b] = v9[3 * a + b]
    return v


def schmidt2_circuit(v9, name):
    """RY -> CX(a0 -> b0) -> U_A (x) U_B; columns 0..2 of unitary = Schmidt vectors, |11> untouched."""
    U, s, Vh = np.linalg.svd(v9.reshape(3, 3))
    assert s[2] < 1e-7, s

    def comp(X):
        W = np.eye(4, dtype=complex); W[:3, :3] = X
        return W
    qc = QuantumCircuit(4, name=name)
    qc.ry(2 * np.arctan2(s[1], s[0]), 0)
    qc.cx(0, 2)
    qc.append(UnitaryGate(comp(U)), [0, 1])
    qc.append(UnitaryGate(comp(Vh.T)), [2, 3])
    return qc


def code_circuit(j):
    x = CODE9[j]
    qc = QuantumCircuit(4, name=f"kod{j}")
    for k in range(4):
        if (x >> k) & 1:
            qc.x(k)
    return qc


def logical_prep(state, V):
    """Logic circuit (4 qubits) for state 0..12."""
    if state < 4:
        return schmidt2_circuit(V[:, state], f"member{state}")
    return code_circuit(state - 4)


def ideal_vector(state, V):
    if state < 4:
        U, s, Vh = np.linalg.svd(V[:, state].reshape(3, 3))
        v9 = (U[:, :2] * s[:2]) @ Vh[:2]          # truncate to rank 2 (s3 < 1e-7) = exactly what the circuit does
        v = emb9((v9 / np.linalg.norm(v9)).reshape(9))
    else:
        v = np.zeros(16, complex); v[CODE9[state - 4]] = 1
    return v


def tile_layout(tile):
    a1, a0, b0, b1 = tile
    return [a0, a1, b0, b1]


def prep_isa(state, tile, backend, V):
    """Transpilation of preparation (without measurement) onto a tile; returns (list of instructions on physical qubits, map log->phys)."""
    qc = logical_prep(state, V)
    lay = tile_layout(tile)
    if qc.size() == 0:
        return [], lay
    tq = transpile(qc, backend=backend, optimization_level=3, seed_transpiler=SEED, initial_layout=lay)
    fil = list(tq.layout.final_index_layout())[:4]
    if fil != lay:
        raise AssertionError(f"final_index_layout {fil} != {lay} (state {state}, tile {tile})")
    ins = []
    for it in tq.data:
        nm = it.operation.name
        if nm in ("barrier", "delay"):
            continue
        qs = [tq.find_bit(q).index for q in it.qubits]
        if not set(qs) <= set(lay):
            raise AssertionError(f"instruction {nm} outside tile {tile}: {qs}")
        if nm not in NATIVE:
            raise AssertionError(f"non-native instruction {nm}")
        ins.append((it.operation, qs))
    return ins, lay


def setting_ops(setting):
    """ISA measurement rotations for logical qubits 0..3: list (name, logical_qubit, angle)."""
    out = []
    for k, b in enumerate(setting):
        if b == "X":
            out += [("rz", k, np.pi / 2), ("sx", k, None)]
        elif b == "Y":
            out += [("sx", k, None)]
    return out


def n2q(ins):
    return sum(1 for op, qs in ins if len(qs) == 2)


def build_wide(n_qubits, tiles, slots, prep_cache, name):
    """slots[t] = ('tomo', state, setting) | ('kal', 4-bit logical pattern). Returns ISA circuit (n_qubits, 4 N_clbits)."""
    N = len(tiles)
    qc = QuantumCircuit(n_qubits, 4 * N, name=name)
    for t, (tile, sl) in enumerate(zip(tiles, slots)):
        lay = tile_layout(tile)
        if sl[0] == "tomo":
            _, st, s = sl
            ins, _ = prep_cache[(st, t)]
            for op, qs in ins:
                qc.append(op, qs)
            for nm, k, ang in setting_ops(SETTINGS[s]):
                if nm == "rz":
                    qc.rz(ang, lay[k])
                else:
                    qc.sx(lay[k])
        elif sl[0] == "kal":
            for k, bit in enumerate(sl[1]):
                if bit == "1":
                    qc.x(lay[k])
        else:
            raise ValueError(sl)
    for t, tile in enumerate(tiles):
        lay = tile_layout(tile)
        for k in range(4):
            qc.measure(lay[k], 4 * t + k)
    return qc


def tile_marginal_exact(wide, tile, t):
    """Exact distribution of 16 tile t outcomes (index = sum_k bit(clbit 4t+k) 2^k) from wide circuit:
    slice instructions on tile qubits (check none exit tile) and simulate 4 qubits."""
    lay = tile_layout(tile)
    m = {q: i for i, q in enumerate(lay)}
    sub = QuantumCircuit(4)
    meas = {}
    for it in wide.data:
        qs = [wide.find_bit(q).index for q in it.qubits]
        inside = [q in m for q in qs]
        if any(inside) and not all(inside):
            raise AssertionError(f"instruction {it.operation.name} {qs} intersects tile {tile}")
        if not any(inside):
            continue
        if it.operation.name == "measure":
            c = wide.find_bit(it.clbits[0]).index
            meas[c] = m[qs[0]]
            continue
        if it.operation.name in ("barrier", "delay"):
            continue
        sub.append(it.operation, [m[q] for q in qs])
    want = {4 * t + k: k for k in range(4)}
    if meas != want:
        raise AssertionError(f"tile {t} measurement map {meas} != {want}")
    p = Statevector(sub).probabilities()          # little-endian index after local 0..3 = logical 0..3
    return p


def intended_probs(state, setting, V):
    """Intended distribution: ideal state vector, H rotation / (S^dag, H), Z measurement (little-endian logical index)."""
    v = ideal_vector(state, V)
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2); Sd = np.diag([1, -1j])
    R = {"X": H, "Y": H @ Sd, "Z": np.eye(2)}
    U = np.array([[1.]])
    for k in reversed(range(4)):
        U = np.kron(U, R[SETTINGS[setting][k]])
    return np.abs(U @ v) ** 2


def intended_kal(pattern):
    x = sum(int(b) << k for k, b in enumerate(pattern))
    p = np.zeros(16); p[x] = 1
    return p
