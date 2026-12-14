"""Decomposition of a rank-4 state (real R^4 range) into an ensemble of vectors with Schmidt rank 2:
rho = sum_j q_j |phi_j><phi_j|, phi_j in range, det C(phi_j) = 0. Circuit for phi = s0 u0 v0 + s1 u1 v1:
RY(a0) -> CX(a0 -> b0) -> U_A (kurt, 2 qubits) x U_B (kurt, 2 qubits). Save -> data/ensemble_<state>.npz."""
import sys
import numpy as np
from scipy.optimize import nnls
sys.path.insert(0, ".")
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from circuits_be import qutrit_unitary16


def rank2_points(E, n, rng):
    pts = []
    while len(pts) < n:
        c0, d = rng.standard_normal(4), rng.standard_normal(4)
        f = lambda t: np.linalg.det((E @ (c0 + t * d)).reshape(3, 3))
        ts = np.linspace(-3, 3, 7)
        vals = [f(t) for t in ts]
        coef = np.polyfit(ts, vals, 3)            # polynomial of degree 3 exactly
        for t in np.roots(coef):
            if abs(t.imag) < 1e-9:
                c = c0 + t.real * d; c /= np.linalg.norm(c)
                v = E @ c
                s = np.linalg.svd(v.reshape(3, 3), compute_uv=False)
                if s[2] < 1e-9:
                    pts.append(c)
    return np.array(pts[:n])


def tight_frame(P, target):
    """NNLS: sum q_j c_j c_j^T = target (4x4 sym) -> q >= 0."""
    iu = np.triu_indices(4)
    A = np.array([np.outer(c, c)[iu] for c in P]).T
    q, res = nnls(A, target[iu])
    return q, res


def schmidt2_circuit(v9, name):
    C = v9.reshape(3, 3)
    U, s, Vh = np.linalg.svd(C)
    assert s[2] < 1e-8
    th = 2 * np.arctan2(s[1], s[0])
    qc = QuantumCircuit(4, name=name)
    qc.ry(th, 0)                       # a0: s0|0> + s1|1>  (poziom kutritu 1 = a0)
    qc.cx(0, 2)                        # b0 <- a0 : s0|0,0> + s1|1,1>
    qc.append(UnitaryGate(qutrit_unitary16(U)), [0, 1])        # |k>_A -> u_k
    qc.append(UnitaryGate(qutrit_unitary16(Vh.T)), [2, 3])     # |k>_B -> v_k
    return qc


def build(r9, seed=1, pool=400):
    lam, E = np.linalg.eigh(r9); E = E[:, lam > 1e-9]; lam = lam[lam > 1e-9]
    target = E.T @ r9 @ E                 # = diag(lam) in eigenbasis
    rng = np.random.default_rng(seed)
    P = rank2_points(E, pool, rng)
    q, res = tight_frame(P, target)
    keep = q > 1e-10
    return E @ P[keep].T, q[keep], res
