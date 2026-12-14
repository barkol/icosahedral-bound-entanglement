"""Stage 2 of the single-copy path: expected values and estimator variances on the effective state (Aachen noise model).
Witnesses: (1) Linear CCNR W_R = Re Tr[O^T R(rho)] (O from SVD of R(rho_ideal); separable <= 1; also works for 4x4, because O
extended with zeros has ||O|| <= 1), (2) UPB: W_U = sum_j <a_j b_j|rho|a_j b_j> - eps_cert * Pr(kod_A, kod_B) (separable >= 0),
(3) tomography (81 Paulio settings) -> lambda_min(rho^Gamma) (PPT) and ||R||_1 (4x4).
Readout: symmetric error from target, mitigation of inversion (calibration in the same task)."""
import itertools, json, sys
import numpy as np
sys.path.insert(0, ".")
from states import pyramid, tiles, realign
from circuits_be import emb_rho, rho16_to_AB
from target_backend import apply_readout

PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1., -1.])}
SETTINGS = list(itertools.product("XYZ", repeat=4))            # letter for logical qubits 0..3
EPS = json.load(open("data/eps_upb.json"))


def op4(s):
    """16x16 operator in little-endian convention (qubit 0 youngest): kron(q3, q2, q1, q0)."""
    m = np.array([[1.]])
    for q in reversed(range(4)):
        m = np.kron(m, PAULI[s[q]])
    return m


def rot(s):
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2); Sd = np.diag([1, -1j])
    R = {"X": H, "Y": H @ Sd, "Z": np.eye(2)}
    m = np.array([[1.]])
    for q in reversed(range(4)):
        m = np.kron(m, R[s[q]])
    return m


def setting_probs(rho16, s, eps):
    U = rot(s)
    p = np.real(np.diag(U @ rho16 @ U.conj().T))
    return apply_readout(np.clip(p, 0, None) / p.sum(), eps)


def parity_vec(mask):
    """(-1)^{sum_{q in mask} x_q} for x = 0..15 (little-endian)."""
    return np.array([(-1) ** sum((x >> q) & 1 for q in mask) for x in range(16)])


def ccnr_operator(r9):
    R = realign(r9, 3, 3)
    U, s, Vh = np.linalg.svd(R)
    k = int(np.sum(s > 1e-10))
    O = U[:, :k] @ Vh[:k]                                    # ||O|| = 1, Tr[O^T R] = ||R||_1
    # Tr[O^T R(rho)] = sum O[(ij),(kl)] rho[(ik),(jl)]  ->  M[(jl),(ik)] = O[(ij),(kl)]
    M = O.reshape(3, 3, 3, 3).transpose(1, 3, 0, 2).reshape(9, 9)
    Mh = (M + M.conj().T) / 2
    assert abs(np.trace(Mh @ r9).real - s.sum()) < 1e-10
    return emb_rho(Mh)


def linear_estimator(M16, eps, settings=SETTINGS):
    """Coefficients a[s, x] of estimator Tr[M rho] from frequency of Pauli settings (uniform distribution over consistent settings,\n    readout mitigation by 1/prod(1-2e))."""
    a = np.zeros((len(settings), 16))
    for P in itertools.product("IXYZ", repeat=4):
        c = np.trace(M16 @ op4(P)).real / 16
        if abs(c) < 1e-14:
            continue
        supp = [q for q in range(4) if P[q] != "I"]
        comp = [i for i, s in enumerate(settings) if all(s[q] == P[q] for q in supp)]
        fac = np.prod([1 - 2 * eps[q] for q in supp]) if supp else 1.0
        for i in comp:
            a[i] += c / len(comp) * parity_vec(supp) / fac
    return a


def lin_inversion(freqs, eps):
    """Linear tomography (with readout mitigation) from frequencies [81, 16] -> rho 16x16."""
    rho = np.zeros((16, 16), complex)
    for P in itertools.product("IXYZ", repeat=4):
        supp = [q for q in range(4) if P[q] != "I"]
        if not supp:
            rho += np.eye(16) / 16; continue
        comp = [i for i, s in enumerate(SETTINGS) if all(s[q] == P[q] for q in supp)]
        fac = np.prod([1 - 2 * eps[q] for q in supp])
        e = np.mean([freqs[i] @ parity_vec(supp) for i in comp]) / fac
        rho += e * op4(P) / 16
    return rho


def pt_min(r16):
    rab = rho16_to_AB(r16)
    return float(np.linalg.eigvalsh(rab.reshape(4, 4, 4, 4).transpose(2, 1, 0, 3).reshape(16, 16)).min())


def r1_44(r16):
    return float(np.linalg.svd(realign(rho16_to_AB(r16), 4, 4), compute_uv=False).sum())


def code_proj16():
    Pc = np.zeros(16)
    for a in range(3):
        for b in range(3):
            Pc[a + 4 * b] = 1
    return np.diag(Pc)
