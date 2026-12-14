"""Audit: INDEPENDENT reconstruction of rho_bar (own code; from biore plan only assignment (circuit, tile) -> (state, setting)
plus calibration patterns; measurement operators built from gate matrices rz(pi/2), sx used in circuits)."""
import os  # needed by the relative paths below
import json, itertools
import numpy as np
SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../single_copy_experiment")) + "/"
FEAS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../target_state_design")) + "/"
plan = json.load(open(SRC + "plan/plan.json"))
D = plan["design"]; N = D["N"]; C = len(D["circuits"])
SETS = list(itertools.product("XYZ", repeat=4))
RZ = lambda th: np.diag([np.exp(-1j * th / 2), np.exp(1j * th / 2)])
SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])
UQ = {"X": SX @ RZ(np.pi / 2), "Y": SX, "Z": np.eye(2)}       # first rz, then sx (order in circuits)
def kron_le(mats):                                             # qubit 0 = least significant bit
    m = np.array([[1.0 + 0j]])
    for q in reversed(range(4)):
        m = np.kron(m, mats[q])
    return m
POVM = np.zeros((81, 16, 16, 16), complex)
for s, st in enumerate(SETS):
    U = kron_le([UQ[ch] for ch in st])
    for x in range(16):
        POVM[s, x] = np.outer(U[x].conj(), U[x])               # U^dag |x><x| U
PA = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
PSTR = list(itertools.product("IXYZ", repeat=4))
OPS = np.array([kron_le([PA[c] for c in p]) for p in PSTR])
Amat = np.real(np.einsum("sxij,pji->sxp", POVM, OPS)).reshape(81 * 16, 256) / 16
APINV = np.linalg.pinv(Amat)                                   # LS: c = pinv @ f
CODE = [a + 4 * b for a in range(3) for b in range(3)]          # indeks kodu 3a+b

# --- przypisanie
tomo = []; kal = []
for c, ci in enumerate(D["circuits"]):
    for t, sl in enumerate(ci["tiles"]):
        if sl[0] == "tomo":
            tomo.append((c, t, ci["b"], sl[1], sl[2]))
        else:
            kal.append((c, t, sl[1]))
tomo = np.array(tomo); 
slots = sorted({(b, t) for c, t, b, j, s in tomo})
sidx = {s: i for i, s in enumerate(slots)}
slot_state = {}
for c, t, b, j, s in tomo:
    slot_state.setdefault(sidx[(b, t)], set()).add(j)
assert all(len(v) == 1 for v in slot_state.values())
slot_state = np.array([list(slot_state[i])[0] for i in range(len(slots))])
slot_tile = np.array([t for b, t in slots])
T_SLOT = np.array([sidx[(b, t)] for c, t, b, j, s in tomo])
BITS = (np.arange(16)[:, None] >> np.arange(4)[None, :]) & 1

def readout(K, kal_sel=None):
    """e0 = P(1|0), e1 = P(0|1) per tile, logical qubit; kal_sel: list of calibration circuit numbers."""
    n01 = np.zeros((N, 4)); n0 = np.zeros((N, 4)); n10 = np.zeros((N, 4)); n1 = np.zeros((N, 4))
    for c, t, pat in kal:
        if kal_sel is not None and c not in kal_sel:
            continue
        k = K[c, t]; r1 = k @ BITS; tot = k.sum()
        for q in range(4):
            if pat[q] == "0": n01[t, q] += r1[q]; n0[t, q] += tot
            else: n10[t, q] += tot - r1[q]; n1[t, q] += tot
    return n01 / np.maximum(n0, 1), n10 / np.maximum(n1, 1)

def Ainv_from(e0, e1):
    out = np.empty((N, 16, 16))
    for t in range(N):
        out[t] = np.linalg.inv(np.real(kron_le([np.array([[1 - e0[t, q], e1[t, q]], [e0[t, q], 1 - e1[t, q]]]) for q in range(4)])))
    return out

def slot_rhos(K, Ainv=None, circ_mask=None):
    """rho (16x16) for each slot from LS; Ainv None = no mitigation. circ_mask: bool[C] which tomography circuits to use."""
    F = np.zeros((len(slots), 81, 16))
    sel = np.ones(len(tomo), bool) if circ_mask is None else circ_mask[tomo[:, 0]]
    np.add.at(F, (T_SLOT[sel], tomo[sel, 4]), K[tomo[sel, 0], tomo[sel, 1]])
    n = F.sum(2, keepdims=True)
    F = F / np.maximum(n, 1)
    if Ainv is not None:
        F = np.einsum("nij,nsj->nsi", Ainv[slot_tile], F)
    coef = np.einsum("pk,nk->np", APINV, F.reshape(len(slots), -1))
    return np.einsum("np,pij->nij", coef, OPS) / 16

def mixture(R, p, slot_sel=None):
    w = np.array([(1 - p) / 4] * 4 + [p / 9] * 9)
    out = np.zeros((16, 16), complex)
    for j in range(13):
        idx = [i for i in range(len(slots)) if slot_state[i] == j and (slot_sel is None or slot_sel[i])]
        if not idx:
            raise ValueError(f"no slot for state {j}")
        out += w[j] * R[idx].mean(0)
    return out

def code9(r):
    return r[np.ix_(CODE, CODE)]
def ptA(r9):
    return r9.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(9, 9)
def realign(r9):
    return r9.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)
def ptA16(r):   # partial transposition on qubits 0,1 (A): index x = a + 4b
    return r.reshape(4, 4, 4, 4).transpose(0, 3, 2, 1).reshape(16, 16)  # r[(b,a),(b',a')] -> zamiana a<->a'

RHO_ID = None
def ideal():
    global RHO_ID
    if RHO_ID is None:
        B = np.load(FEAS + "optimisation/best_states.npz")
        r = B["ref_ikosaedr"].real; r = (r + r.T) / 2; RHO_ID = r / np.trace(r)
    return RHO_ID
def omega():
    U, s, Vh = np.linalg.svd(realign(ideal()))
    k = (s > 1e-10).sum()
    return U[:, :k] @ Vh[:k]

def stats(r16):
    r9 = code9(r16); tr = np.real(np.trace(r9)); rc = r9 / tr
    Om = omega()
    W = float(np.real(np.trace(Om.conj().T @ realign(rc))))
    return dict(tr_code=float(tr), W=W, lam=float(np.linalg.eigvalsh(ptA(rc)).min()),
                ccnr_full=float(np.linalg.svd(realign(rc), compute_uv=False).sum()),
                eig_min_rho=float(np.linalg.eigvalsh(rc).min()),
                lam16=float(np.linalg.eigvalsh(ptA16(r16 / np.real(np.trace(r16)))).min()),
                eig_min_rho16=float(np.linalg.eigvalsh(r16).min()))

def load_K():
    return np.load("data/K_from_bits.npy")
