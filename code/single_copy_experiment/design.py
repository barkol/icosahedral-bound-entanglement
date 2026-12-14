"""Balanced design (planned constants + circuit system construction). No side effects on import.

Data unit = SLOT (block b, tile t): over the entire block of tiles t prepares ONE state J[b][t] (0..3 member,
4..12 code states) and traverses the full SEQ sequence (81 Paulie settings + 7 CCNR witness settings
repeated R_CCNR times extra; length L). In block b circuit r tile t measures SEQ[(r + t) mod L] (circular shift:
in one circuit tiles measure different settings, and each slot receives every setting with the same multiplicity
and the same number of shots). Measurement circuits: B * L; plus N_KAL calibration circuits per readout (tile t in circuit k:
pattern KAL[(k + t) mod 4], each qubit of each tile 2 x |0> and 2 x |1>), all in ONE task.

Certified state (definition, plan_record):
  rho_bar = (1 - p) * (1/4) sum_i [ average over member slots i and rho_{i, t(slot)} ] + p * (1/9) sum_c rho_{c, t(slot c)},
 i.e. a classical mixture of actually prepared states on actual tiles with weights set before measurement
(random: member slot i with probability (1-p)/4/n_i, code state slot c with probability p/9). Each setting sees exactly the same
mixture (each slot has full sequence), so the linear estimator is unbiased for rho_bar. After local filter
Pi_A x Pi_B (code {00,01,10} on each side) -> rho_c (heralded, 3x3). Local filter does not create entanglement."""
import itertools, json
import numpy as np
from common import DANE, FEAS
import circuits as O

B_BLOKI = 2
R_CCNR = 3                    # additional repetitions of 7 CCNR witness settings (~27% shots on those settings)
KAL = ["0000", "1111", "0101", "1010"]
N_KAL = 4
SEED_PROJ = 20261003
P_MAIN = None               # set in simulation.py -> data/plan_record.json


def realign(r, d):
    return r.reshape(d, d, d, d).transpose(0, 2, 1, 3).reshape(d * d, d * d)


def ccnr_M16():
    """Witness operator W = Tr[M rho] (separable 3x3 <= 1), M from SVD R(rho_icosahedron); embedded in 16 dimensions (code)."""
    r = np.load(DANE / "ensemble4.npz")["rho"]
    U, s, Vh = np.linalg.svd(realign(r, 3))
    k = int(np.sum(s > 1e-10)); Om = U[:, :k] @ Vh[:k]
    M = Om.conj().reshape(3, 3, 3, 3).transpose(1, 3, 0, 2).reshape(9, 9)
    M = (M + M.conj().T) / 2
    assert abs(np.trace(M @ r).real - s.sum()) < 1e-9 and abs(s.sum() - 7 / 6) < 1e-9
    P = np.zeros((16, 9))
    for a in range(3):
        for b in range(3):
            P[a + 4 * b, 3 * a + b] = 1
    return P @ M @ P.T, float(s.sum())


PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1., -1.])}
PSTR = list(itertools.product("IXYZ", repeat=4))


def op4(s):
    m = np.array([[1.]])
    for q in reversed(range(4)):
        m = np.kron(m, PAULI[s[q]])
    return m


OPS = np.array([op4(P) for P in PSTR])                                         # 256 x 16 x 16
SUPP = [[q for q in range(4) if P[q] != "I"] for P in PSTR]
PAR = np.array([[(-1) ** sum((x >> q) & 1 for q in sp) for x in range(16)] for sp in SUPP], float)   # 256 x 16
COMPAT = np.array([[all(O.SETTINGS[s][q] == P[q] for q in sp) for s in range(81)] for P, sp in zip(PSTR, SUPP)])  # 256 x 81


def ccnr_cover(M16):
    need = {i for i in range(256) if abs(np.trace(M16 @ OPS[i])) > 1e-10 and SUPP[i]}
    chosen = []
    while need:
        best = max(range(81), key=lambda s: sum(COMPAT[i, s] for i in need))
        need -= {i for i in need if COMPAT[i, best]}
        chosen.append(best)
    return chosen


def sequence():
    M16, _ = ccnr_M16()
    cov = ccnr_cover(M16)
    seq = list(range(81))
    # additional repetitions of CCNR settings evenly distributed in sequence
    extra = [s for _ in range(R_CCNR) for s in cov]
    L = 81 + len(extra)
    pos = np.linspace(0, L - 1, len(extra) + 2)[1:-1].round().astype(int)
    out, ei, si = [], 0, 0
    for k in range(L):
        if ei < len(extra) and k == pos[ei]:
            out.append(extra[ei]); ei += 1
        else:
            out.append(seq[si]); si += 1
    assert sorted(out) == sorted(seq + extra)
    return out, cov


def assign_states(N, seed=SEED_PROJ):
    """J[b][t]: 9 slots of code states, rest members evenly (different tiles); in a tile different states, max 1 code state."""
    nslots = B_BLOKI * N
    nm = nslots - 9
    assert nm >= 8, "not enough slots"
    counts = [nm // 4 + (1 if i < nm % 4 else 0) for i in range(4)]
    labels = [i for i in range(4) for _ in range(counts[i])] + list(range(4, 13))
    rng = np.random.default_rng(seed)
    for _ in range(100000):
        perm = rng.permutation(labels)
        J = perm.reshape(B_BLOKI, N)
        ok = all(len(set(J[:, t])) == B_BLOKI and sum(J[:, t] >= 4) <= 1 for t in range(N))
        if ok:
            return J.astype(int), counts
    raise RuntimeError("allocation not found")


def build_design(tiles, shots):
    """Full project description (without circuits): order of circuits, slots, multiplicity of settings."""
    N = len(tiles)
    seq, cov = sequence()
    L = len(seq)
    J, counts = assign_states(N)
    circ = []
    # execution order: interleaved blocks (b0 r0, b1 r0, b0 r1, ...), calibrations distributed (start, 1/3, 2/3, end)
    meas = [(b, r) for r in range(L) for b in range(B_BLOKI)]
    n_tot = len(meas) + N_KAL
    kal_pos = set(np.linspace(0, n_tot - 1, N_KAL).round().astype(int).tolist())
    k_kal, it = 0, iter(meas)
    for c in range(n_tot):
        if c in kal_pos:
            circ.append(dict(kind="kal", k=k_kal, tiles=[["kal", KAL[(k_kal + t) % 4]] for t in range(N)]))
            k_kal += 1
        else:
            b, r = next(it)
            circ.append(dict(kind="tomo", b=b, r=r,
                             tiles=[["tomo", int(J[b, t]), int(seq[(r + t) % L])] for t in range(N)]))
    slots = [dict(b=b, t=t, state=int(J[b, t])) for b in range(B_BLOKI) for t in range(N)]
    mult = np.bincount(seq, minlength=81)
    return dict(N=N, tiles=[list(map(int, x)) for x in tiles], shots=int(shots), B=B_BLOKI, L=L, seq=list(map(int, seq)),
                ccnr_settings=list(map(int, cov)), R_ccnr=R_CCNR, mult=mult.tolist(), J=J.tolist(), member_slots=counts,
                kal=KAL, n_circuits=len(circ), circuits=circ, slots=slots)


def slot_index(design):
    """(b, t) -> slot index; slot indices per state."""
    N = design["N"]
    idx = {(s["b"], s["t"]): i for i, s in enumerate(design["slots"])}
    per_state = [[i for i, s in enumerate(design["slots"]) if s["state"] == j] for j in range(13)]
    return idx, per_state


def weights(p):
    return np.array([(1 - p) / 4] * 4 + [p / 9] * 9)


def shots_for_budget(n_circ, kons_max_s):
    """Maximum number of shots per circuit (multiple of 50), for which 293 us * shots + 45 ms * circuit <= cons_max_s."""
    from common import US_KONS, OVH_FIT
    s = (kons_max_s - OVH_FIT * n_circ) / (US_KONS * n_circ)
    return int(s // 50 * 50)
