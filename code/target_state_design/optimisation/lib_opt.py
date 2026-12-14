"""Optimization tools for BE sites: DPS (k-symmetric PPT extension), dual witnesses,
see-saw for white-noise robustness, trace distance and CCNR violation."""
import itertools, json, os, sys, time
import numpy as np
import cvxpy as cp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from states import realign, pt_A, sv  # noqa: E402

MOSEK = dict(solver="MOSEK", mosek_params={"MSK_IPAR_NUM_THREADS": 1})


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def atomic_npz(path, **kw):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **kw)
    os.replace(tmp, path)


def swap_AB(r, dA, dB):
    return r.reshape(dA, dB, dA, dB).transpose(1, 0, 3, 2).reshape(dA * dB, dA * dB)


def sym_basis(d, k):
    cols = []
    for occ in itertools.combinations_with_replacement(range(d), k):
        v = np.zeros(d ** k)
        for p in set(itertools.permutations(occ)):
            v[np.ravel_multi_index(p, [d] * k)] = 1
        cols.append(v / np.linalg.norm(v))
    return np.array(cols).T


def _dps_omega(dA, dB, k):
    V = np.kron(np.eye(dA), sym_basis(dB, k))
    X = cp.Variable((V.shape[1], V.shape[1]), hermitian=True)
    Om = V @ X @ V.T
    dims = [dA] + [dB] * k
    red, dd = Om, list(dims)
    for _ in range(k - 1):
        red = cp.partial_trace(red, dd, axis=len(dd) - 1)
        dd = dd[:-1]
    cons = [X >> 0]
    for j in range(1, k + 1):
        o = Om
        for ax in range(k + 1 - j, k + 1):
            o = cp.partial_transpose(o, dims, axis=ax)
        cons.append(o >> 0)
    return X, red, cons


def dps_robustness(rho, dA, dB, k=2, side="B"):
    """min t: (1-t) rho + t I/d has k-symmetric PPT extension (side).\n    Returns (t, W): W = dual witness (candidate, NOT verified)."""
    d = dA * dB
    if side == "A":
        rho = swap_AB(rho, dA, dB); dA, dB = dB, dA
    X, red, cons = _dps_omega(dA, dB, k)
    t = cp.Variable()
    eq = red == (1 - t) * rho + t * np.eye(d) / d
    pr = cp.Problem(cp.Minimize(t), cons + [eq, t >= -1, t <= 1])
    pr.solve(**MOSEK)
    assert pr.status in ("optimal", "optimal_inaccurate"), pr.status
    W = np.array(eq.dual_value)
    W = (W + W.conj().T) / 2
    if side == "A":
        W = swap_AB(W, dB, dA)
    return float(t.value), W


def dps_min(W, dA, dB, k=2, side="B"):
    """min Tr(W tau) over states tau with k-symmetric PPT extension (DPS_k set contains SEP)."""
    if side == "A":
        W = swap_AB(W, dA, dB); dA, dB = dB, dA
    X, red, cons = _dps_omega(dA, dB, k)
    pr = cp.Problem(cp.Minimize(cp.real(cp.trace(W @ red))), cons + [cp.real(cp.trace(red)) == 1])
    pr.solve(**MOSEK)
    assert pr.status in ("optimal", "optimal_inaccurate"), pr.status
    return float(pr.value)


def validated_witness(W, dA, dB, k=2, side="B"):
    """Returns W' = s*W - m I with min_DPS Tr(W' tau) = 0 (for both signs s we choose the one passed; here s = +1). Guarantee: Tr(W' sigma) >= 0 for every sigma in SEP (since SEP is DPS_k).\n    Add margin 1e-7 for solver inaccuracy."""
    m = dps_min(W, dA, dB, k, side)
    return W - (m - 1e-7) * np.eye(W.shape[0])


def p_from_witness(Wp, rho):
    """White noise: Tr(W'((1-p)rho + p I/d)) < 0 for p < x/(c+x), x = -Tr(W' rho), c = Tr W'/d."""
    d = rho.shape[0]
    x = -np.real(np.trace(Wp @ rho))
    c = np.real(np.trace(Wp)) / d
    return x / (c + x) if x > 0 else 0.0


def dist_from_witness(Wp, rho):
    """D_tr(rho, SEP) >= -Tr(W' rho)/(lmax(W') - lmin(W')): for sigma in SEP Tr(W' sigma) >= 0 and\n    |Tr(W' Delta)| <= (lmax - lmin) ||Delta||_1 / 2 for trace-zero Delta = rho - sigma."""
    ev = np.linalg.eigvalsh(Wp)
    x = -np.real(np.trace(Wp @ rho))
    return x / (ev[-1] - ev[0]) if x > 0 else 0.0


def dps_trace_distance(rho, dA, dB, k=2, side="B"):
    """min 1/2||rho - tau||_1, tau w DPS_k; zwraca (D, W kandydat = dual rownosci)."""
    if side == "A":
        rho = swap_AB(rho, dA, dB); dA, dB = dB, dA
    d = dA * dB
    X, red, cons = _dps_omega(dA, dB, k)
    P = cp.Variable((d, d), hermitian=True); N = cp.Variable((d, d), hermitian=True)
    eq = rho - red == P - N
    pr = cp.Problem(cp.Minimize(cp.real(cp.trace(P + N)) / 2),
                    cons + [eq, P >> 0, N >> 0, cp.real(cp.trace(red)) == 1])
    pr.solve(**MOSEK)
    assert pr.status in ("optimal", "optimal_inaccurate"), pr.status
    W = np.array(eq.dual_value); W = (W + W.conj().T) / 2
    if side == "A":
        W = swap_AB(W, dB, dA)
    return float(pr.value), W


def ppt_min_linear(W, dA, dB, real=False):
    """min Re Tr(W rho) po stanach PPT."""
    d = dA * dB
    r = cp.Variable((d, d), hermitian=True)
    cons = [cp.imag(r) == 0] if real else []
    cons += [r >> 0, cp.real(cp.trace(r)) == 1, cp.partial_transpose(r, [dA, dB], axis=0) >> 0]
    pr = cp.Problem(cp.Minimize(cp.real(cp.trace(W @ r))), cons)
    pr.solve(**MOSEK)
    assert pr.status in ("optimal", "optimal_inaccurate"), pr.status
    x = np.array(r.value); x = (x + x.conj().T) / 2
    return clean_state(x, dA, dB)


def clean_state(x, dA, dB):
    """Projection onto PPT states after solver noise: minimally mixes with I/d so that lambda_min(rho), lambda_min(rho^G) >= 0."""
    d = dA * dB
    x = x / np.trace(x).real
    lm = min(np.linalg.eigvalsh(x).min(), np.linalg.eigvalsh(pt_A(x, dA, dB)).min())
    if lm < 0:
        q = -lm * d / (1 - lm * d)
        x = (1 - q) * x + q * np.eye(d) / d
    return x


def unrealign(C, dA, dB):
    """Odwrotnosc realign: realign(unrealign(C)) = C."""
    return C.reshape(dA, dA, dB, dB).transpose(0, 2, 1, 3).reshape(dA * dB, dA * dB)


def ccnr_step(rho, dA, dB, real=False):
    """One see-saw step: SVD R = A S B^dag; maximize Re Tr(A^dag R(rho') B) over PPT rho'."""
    R = realign(rho, dA, dB)
    A, s, Bh = np.linalg.svd(R, full_matrices=False)
    C = (Bh.conj().T @ A.conj().T).T            # Tr(R B A^dag) = sum R_ij C_ij
    Cp = unrealign(C, dA, dB)                   # sum rho_xy Cp_xy
    return ppt_min_linear(-Cp.T, dA, dB, real)  # Tr(K rho) = sum K_yx rho_xy


def random_ppt_extreme(dA, dB, rng, real=False):
    d = dA * dB
    M = rng.standard_normal((d, d)) + (0 if real else 1j * rng.standard_normal((d, d)))
    return ppt_min_linear((M + M.conj().T) / 2, dA, dB, real)


def ccnr_threshold(rho, dA, dB):
    d = dA * dB
    if sv(rho, dA, dB).sum() <= 1:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(50):
        m = (lo + hi) / 2
        if sv((1 - m) * rho + m * np.eye(d) / d, dA, dB).sum() > 1: lo = m
        else: hi = m
    return lo


def random_witness_seed(dA, dB, rng, k=2):
    """Random W, shifted so that min_DPS Tr(W' tau) = 0; rho = argmin_PPT Tr(W' rho).\n    If Tr(W' rho) < 0, rho is an entangled PPT state (start see-saw)."""
    d = dA * dB
    M = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
    Wp = validated_witness((M + M.conj().T) / 2, dA, dB, k)
    rho = ppt_min_linear(Wp, dA, dB)
    return rho, float(np.real(np.trace(Wp @ rho)))


def ikosaedr():
    """Analytical candidate (identified by optimization): 6 diagonal icosahedron vertices v_i in R^3 (|cos| = 1/sqrt5),\n    kernel = span{v_i (x) v_sig(i)} (dimension 5 for 60 sig permutations), rho = (I - P_kernel)/4."""
    phi = (1 + np.sqrt(5)) / 2
    V = [(0, 1, phi), (0, -1, phi), (1, phi, 0), (-1, phi, 0), (phi, 0, 1), (phi, 0, -1)]
    V = [np.array(v) / np.linalg.norm(v) for v in V]
    sig = (0, 1, 4, 5, 3, 2)          # one of 60 pairs giving a 5-dimensional kernel (all: PPT, S1 = 7/6)
    M = np.array([np.kron(V[i], V[sig[i]]) for i in range(6)]).T
    Q, s, _ = np.linalg.svd(M, full_matrices=False)
    Q = Q[:, s > 1e-9]
    assert Q.shape[1] == 5
    return (np.eye(9) - Q @ Q.T) / 4


def ppt_min_linear_delta(W, dA, dB, delta=0.0):
    """min Re Tr(W rho) subject to rho >= 0, Tr rho = 1, rho^{T_A} >= delta I (inside PPT cone)."""
    d = dA * dB
    r = cp.Variable((d, d), hermitian=True)
    cons = [r >> 0, cp.real(cp.trace(r)) == 1, cp.partial_transpose(r, [dA, dB], axis=0) >> delta * np.eye(d)]
    pr = cp.Problem(cp.Minimize(cp.real(cp.trace(W @ r))), cons)
    pr.solve(**MOSEK)
    assert pr.status in ("optimal", "optimal_inaccurate"), pr.status
    x = np.array(r.value); x = (x + x.conj().T) / 2
    return x / np.trace(x).real


def ccnr_step_delta(rho, dA, dB, delta):
    R = realign(rho, dA, dB)
    A, s, Bh = np.linalg.svd(R, full_matrices=False)
    C = (Bh.conj().T @ A.conj().T).T
    return ppt_min_linear_delta(-unrealign(C, dA, dB).T, dA, dB, delta)


def to_interior(rho, dA, dB, delta):
    """Minimum admixture I/d, at which lambda_min(rho^G) >= delta (and rho >= 0)."""
    d = dA * dB
    lm = min(np.linalg.eigvalsh(pt_A(rho, dA, dB)).min(), np.linalg.eigvalsh(rho).min())
    if lm >= delta: return rho
    q = (delta - lm) / (1 / d - lm)
    return (1 - q) * rho + q * np.eye(d) / d


def embed(rho, dA, dB, DA, DB):
    """Embedding state dA x dB in DA x DB (additional horizontal empty)."""
    T = np.zeros((DA, DB, DA, DB), complex)
    T[:dA, :dB, :dA, :dB] = rho.reshape(dA, dB, dA, dB)
    return T.reshape(DA * DB, DA * DB)
