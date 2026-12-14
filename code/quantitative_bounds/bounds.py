"""Quantitative limits of entanglement with a gap F in subspace (this article).

Convention: P = projection onto subspace R (dimension r) in C^dA (x) C^dB, d = dA dB, P_K = I - P,
F = F(P) = min_{ab} <ab|P_K|ab>, omega = Tr(P_K rho). Witness W = (1-F) I - P.

Limits (Theorems 1-4 in REPORT.md), all for omega <= F (otherwise 0):
  D_tr(rho, SEP)  >= F - omega
  R_g(rho)        >= (F - omega) / (1 - F)
  R_r(rho)        >= (F - omega) / ((1 - F) - r/d)          [if (1-F) > r/d]
  Lambda_BSA      <= omega / F                               (Lewenstein-Sanpera separability weight)
  E_R(rho)        >= d(omega || F)    (binary KL divergence, nat)
  E_G(rho)        >= sin^2(arcsin sqrt F - arcsin sqrt omega) = 1 - max_{sigma in SEP} Fid(rho, sigma)
Boundary state sigma* = (1-F) P/r + F P_K/(d-r); if separable, all limits are achieved by
rho_omega = (1-omega) P/r + omega P_K/(d-r).
"""
import itertools
import numpy as np

# ------------------------------------------------------------------------------------------- boundaries
def b_trace(F, w):
    return max(0.0, F - w)


def b_Rg(F, w):
    return max(0.0, (F - w) / (1 - F))


def b_Rr(F, w, r, d):
    den = (1 - F) - r / d
    return max(0.0, (F - w) / den) if den > 0 else np.nan


def b_bsa_sep(F, w):
    """upper bound on separability weight BSA"""
    return min(1.0, w / F)


def kl2(w, F):
    out = 0.0
    if w > 0:
        out += w * np.log(w / F)
    if w < 1:
        out += (1 - w) * np.log((1 - w) / (1 - F))
    return out


def b_ER(F, w):
    w = max(w, 0.0)
    return kl2(w, F) if w < F else 0.0


def b_EG(F, w):
    if w >= F:
        return 0.0
    w = max(w, 0.0)
    return np.sin(np.arcsin(np.sqrt(F)) - np.arcsin(np.sqrt(w))) ** 2


def all_bounds(F, w, r, d):
    return dict(D_tr=b_trace(F, w), R_g=b_Rg(F, w), R_r=b_Rr(F, w, r, d), BSA_sep_max=b_bsa_sep(F, w),
                E_R=b_ER(F, w), E_G=b_EG(F, w))

# ------------------------------------------------------------------------------------------- states
PHI = (1 + np.sqrt(5)) / 2


def nv(x):
    x = np.asarray(x, float); return x / np.linalg.norm(x)


def from_kernel_vectors(vecs, d=9):
    M = np.array(vecs).T
    Q, s, _ = np.linalg.svd(M, full_matrices=False)
    Q = Q[:, s > 1e-9]
    PK = Q @ Q.conj().T
    return np.eye(d) - PK                      # P (rzut na zakres)


def P_ico():
    V = [nv(v) for v in [(0, 1, PHI), (0, -1, PHI), (1, PHI, 0), (-1, PHI, 0), (PHI, 0, 1), (PHI, 0, -1)]]
    sig = (0, 1, 4, 5, 3, 2)
    return from_kernel_vectors([np.kron(V[i], V[sig[i]]) for i in range(6)])


def P_tiles():
    e = np.eye(3)
    pv = lambda x, y: np.kron(nv(x), nv(y))
    psi = [pv(e[0], e[0] - e[1]), pv(e[2], e[1] - e[2]), pv(e[0] - e[1], e[2]),
           pv(e[1] - e[2], e[0]), pv(e[0] + e[1] + e[2], e[0] + e[1] + e[2])]
    return from_kernel_vectors(psi)


def P_pyramid():
    h = 0.5 * np.sqrt(1 + np.sqrt(5))
    v = [nv((np.cos(2 * np.pi * i / 5), np.sin(2 * np.pi * i / 5), h)) for i in range(5)]
    return from_kernel_vectors([np.kron(v[i], v[(2 * i) % 5]) for i in range(5)])


def rho_chess(a, b, c, d, m, n):
    s = a * c / n; t = a * d / m
    vs = [np.array([m, 0, s, 0, n, 0, 0, 0, 0.]), np.array([0, a, 0, b, 0, c, 0, 0, 0.]),
          np.array([n, 0, 0, 0, -m, 0, t, 0, 0.]), np.array([0, b, 0, -a, 0, 0, 0, d, 0.])]
    r = sum(np.outer(v, v) for v in vs)
    return r / np.trace(r)


def range_proj(rho, tol=1e-9):
    w, U = np.linalg.eigh((rho + rho.conj().T) / 2)
    U = U[:, w > tol]
    return U @ U.conj().T


def ptA(r, dA=3, dB=3):
    return r.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dA * dB, dA * dB)


def sigma_star(P, F):
    d = P.shape[0]; r = int(round(np.real(np.trace(P))))
    return (1 - F) * P / r + F * (np.eye(d) - P) / (d - r)


def rho_omega(P, w):
    return sigma_star(P, w)

# ------------------------------------------------------------------------------------------- gap F
def F_upper(PK, starts=300, iters=500, seed=0, dA=3, dB=3):
    """min_{ab}<ab|PK|ab> alternating, entangled; UPPER bound. Returns (F, a, b)."""
    rng = np.random.default_rng(seed)
    T = PK.reshape(dA, dB, dA, dB)
    best = (np.inf, None, None)
    for _ in range(starts):
        b = rng.standard_normal(dB) + 1j * rng.standard_normal(dB); b /= np.linalg.norm(b)
        prev = np.inf
        for it in range(iters):
            Ma = np.einsum("b,abcd,d->ac", b.conj(), T, b); a = np.linalg.eigh((Ma + Ma.conj().T) / 2)[1][:, 0]
            Mb = np.einsum("a,abcd,c->bd", a.conj(), T, a); w, U = np.linalg.eigh((Mb + Mb.conj().T) / 2); b = U[:, 0]
            if prev - w[0] < 1e-15 and it > 5:
                break
            prev = w[0]
        if w[0] < best[0]:
            best = (float(w[0]), a.copy(), b.copy())
    return best

# ------------------------------------------------------------------------------------------- SDP (cvxpy)
def _bos_iso(k=2, d=3):
    kol = []
    for occ in itertools.combinations_with_replacement(range(d), k):
        v = np.zeros(d ** k)
        for p in set(itertools.permutations(occ)):
            v[int("".join(map(str, p)), d)] = 1
        kol.append(v / np.linalg.norm(v))
    return np.kron(np.eye(d), np.array(kol).T)


def set_constraints(S, kind, cp, d=3):
    """S: (unnormalized) 9x9 operator (cvxpy, real symmetric). kind: 'ppt' or 'dps2'.
    Returns a list of weights S in cone(kind). The restriction to real matrices is lossless, as test states are
    real, sets are invariant under conjugation, and objective functions are convex (averaging S and S*)."""
    if kind == "ppt":
        return [S >> 0, cp.partial_transpose(S, [d, d], axis=0) >> 0]
    if kind == "dps2":
        V = _bos_iso(2, d)
        X = cp.Variable((V.shape[1], V.shape[1]), symmetric=True)
        Om = V @ X @ V.T
        dims = [d, d, d]
        red = cp.partial_trace(Om, dims, axis=2)
        return [X >> 0, red == S, cp.partial_transpose(Om, dims, axis=2) >> 0,
                cp.partial_transpose(cp.partial_transpose(Om, dims, axis=1), dims, axis=2) >> 0]
    raise ValueError(kind)


def sdp_trace_distance(rho, kind, solver="MOSEK"):
    """min_{sigma in kind} 1/2 ||rho - sigma||_1  = LOWER bound D_tr(rho, SEP)."""
    import cvxpy as cp
    n = rho.shape[0]
    S = cp.Variable((n, n), symmetric=True); Y = cp.Variable((n, n), symmetric=True)
    cons = set_constraints(S, kind, cp) + [cp.trace(S) == 1, Y >> 0, Y - (rho - S) >> 0]
    pr = cp.Problem(cp.Minimize(cp.trace(Y)), cons); pr.solve(solver=solver)
    assert pr.status == "optimal", pr.status
    return float(pr.value)


def sdp_Rg(rho, kind, solver="MOSEK"):
    """min s: rho + s tau = (1+s) sigma, sigma in kind  -> Sigma = (1+s) sigma, Sigma >= rho."""
    import cvxpy as cp
    n = rho.shape[0]
    S = cp.Variable((n, n), symmetric=True)
    cons = set_constraints(S, kind, cp) + [S - rho >> 0]
    pr = cp.Problem(cp.Minimize(cp.trace(S) - 1), cons); pr.solve(solver=solver)
    assert pr.status == "optimal", pr.status
    return float(pr.value)


def sdp_Rr(rho, kind, solver="MOSEK"):
    import cvxpy as cp
    n = rho.shape[0]
    s = cp.Variable()
    S = rho + s * np.eye(n) / n
    cons = set_constraints(S, kind, cp) + [s >= 0]
    pr = cp.Problem(cp.Minimize(s), cons); pr.solve(solver=solver)
    assert pr.status == "optimal", pr.status
    return float(pr.value)


def sdp_maxfid(rho, kind, solver="MOSEK"):
    """max_{sigma in kind} Fid(rho, sigma) (Fid = (Tr|sqrt rho sqrt sigma|)^2), SDP Watrous.
    1 - result = LOWER bound E_G(rho)."""
    import cvxpy as cp
    n = rho.shape[0]
    S = cp.Variable((n, n), symmetric=True); X = cp.Variable((n, n))
    blk = cp.bmat([[rho, X], [X.T, S]])
    cons = set_constraints(S, kind, cp) + [cp.trace(S) == 1, (blk + blk.T) / 2 >> 0]
    pr = cp.Problem(cp.Maximize(cp.trace(X)), cons); pr.solve(solver=solver)
    assert pr.status == "optimal", pr.status
    return float(pr.value) ** 2


def sdp_bsa_sep(rho, kind, solver="MOSEK"):
    """max Lambda: rho - Lambda sigma >= 0, sigma in kind -> UPPER bound on separability weight BSA."""
    import cvxpy as cp
    n = rho.shape[0]
    S = cp.Variable((n, n), symmetric=True)
    cons = set_constraints(S, kind, cp) + [rho - S >> 0]
    pr = cp.Problem(cp.Maximize(cp.trace(S)), cons); pr.solve(solver=solver)
    assert pr.status == "optimal", pr.status
    return float(pr.value)

# ------------------------------------------------------------------------------------------- internal approximation
def product_minimizer(Z, rng, starts=40, iters=200, real=False, dA=3, dB=3):
    """min_{ab} <ab|Z|ab>, returns (value, vector ab)."""
    T = Z.reshape(dA, dB, dA, dB)
    best = (np.inf, None)
    for _ in range(starts):
        b = rng.standard_normal(dB) + (0 if real else 1j * rng.standard_normal(dB)); b = b / np.linalg.norm(b)
        prev = np.inf
        for it in range(iters):
            Ma = np.einsum("b,abcd,d->ac", b.conj(), T, b); a = np.linalg.eigh((Ma + Ma.conj().T) / 2)[1][:, 0]
            Mb = np.einsum("a,abcd,c->bd", a.conj(), T, a); w, U = np.linalg.eigh((Mb + Mb.conj().T) / 2); b = U[:, 0]
            if prev - w[0] < 1e-13 and it > 5:
                break
            prev = w[0]
        if w[0] < best[0]:
            best = (float(w[0]), np.kron(a, b))
    return best


def _real_rep(v):
    """|v><v| complex -> real part (real test states; Re|v><v| = (|v><v| + |v*><v*|)/2 also sep.)"""
    return np.real(np.outer(v, v.conj()))


def _psd_sqrt(A):
    w, U = np.linalg.eigh((A + A.T) / 2); w = np.clip(w, 0, None)
    return (U * np.sqrt(w)) @ U.T


def fidelity(r, s):
    sr = _psd_sqrt(r)
    ev = np.linalg.eigvalsh(sr @ s @ sr); ev = np.clip(ev, 0, None)
    return float(np.sum(np.sqrt(ev)) ** 2)


def rel_entropy(r, s, tol=1e-12):
    wr, Ur = np.linalg.eigh(r); ws, Us = np.linalg.eigh(s)
    if np.any((wr > tol) & (np.abs(Us.T @ Ur) ** 2 @ (ws > tol) < 1 - 1e-9)):
        return np.inf
    lr = np.where(wr > tol, np.log(np.clip(wr, tol, None)), 0.0)
    ls = np.log(np.clip(ws, 1e-300, None))
    return float(np.sum(wr * lr) - np.sum((np.abs(Us.T @ Ur) ** 2 * ls[:, None]) @ np.where(wr > tol, wr, 0)))


def exact_eval(rho, sig):
    """Exact values for a PUBLIC separable state sig (mixture of products): each is an UPPER bound
    on the corresponding entanglement measure of rho. No solver tolerance: we compute from the ready matrix."""
    d = rho.shape[0]
    out = dict(D_tr=0.5 * float(np.abs(np.linalg.eigvalsh(rho - sig)).sum()),
               EG=1 - fidelity(rho, sig), ER=rel_entropy(rho, sig))
    # R_g: min t: t sig >= rho  -> t = lambda_max(sig^{-1/2} rho sig^{-1/2}) (sig full rank)
    ws = np.linalg.eigvalsh(sig)
    if ws.min() > 1e-12:
        si = np.linalg.inv(_psd_sqrt(sig))
        out["R_g"] = float(np.linalg.eigvalsh(si @ rho @ si).max()) - 1
    else:
        out["R_g"] = np.inf
    # BSA: max lam: rho - lam sig >= 0  (na nosniku rho)
    wr, Ur = np.linalg.eigh(rho); k = wr > 1e-12
    if np.linalg.norm((np.eye(d) - Ur[:, k] @ Ur[:, k].T) @ sig) > 1e-9:
        out["BSA_sep"] = 0.0
    else:
        B = Ur[:, k]; ri = np.diag(wr[k] ** -0.5)
        out["BSA_sep"] = float(1 / np.linalg.eigvalsh(ri @ B.T @ sig @ B @ ri).max())
    return out


def rr_from_sigma(rho, sig):
    """UPPER bound R_r from explicit sig: find s such that (rho + s I/d)/(1+s) = (1-e) sig + e*tau, where tau lies
    in the Gurvits-Barnum ball (||tau - I/d||_2 <= 1/sqrt(d(d-1)) => tau separable). Solution: for a given s
    difference Delta = T_s - sig; we take e = min with condition ||(Delta + e(sig - I/d)) / e||_2 ... simplify:
    T_s = (1-e) sig + e tau  <=>  tau = (T_s - (1-e) sig)/e; we check the GB ball, scanning s and e."""
    d = rho.shape[0]; R = 1 / np.sqrt(d * (d - 1)); best = np.inf
    for s in np.linspace(0, 3, 3001):
        T = (rho + s * np.eye(d) / d) / (1 + s)
        for e in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0):
            tau = (T - (1 - e) * sig) / e
            if np.linalg.norm(tau - np.eye(d) / d) <= R:
                best = s; break
        if best < np.inf:
            break
    return best


def _solve(pr, solver):
    """solve; False on solver error or status other than optimal (then we skip this problem in the round)"""
    try:
        if solver == "MOSEK":    # time limit: MOSEK can stall on degenerate LPs (observed 04.10)
            pr.solve(solver=solver, mosek_params={"MSK_DPAR_OPTIMIZER_MAX_TIME": 20.0, "MSK_IPAR_NUM_THREADS": 1})
        else:
            pr.solve(solver=solver)
    except Exception:
        return False                      # without backup CLARABEL (it could hang); the round skips this problem
    return pr.status == "optimal"


def inner_measures(rho, rng, rounds=60, init=None, solver="MOSEK", log=None):
    """UPPER bounds (explicit separable decompositions) for D_tr, R_g, R_r, BSA, E_G, E_R via column generation:
    SEP approximates a cone from a list of products X_k (real parts |ab><ab|, also separable). In each round
    for each problem we refine the product minimizing <ab|+-Z|ab> (Z = dual weight). Finally each decomposition
    q >= 0 IS EVALUATED EXACTLY (exact_eval) -> values are correct upper bounds without solver tolerance."""
    import cvxpy as cp
    n = rho.shape[0]
    cols = [] if init is None else [np.asarray(x) for x in init]
    for _ in range(30):
        a = rng.standard_normal(3); b = rng.standard_normal(3)
        cols.append(_real_rep(np.kron(a / np.linalg.norm(a), b / np.linalg.norm(b))))
    sigmas = {}
    for rd in range(rounds):
        X = np.array(cols); K = len(cols)
        q = cp.Variable(K, nonneg=True)
        Sig = cp.reshape(X.reshape(K, -1).T @ q, (n, n), order="C")
        newZ = []
        Y = cp.Variable((n, n), symmetric=True)
        c1 = Y - (rho - Sig) >> 0
        if _solve(cp.Problem(cp.Minimize(cp.trace(Y)), [Y >> 0, c1, cp.sum(q) == 1]), solver) and c1.dual_value is not None:
            sigmas["D"] = q.value.copy(); newZ.append(-c1.dual_value)
        c2 = Sig - rho >> 0
        if _solve(cp.Problem(cp.Minimize(cp.sum(q) - 1), [c2]), solver) and c2.dual_value is not None:
            sigmas["Rg"] = q.value.copy(); newZ.append(c2.dual_value)
        s = cp.Variable(nonneg=True)
        c3 = Sig == rho + s * np.eye(n) / n
        if _solve(cp.Problem(cp.Minimize(s), [c3]), solver) and c3.dual_value is not None:
            sigmas["Rr"] = q.value.copy(); newZ.append(np.real(c3.dual_value))
        c4 = rho - Sig >> 0
        if _solve(cp.Problem(cp.Maximize(cp.sum(q)), [c4]), solver) and c4.dual_value is not None:
            sigmas["BSA"] = q.value.copy(); newZ.append(c4.dual_value)
        for Z in newZ:
            Z = (Z + Z.T) / 2
            for sgn in (1, -1):
                val, v = product_minimizer(sgn * Z, rng, starts=12)
                cols.append(_real_rep(v))
        if log and rd % 20 == 0:
            log(f"    inner rd {rd} |cols|={len(cols)}")
    X = np.array(cols[:K])                                   # columns of the last solution
    res = dict(D_tr=np.inf, R_g=np.inf, R_r=np.inf, BSA_sep=0.0, EG=np.inf, ER=np.inf)
    for key, qv in sigmas.items():
        qv = np.clip(qv[:len(X)], 0, None)
        if qv.sum() <= 0:
            continue
        sig = np.einsum("k,kij->ij", qv / qv.sum(), X[:len(qv)])
        ev = exact_eval(rho, sig)
        for m in ("D_tr", "R_g", "EG", "ER"):
            res[m] = min(res[m], ev[m])
        res["BSA_sep"] = max(res["BSA_sep"], ev["BSA_sep"])
    res["R_r"] = rr_inner(rho, np.array(cols), solver)
    res["n_cols"] = len(cols)
    return res


def rr_inner(rho, X, solver="MOSEK"):
    """UPPER bound R_r: rho + s I/d = sum_k q_k X_k + c (I/d + Y), ||Y||_2 <= 1/sqrt(d(d-1)), Tr Y = 0.
    The second term is separable (Gurvits-Barnum ball). Step 1: min s. Step 2: for s <= s* + eta we maximize
    slack c (to make verification independent of tolerance). After solving we CHECK exactly with the ready q, s
    (q clipped to >= 0, c from trace closure): we return s only if ||Y||_2 <= c/sqrt(d(d-1)); otherwise we try
    larger eta; at the end inf."""
    import cvxpy as cp
    d = rho.shape[0]; K = len(X); Rgb = 1 / np.sqrt(d * (d - 1))
    q = cp.Variable(K, nonneg=True); s = cp.Variable(nonneg=True); c = cp.Variable(nonneg=True)
    Sig = cp.reshape(X.reshape(K, -1).T @ q, (d, d), order="C")
    Y = rho + s * np.eye(d) / d - Sig - c * np.eye(d) / d
    base = [cp.trace(Y) == 0, cp.norm(cp.vec(Y, order="C"), 2) <= 0.98 * Rgb * c]
    if not _solve(cp.Problem(cp.Minimize(s), base), solver):
        return np.inf
    s0 = float(s.value)

    def check():
        qv = np.clip(q.value, 0, None); sv = float(s.value)
        Sv = np.einsum("k,kij->ij", qv, X)
        cv = float(np.trace(rho) + sv - np.trace(Sv))
        Yv = rho + sv * np.eye(d) / d - Sv - cv * np.eye(d) / d
        return sv if (cv > 0 and np.linalg.norm(Yv) <= cv * Rgb) else None
    v = check()
    if v is not None:
        return v
    for eta in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        if _solve(cp.Problem(cp.Maximize(c), base + [s <= s0 + eta]), solver):
            v = check()
            if v is not None:
                return v
    return np.inf
