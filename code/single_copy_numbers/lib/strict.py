"""Strict (non-asymptotic) PPT and CCNR certificates for the linear estimator rho_bar (multiplexed design).

Model: independent shots (different circuits/tiles may have different distributions - goal = average of their expected values, i.e. a prepared mixture). Estimator T^ = (Pi rho^ Pi)^Gamma_A (9x9, unnormalized; lambda_min sign same as for the post-filter state) is the sum of single-shot contributions:
  tomography shot in slot sigma (tile t), setting s, outcome x:  Y = (w_sigma / n_{sigma,s}) B_{t,s}(x),
      B_{t,s}(x) = sum_P G[P,s] (Ainv_t^T par_P)(x) Q_P,   Q_P = Pi (P/16)^Gamma Pi;
  readout calibration shot (qubit q of tile t, parameter e0 or e1, n_k shots): linearized contribution
      D_k (b - e_k) / n_k,  D_k = dT^/de_k (finite differences); second-order remainder O(delta_e^2) omitted (provided).
Matrix Bernstein (Tropp 2012, Thm. 6.1): P(lambda_max(sum Z_i) >= tau) <= d exp(-tau^2/2/(sigma^2 + L tau/3)).
Variance: (a) 'inserted' - empirical frequencies of the group (approximation, usually in practice),
           (e) 'emp' - STRICT from data: Var_g <= E_p[(B - c)^2] (c = empirical mean), and E_p estimated from above by p^ and the L1 Weissman interval (union over groups, level alpha/4; remaining alpha on Bernstein),
           (b) 'worst' - for any distribution: Var <= E(Y - c)^2 <= max_x ||B(x) - Bbar||^2 (c = mean over x);
               calibration: Var(b) <= 1/4. This is the fully strict version (conditionally on independence of shots).
PPT - distribution on block S = 5-dimensional kernel of the ideal (rho_icosahedron)^Gamma (predefined, data-independent) and S_perp:
  lambda_min(T) >= lambda_min [[a, -c], [-c, b]],  a = lambda_min(T^_S) - tau_S (Bernstein in 5 dimensions on Pi_S Z Pi_S),
  b = lambda_min(T^_perp) - tau_9, c = ||T^_{S,perp}|| + tau_9 (tau_9: Bernstein in 9 dimensions); alpha split evenly.
CCNR - scalar Bernstein for Tr[M rho^] with the same components; W(rho_c) >= Tr[M rho] when Tr[M rho] > 0."""
import numpy as np
import design as P

ALPHA5 = 2.866515718791939e-07
ALPHA_VAR = ALPHA5 / 4          # variant 'emp': level intended for intervals (Weissman) for group variance


def bern_tau(s2, L, d, alpha):
    a = np.log(d / alpha)
    return float(L * a / 3 + np.sqrt((L * a / 3) ** 2 + 2 * s2 * a))


def kernel_S():
    import analysis as A
    r = np.load(A.DANE / "ensemble4.npz")["rho"]
    w, U = np.linalg.eigh(A.ptA9(r))
    assert np.allclose(w[:5], 0, atol=1e-9) and w[5] > 0.2
    return U[:, :5], U[:, 5:]


def _T_hat(F, Ainv, pj, p):
    import analysis as A
    E, _ = A.slot_expect(F, Ainv, pj)
    e = A.mix_expect(E, pj, p)
    return np.einsum("p,pij->ij", e, A.QP), float(pj.mvec @ e)


def _Ainv_from(e0, e1, N):
    Ai = np.empty((N, 16, 16))
    for t in range(N):
        A_ = np.array([[1.]])
        for q in reversed(range(4)):
            A_ = np.kron(A_, np.array([[1 - e0[t, q], e1[t, q]], [e0[t, q], 1 - e1[t, q]]]))
        Ai[t] = np.linalg.inv(A_)
    return Ai


def components(K, pj, p, n_scale=1.0):
    """All variance/interval components; n_scale scales the number of shots (planning: how many shots are needed)."""
    import analysis as A
    e0, e1, Ainv = A.readout_cal(K, pj)
    F = A.slot_freqs(K, pj)
    T, Wu = _T_hat(F, Ainv, pj, p)
    US, UP = kernel_S()
    w = P.weights(p)
    n_set = np.zeros((pj.nslots, 81)); cnt = np.zeros((pj.nslots, 81, 16))
    np.add.at(n_set, (pj.tomo_slot, pj.tomo_set), K[pj.tomo_c, pj.tomo_t].sum(1))
    np.add.at(cnt, (pj.tomo_slot, pj.tomo_set), K[pj.tomo_c, pj.tomo_t])
    pg_all = cnt / n_set[:, :, None]
    n_set = n_set * n_scale
    out = dict(T=T, Wu=Wu, US=US, UP=UP)
    V9p = np.zeros((9, 9), complex); V5p = np.zeros((5, 5), complex); V9w = 0.0; V5w = 0.0
    V9e = np.zeros((9, 9), complex); V5e = np.zeros((5, 5), complex); vWe = 0.0
    G = pj.nslots * 81
    # Weissman et al. (2003): P(||p^ - p||_1 >= eps) <= (2^16 - 2) exp(-n eps^2 / 2); union over groups at level alpha_var
    lnW = np.log(2.0 ** 16) + np.log(2 * G / ALPHA_VAR)          # polowa alpha_var na grupy
    vWp = vWw = 0.0; L9 = L5 = LW = 0.0
    per_set5 = np.zeros((81, 5, 5), complex); per_setW = np.zeros(81)      # for allocation optimization
    Bc = {}
    for t in range(pj.N):
        CA = P.PAR @ Ainv[t]
        Bc[t] = (np.einsum("ps,px,pij->sxij", pj.G, CA, A.QP, optimize=True),
                 np.einsum("p,ps,px->sx", pj.mvec, pj.G, CA))
    for sg in range(pj.nslots):
        j = pj.slot_state[sg]; ws = w[j] / len(pj.per_state[j])
        B9, cW = Bc[pj.slot_tile[sg]]
        B5 = np.einsum("ia,sxij,jb->sxab", US.conj(), B9, US)
        pg = pg_all[sg]; coef = ws ** 2 / n_set[sg]
        for B, d in ((B9, 9), (B5, 5)):
            EB = np.einsum("sx,sxij->sij", pg, B)
            EB2 = np.einsum("sx,sxij,sxjk->sik", pg, B, B)
            Vg = EB2 - EB @ EB
            Bbar = B.mean(1, keepdims=True)
            wc = np.linalg.norm(B - Bbar, ord=2, axis=(2, 3)).max(1) ** 2
            rng_ = 2 * np.linalg.norm(B, ord=2, axis=(2, 3)).max(1)
            # strict from data: Var <= E_p[(B - c)^2], c = empirical mean; ||sum (p - p^) M_x|| <= eps/2 max ||M_x||
            Mx = np.einsum("sxij,sxjk->sxik", B - EB[:, None], B - EB[:, None])
            eps = np.sqrt(2 * lnW / (n_set[sg] / n_scale))
            Ve = np.einsum("sx,sxij->sij", pg, Mx) + (eps / 2 * np.linalg.norm(Mx, ord=2, axis=(2, 3)).max(1))[:, None, None] * np.eye(d)
            if d == 9:
                V9e += np.einsum("s,sik->ik", coef, Ve)
                V9p += np.einsum("s,sik->ik", coef, Vg); V9w += float(np.sum(coef * wc))
                L9 = max(L9, float(np.max(ws * rng_ / n_set[sg])))
            else:
                V5e += np.einsum("s,sik->ik", coef, Ve)
                V5p += np.einsum("s,sik->ik", coef, Vg); V5w += float(np.sum(coef * wc))
                L5 = max(L5, float(np.max(ws * rng_ / n_set[sg])))
                per_set5 += coef[:, None, None] * Vg * n_set[sg][:, None, None]       # * n -> skladnik 1/n
        m = (pg * cW).sum(1); v = (pg * cW ** 2).sum(1) - m ** 2
        epsW = np.sqrt(2 * lnW / (n_set[sg] / n_scale))
        vWe += float(np.sum(coef * (v + epsW / 2 * ((cW - m[:, None]) ** 2).max(1))))
        vWp += float(np.sum(coef * v)); vWw += float(np.sum(coef * (cW.max(1) - cW.min(1)) ** 2 / 4))
        per_setW += coef * v * n_set[sg]
        LW = max(LW, float(np.max(ws * (cW.max(1) - cW.min(1)) / n_set[sg])))
    # readout calibration (linearised)
    n0 = np.zeros((pj.N, 4)); n1 = np.zeros((pj.N, 4))
    for c, t, pb in zip(pj.kal_c, pj.kal_t, pj.kal_bits):
        tot = K[c, t].sum()
        for q in range(4):
            (n0 if pb[q] == 0 else n1)[t, q] += tot
    n0 *= n_scale; n1 *= n_scale
    h = 1e-6
    kal = dict(V9p=np.zeros((9, 9), complex), V5p=np.zeros((5, 5), complex), V9w=np.zeros((9, 9), complex),
               V5w=np.zeros((5, 5), complex), V9e=np.zeros((9, 9), complex), V5e=np.zeros((5, 5), complex),
               vWp=0.0, vWw=0.0, vWe=0.0, L9=0.0, L5=0.0, LW=0.0, d2=0.0)
    from scipy.stats import beta as _beta
    a_cp = ALPHA_VAR / 2 / (8 * pj.N)              # half of alpha_var on the upper Clopper-Pearson bounds e_k
    for which, arr, nn in (("e0", e0, n0), ("e1", e1, n1)):
        for t in range(pj.N):
            for q in range(4):
                bak = arr[t, q]
                arr[t, q] = bak + h
                Tp, Wp = _T_hat(F, _Ainv_from(e0, e1, pj.N), pj, p)
                arr[t, q] = bak - h
                Tm, Wm = _T_hat(F, _Ainv_from(e0, e1, pj.N), pj, p)
                arr[t, q] = bak
                D = (Tp - Tm) / (2 * h); g = (Wp - Wm) / (2 * h)
                D2 = (Tp + Tm - 2 * T) / h ** 2
                D5 = US.conj().T @ D @ US
                ve = bak * (1 - bak); n = nn[t, q]
                kk = round(bak * n / n_scale); nr = n / n_scale
                e_hi = _beta.ppf(1 - a_cp, kk + 1, nr - kk) if kk < nr else 1.0
                vh = min(e_hi, 0.5) * (1 - min(e_hi, 0.5))
                kal["V9e"] += D @ D * vh / n; kal["V5e"] += D5 @ D5 * vh / n; kal["vWe"] += g * g * vh / n
                kal["V9p"] += D @ D * ve / n; kal["V5p"] += D5 @ D5 * ve / n
                kal["V9w"] += D @ D * 0.25 / n; kal["V5w"] += D5 @ D5 * 0.25 / n
                kal["vWp"] += g * g * ve / n; kal["vWw"] += g * g * 0.25 / n
                kal["L9"] = max(kal["L9"], np.linalg.norm(D, 2) / n); kal["L5"] = max(kal["L5"], np.linalg.norm(D5, 2) / n)
                kal["LW"] = max(kal["LW"], abs(g) / n)
                kal["d2"] += np.linalg.norm(D2, 2) * (5 * np.sqrt(max(ve, 1e-4) / n)) ** 2 / 2   # remainder 2nd order at 5 sigma
    lmax = lambda X: float(np.linalg.eigvalsh((X + X.conj().T) / 2).max())
    out.update(s2_9_wst=lmax(V9p + kal["V9p"]), s2_5_wst=lmax(V5p + kal["V5p"]),
               s2_9_naj=V9w + lmax(kal["V9w"]), s2_5_naj=V5w + lmax(kal["V5w"]),
               s2_W_wst=vWp + kal["vWp"], s2_W_naj=vWw + kal["vWw"],
               s2_9_emp=lmax(V9e + kal["V9e"]), s2_5_emp=lmax(V5e + kal["V5e"]), s2_W_emp=vWe + kal["vWe"],
               L9=max(L9, kal["L9"]), L5=max(L5, kal["L5"]), LW=max(LW, kal["LW"]), reszta2=kal["d2"],
               s2_5_kal=lmax(kal["V5p"]), s2_W_kal=kal["vWp"], per_set5=per_set5, per_setW=per_setW)
    return out


def certify(comp, alpha=ALPHA5):
    """-> lower bounds lambda_min (unnorm.) and Tr[M rho] for inserted variance and worst case."""
    T, US, UP = comp["T"], comp["US"], comp["UP"]
    TS = US.conj().T @ T @ US; TP = UP.conj().T @ T @ UP; TC = US.conj().T @ T @ UP
    lS = float(np.linalg.eigvalsh(TS).min()); lP = float(np.linalg.eigvalsh(TP).min()); nC = float(np.linalg.norm(TC, 2))
    lam_hat = float(np.linalg.eigvalsh(T).min())
    res = dict(lam_hat_u=lam_hat, lam_S=lS, lam_perp=lP, norm_cross=nC, Wu=comp["Wu"], reszta2=comp["reszta2"])
    for v in ("wst", "emp", "naj"):
        al = alpha if v != "emp" else alpha - ALPHA_VAR        # 'emp': part of alpha used for variance intervals
        tS = bern_tau(comp[f"s2_5_{v}"], comp["L5"], 5, al / 2)
        t9 = bern_tau(comp[f"s2_9_{v}"], comp["L9"], 9, al / 2)
        a = lS - tS - comp["reszta2"]; b = lP - t9; c = nC + t9
        low = (a + b) / 2 - np.sqrt(((b - a) / 2) ** 2 + c ** 2)
        tW = bern_tau(comp[f"s2_W_{v}"], comp["LW"], 1, al)
        res[v] = dict(tau_S=tS, tau_9=t9, lam_dolna=float(low), ppt=bool(low > 0),
                      tau_W=tW, Wu_dolna=comp["Wu"] - tW, ccnr=bool(comp["Wu"] - tW > 1))
    return res


def shots_needed(K, pj, p, alpha=ALPHA5, v="naj"):
    """Smallest shot multiplier f (tomography and calibration together), at which PPT bound > 0 (bisection)."""
    def ok(f):
        return certify(components(K, pj, p, n_scale=f), alpha)[v]["lam_dolna"] > 0
    lo, hi = 0.05, 1.0
    if ok(lo):
        return lo
    while not ok(hi):
        lo, hi = hi, hi * 2
        if hi > 1e4:
            return float("inf")
    for _ in range(25):
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def optimal_allocation(comp, mult):
    """Allocation of shots after settings minimizing lambda_max(sum_s V_s / f_s) (block S, inserted variance)
    with fixed number of shots sum_s mult_s f_s = sum_s mult_s. Returns f_s and variance gain (old/new)."""
    from scipy.optimize import minimize
    Vs = comp["per_set5"]; m = np.array(mult, float)
    base = float(np.linalg.eigvalsh(Vs.sum(0)).max())

    def obj(x):
        f = np.exp(x); f *= m.sum() / (m @ f)
        return float(np.linalg.eigvalsh(np.einsum("s,sij->ij", 1 / f, Vs)).max())
    x0 = 0.5 * np.log(np.maximum(np.real(np.trace(Vs, axis1=1, axis2=2)), 1e-30))
    best = None
    for start in (np.zeros(81), x0):
        r = minimize(obj, start, method="L-BFGS-B", options=dict(maxiter=500))
        if best is None or r.fun < best.fun:
            best = r
    f = np.exp(best.x); f *= m.sum() / (m @ f)
    return f, base / best.fun


def directional_net(K, pj, p, comp, eps=0.1, alpha=ALPHA5, starts=60, seed=3):
    """Directional variant for block S (k=5): sup_phi variance <phi|Y|phi> (inserted) found numerically (multi-start), union over eps-net of sphere in C^5 (|N| <= (1+2/eps)^10), ||Delta_S|| <= max_N |<phi|Delta|phi>| / (1 - 2 eps).
    Note: sup variance is numerical (no proof), thus this variant is 'practically strict'."""
    import analysis as A
    from scipy.optimize import minimize
    e0, e1, Ainv = A.readout_cal(K, pj)
    US = comp["US"]; w = P.weights(p)
    n_set = np.zeros((pj.nslots, 81)); cnt = np.zeros((pj.nslots, 81, 16))
    np.add.at(n_set, (pj.tomo_slot, pj.tomo_set), K[pj.tomo_c, pj.tomo_t].sum(1))
    np.add.at(cnt, (pj.tomo_slot, pj.tomo_set), K[pj.tomo_c, pj.tomo_t])
    pg = cnt / n_set[:, :, None]
    B5 = {}
    for t in range(pj.N):
        CA = P.PAR @ Ainv[t]
        B9 = np.einsum("ps,px,pij->sxij", pj.G, CA, A.QP, optimize=True)
        B5[t] = np.einsum("ia,sxij,jb->sxab", US.conj(), B9, US)
    coefs = [(w[pj.slot_state[sg]] / len(pj.per_state[pj.slot_state[sg]])) ** 2 / n_set[sg] for sg in range(pj.nslots)]

    def var(phi):
        phi = phi / np.linalg.norm(phi); v = 0.0
        for sg in range(pj.nslots):
            y = np.real(np.einsum("a,sxab,b->sx", phi.conj(), B5[pj.slot_tile[sg]], phi))
            m = (pg[sg] * y).sum(1)
            v += float(np.sum(coefs[sg] * ((pg[sg] * y ** 2).sum(1) - m ** 2)))
        return v
    rng = np.random.default_rng(seed); best = 0.0
    f = lambda x: -var(x[:5] + 1j * x[5:])
    for _ in range(starts):
        r = minimize(f, rng.standard_normal(10), method="L-BFGS-B", options=dict(maxiter=200))
        best = max(best, -r.fun)
    s2 = best + comp["s2_5_kal"]
    lnN = 10 * np.log(1 + 2 / eps)
    a = lnN + np.log(2 * 2 / alpha)                     # two-sided, half alpha
    L = comp["L5"]
    tau = (L * a / 3 + np.sqrt((L * a / 3) ** 2 + 2 * s2 * a)) / (1 - 2 * eps)
    return dict(sup_var=best, tau_S_net=float(tau), eps=eps)


def certify_dwustronny(comp, alpha=ALPHA5, var_scale=1.0):
    """CORRECTION (audit BE 03.10.2026, item 3.4): c = ||T_{S,perp}|| + ||Delta|| requires TWO-SIDED bound ||Delta||, i.e.
    matrix Bernstein in dimension 2*9 = 18 (lambda_max(Delta) and lambda_max(-Delta)). Alpha split: block S
    (one-sided, dimension 5) alpha/3, full norm (two-sided, dimension 18) 2 alpha/3. The same event ||Delta|| <= tau_9
    also gives b = lambda_min(T_perp) - tau_9. CCNR unchanged (scalar, one-sided). var_scale: sensitivity test."""
    T, US, UP = comp["T"], comp["US"], comp["UP"]
    lS = float(np.linalg.eigvalsh(US.conj().T @ T @ US).min()); lP = float(np.linalg.eigvalsh(UP.conj().T @ T @ UP).min())
    nC = float(np.linalg.norm(US.conj().T @ T @ UP, 2))
    res = dict(lam_hat_u=float(np.linalg.eigvalsh(T).min()), lam_S=lS, lam_perp=lP, norm_cross=nC, reszta2=comp["reszta2"])
    for v in ("wst", "emp", "naj"):
        al = alpha if v != "emp" else alpha - ALPHA_VAR
        tS = bern_tau(var_scale * comp[f"s2_5_{v}"], comp["L5"], 5, al / 3)
        t9 = bern_tau(var_scale * comp[f"s2_9_{v}"], comp["L9"], 2 * 9, 2 * al / 3)
        a = lS - tS - comp["reszta2"]; b = lP - t9; c = nC + t9
        low = (a + b) / 2 - np.sqrt(((b - a) / 2) ** 2 + c ** 2)
        tW = bern_tau(var_scale * comp[f"s2_W_{v}"], comp["LW"], 1, al)
        t9w = bern_tau(var_scale * comp[f"s2_9_{v}"], comp["L9"], 9, al)
        res[v] = dict(tau_S=tS, tau_9_dwustr=t9, lam_dolna=float(low), ppt=bool(low > 0), tau_W=tW,
                      Wu_dolna=comp["Wu"] - tW, ccnr=bool(comp["Wu"] - tW > 1),
                      weyl_bez_bloku=float(res["lam_hat_u"] - t9w))
    return res
