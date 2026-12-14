"""State Pyramid (UPB, Bennett et al. 1999) computed the same as Tiles in the article.

Steps (each writes result to pyramid_ckpt.json; restart skips completed):
  0  construction check (UPB orthogonality, PPT, margins)
  1  invariants: rank, spectrum, S1,S2,G1,G2,D1,D2,C3,C4, ||R_-||, dG3, F
  2  white noise eps in [0,0.15]: CCNR, F, PPT (as 'Tiles + noise')
  3  margin noise t: threshold S1<1, G1/S1, D2 (as 'MN Tiles')
  4  DPS hierarchy (PPT-symmetric extensions k=2,3): threshold t_k, below which the state is certified entangled
  5  Frobenius distance to separable set (Gilbert), calibration on Tiles (0.0435)
  6  RF classifier from protocol 2026-09-20 (8 features, threshold from CV training) on Pyramid
Tiles counted in parallel as control for each number from the paper.
"""
import json, os, sys, time
import numpy as np
from scipy import linalg

TU = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(TU, ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "theory_checks"))
from grobner_negativity_chirality_common import quantum_ops as qops, state_generators as sgen
from common import luka_F

CK = os.path.join(TU, "pyramid_ckpt.json")
ck = json.load(open(CK)) if os.path.exists(CK) else {}
LOG = open(os.path.join(TU, "pyramid.log"), "a")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n"); LOG.flush()


def zapisz(k, v):
    ck[k] = v
    json.dump(ck, open(CK + ".tmp", "w"), indent=1)
    os.replace(CK + ".tmp", CK)


d = 9


def pyramid_upb():
    h = 0.5 * np.sqrt(1 + np.sqrt(5))
    v = [np.array([np.cos(2 * np.pi * j / 5), np.sin(2 * np.pi * j / 5), h]) for j in range(5)]
    v = [x / np.linalg.norm(x) for x in v]
    return [np.kron(v[j], v[(2 * j) % 5]) for j in range(5)]


def upb_state(upb):
    return (np.eye(d) - sum(np.outer(p, p.conj()) for p in upb)) / 4


RHO = {"Tiles": sgen.tiles_3x3_be_state(), "Pyramid": upb_state(pyramid_upb())}
UPB = {"Tiles": sgen.tiles_3x3_upb(), "Pyramid": pyramid_upb()}


def pt_A(r):
    return r.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(d, d)


def marg(r):
    r4 = r.reshape(3, 3, 3, 3)
    return np.einsum("ijkj->ik", r4), np.einsum("ijil->jl", r4)


def cechy(r):
    """[S1,S2,G1,G2,D1,D2,C3,C4] exactly as in build_v3_from_v2_linux.py."""
    R = qops.realignment(r, 3, 3)
    S1, S2 = qops.compute_Sk(R, 1), qops.compute_Sk(R, 2)
    G1, G2 = qops.compute_Gk(R, 1), qops.compute_Gk(R, 2)
    ept, er = linalg.eigvals(pt_A(r)), linalg.eigvals(r)
    C3 = float(np.real(np.sum(ept ** 3) - np.sum(er ** 3)))
    C4 = float(np.real(np.sum(ept ** 4) - np.sum(er ** 4)))
    return [float(S1), float(S2), float(G1), float(G2), float(S1 - G1), float(S2 - G2), C3, C4]


NAZWY = ["S1", "S2", "G1", "G2", "D1", "D2", "C3", "C4"]


def dG3_Rminus(r):
    R = qops.realignment(r, 3, 3)
    Rp = qops.realignment(pt_A(r), 3, 3)
    dG3 = float(np.real(np.trace(R @ R @ R) - np.trace(Rp @ Rp @ Rp)))
    # antisymmetric sector: P = row permutation (a,a') -> (a',a)
    P = np.zeros((9, 9))
    for a in range(3):
        for b in range(3):
            P[3 * b + a, 3 * a + b] = 1
    Rm = (R - P @ R) / 2   # for R commuting with P this is R_-, generally the odd part
    return dG3, float(np.linalg.norm(Rm)), float(np.linalg.norm(P @ R - R @ P))


def min_eig_pt(r):
    return float(linalg.eigvalsh(pt_A(r)).min())


# ------------------------------------------------------------------ etap 0
if "e0" not in ck:
    log("=== etap 0: konstrukcja ===")
    e0 = {}
    for nz in ("Tiles", "Pyramid"):
        U = np.array(UPB[nz])
        G = np.abs(U.conj() @ U.T)
        r = RHO[nz]
        rA, rB = marg(r)
        e0[nz] = dict(max_offdiag_overlap=float((G - np.eye(5)).max()), tr=float(np.trace(r).real),
                      min_eig=float(linalg.eigvalsh(r).min()), min_eig_PT=min_eig_pt(r),
                      rhoA_minus_I3=float(np.abs(rA - np.eye(3) / 3).max()),
                      rhoB_minus_I3=float(np.abs(rB - np.eye(3) / 3).max()),
                      real=bool(np.allclose(r.imag, 0)))
        log(nz, e0[nz])
    zapisz("e0", e0)

# ------------------------------------------------------------------ etap 1
if "e1" not in ck:
    log("=== etap 1: niezmienniki ===")
    e1 = {}
    for nz in ("Tiles", "Pyramid"):
        r = RHO[nz]
        w = np.sort(linalg.eigvalsh(r))[::-1]
        F, rk, hits = luka_F(r, n_start=2000, seed=5)
        dG3, nRm, komut = dG3_Rminus(r)
        sv = np.linalg.svd(qops.realignment(r, 3, 3), compute_uv=False)
        e1[nz] = dict(zip(NAZWY, cechy(r)), rank=int(rk), widmo=[float(x) for x in w[:5]],
                      F=float(F), F_trafienia=f"{hits}/2000", dG3=dG3, norm_R_minus=nRm,
                      komutator_PR=komut, sv_R=[float(x) for x in sv], G1_S1=None)
        e1[nz]["G1_S1"] = e1[nz]["G1"] / e1[nz]["S1"]
        log(nz, json.dumps(e1[nz]))
    zapisz("e1", e1)

# ------------------------------------------------------------------ etap 2
if "e2" not in ck:
    log("=== stage 2: white noise ===")
    e2 = {}
    eps_grid = np.linspace(0, 0.15, 100)          # same grid as Tiles family in the set
    for nz in ("Tiles", "Pyramid"):
        r0 = RHO[nz]
        S1 = np.array([cechy((1 - e) * r0 + e * np.eye(d) / d)[0] for e in eps_grid])
        # CCNR threshold analytically: S1(eps) is linear in the region where sv signs do not change
        from scipy.optimize import brentq
        f = lambda e: cechy((1 - e) * r0 + e * np.eye(d) / d)[0] - 1
        eps_ccnr = brentq(f, 0, 1) if f(0) > 0 and f(1) < 0 else None
        Fs = {str(e): luka_F((1 - e) * r0 + e * np.eye(d) / d, n_start=200, seed=7)[0]
              for e in (0.0, 1e-9, 1e-3, 0.05)}
        e2[nz] = dict(eps_ccnr=eps_ccnr, frac_CCNR_on_grid=float(np.mean(S1 > 1)),
                      min_eig_PT_eps015=min_eig_pt(0.85 * r0 + 0.15 * np.eye(d) / d), F=Fs)
        log(nz, json.dumps(e2[nz]))
    zapisz("e2", e2)

# ------------------------------------------------------------------ etap 3
if "e3" not in ck:
    log("=== stage 3: margin noise ===")
    e3 = {}
    from scipy.optimize import brentq
    for nz in ("Tiles", "Pyramid"):
        r0 = RHO[nz]
        rA, rB = marg(r0)
        mn = lambda t: (1 - t) * r0 + t * np.kron(rA, rB)
        f = lambda t: cechy(mn(t))[0] - 1
        t_ccnr = brentq(f, 0, 1) if f(0) > 0 else 0.0
        tt = np.linspace(0, 0.3, 31)
        X = np.array([cechy(mn(t)) for t in tt])
        e3[nz] = dict(t_S1_below_1=t_ccnr,
                      G1_S1_range_t0_0p3=[float((X[:, 2] / X[:, 0]).min()), float((X[:, 2] / X[:, 0]).max())],
                      D1_S1_range=[float((X[:, 4] / X[:, 0]).min()), float((X[:, 4] / X[:, 0]).max())],
                      D2_range=[float(X[:, 5].min()), float(X[:, 5].max())],
                      MN_equals_depolarised=bool(np.allclose(np.kron(rA, rB), np.eye(d) / d)))
        log(nz, json.dumps(e3[nz]))
    zapisz("e3", e3)

# ------------------------------------------------------------------ etap 4
def sym_isometry(k):
    """Izometria V: Sym^k(C^3) -> (C^3)^{(x)k}."""
    import itertools
    from math import factorial
    kol = []
    for occ in itertools.combinations_with_replacement(range(3), k):
        v = np.zeros(3 ** k)
        perms = set(itertools.permutations(occ))
        for p in perms:
            idx = 0
            for x in p:
                idx = idx * 3 + x
            v[idx] = 1
        kol.append(v / np.linalg.norm(v))
    return np.array(kol).T


def dps_t_min(r0, sigma, k):
    """Smallest t for which (1-t) r0 + t sigma has a k-boson extension PPT (DPS). For t < t_min the state has NO extension => it is entangled (certificate)."""
    import cvxpy as cp
    V = np.kron(np.eye(3), sym_isometry(k))          # (3*3^k) x (3*dimSym)
    ds = V.shape[1]
    X = cp.Variable((ds, ds), hermitian=True)
    t = cp.Variable()
    Om = V @ X @ V.T
    D = 3 ** (k + 1)
    dims = [3] * (k + 1)
    cons = [X >> 0, t >= 0, t <= 1]
    red = Om
    dd = list(dims)
    for _ in range(k - 1):
        red = cp.partial_trace(red, dd, axis=len(dd) - 1)
        dd = dd[:-1]
    cons.append(red == (1 - t) * r0 + t * sigma)
    # PPT: partial transpose on the last j copies of B, j = 1..k
    for j in range(1, k + 1):
        cons.append(_pt_many(Om, dims, list(range(k + 1 - j, k + 1))) >> 0)
    pr = cp.Problem(cp.Minimize(t), cons)
    pr.solve(solver="MOSEK")
    return float(t.value), pr.status


def _pt_many(Om, dims, osie):
    import cvxpy as cp
    out = Om
    for a in osie:
        out = cp.partial_transpose(out, dims, axis=a)
    return out


if "e4" not in ck:
    log("=== etap 4: DPS ===")
    e4 = ck.get("e4_czesc", {})
    for nz in ("Tiles", "Pyramid"):
        for k in (2, 3):
            key = f"{nz}_k{k}"
            if key in e4:
                continue
            t0 = time.time()
            tm, st = dps_t_min(RHO[nz], np.eye(d) / d, k)
            e4[key] = dict(t_min=tm, status=st, sek=round(time.time() - t0, 1))
            log(key, e4[key])
            zapisz("e4_czesc", e4)
    zapisz("e4", e4)

# ------------------------------------------------------------------ etap 5
def gilbert(rho, n_iter, rng, n_start=6):
    sig = np.eye(d) / d
    hist = []
    for it in range(n_iter):
        Dm = rho - sig
        D4 = Dm.reshape(3, 3, 3, 3)
        best, bv = -np.inf, None
        for _ in range(n_start):
            a = rng.normal(size=3) + 1j * rng.normal(size=3); a /= np.linalg.norm(a)
            b = rng.normal(size=3) + 1j * rng.normal(size=3); b /= np.linalg.norm(b)
            for _ in range(30):
                Ma = np.einsum("b,abcd,d->ac", b.conj(), D4, b)
                a = linalg.eigh((Ma + Ma.conj().T) / 2)[1][:, -1]
                Mb = np.einsum("a,abcd,c->bd", a.conj(), D4, a)
                w, U = linalg.eigh((Mb + Mb.conj().T) / 2)
                b = U[:, -1]
            if w[-1] > best:
                best, bv = w[-1], np.kron(a, b)
        P = np.outer(bv, bv.conj())
        # min_p ||rho - (1-p) sig - p P||_F
        A = P - sig
        p = np.real(np.vdot(A, Dm)) / np.real(np.vdot(A, A))
        p = min(max(p, 0.0), 1.0)
        sig = (1 - p) * sig + p * P
        if it % 1000 == 0 or it == n_iter - 1:
            hist.append((it, float(np.linalg.norm(rho - sig))))
    return hist


if "e5" not in ck:
    log("=== etap 5: Gilbert ===")
    e5 = {}
    rng = np.random.default_rng(2026)
    for nz in ("Tiles", "Pyramid"):
        t0 = time.time()
        h = gilbert(RHO[nz], 40000, rng)
        e5[nz] = dict(dF_koniec=h[-1][1], hist=h[::5] + [h[-1]], sek=round(time.time() - t0))
        log(nz, "dF =", h[-1][1], "przebieg:", h[::8])
    # check: random separable state should drop to ~0
    s = sgen.random_separable(3, 3, rng=rng)
    e5["kontrola_sep"] = gilbert(s, 40000, rng)[-1][1]
    log("separability check dF =", e5["kontrola_sep"])
    zapisz("e5", e5)

# ------------------------------------------------------------------ etap 6
if "e6" not in ck:
    log("=== etap 6: klasyfikator RF (protokol 2026-09-20) ===")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_curve
    D = np.load(os.path.join(TU, "be_dataset_v3_with_Ck.oczyszczony.npz"), allow_pickle=True)
    X, y, fam = D["X"], D["y"], D["fam"]
    assert list(D["feat_names"]) == NAZWY
    # check: Tiles features computed here == features in the set (eps=0)
    xt = np.array(cechy(RHO["Tiles"]))
    dmin = np.abs(X[fam == "Tiles"] - xt).max(axis=1).min()
    log("control of Tiles feature consistency with dataset: min max|difference| =", dmin)
    e6 = {"kontrola_cech_Tiles": float(dmin)}
    warianty = {}
    for nz in ("Tiles", "Pyramid"):
        r0 = RHO[nz]
        warianty[f"{nz}_szum_eps0-0.15"] = [cechy((1 - e) * r0 + e * np.eye(d) / d) for e in np.linspace(0, .15, 100)]
        rA, rB = marg(r0)
        warianty[f"{nz}_MN_t0-0.3"] = [cechy((1 - t) * r0 + t * np.kron(rA, rB)) for t in np.linspace(0, .3, 61)]
    for seed in (42, 0, 1, 2, 7):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        m = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1)
        s = cross_val_predict(m, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        fpr, tpr, th = roc_curve(ytr, s)
        kk = next(j for j in range(len(fpr)) if fpr[j] > 0)
        T = float(th[kk - 1])
        m.fit(Xtr, ytr)
        ste = m.predict_proba(Xte)[:, 1]
        wyn = {"prog": T, "recall_test": float((ste[yte == 1] >= T).mean()),
               "FP_test": int((ste[yte == 0] >= T).sum())}
        for w, F_ in warianty.items():
            p = m.predict_proba(np.array(F_))[:, 1]
            wyn[w] = dict(wykryte=int((p >= T).sum()), n=len(p), p_min=float(p.min()),
                          p_max=float(p.max()), p0=float(p[0]))
        e6[f"seed{seed}"] = wyn
        log(f"seed {seed}:", json.dumps(wyn))
    zapisz("e6", e6)

log("=== completed ===")
