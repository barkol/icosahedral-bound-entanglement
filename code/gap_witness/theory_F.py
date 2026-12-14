"""Theoretical part (compute-if-missing -> data/theory_F.json; --force).
 0. Synthetic checks: separable rank 4 -> F = 0 (numerically and DPS); F(icosahedron) = 1/9 numerically and DPS (strict);
    rho_ico from ensemble4.npz experiment == icosahedron() (same base).
 1. Gap witness: W_P = (I - P) - F(P) I. For separable Tr[W_P sigma] >= 0 (since <ab|I-P|ab> >= F(P)).
    White noise threshold for icosahedron; number of Paulio strings and settings for measuring Tr[P_kernel rho] in 2+2 qubit code.
 2. Lipschitz: |F(P) - F(Q)| <= ||P - Q||_op (test on random perturbations).
 3. Counterexample: separable state (close to I/9), whose dominant 4-dimensional eigenspace is the icosahedron range:
    F(rank-4 truncation) = 1/9 > 0, and the state is separable -> truncation F is NOT a certificate.
 4. 'Promise' version of Vandermonde protocol (degenerate spectrum 4 x 1/4 => F(a,b) = 1 - 4<ab|rho|ab>) on noisy state
    load up by 5 eps/9, value > 0 also for I/9 -> not a witness.
 5. Chessboard from grid (a,c in 1..4; b,d,m,n in 1..3; mn != ab): F, kappa(V), coefficients c, shots to 5 sigma
    for F(a*,b*) from Vandermonde protocol (only shot noise, f = 1, eigenvalues known EXACTLY -> lower bound)."""
import itertools, sys
import numpy as np
from common_F import *

OUT = DANE / "theory_F.json"
log = log_to(LOGI / "theory_F.log")


def sep_rank4(seed):
    rng = np.random.default_rng(seed)
    r = np.zeros((9, 9), complex)
    for _ in range(4):
        a = rng.standard_normal(3) + 1j * rng.standard_normal(3); b = rng.standard_normal(3) + 1j * rng.standard_normal(3)
        v = np.kron(a / np.linalg.norm(a), b / np.linalg.norm(b)); r += np.outer(v, v.conj()) * rng.uniform(0.5, 1)
    return r / np.trace(r)


def is_ppt(r):
    return np.linalg.eigvalsh(ptA(r)).min() > -1e-10


def pauli_count_kernel():
    """Paulie strings of 4 qubits needed for Tr[Pi(P_jadro)Pi rho16] and minimal coverage of settings (coolly).
    Convention as in design.py: qubit q = bit q index, A = qubits 0,1, B = 2,3, code index a + 4b."""
    PA = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1., -1.])}
    PSTR = list(itertools.product("IXYZ", repeat=4))
    def op4(s):
        m = np.array([[1.]])
        for q in reversed(range(4)):
            m = np.kron(m, PA[s[q]])
        return m
    OPS = np.array([op4(p) for p in PSTR])
    SUPP = [[q for q in range(4) if p[q] != "I"] for p in PSTR]
    SET = list(itertools.product("XYZ", repeat=4))
    COMPAT = np.array([[all(SET[s][q] == p[q] for q in sp) for s in range(81)] for p, sp in zip(PSTR, SUPP)])
    r = ikosaedr()
    Pk = np.eye(9) - 4 * r
    E = np.zeros((16, 9))
    for a in range(3):
        for b in range(3):
            E[a + 4 * b, 3 * a + b] = 1
    W16 = E @ Pk @ E.T
    coef = np.real(np.einsum("ij,pji->p", W16, OPS)) / 16
    assert np.abs(np.tensordot(coef, OPS, axes=1) - W16).max() < 1e-12
    need = {i for i in range(256) if abs(coef[i]) > 1e-12 and SUPP[i]}
    chosen = []
    nd = set(need)
    while nd:
        best = max(range(81), key=lambda s: sum(COMPAT[i, s] for i in nd))
        nd -= {i for i in nd if COMPAT[i, best]}
        chosen.append(best)
    return dict(n_strun=len(need), n_ustawien_zachlannie=len(chosen), coef_l1=float(np.abs(coef).sum()),
                ustawienia=["".join(SET[s]) for s in chosen])


def main():
    if OUT.exists() and "--force" not in sys.argv:
        log("cache istnieje:", OUT); return
    res = {}
    # ---- 0. kontrole
    r = ikosaedr()
    rx = rho_ico_eksperyment()
    d0 = float(np.abs(r - rx).max())
    log(f"[0] icosahedron() vs ensemble4.npz: max|diff| = {d0:.2e}")
    if d0 > 1e-8:
        raise SystemExit("ERROR: different icosahedron basis than in experiment")
    Kico = np.eye(9) - 4 * r
    Fn, (a_, b_) = F_numeric(Kico, starts=400, return_vec=True)
    Fd2 = F_dps(Kico, 2); Fd3 = F_dps(Kico, 3)
    log(f"[0] F(ico): numerycznie {Fn:.10f}, DPS k=2 {Fd2:.10f}, k=3 {Fd3:.10f}, 1/9 = {1/9:.10f}")
    if not (abs(Fn - 1 / 9) < 1e-7 and Fd2 <= Fn + 1e-7):
        raise SystemExit("ERROR: F(ico) != 1/9 or DPS > numerical")
    seps = []
    for s in range(5):
        rs = sep_rank4(s)
        P, w = range_proj(rs)
        f1 = F_numeric(np.eye(9) - P, starts=60); f2 = F_dps(np.eye(9) - P, 2)
        seps.append((f1, f2))
        if f1 > 1e-8 or f2 > 1e-6:
            raise SystemExit(f"ERROR: separable rank 4 gives F = {f1}, DPS {f2}")
    log(f"[0] separable rank 4 (5 random): max F num {max(x[0] for x in seps):.1e}, max DPS {max(x[1] for x in seps):.1e} -> ok")
    res["kontrole"] = dict(ico_vs_eksperyment=d0, F_ico_num=Fn, F_ico_dps2=Fd2, F_ico_dps3=Fd3,
                           sep_rank4=[list(map(float, x)) for x in seps])
    # ---- 1. gap witness
    Fc = min(Fd2, Fd3)
    # white noise threshold: Tr[P_k ((1-e) rho + e I/9)] = 5e/9 < F  <=> e < 9F/5
    res["swiadek"] = dict(F_cert=Fc, prog_szumu_bialego=9 * Fc / 5,
                          opis="W = Pi(I-P_range)Pi - F_cert Pi x Pi (embedded in 16 dims), Tr[W sigma] >= 0 for sep.")
    pc = pauli_count_kernel()
    res["swiadek"].update(pc)
    log(f"[1] gap witness: F_cert = {Fc:.8f}, white noise threshold e* = {9*Fc/5:.4f} (CCNR: 0,200); "
        f"strings Paulie {pc['n_strun']}, settings (conservative) {pc['n_ustawien_zachlannie']}, ||c||_1 = {pc['coef_l1']:.3f}")
    # ---- 2. Lipschitz
    rng = np.random.default_rng(3); worst = 0
    P0, _ = range_proj(r)
    for _ in range(40):
        H = rng.standard_normal((9, 9)) + 1j * rng.standard_normal((9, 9)); H = (H + H.conj().T) * rng.uniform(0.002, 0.05)
        Pq, _ = range_proj(r + H, rank=4)
        dF = abs(F_numeric(np.eye(9) - Pq, starts=40, seed=1) - Fn); dn = np.linalg.norm(Pq - P0, 2)
        worst = max(worst, dF / dn)
    log(f"[2] Lipschitz: max |dF|/||dP||_op = {worst:.3f} (theory <= 1)")
    if worst > 1.05:
        raise SystemExit("ERROR: Lipschitz violated (numerics F?)")
    res["lipschitz_max_ratio"] = worst
    # ---- 3. counterexample separable
    dl = 0.02
    sig = (1 - dl) * np.eye(9) / 9 + dl * r
    # separability: Gurvitz-Barnum sphere ||sigma - I/9||_2 <= 1/sqrt(9*8) -> separable
    gb = np.linalg.norm(sig - np.eye(9) / 9) <= 1 / np.sqrt(9 * 8)
    P4, w = range_proj(sig, rank=4)
    F4 = F_numeric(np.eye(9) - P4, starts=100)
    kern_w = float(np.real(np.trace((np.eye(9) - 4 * r) @ sig)))
    log(f"[3] sigma = 0.98 I/9 + 0.02 rho_ico: in Gurvits-Barnum sphere (separable) = {gb}; F(4) = {F4:.5f}; "
        f"kernel weight {kern_w:.4f} >= F -> witness correctly does not detect")
    if not gb or abs(F4 - 1 / 9) > 1e-6:
        raise SystemExit("BLAD: kontrprzyklad")
    res["kontrprzyklad"] = dict(delta=dl, separowalny_GB=bool(gb), F_obciecia=F4, waga_jadra=kern_w)
    # ---- 4. version with promise
    rows = []
    for e in (0.0, 0.02, 0.05, 0.1, 0.2, 1.0):
        re = (1 - e) * r + e * np.eye(9) / 9
        # min_{ab} 1 - 4<ab|re|ab> = min <ab|I - 4 re|ab>
        fpr = F_numeric(np.eye(9) - 4 * re, starts=60)
        rows.append(dict(eps=e, F_obietnica=fpr, teoria=(1 - e) / 9 + 5 * e / 9, swiadek=5 * e / 9 - Fc))
    log("[4] 'obietnica' 1 - 4 max<ab|rho|ab> vs eps: " + ", ".join(f"{x['eps']}: {x['F_obietnica']:.4f}" for x in rows)
        + "  (I/9 gives 5/9 > 0: this is NOT a witness)")
    res["obietnica"] = rows
    # ---- 5. szachownice
    grid = []
    for a, c in itertools.product(range(1, 5), repeat=2):
        for b, d, m, n in itertools.product(range(1, 4), repeat=4):
            if m * n == a * b:
                continue
            grid.append((a, b, c, d, m, n))
    log(f"[5] chessboard grid: {len(grid)} sites")
    ck = DANE / "theory_F_chessboards.ckpt.json"
    done = json.load(open(ck)) if ck.exists() else {}
    t0 = time.time()
    for i, g in enumerate(grid):
        key = ",".join(map(str, g))
        if key in done:
            continue
        rc = chess(*g)
        P, w = range_proj(rc)
        lam = np.sort(w[w > 1e-9])[::-1]
        if len(lam) != 4 or not is_ppt(rc):
            done[key] = dict(skip=f"rzad {len(lam)} / PPT {is_ppt(rc)}"); continue
        Fv, (av, bv) = F_numeric(np.eye(9) - P, starts=30, return_vec=True, seed=i)
        # distinguishable eigenvalues (clusters 1e-9)
        distinct = []
        for l in lam:
            if not distinct or abs(distinct[-1] - l) > 1e-7:
                distinct.append(l)
        distinct = np.array(distinct); r_ = len(distinct)
        V = np.array([[l ** k for l in distinct] for k in range(1, r_ + 1)])
        c = np.linalg.solve(V.T, np.ones(r_))
        kap = float(np.linalg.cond(V))
        # shots to 5 sigma for F(a*,b*): estimator m_k = E[X_anc * 1_ab] (variants <= <ab|rho^{k-1}...|ab>, here Var <= 1)
        # single-copy k = 1: variable 0/1 -> Var = m1(1 - m1); k >= 2: Var <= E[1_ab] = m1 (upper) - m_k^2
        pr = np.kron(av, bv)
        m = np.array([np.real(pr.conj() @ np.linalg.matrix_power(rc, k) @ pr) for k in range(1, r_ + 1)])
        sd = np.sqrt(np.array([m[0] * (1 - m[0])] + [max(m[0] - m[k] ** 2, 1e-30) for k in range(1, r_)]))
        Nopt = 25 * (np.sum(np.abs(c) * sd)) ** 2 / max(Fv, 1e-300) ** 2
        done[key] = dict(F=Fv, rank=4, n_distinct=r_, lam=lam.tolist(), kappa=kap, c=c.tolist(), m=m.tolist(),
                         N5=float(Nopt), copies_max=r_)
        if (i + 1) % 200 == 0:
            atomic_json(ck, done); log(f"    {i+1}/{len(grid)} [{time.time()-t0:.0f} s]")
    atomic_json(ck, done)
    ok = [v for v in done.values() if "F" in v]
    Fs = np.array([v["F"] for v in ok]); N5 = np.array([v["N5"] for v in ok]); kap = np.array([v["kappa"] for v in ok])
    nd = np.array([v["n_distinct"] for v in ok])
    iN = int(np.argmin(N5))
    best = [k for k, v in done.items() if "F" in v][iN]
    res["szachownice"] = dict(n=len(ok), F_min=float(Fs.min()), F_med=float(np.median(Fs)), F_max=float(Fs.max()),
                              kappa_min_nondeg=float(kap[nd == 4].min()) if np.any(nd == 4) else None,
                              kappa_max_nondeg=float(kap[nd == 4].max()) if np.any(nd == 4) else None,
                              frac_degenerate=float(np.mean(nd < 4)),
                              N5_min=float(N5.min()), N5_min_state=best, N5_min_ndistinct=int(nd[iN]),
                              N5_min_nondeg=float(N5[nd == 4].min()) if np.any(nd == 4) else None,
                              N5_med=float(np.median(N5)),
                              frac_N5_below_1e6=float(np.mean(N5 < 1e6)), frac_N5_below_1e8=float(np.mean(N5 < 1e8)))
    log(f"[5] chessboard: n = {len(ok)}, F {Fs.min():.2e}..{Fs.max():.2e} (median {np.median(Fs):.2e}); "
        f"degenerate {np.mean(nd<4)*100:.0f} %; N_5sigma (ideal, f = 1, lambda known) min {N5.min():.2e} ({best}, "
        f"{nd[iN]} different lambda), median {np.median(N5):.2e}; nondegenerate min {res['szachownice']['N5_min_nondeg']:.2e}")
    atomic_json(OUT, res)
    log("->", OUT)


if __name__ == "__main__":
    main()
