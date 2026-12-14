"""
Calculations for 3D plot of this article (cross-section of related entangled states): compute-if-missing -> data/compute_graphic3d.npz.
Family: rho(a,t,p) = (1-t-p) rho_H(a) + t rho_A(x)rho_B + p I/9, rho_H = Horodecki 3x3 states (row 7, PPT).
For each pair (a,p): thresholds t: t_ccnr (||R||_1=1), t_fnf (CCNR after normal filter), t_cert (level 2 extensions of symmetric PPT, SDP, MOSEK).
Checkpoint: data/czesc_<i>.npz per cell-package; resume skips computed. Pret ico: separate (not from Horodecki family)."""
import os, sys, itertools, json, time, numpy as np
from multiprocessing import Pool
from scipy.linalg import sqrtm, inv
from scipy.optimize import brentq
TU = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(TU, "data"); os.makedirs(DATA, exist_ok=True)
OUT = os.path.join(DATA, "compute_graphic3d.npz")
A_GRID = np.round(np.linspace(0.1, 0.9, 17), 4)
P_GRID = np.round(np.arange(0, 0.1001, 0.004), 4)

def horo(a):
    r = np.zeros((9, 9))
    for i in (0, 4, 8):
        for j in (0, 4, 8): r[i, j] = a
    for i in (1, 2, 3, 5, 7): r[i, i] = a
    r[6, 6] = r[8, 8] = (1 + a) / 2; r[6, 8] = r[8, 6] = np.sqrt(1 - a * a) / 2; r[8, 8] = (1 + a) / 2
    r[0, 8] = r[8, 0] = a; r[4, 8] = r[8, 4] = a
    return r / np.trace(r)
def pt(r, d=3): return r.reshape(d, d, d, d).transpose(2, 1, 0, 3).reshape(d * d, d * d)
def marg(r, d=3):
    R = r.reshape(d, d, d, d); return np.einsum("ijkj->ik", R), np.einsum("ijil->jl", R)
def realign(r, d=3): return r.reshape(d, d, d, d).transpose(0, 2, 1, 3).reshape(d * d, d * d)
def ccnr(r): return np.linalg.svd(realign(r), compute_uv=False).sum()
def fnf(r, it=300):
    for _ in range(it):
        A, B = marg(r); X = np.kron(inv(sqrtm(A)), inv(sqrtm(B))); r = X @ r @ X.conj().T; r = r / np.trace(r).real
        A, B = marg(r)
        if max(np.abs(A - np.eye(3) / 3).max(), np.abs(B - np.eye(3) / 3).max()) < 1e-12: break
    return r
def stan(r0, t, p):
    A, B = marg(r0); return (1 - t - p) * r0 + t * np.kron(A, B) + p * np.eye(9) / 9
def bis(f, hi, n=36):
    if f(0.0) <= 0: return 0.0
    lo = 0.0
    for _ in range(n):
        m = (lo + hi) / 2
        if f(m) > 0: lo = m
        else: hi = m
    return lo
def dps(r0, p, k=2):
    import cvxpy as cp
    kol = []
    for occ in itertools.combinations_with_replacement(range(3), k):
        v = np.zeros(3 ** k)
        for q in set(itertools.permutations(occ)): v[int("".join(map(str, q)), 3)] = 1
        kol.append(v / np.linalg.norm(v))
    V = np.kron(np.eye(3), np.array(kol).T)
    X = cp.Variable((V.shape[1], V.shape[1]), hermitian=True); t = cp.Variable()
    Om = V @ X @ V.T; dims = [3] * (k + 1); red = Om; dd = list(dims)
    for _ in range(k - 1): red = cp.partial_trace(red, dd, axis=len(dd) - 1); dd = dd[:-1]
    A, B = marg(r0)
    cons = [X >> 0, t >= 0, t <= 1 - p, red == (1 - t - p) * r0 + t * np.kron(A, B) + p * np.eye(9) / 9]
    for j in range(1, k + 1):
        o = Om
        for ax in range(k + 1 - j, k + 1): o = cp.partial_transpose(o, dims, axis=ax)
        cons.append(o >> 0)
    pr = cp.Problem(cp.Minimize(t), cons); pr.solve(solver="MOSEK", mosek_params={"MSK_IPAR_NUM_THREADS": 1})
    assert pr.status == "optimal", pr.status
    return float(t.value)
def komorka(args):
    ia, ip = args; a, p = A_GRID[ia], P_GRID[ip]; r0 = horo(a); hi = 1 - p
    tc = bis(lambda t: ccnr(stan(r0, t, p)) - 1, min(hi, 0.3))
    tf = bis(lambda t: ccnr(fnf(stan(r0, t, p))) - 1, min(hi, 0.3))
    td = dps(r0, p)
    ev = min(np.linalg.eigvalsh(pt(stan(r0, t, p))).min() for t in (0.0, td, min(hi, 0.3)))
    return ia, ip, tc, tf, td, ev
def main():
    if os.path.exists(OUT) and "--force" not in sys.argv: print("cache istnieje:", OUT); return
    nA, nP = len(A_GRID), len(P_GRID); T = np.full((3, nA, nP), np.nan); EV = np.full((nA, nP), np.nan)
    ck = os.path.join(DATA, "checkpoint.npz")
    if os.path.exists(ck) and "--force" not in sys.argv:
        z = np.load(ck); T, EV = z["T"], z["EV"]; print("resume from checkpoint:", int((~np.isnan(EV)).sum()), "komorek")
    todo = [(i, j) for i in range(nA) for j in range(nP) if np.isnan(EV[i, j])]
    t0 = time.time()
    with Pool(int(os.environ.get("NPROC", "6"))) as pool:
        for k, (ia, ip, tc, tf, td, ev) in enumerate(pool.imap_unordered(komorka, todo, chunksize=2)):
            T[0, ia, ip], T[1, ia, ip], T[2, ia, ip], EV[ia, ip] = tc, tf, td, ev
            if k % 20 == 19:
                np.savez(ck + ".tmp.npz", T=T, EV=EV); os.replace(ck + ".tmp.npz", ck); print(f"{k+1}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
    np.savez(ck + ".tmp.npz", T=T, EV=EV); os.replace(ck + ".tmp.npz", ck)
    # control points from work (figure 3): thresholds at edge p=0 for a=0.3,0.5,0.7
    ref = json.load(open(os.path.join(TU, "..", "..", "code", "classifier_numbers", "numbers.json")))["L3"]
    chk = {f"Horo_{a}": ref[f"Horo_{a}"] for a in (0.1, 0.3, 0.5, 0.7, 0.9)}
    zgod = {}
    for a in (0.1, 0.3, 0.5, 0.7, 0.9):
        ia = int(np.argmin(abs(A_GRID - a))); zgod[str(a)] = [float(T[0, ia, 0]) - chk[f"Horo_{a}"]["t_ccnr"], float(T[2, ia, 0]) - chk[f"Horo_{a}"]["t_dps"]]
    # pret ico: ensemble4.npz (rho = target state ico, 9x9; P_zakres = 4 rho)
    rho = np.load(os.path.join(TU, "..", "..", "code", "single_copy_experiment", "data", "ensemble4.npz"))["rho"]
    pg = np.round(np.arange(0, 0.3001, 0.005), 4); lam = []; r1 = []; om = []
    for p in pg:
        s = (1 - p) * rho + p * np.eye(9) / 9
        lam.append(np.linalg.eigvalsh(pt(s)).min()); r1.append(ccnr(s)); om.append(float(np.trace((np.eye(9) - 4 * rho) @ s).real))
    np.savez(OUT, a=A_GRID, p=P_GRID, t_ccnr=T[0], t_fnf=T[1], t_cert=T[2], ev_pt_min=EV, zgodnosc=json.dumps(zgod),
             ico_p=pg, ico_lam=np.array(lam), ico_ccnr=np.array(r1), ico_omega=np.array(om))
    print("agreement with numbers.json L3 (ccnr, dps):", zgod, "min ev PT:", float(np.nanmin(EV)))
if __name__ == "__main__": main()
