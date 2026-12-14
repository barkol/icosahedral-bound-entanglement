"""Strict separability certificate: rho = (1-b) sigma + b omega, sigma = result of Gilbert for tau = (rho - b I/9)/(1-b) (explicit mixture of product states), omega = I/9 + (1-b)(tau - sigma)/b; if ||omega - I/9||_F <= 1/sqrt(72) (Gurvits-Barnum sphere), then omega is separable, so rho too."""
import json, numpy as np
from multiprocessing import Pool
src = open("pyramid.py").read()
ns = {"__file__": "pyramid.py", "__name__": "lib"}
exec(compile(src.split("# ------------------------------------------------------------------ etap 0")[0], "p", "exec"), ns)
exec(compile(src[src.index("def gilbert"):src.index('if "e5" not in ck')], "p", "exec"), ns)
RHO, marg = ns["RHO"], ns["marg"]
R_GB = 1 / np.sqrt(72)
def stan(nz, typ, t):
    r0 = RHO[nz]; rA, rB = marg(r0)
    s = np.eye(9) / 9 if typ == "bialy" else np.kron(rA, rB)
    return (1 - t) * r0 + t * s
def gilbert_sigma(rho, n_iter, rng):
    # copy loop from pyramid.py, returns sigma
    from scipy import linalg
    sig = np.eye(9) / 9
    for it in range(n_iter):
        D4 = (rho - sig).reshape(3, 3, 3, 3)
        best, bv = -np.inf, None
        for _ in range(6):
            a = rng.normal(size=3) + 1j * rng.normal(size=3); a /= np.linalg.norm(a)
            b = rng.normal(size=3) + 1j * rng.normal(size=3); b /= np.linalg.norm(b)
            for _ in range(30):
                Ma = np.einsum("b,abcd,d->ac", b.conj(), D4, b)
                a = linalg.eigh((Ma + Ma.conj().T) / 2)[1][:, -1]
                Mb = np.einsum("a,abcd,c->bd", a.conj(), D4, a)
                w, U = linalg.eigh((Mb + Mb.conj().T) / 2); b = U[:, -1]
            if w[-1] > best: best, bv = w[-1], np.kron(a, b)
        P = np.outer(bv, bv.conj()); A = P - sig
        p = min(max(np.real(np.vdot(A, rho - sig)) / np.real(np.vdot(A, A)), 0.0), 1.0)
        sig = (1 - p) * sig + p * P
    return sig
zad = [("Tiles", "bialy", 0.14), ("Tiles", "bialy", 0.15), ("Tiles", "MN", 0.20), ("Tiles", "MN", 0.25),
       ("Pyramid", "bialy", 0.15), ("Pyramid", "bialy", 0.16), ("Pyramid", "MN", 0.20), ("Pyramid", "MN", 0.25)]
def run(z):
    rho = stan(*z); out = list(z)
    for b in (0.01, 0.03):
        tau = (rho - b * np.eye(9) / 9) / (1 - b)
        sig = gilbert_sigma(tau, 120000, np.random.default_rng(3))
        om = np.eye(9) / 9 + (1 - b) * (tau - sig) / b
        odl = float(np.linalg.norm(om - np.eye(9) / 9))
        out.append(dict(b=b, d_tau=float(np.linalg.norm(tau - sig)), omega_odl=odl, R_GB=R_GB,
                        SEPAROWALNY=bool(odl <= R_GB), tr_sig=float(np.trace(sig).real)))
        if odl <= R_GB: break
    print(out, flush=True); return out
if __name__ == "__main__":
    with Pool(len(zad)) as p: w = p.map(run, zad)
    json.dump(w, open("certificate_sep.json", "w"), indent=1)
