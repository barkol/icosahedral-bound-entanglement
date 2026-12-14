"""Strict separability certificate for white noise. sigma = Gilbert(rho_eps0) is an explicit mixture of product states, d = ||rho_eps0 - sigma||_F. For a = r/(r+d), r = 1/sqrt(72) (Gurvits-Barnum sphere): rho_eps2 = a rho_eps0 + (1-a) I/9 = a sigma + (1-a) omega, omega = I/9 + a(rho_eps0 - sigma)/(1-a), ||omega - I/9|| = a d/(1-a) = r  => omega separable => rho_eps2 separable, eps2 = 1 - (1-eps0) a. White noise closes the family, so every eps >= eps2 also (mixing with I/9)."""
import json, numpy as np
from multiprocessing import Pool
src = open("pyramid.py").read(); ns = {"__file__": "pyramid.py", "__name__": "lib"}
exec(compile(src.split("# ------------------------------------------------------------------ etap 0")[0], "p", "exec"), ns)
RHO = ns["RHO"]; r = 1 / np.sqrt(72)
def gilbert_sigma(rho, n_iter, rng):
    from scipy import linalg
    sig = np.eye(9) / 9
    for it in range(n_iter):
        D4 = (rho - sig).reshape(3, 3, 3, 3); best, bv = -np.inf, None
        for _ in range(6):
            a = rng.normal(size=3) + 1j * rng.normal(size=3); a /= np.linalg.norm(a)
            b = rng.normal(size=3) + 1j * rng.normal(size=3); b /= np.linalg.norm(b)
            for _ in range(30):
                Ma = np.einsum("b,abcd,d->ac", b.conj(), D4, b); a = linalg.eigh((Ma + Ma.conj().T) / 2)[1][:, -1]
                Mb = np.einsum("a,abcd,c->bd", a.conj(), D4, a); w, U = linalg.eigh((Mb + Mb.conj().T) / 2); b = U[:, -1]
            if w[-1] > best: best, bv = w[-1], np.kron(a, b)
        P = np.outer(bv, bv.conj()); A = P - sig
        p = min(max(np.real(np.vdot(A, rho - sig)) / np.real(np.vdot(A, A)), 0.0), 1.0)
        sig = (1 - p) * sig + p * P
    return sig
def run(z):
    nz, e0 = z; rho = (1 - e0) * RHO[nz] + e0 * np.eye(9) / 9
    sig = gilbert_sigma(rho, 60000, np.random.default_rng(5))
    dd = float(np.linalg.norm(rho - sig)); a = r / (r + dd)
    mineig = float(np.linalg.eigvalsh(sig).min())
    return dict(stan=nz, eps0=e0, d=dd, eps2_separowalny_od=1 - (1 - e0) * a, min_eig_sigma=mineig, tr_sigma=float(np.trace(sig).real))
if __name__ == "__main__":
    with Pool(4) as p: w = p.map(run, [("Tiles", 0.14), ("Tiles", 0.15), ("Pyramid", 0.15), ("Pyramid", 0.16)])
    for x in w: print(x)
    json.dump(w, open("certificate_white.json", "w"), indent=1)
