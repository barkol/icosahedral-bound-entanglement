"""Symmetry A5 of state rho_ico: the icosahedron rotation group G (60) acts on A via g, on B via g' (outer automorphism
by permutations sigma of diagonals). We check: (i) U_g = g (x) g' preserves P_K, (ii) the commutant
{U_g} has dimension 2 (C^9 = 4 + 5, non-trivial), (iii) the mixture of any |ab><ab| = t P/4 + (1-t) P_K/5.
Conclusion: sigma* = (1-F) P/4 + F P_K/5 is separable (mixture of minimizer)."""
import itertools, json, sys
import numpy as np
sys.path.insert(0, '../gap_witness'); sys.dont_write_bytecode = True
from common_F import ikosaedr, F_numeric

phi = (1 + np.sqrt(5)) / 2
V = np.array([(0, 1, phi), (0, -1, phi), (1, phi, 0), (-1, phi, 0), (phi, 0, 1), (phi, 0, -1)], float)
V /= np.linalg.norm(V, axis=1)[:, None]
sig = (0, 1, 4, 5, 3, 2)
rho = ikosaedr(); P = 4 * rho; PK = np.eye(9) - P

# rotation group: all orthogonal matrices det=+1 permuting diagonals (with sign precision)
def perm_of(g):
    out = []
    for v in V:
        w = g @ v
        j = [k for k in range(6) if abs(abs(w @ V[k]) - 1) < 1e-9]
        if len(j) != 1: return None
        out.append(j[0])
    return tuple(out)

G = []
# generate: rotations defined by the image of two diagonals (with signs)
for i, j in itertools.permutations(range(6), 2):
    for si in (1, -1):
        for sj in (1, -1):
            A = np.array([V[0], V[1], np.cross(V[0], V[1])]).T
            b0, b1 = si * V[i], sj * V[j]
            if abs(b0 @ b1 - V[0] @ V[1]) > 1e-9: continue
            B = np.array([b0, b1, np.cross(b0, b1)]).T
            g = B @ np.linalg.inv(A)
            if abs(np.linalg.det(g) - 1) > 1e-9 or np.abs(g @ g.T - np.eye(3)).max() > 1e-9: continue
            if perm_of(g) is None: continue
            if not any(np.abs(g - h).max() < 1e-9 for h in G): G.append(g)
print("|G| =", len(G))
perms = {perm_of(g): g for g in G}
sinv = np.argsort(sig)
U = []
for g in G:
    pg = perm_of(g)
    pt = tuple(sig[pg[sinv[k]]] for k in range(6))   # sigma o pg o sigma^-1
    gp = perms.get(pt)
    if gp is None: raise SystemExit("no g' (sigma does not normalize)")
    U.append(np.kron(g, gp))
err = max(np.abs(u @ PK @ u.T - PK).max() for u in U)
print("max |U P_K U^T - P_K| =", err)
# komutant: wymiar = (1/|G|) sum |chi(g)|^2
dimcom = np.mean([np.trace(u) ** 2 for u in U])
print("dim komutanta =", dimcom)
F, (a, b) = F_numeric(PK, starts=200, seed=1, return_vec=True)
ab = np.kron(a, b); X = np.outer(ab, ab.conj())
tw = sum(u @ X @ u.T for u in U) / len(U)
t = np.real(np.trace(P @ X))
pred = t * P / 4 + (1 - t) * PK / 5
print("F =", F, " 1/9 =", 1 / 9, " |twirl - pred| =", np.abs(tw - pred).max())
p = 0.2; rp = (1 - p) * rho + p * np.eye(9) / 9
print("|twirl(min) - rho_{1/5}| =", np.abs(tw - rp).max())
# number of distinct products in the minimizer orbit
orb = []
for u in U:
    v = u @ ab
    if not any(abs(abs(np.vdot(w, v)) - 1) < 1e-8 for w in orb): orb.append(v)
print("orbita minimalizatora:", len(orb), "vectors; and real?", np.abs(np.imag(a * np.conj(a[np.argmax(abs(a))]))).max())
json.dump(dict(G=len(G), err_PK=err, dim_komutant=float(np.real(dimcom)), F=F, twirl_err=float(np.abs(tw - pred).max()),
               twirl_vs_rho02=float(np.abs(tw - rp).max()), orbita=len(orb)), open('data/symmetry_A5.json', 'w'), indent=1)

# --- identification of minimizers: 3-fold axes (centers of icosahedron faces ~ vertices of dodecahedron)
D = [(1,1,1),(1,1,-1),(1,-1,1),(-1,1,1),(0,phi,1/phi),(0,phi,-1/phi),(1/phi,0,phi),(-1/phi,0,phi),(phi,1/phi,0),(phi,-1/phi,0)]
D = np.array(D, float); D /= np.linalg.norm(D, axis=1)[:, None]
pary = []
for v in orb:
    M = v.reshape(3, 3); u, s, vt = np.linalg.svd(M)
    a_, b_ = u[:, 0], vt[0]
    ia = int(np.argmax(np.abs(D @ a_))); ib = int(np.argmax(np.abs(D @ b_)))
    pary.append((ia, ib, float(abs(D[ia] @ a_)), float(abs(D[ib] @ b_)), float(np.real(v.conj() @ P @ v))))
for x in pary: print("a ~ D[%d] (|cos|=%.12f), b ~ D[%d] (|cos|=%.12f), <ab|P|ab>=%.15f" % (x[0], x[2], x[1], x[3], x[4]))

# --- explicit 10-term decomposition rho_{1/5} = (1/10) sum_j |d_j><d_j| (x) |d_tau(j)><d_tau(j)|
tau = {ia: ib for ia, ib, *_ in pary}
print("tau:", dict(sorted(tau.items())))
R5 = sum(np.kron(np.outer(D[j], D[j]), np.outer(D[tau[j]], D[tau[j]])) for j in range(10)) / 10
err10 = float(np.abs(R5 - rp).max())
print("|(1/10) sum d_j d_tau(j) - rho_{1/5}| =", err10)
print("<d_j d_tau(j)|P_K|d_j d_tau(j)> =", sorted({round(float(np.kron(D[j], D[tau[j]]) @ PK @ np.kron(D[j], D[tau[j]])), 14) for j in range(10)}))
d = json.load(open('data/symmetry_A5.json')); d.update(tau={int(k): int(v) for k, v in tau.items()}, err_rozklad10=err10,
    D=D.tolist()); json.dump(d, open('data/symmetry_A5.json', 'w'), indent=1)
