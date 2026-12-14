#!/usr/bin/env python3
"""Figure 1 (geometry of the icosahedral state), data layer -> data/geom_ico.json (compute-if-missing; set RECOMPUTE=1 to recompute)."""
import os, json, itertools, numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "data", "geom_ico.json")
if os.path.exists(OUT) and not os.environ.get("RECOMPUTE"): print("cache:", OUT); raise SystemExit
os.makedirs(os.path.dirname(OUT), exist_ok=True)
phi = (1 + 5 ** .5) / 2
V = np.array([(0, 1, phi), (0, -1, phi), (1, phi, 0), (-1, phi, 0), (phi, 0, 1), (phi, 0, -1)], float)
V /= np.linalg.norm(V, axis=1)[:, None]; sig = [0, 1, 4, 5, 3, 2]
PK = sum(np.outer(np.kron(V[k], V[sig[k]]), np.kron(V[k], V[sig[k]])) for k in range(6)) * 5 / 6
verts = np.vstack([V, -V]); 
edges = [(i, j) for i, j in itertools.combinations(range(12), 2) if abs(np.linalg.norm(verts[i] - verts[j]) - np.min([np.linalg.norm(verts[0] - verts[m]) for m in range(1, 12)])) < 1e-9]
faces = [f for f in itertools.combinations(range(12), 3) if all(tuple(sorted(p)) in edges for p in itertools.combinations(f, 2))]
def g(a):  # min_b <a,b|P_K|a,b> dla rzeczywistego a (dla danego a minimum po zespolonym b = najmniejsza wartosc wlasna)
    A = np.kron(a.reshape(3, 1), np.eye(3)); return np.linalg.eigvalsh(A.T @ PK @ A)[0]
nt, nph = 60, 120
th = np.linspace(0, np.pi, nt + 1); ph = np.linspace(0, 2 * np.pi, nph + 1)
G = np.array([[g(np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])) for p in ph] for t in th])
# minimum over all product states (complex a, b), multistart
rng = np.random.default_rng(1)
def f(x):
    a = x[:3] + 1j * x[3:6]; b = x[6:9] + 1j * x[9:]; v = np.kron(a / np.linalg.norm(a), b / np.linalg.norm(b)); return (v.conj() @ PK @ v).real
mc = min(minimize(f, rng.normal(size=12), method="BFGS").fun for _ in range(200))
amin = []
for _ in range(400):
    r = minimize(lambda x: g(x / np.linalg.norm(x)), rng.normal(size=3), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-13})
    a = r.x / np.linalg.norm(r.x); a = a * np.sign(a[np.argmax(abs(a))])
    if abs(r.fun - 1 / 9) < 1e-6 and not any(np.linalg.norm(a - b) < 1e-3 for b in amin): amin.append(a)
gv = [g(v) for v in V]
out = dict(V=V.tolist(), sig=sig, verts=verts.tolist(), edges=edges, faces=[list(x) for x in faces], th=th.tolist(), ph=ph.tolist(), G=G.tolist(),
           Gmin=float(G.min()), Gmax=float(G.max()), F_complex=float(mc), argmin=[a.tolist() for a in amin], g_at_axes=gv,
           omega_exp=0.09706, omega_sd_two=0.00184, omega_I9=5 / 9)
json.dump(out, open(OUT, "w"))
print("edges", len(edges), "faces", len(faces), "Gmin", G.min(), "Gmax", G.max(), "complex min", mc, "n argmin", len(amin), "g(v_k)", np.round(gv, 4))
print("argmin:", np.round(amin, 4))
