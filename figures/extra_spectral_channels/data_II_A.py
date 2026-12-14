"""Data of figure 2: compute-if-missing -> data/data_II_A.npz (plot_II_A.py only loads it). Convention
R_{(i,k),(j,l)} = rho_{(i,j),(k,l)}. Contents: detection matrix of the channels (data/map.json, from code/channel_map),
||R||_1 of the chessboard states on the integer grids, |delta G_3| of the Horodecki family and of sigma_star."""
import os, json, itertools, numpy as np
TU = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(TU, "data", "data_II_A.npz")

def R(rho): return rho.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)
def TA(rho): return rho.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(9, 9)
def nn(x): return float(np.linalg.svd(x, compute_uv=False).sum())
def G3(rho): return float(np.real(np.trace(np.linalg.matrix_power(R(rho), 3))))
def ket(i, j):
    v = np.zeros(9); v[3 * i + j] = 1.0; return v
def szachownica(a, b, c, d, m, n):
    s, t = a * c / n, a * d / m
    V = [m * ket(0, 0) + s * ket(0, 2) + n * ket(1, 1), a * ket(0, 1) + b * ket(1, 0) + c * ket(1, 2),
         n * ket(0, 0) - m * ket(1, 1) + t * ket(2, 0), b * ket(0, 1) - a * ket(1, 0) + d * ket(2, 1)]
    rho = sum(np.outer(v, v) for v in V); return rho / np.trace(rho)
def horodecki(a):
    b, c = 0.5 * np.sqrt(1 - a * a), (1 + a) / 2
    M = np.zeros((9, 9))
    for i in (0, 4, 8):
        for j in (0, 4, 8): M[i, j] = a
    for i in (1, 2, 3, 5, 7): M[i, i] = a
    M[6, 6] = c; M[8, 8] = c; M[6, 8] = M[8, 6] = b
    return M / (8 * a + 1)
def siatka(zakresy):
    return np.array([nn(R(szachownica(*p))) for p in itertools.product(*zakresy) if p[4] * p[5] != p[0] * p[1]])

def licz():
    M = json.load(open(os.path.join(TU, "data", "map.json")))
    rod, kol = M["rodziny"], M["kolumny"]
    hk = np.array([[M["komorki"][f][c]["k"] for c in kol] for f in rod]); hn = np.array([[M["komorki"][f][c]["n"] for c in kol] for f in rod])
    r4, r3 = range(1, 5), range(1, 4)
    g2032 = siatka([r4, r4, r4, r4, r3, r3]); g1104 = siatka([r4, r3, r4, r3, r3, r3])
    a = np.linspace(0.005, 0.995, 199)
    hR = np.array([nn(R(horodecki(x))) - 1 for x in a]); hG = np.array([abs(G3(horodecki(x)) - G3(TA(horodecki(x)))) for x in a])
    v = np.array([1, 1j, 0]) / np.sqrt(2); ab = np.kron(v, v)
    s = (0.5 * (np.outer(ab, ab.conj()) + np.outer(ab.conj(), ab))).real
    np.savez(OUT, heat_k=hk, heat_n=hn, rodziny=np.array(rod), kolumny=np.array(kol), grid2032_R1=g2032, grid1104_R1=g1104,
             horo_a=a, horo_R1m1=hR, horo_dG3=hG, sigma_dG3=abs(G3(s) - G3(TA(s))), sigma_R1=nn(R(s)),
             chess_dG3_max=max(abs(G3(szachownica(*p)) - G3(TA(szachownica(*p)))) for p in list(itertools.product(r3, r3, r3, r3, r3, r3))[:300] if p[4]*p[5] != p[0]*p[1]))

def dane():
    if not os.path.exists(OUT):
        os.makedirs(os.path.dirname(OUT), exist_ok=True); licz()
    return np.load(OUT)

if __name__ == "__main__":
    d = dane()
    for k in ("sigma_dG3", "sigma_R1", "chess_dG3_max"): print(k, float(d[k]))
    g = d["grid2032_R1"]; print("2032:", len(g), (g < 1 - 1e-12).mean(), (g > 1 + 1e-12).mean(), g.max())
    g = d["grid1104_R1"]; print("1104:", len(g), (g < 1 - 1e-12).mean())
    print("horo max R1-1", d["horo_R1m1"].max(), "max dG3", d["horo_dG3"].max(), "at a=", d["horo_a"][d["horo_dG3"].argmax()])
