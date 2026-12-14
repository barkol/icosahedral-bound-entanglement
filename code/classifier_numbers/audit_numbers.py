"""Numbers entered in corrections after the internal audit, counted independently of verifier scripts.
Result: audit_numbers.json (missing if none; written after each block, resume skips completed blocks).
  grids   CCNR (||R||_1 > 1) on four chessboard grids (V2-R4): 2032 / 1104 / 594 / 42336 states
  gap     BE percentage of classification set with F > 0 (chessboards + clean UPB), V2-R1
  sigma    sigma_star: ||R_-||_F, delta G_3; identity ||R_-||_F = 1/2 ||rho - rho^TA||_F on random real states (V1-T5)
  minor   ||R||_1 chessboard (1,1,2,1,1,3); Tiles spectrum (four values 1/4)
  horo     |delta G_3| Horodecki for a = 0.5 and ratio 1/4 : |delta G_3| (V1-T6)
Convention: R_{(i,k),(j,l)} = rho_{(i,j),(k,l)}, P|i,k> = |k,i>."""
import os, json, itertools, numpy as np

TU = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(TU, "audit_numbers.json")
L = json.load(open(OUT)) if os.path.exists(OUT) else {}


def pisz(k, v):
    L[k] = v
    json.dump(L, open(OUT, "w"), indent=1)
    print(f"[{k}] zapisane", flush=True)


def R(rho):
    return rho.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)


def TA(rho):
    return rho.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(9, 9)


def ket(i, j):
    v = np.zeros(9); v[3 * i + j] = 1.0
    return v


def szachownica(a, b, c, d, m, n):
    s, t = a * c / n, a * d / m
    V = [m * ket(0, 0) + s * ket(0, 2) + n * ket(1, 1), a * ket(0, 1) + b * ket(1, 0) + c * ket(1, 2),
         n * ket(0, 0) - m * ket(1, 1) + t * ket(2, 0), b * ket(0, 1) - a * ket(1, 0) + d * ket(2, 1)]
    rho = sum(np.outer(v, v) for v in V)
    return rho / np.trace(rho)


def nn(x):
    return float(np.linalg.svd(x, compute_uv=False).sum())


# ------------------------------------------------ siatki
if "siatki" not in L:
    def siatka(zakresy):
        wyn = []
        for a, b, c, d, m, n in itertools.product(*zakresy):
            if m * n == a * b:
                continue
            wyn.append(nn(R(szachownica(a, b, c, d, m, n))))
        w = np.array(wyn)
        return {"N": int(len(w)), "frac_gt1": float((w > 1 + 1e-12).mean()), "frac_lt1": float((w < 1 - 1e-12).mean()), "max": float(w.max())}
    r4, r3 = range(1, 5), range(1, 4)
    pm3 = [-3, -2, -1, 1, 2, 3]
    pisz("siatki", {"SI_2032": siatka([r4, r4, r4, r4, r3, r3]), "zbior_1104": siatka([r4, r3, r4, r3, r3, r3]),
                    "dodatnia_594": siatka([r3] * 6), "pm_42336": siatka([pm3] * 6)})

# ------------------------------------------------ gap
if "luka" not in L:
    Z = np.load(os.path.abspath(os.path.join(TU, "../classifier_dataset/dataset.npz")), allow_pickle=True)
    U = Z["cert"] | (Z["y"] == 0)
    y, fam, par = Z["y"][U], Z["fam"].astype(str)[U], Z["par"][U]
    be = y == 1
    gap = np.isin(fam, ["Chess"]) | (np.isin(fam, ["Tiles", "Pyramid"]) & (par == 0))   # F > 0: sparsity 4 (chessboards, clean UPB)
    pisz("luka", {"n_F_dodatnie": int(gap[be].sum()), "n_be": int(be.sum()), "frac": float(gap[be].mean())})

# ------------------------------------------------ sigma
if "sigma" not in L:
    P = np.zeros((9, 9))
    for i in range(3):
        for k in range(3):
            P[3 * k + i, 3 * i + k] = 1.0
    Pm = (np.eye(9) - P) / 2

    def Rminus_F(rho):
        r = R(rho)
        return float(np.linalg.norm(Pm @ r @ Pm))

    def G(rho, k):
        return float(np.real(np.trace(np.linalg.matrix_power(R(rho), k))))

    a = np.array([1, 1j, 0]) / np.sqrt(2)
    ab = np.kron(a, a)
    s = 0.5 * (np.outer(ab, ab.conj()) + np.outer(ab.conj(), ab))
    assert np.allclose(s.imag, 0)
    s = s.real
    rng = np.random.default_rng(20261001)
    bl = 0.0
    for _ in range(500):
        k = int(rng.integers(1, 10)); X = rng.normal(size=(9, k)); rho = X @ X.T; rho /= np.trace(rho)
        bl = max(bl, abs(Rminus_F(rho) - 0.5 * np.linalg.norm(rho - TA(rho))))
    pisz("sigma", {"Rminus_F": Rminus_F(s), "dG3": G(s, 3) - G(TA(s), 3), "R1": nn(R(s)),
                   "PT_rowne": bool(np.allclose(TA(s), s)), "tozsamosc_max_blad": bl})

# ------------------------------------------------ horo
if "horo" not in L:
    def horodecki(a):
        b, c = 0.5 * np.sqrt(1 - a * a), (1 + a) / 2
        M = np.zeros((9, 9))
        for i in (0, 4, 8):
            for j in (0, 4, 8):
                M[i, j] = a
        for i in (1, 2, 3, 5, 7):
            M[i, i] = a
        M[6, 6] = c; M[8, 8] = c; M[6, 8] = M[8, 6] = b
        return M / (8 * a + 1)

    def G3(rho):
        return float(np.real(np.trace(np.linalg.matrix_power(R(rho), 3))))
    h = horodecki(0.5)
    dg = abs(G3(h) - G3(TA(h)))
    pisz("horo", {"dG3_a05": dg, "stosunek": 0.25 / dg, "R1_minus_1": nn(R(h)) - 1})

# ------------------------------------------------ drobne
if "drobne" not in L:
    ch = szachownica(1, 1, 2, 1, 1, 3)
    s3 = np.ones(3) / np.sqrt(3)
    def pk(x, y): return np.kron(x, y)
    e = np.eye(3); m01 = (e[0] - e[1]) / np.sqrt(2); m12 = (e[1] - e[2]) / np.sqrt(2)
    upb = [pk(e[0], m01), pk(e[2], m12), pk(m01, e[2]), pk(m12, e[0]), pk(s3, s3)]
    tiles = (np.eye(9) - sum(np.outer(v, v) for v in upb)) / 4
    w = np.sort(np.linalg.eigvalsh(tiles))[::-1]
    pisz("drobne", {"chess_112113_R1": nn(R(ch)), "chess_112113_PT_rowne": bool(np.allclose(TA(ch), ch)),
                    "tiles_widmo_niezerowe": [float(x) for x in w[:5]]})

print(json.dumps(L, indent=1))
