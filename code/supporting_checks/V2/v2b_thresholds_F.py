"""V2b (R3): independent recalculation of F thresholds on chessboards.
(1) smallest F on SI grid {1..4}^4 x {1..3}^2 per audit B: again, different optimizer (luka_F, maximizing
    <ab|P|ab>, 400 starts) and rank control (lambda_4 vs lambda_5) -> is F <= 5e-5 an artifact of rank threshold.
(2) full SI grid (2032) and set grid (a,c in 1..4; b,d,m,n in 1..3; 1104): F, 40 starts, own seed.
(3) near-boundary per SI prescription, 500 states, NEW seed (13): fraction F <= 2e-6; min lambda_4.
Checkpoint v2b_ckpt.json after each portion."""
import sys, os, json, itertools, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../theory_checks")))
from common import chessboard, luka_F
KAT = os.path.dirname(os.path.abspath(__file__)); CK = os.path.join(KAT, "v2b_ckpt.json")
ck = json.load(open(CK)) if os.path.exists(CK) else {}

def zad(arg):
    key, p, ns = arg
    r = chessboard(*p); w = np.sort(np.linalg.eigvalsh(r))[::-1]
    F, rk, traf = luka_F(r, n_start=ns, seed=int(sum(ord(c) * (i + 1) for i, c in enumerate(key))) % 2**31)
    return key, [float(F), int(rk), float(w[3]), float(w[4])]

def zapisz():
    json.dump(ck, open(CK + ".tmp", "w")); os.replace(CK + ".tmp", CK)

if __name__ == "__main__":
    SI = [(a, b, c, d, m, n) for a, b, c, d in itertools.product(range(1, 5), repeat=4)
          for m, n in itertools.product(range(1, 4), repeat=2) if m * n != a * b]
    ZB = [p for p in SI if p[1] <= 3 and p[3] <= 3]
    rng = np.random.default_rng(13); NB = []
    while len(NB) < 500:
        a, b, c, d = rng.uniform(0.3, 5, 4); m = rng.uniform(0.3, 3); dl = rng.uniform(0.02, 0.5) * rng.choice([-1, 1])
        NB.append((a, b, c, d, m, a * b * (1 + dl) / m))
    zad_l = [("X" + str(p), p, 400) for p in [(2, 4, 1, 1, 3, 3), (4, 2, 1, 1, 3, 3), (1, 1, 1, 1, 3, 3)]]
    zad_l += [("S" + str(p), p, 40) for p in SI] + [("N%d" % i, p, 40) for i, p in enumerate(NB)]
    zad_l = [z for z in zad_l if z[0] not in ck]
    for i in range(0, len(zad_l), 480):
        with Pool(20) as pool:
            for k, v in pool.imap_unordered(zad, zad_l[i:i + 480]):
                ck[k] = v
        zapisz(); print("porcja", i, len(ck), flush=True)
    for p in [(2, 4, 1, 1, 3, 3), (4, 2, 1, 1, 3, 3), (1, 1, 1, 1, 3, 3)]:
        print("X", p, "F, rank, l4, l5 =", ck["X" + str(p)])
    fs = np.array([ck["S" + str(p)][0] for p in SI]); fz = np.array([ck["S" + str(p)][0] for p in ZB])
    fn = np.array([ck["N%d" % i][0] for i in range(500)]); l4 = np.array([ck["N%d" % i][2] for i in range(500)])
    rk = np.array([ck["S" + str(p)][1] for p in SI] + [ck["N%d" % i][1] for i in range(500)])
    print(f"rzedy: {np.unique(rk, return_counts=True)}")
    print(f"SI ({len(fs)}): min F {fs.min():.3e}, F<=5e-5: {(fs <= 5e-5).sum()}")
    print(f"zbior ({len(fz)}): min F {fz.min():.3e}, F<=5e-5: {(fz <= 5e-5).sum()}")
    print(f"NB ({len(fn)}): min F {fn.min():.3e}, F<=2e-6: {(fn <= 2e-6).sum()} = {100*(fn <= 2e-6).mean():.1f}%, min lambda4 {l4.min():.2e}")
    for q in (1e-10, 1e-8, 1e-6): print(f"   NB F<={q:g}: {(fn <= q).sum()}")
