"""INDEPENDENT VERIFICATION OF COUNTEREXAMPLE TO THEOREM 2 OF WORK II.
No shared functions - everything is computed with explicit loops over indices,
according to the definitions stated directly in SI.tex.

SI, Prop. prop:sep_R_minus (lines 338-341):
  "For any real separable state rho on R^d (x) R^d, the antisymmetric sector
   of the realignment matrix vanishes: R_- = 0. Consequently, delta G_k = 0
   for all k >= 1."
main.tex Theorem 2 (lines 139-142):
  "For every real separable state, R_- = 0, and hence delta G_k = 0 for all
   k >= 1. If a real state has delta G_k != 0 for some odd k, it is entangled."
"""
import numpy as np
import itertools

d = 3
D = d * d


def R_jawnie(rho):
    """R_{(i,k),(j,l)} = rho_{(i,j),(k,l)}   [SI eq. S3]"""
    R = np.zeros((D, D), dtype=complex)
    for i in range(d):
        for k in range(d):
            for j in range(d):
                for l in range(d):
                    R[i * d + k, j * d + l] = rho[i * d + j, k * d + l]
    return R


def PT_A_jawnie(rho):
    """(rho^{T_A})_{(i,j),(k,l)} = rho_{(k,j),(i,l)}  [SI l.284]"""
    s = np.zeros((D, D), dtype=complex)
    for i in range(d):
        for j in range(d):
            for k in range(d):
                for l in range(d):
                    s[i * d + j, k * d + l] = rho[k * d + j, i * d + l]
    return s


def baza_anty():
    """Baza sektora P-antysymetrycznego: (|i,k> - |k,i>)/sqrt2, i<k."""
    kol = []
    for i in range(d):
        for k in range(i + 1, d):
            v = np.zeros(D)
            v[i * d + k] = 1 / np.sqrt(2)
            v[k * d + i] = -1 / np.sqrt(2)
            kol.append(v)
    return np.array(kol).T


def baza_sym():
    kol = []
    for i in range(d):
        for k in range(i, d):
            v = np.zeros(D)
            if i == k:
                v[i * d + i] = 1.0
            else:
                v[i * d + k] = 1 / np.sqrt(2)
                v[k * d + i] = 1 / np.sqrt(2)
            kol.append(v)
    return np.array(kol).T


def raport(nazwa, ps, avecs, bvecs):
    print("=" * 78)
    print(nazwa)
    print("=" * 78)
    # --- 1. construction of a state from an explicit separable decomposition
    rho = np.zeros((D, D), dtype=complex)
    skladniki = []
    for p, a, b in zip(ps, avecs, bvecs):
        a = np.asarray(a, dtype=complex); a = a / np.linalg.norm(a)
        b = np.asarray(b, dtype=complex); b = b / np.linalg.norm(b)
        for (aa, bb) in [(a, b), (a.conj(), b.conj())]:      # para sprzezona
            v = np.kron(aa, bb)
            rho += (p / 2) * np.outer(v, v.conj())
            skladniki.append((p / 2, aa, bb))
    print(f"  number of product components in explicit decomposition: {len(skladniki)}")
    print(f"  suma wag = {sum(w for w,_,_ in skladniki):.12f}")

    # --- 2. checks that this is a legal REAL state
    print(f"  max |Im rho_ij|            = {np.abs(np.imag(rho)).max():.3e}   (rzeczywisty?)")
    print(f"  ||rho - rho^dag||          = {np.linalg.norm(rho - rho.conj().T):.3e}")
    w = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    print(f"  minimum eigenvalue rho     = {w.min():.3e}   (positive semi-definite?)")
    print(f"  Tr rho                     = {np.trace(rho).real:.12f}")
    print(f"  rzad rho                   = {int(np.sum(w > 1e-9))}")

    rhoR = np.real(rho)

    # --- 3. realignment and P-sector decomposition
    R = np.real(R_jawnie(rhoR))
    Ba, Bs = baza_anty(), baza_sym()
    Rm = Ba.T @ R @ Ba
    Rp = Bs.T @ R @ Bs
    mix1 = Ba.T @ R @ Bs
    mix2 = Bs.T @ R @ Ba
    # check: whether R commutes with P (swap)
    P = np.zeros((D, D))
    for i in range(d):
        for k in range(d):
            P[k * d + i, i * d + k] = 1.0
    print(f"  ||[R,P]||                  = {np.linalg.norm(R @ P - P @ R):.3e}  (0 => decomposition R_+ (+) R_- is legal)")
    print(f"  ||off-diagonal blocks||   = {max(np.linalg.norm(mix1), np.linalg.norm(mix2)):.3e}")
    print(f"  ||R||_F                    = {np.linalg.norm(R):.6f}")
    print(f"  ||R_+||_F                  = {np.linalg.norm(Rp):.6f}")
    print(f"  ||R_-||_F                  = {np.linalg.norm(Rm):.6f}   <<< TEZA SI: = 0")
    print(f"  R_- (matrix {Rm.shape[0]}x{Rm.shape[1]}):")
    for row in Rm:
        print("      " + "  ".join(f"{x:+.6f}" for x in row))

    # --- 4. delta G_k jawnie
    RT = np.real(R_jawnie(PT_A_jawnie(rhoR)))
    print(f"  check R(rho^TA) = P R(rho):  ||difference|| = {np.linalg.norm(RT - P @ R):.3e}")
    evR = np.linalg.eigvals(R)
    evRT = np.linalg.eigvals(RT)
    for k in [1, 2, 3, 4, 5]:
        Gk = np.real(np.sum(evR ** k))
        GkT = np.real(np.sum(evRT ** k))
        trm = np.real(np.trace(np.linalg.matrix_power(Rm, k)))
        print(f"   k={k}: G_k={Gk:+.8e}  G_k^PT={GkT:+.8e}  delta G_k={Gk-GkT:+.8e}   "
              f"Tr[R_-^k]={trm:+.8e}   iloraz={((Gk-GkT)/trm if abs(trm)>1e-12 else float('nan')):+.4f}")
    # --- 5. norma CCNR
    print(f"  ||R||_1 (CCNR) = {np.sum(np.linalg.svd(R, compute_uv=False)):.6f}   (<=1 => CCNR does not detect)")
    print()
    return rhoR, np.linalg.norm(Rm)


# ---------------------------------------------------------------- case 1
print("\n\n########  KONTRPRZYKLADY DO TW. 2 PRACY II  ########\n")
raport("EXAMPLE A (simplest): rho = 1/2(|ab><ab| + |a*b*><a*b*|),  "
       "a=(1,i,0)/sqrt2, b=(1,0,i)/sqrt2",
       [1.0], [[1, 1j, 0]], [[1, 0, 1j]])

raport("EXAMPLE B: same scheme, a=(1,i,1)/sqrt3, b=(1,2i,-1)/sqrt6",
       [1.0], [[1, 1j, 1]], [[1, 2j, -1]])

raport("EXAMPLE C (strong delta G_3 signal): two complex ensemble members",
       [0.5, 0.5],
       [[1, 1j, 0.3], [0.2, 1, -1j]],
       [[1, 0, 1j], [1j, 1, 0.5]])

# ---------------------------------------------------------------- skan
print("\n########  SCAN: how large a falsely-positive signal can be obtained  ########\n")
rng = np.random.default_rng(2026)
najlepszy = None
for trial in range(20000):
    N = int(rng.integers(1, 4))
    rho = np.zeros((D, D), dtype=complex)
    p = rng.dirichlet(np.ones(N))
    for k in range(N):
        a = rng.normal(size=d) + 1j * rng.normal(size=d); a /= np.linalg.norm(a)
        b = rng.normal(size=d) + 1j * rng.normal(size=d); b /= np.linalg.norm(b)
        for (aa, bb) in [(a, b), (a.conj(), b.conj())]:
            v = np.kron(aa, bb)
            rho += (p[k] / 2) * np.outer(v, v.conj())
    rhoR = np.real(rho)
    R = np.real(R_jawnie(rhoR))
    RT = np.real(R_jawnie(PT_A_jawnie(rhoR)))
    dG3 = np.real(np.sum(np.linalg.eigvals(R) ** 3) - np.sum(np.linalg.eigvals(RT) ** 3))
    if najlepszy is None or abs(dG3) > abs(najlepszy[0]):
        najlepszy = (dG3, rhoR.copy())
print(f"20000 random REAL states SEPARABLE (explicit product decomposition):")
print(f"  largest |delta G_3| = {abs(najlepszy[0]):.6e}")
print(f"  (Horodecki a=0.5, i.e. entangled state, has |delta G_3| = 6.0e-3 -- Table S, SI l.415)")
print(f"  ratio false_alarm / Horodecki_signal = {abs(najlepszy[0])/6.0e-3:.1f}x")
np.save("counterexample_max_dG3.npy", najlepszy[1])
