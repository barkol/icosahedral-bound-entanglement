"""Additional adversarial claims detected while reading the text.
I1. Are G_k and D_k truly state functions (local invariants)?
I2. SI l.99/926: "Bound entangled states have nearly Hermitian realignment
    matrices (D_k ~ 0); separable states exhibit substantial non-Hermiticity."
I3. SI l.107: "By Cauchy-Schwarz these ratios satisfy >= 1" - so for G_k as well?
I4. SI l.99: "For Hermitian (or normal) matrices eigenvalues equal singular
    values (up to sign), so D_k ~ 0."
I5. SI l.83: Sigma_2 = Tr[R^dag R] = Tr[rho^2] = I_2 = mu_2.
"""
import numpy as np
from scipy import linalg
from common import (realign, ptrans_A, chessboard, tiles, horodecki,
                     sep_losowy, log_do)

log = log_do("i_additional.log")
rng = np.random.default_rng(606)
S1 = lambda R: float(np.sum(linalg.svdvals(R)))


def Sig(rho, k):
    return float(np.sum(linalg.svdvals(realign(rho, 3, 3)) ** k))


def G(rho, k):
    return float(np.real(np.sum(linalg.eigvals(realign(rho, 3, 3)) ** k)))


def haar(d, rng):
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


log("### I1. Are G_k, D_k local invariants (state functions)?")
log("  Test: rho -> (U_A (x) U_B) rho (U_A (x) U_B)^dag, U Haara.")
log("  state | spread Sigma_1 | spread G_1 | spread D_2 | spread G_2")
for nz, rho in [("chess(1,1,2,1,1,3)", chessboard(1, 1, 2, 1, 1, 3)),
                ("Horodecki a=0.5", horodecki(0.5).astype(complex)),
                ("Tiles", tiles().astype(complex)),
                ("random sep", sep_losowy(rng, 3, 3, N=6))]:
    s1, g1, d2, g2 = [], [], [], []
    for _ in range(60):
        U = np.kron(haar(3, rng), haar(3, rng))
        r = U @ rho @ U.conj().T
        s1.append(Sig(r, 1)); g1.append(G(r, 1))
        d2.append(Sig(r, 2) - G(r, 2)); g2.append(G(r, 2))
    f = lambda a: f"{min(a):.6f}..{max(a):.6f} (rozrzut {max(a)-min(a):.2e})"
    log(f"  {nz:20s} Sigma_1 {f(s1)}")
    log(f"  {'':20s} G_1     {f(g1)}")
    log(f"  {'':20s} G_2     {f(g2)}")
    log(f"  {'':20s} D_2     {f(d2)}")
log("  => Sigma_k are local invariants; G_k and D_k ARE NOT.")
log("     G_k, D_k depend on the choice of local basis, so they are not state magnitudes")
log("     physical state. The work treats D_k as a state property (main l.115,")
log("     SI l.99, l.174, l.926) and builds a 'detection channel' on them (SI Def. channels).")
log("     For a separable state, a local basis change can arbitrarily alter D_2,")
log("     therefore no inequality of type 'D_2 > 0 => separable' can be a witness.")

log("")
log("  Check: are G_k invariant under actual rotations O_A (x) O_B?")
for nz, rho in [("chess", chessboard(1, 1, 2, 1, 1, 3)), ("Horodecki 0.5", horodecki(0.5))]:
    g1 = []
    for _ in range(60):
        def orth():
            q, r = np.linalg.qr(rng.normal(size=(3, 3)))
            return q * np.sign(np.diag(r))
        O = np.kron(orth(), orth())
        g1.append(G(O @ rho @ O.T, 1))
    log(f"   {nz:16s}: G_1 spread at O(x)O = {max(g1)-min(g1):.3e}")

log("")
log("### I2. 'BE have D_k ~ 0, separable have significant non-Hermitian' (SI l.926, l.520)")
log("  D_1 and D_2 for BE families and for separable states:")
for nz, rho in [("chess(1,1,2,1,1,3)", chessboard(1, 1, 2, 1, 1, 3)),
                ("chess(2,1,4,4,3,3)", chessboard(2, 1, 4, 4, 3, 3)),
                ("Horodecki a=0.1", horodecki(0.1)),
                ("Horodecki a=0.5", horodecki(0.5)),
                ("Tiles", tiles())]:
    log(f"   {nz:20s}: D_1 = {Sig(rho,1)-G(rho,1):.6f}  D_2 = {Sig(rho,2)-G(rho,2):.6f}")
d1s, d2s = [], []
for _ in range(2000):
    r = sep_losowy(rng, 3, 3, N=int(rng.integers(2, 20)))
    d1s.append(Sig(r, 1) - G(r, 1)); d2s.append(Sig(r, 2) - G(r, 2))
log(f"   2000 separable: D_1 min {min(d1s):.4f} median {np.median(d1s):.4f} max {max(d1s):.4f}")
log(f"   2000 separable: D_2 min {min(d2s):.6f} median {np.median(d2s):.6f} max {max(d2s):.6f}")
log("   => Tiles has D_1 = 0.84, i.e. MORE than typical separable state.")
log("      SI statement l.926 contradicts main l.115 ('Separable states populate")
log("      the whole interval D_2 in [0,1]') and from its own SI Table (D_2(Tiles)=0.125).")

log("")
log("### I3. SI l.107: 'By the Cauchy-Schwarz inequality, these ratios satisfy >= 1'")
log("  Sigma_2 Sigma_6 / Sigma_4^2 >= 1 : prawda (C-S na sigma_i > 0).")
log("  G_2 G_6 / G_4^2 >= 1 : G_k can be negative / complex, so NO.")
zle = 0
mn = 1e9
for _ in range(3000):
    r = sep_losowy(rng, 3, 3, N=int(rng.integers(2, 12)))
    g2, g4, g6 = G(r, 2), G(r, 4), G(r, 6)
    if abs(g4) > 1e-12:
        v = g2 * g6 / g4 ** 2
        mn = min(mn, v)
        if v < 1 - 1e-9:
            zle += 1
log(f"   3000 separable states: G_2 G_6 / G_4^2 < 1 in {zle} cases, min = {mn:.6f}")
zle2 = 0
mn2 = 1e9
for _ in range(2000):
    X = rng.normal(size=(9, 9)) + 1j * rng.normal(size=(9, 9))
    r = X @ X.conj().T; r /= np.trace(r).real
    g2, g4, g6 = G(r, 2), G(r, 4), G(r, 6)
    if abs(g4) > 1e-12:
        v = g2 * g6 / g4 ** 2
        mn2 = min(mn2, v); zle2 += (v < 1 - 1e-9)
log(f"   2000 random states: G_2 G_6 / G_4^2 < 1 in {zle2} cases, min = {mn2:.6f}")
log("   => SI statement l.107 is false for the version with G_k.")

log("")
log("### I4. SI l.99: 'For Hermitian (or normal) matrices, eigenvalues equal singular")
log("        values (up to sign), so D_k ~ 0.'")
log("  For a normal matrix sigma_i = |lambda_i|, thus Sigma_k = sum |l|^k,")
log("  and G_k = Re sum l^k. Equal only when the spectrum is NON-DEGENERATE and real.")
log("  Counterexample: R Hermitian with negative eigenvalue.")
A = np.diag([0.5, -0.3, 0.2] + [0.0] * 6)
log(f"   R = diag(0.5,-0.3,0.2,0...): Sigma_1 = {np.sum(np.abs(np.diag(A))):.4f}, "
    f"G_1 = {np.sum(np.diag(A)):.4f}, D_1 = {np.sum(np.abs(np.diag(A)))-np.sum(np.diag(A)):.4f}")
log("   => D_1 = 0.6, the matrix is Hermitian. The statement requires a 'positively half-rectified'.")

log("")
log("### I5. SI l.83: Sigma_2 = Tr[R^dag R] = Tr[rho^2] = I_2 = mu_2")
mx = 0.0
for _ in range(300):
    X = rng.normal(size=(9, 9)) + 1j * rng.normal(size=(9, 9))
    r = X @ X.conj().T; r /= np.trace(r).real
    mx = max(mx, abs(Sig(r, 2) - np.real(np.trace(r @ r))))
log(f"   300 random positions: max |Sigma_2 - I_2| = {mx:.3e}   => CONFIRMED")
log("=== end ===")
