"""CONTRAPOSITIVE TO THEOREM 2 IN EXACT ARITHMETIC (sympy, rational Gaussian numbers).
No floating-point uncertainties: rho has rational entries, R_- has rational entries, Tr[R_-^3] is a non-zero rational number.
"""
import sympy as sp
import itertools

d = 3
D = 9
I = sp.I


def stan_z_par(pary):
    """pairs = [(weight, a, b)], a,b are Gauss vectors. Returns rho = sum w/2 (|ab><ab| + |a*b*><a*b*|),
    normalized. Each |a> is normalized by <a|a> (square of norm, rational)."""
    rho = sp.zeros(D, D)
    opis = []
    for w, a, b in pary:
        a = sp.Matrix(a); b = sp.Matrix(b)
        na = sp.simplify((a.H * a)[0]); nb = sp.simplify((b.H * b)[0])
        for (aa, bb) in [(a, b), (a.conjugate(), b.conjugate())]:
            v = sp.Matrix([aa[i] * bb[j] for i in range(d) for j in range(d)])
            rho += sp.Rational(1, 2) * w * (v * v.H) / (na * nb)
            opis.append((sp.Rational(1, 2) * w, list(aa), list(bb)))
    return sp.simplify(rho), opis


def R_sym(rho):
    R = sp.zeros(D, D)
    for i in range(d):
        for k in range(d):
            for j in range(d):
                for l in range(d):
                    R[i * d + k, j * d + l] = rho[i * d + j, k * d + l]
    return R


def Ba_sym():
    kol = []
    for i in range(d):
        for k in range(i + 1, d):
            v = sp.zeros(D, 1)
            v[i * d + k] = 1
            v[k * d + i] = -1
            kol.append(v)
    return sp.Matrix.hstack(*kol)   # without 1/sqrt2: scales R_- by 1/2 -> Tr scales, sign unchanged


# searching for the simplest example with Tr[R_-^3] != 0
kandydaci = []
male = [sp.Matrix([1, I, 0]), sp.Matrix([1, 0, I]), sp.Matrix([1, I, 1]),
        sp.Matrix([1, 1 + I, 0]), sp.Matrix([0, 1, I]), sp.Matrix([1, I, I]),
        sp.Matrix([1, 2 * I, 1]), sp.Matrix([1, I, 2])]

print("Searching for the simplest exact counterexample (N=2 paired states)...")
znaleziony = None
for a1, b1, a2, b2 in itertools.product(male, repeat=4):
    pary = [(sp.Rational(1, 2), a1, b1), (sp.Rational(1, 2), a2, b2)]
    try:
        rho, opis = stan_z_par(pary)
    except Exception:
        continue
    # is it real?
    if sp.simplify(rho - rho.conjugate()) != sp.zeros(D, D):
        continue
    R = R_sym(rho)
    Ba = Ba_sym()
    Rm = sp.simplify(Ba.T * R * Ba) / 2      # /2 z normalizacji bazy
    t3 = sp.simplify(sp.trace(Rm ** 3))
    if t3 != 0:
        znaleziony = (a1, b1, a2, b2, rho, R, Rm, t3, opis)
        break

if znaleziony is None:
    print("not found in this family")
    raise SystemExit

a1, b1, a2, b2, rho, R, Rm, t3, opis = znaleziony
print()
print("=" * 78)
print("EXACT COUNTEREXAMPLE TO THEOREM 2 WORK II")
print("=" * 78)
print(f"rho = 1/4 * [ |a1 b1><a1 b1| + |a1* b1*><a1* b1*| + |a2 b2><a2 b2| + |a2* b2*><a2* b2*| ]")
print(f"  a1 = {list(a1)}   b1 = {list(b1)}")
print(f"  a2 = {list(a2)}   b2 = {list(b2)}")
print("  (vectors normalized; weights 1/4 each)")
print()
print("State is SEPARABLE by construction: explicit mixture of 4 product states.")
print()
print("rho (exact):")
sp.pprint(rho)
print()
print(f"  rho = rho*  (rzeczywisty):        {sp.simplify(rho - rho.conjugate()) == sp.zeros(D,D)}")
print(f"  rho = rho^dag (hermitowski):      {sp.simplify(rho - rho.H) == sp.zeros(D,D)}")
print(f"  Tr rho = {sp.simplify(sp.trace(rho))}")
ev = sp.Matrix(rho).eigenvals()
print(f"  eigenvalues of rho: {[ (sp.nsimplify(k), v) for k,v in ev.items() ]}")
print(f"  all >= 0:  {all(sp.simplify(sp.re(k)) >= 0 for k in ev)}")
print()
print("R_- (sector P-antisymmetric realignment), EXACT:")
sp.pprint(Rm)
print()
print(f"  ||R_-||_F^2 = {sp.simplify((Rm.T*Rm).trace())}    <<<  TEZA SI: R_- = 0")
print(f"  Tr[R_-^1]   = {sp.simplify(sp.trace(Rm))}")
print(f"  Tr[R_-^3]   = {t3}    (= {sp.nsimplify(t3)} = {float(t3):.6e})")
print(f"  delta G_3   = 2*Tr[R_-^3] = {sp.simplify(2*t3)} = {float(2*t3):.6e}")
print()
print("WNIOSEK:")
print("  1. Theorem 2 of the article ('For every real separable state, R_- = 0') is FALSE.")
print("  2. Witness from Theorem 2 ('If a real state has delta G_k != 0 for some odd k,")
print("     it is entangled') gives FALSE ALARM on the above separable state.")
