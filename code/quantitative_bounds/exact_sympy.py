"""Exact (symbolic) proof: (1/10) sum_j |d_j d_tau(j)><.| = (1-1/5) rho_ico + (1/5) I/9, with rho_ico = (I - P_K)/4.
P_K is constructed symbolically from 6 diagonal products of the icosahedron (Gram-Schmidt in Q(sqrt5))."""
import json, sympy as sp
phi = (1 + sp.sqrt(5)) / 2
V = [sp.Matrix(v) for v in [(0, 1, phi), (0, -1, phi), (1, phi, 0), (-1, phi, 0), (phi, 0, 1), (phi, 0, -1)]]
sig = (0, 1, 4, 5, 3, 2)
cols = [sp.Matrix(sp.kronecker_product(V[i], V[sig[i]])) for i in range(6)]
M = sp.Matrix.hstack(*cols)
# projection onto column space: M (M^T M)^+ M^T ; rank 5 -> choose 5 independent columns
B = sp.Matrix.hstack(*cols[:5])
assert sp.simplify(B.rank()) == 5 and M.rank() == 5
PK = sp.simplify(B * (B.T * B).inv() * B.T)
rho = (sp.eye(9) - PK) / 4
D = [(1,1,1),(1,1,-1),(1,-1,1),(-1,1,1),(0,phi,1/phi),(0,phi,-1/phi),(1/phi,0,phi),(-1/phi,0,phi),(phi,1/phi,0),(phi,-1/phi,0)]
D = [sp.Matrix(v) / sp.sqrt(sum(x**2 for x in v)) for v in D]
tau = {0: 1, 1: 3, 2: 0, 3: 2, 4: 5, 5: 4, 6: 8, 7: 9, 8: 7, 9: 6}
S = sp.zeros(9, 9)
for j in range(10):
    S += sp.kronecker_product(D[j] * D[j].T, D[tau[j]] * D[tau[j]].T)
S = S / 10
diff = sp.simplify(S - (sp.Rational(4, 5) * rho + sp.eye(9) / 45))
ok = diff == sp.zeros(9, 9)
vals = {sp.nsimplify(sp.simplify((sp.kronecker_product(D[j], D[tau[j]]).T * PK * sp.kronecker_product(D[j], D[tau[j]]))[0])) for j in range(10)}
print("exact decomposition:", ok, " <ab|P_K|ab> =", vals, " Tr P_K =", sp.simplify(PK.trace()))
json.dump(dict(rozklad_dokladny=bool(ok), wartosci=[str(v) for v in vals]), open("data/exact_sympy.json", "w"))
