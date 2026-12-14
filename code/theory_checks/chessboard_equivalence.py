"""Check of Eq. (OAOB) of the Methods ("Equivalent forms of the state"): the local orthogonal matrices O_A, O_B map rho_ico
onto the chessboard state with (a, b, c, d, m, n) = (1, -1, 2, 2, 1, 1).  numpy only.
    python code/theory_checks/chessboard_equivalence.py   ->   code/theory_checks/out/chessboard_equivalence.json"""
import json, os
import numpy as np
phi = (1 + 5 ** 0.5) / 2
V = np.array([[0, 1, phi], [0, -1, phi], [1, phi, 0], [-1, phi, 0], [phi, 0, 1], [phi, 0, -1]]); V /= np.linalg.norm(V, axis=1)[:, None]
SIGMA = [0, 1, 4, 5, 3, 2]
PK = 5 / 6 * sum(np.outer(np.kron(V[k], V[SIGMA[k]]), np.kron(V[k], V[SIGMA[k]])) for k in range(6))
rho_ico = (np.eye(9) - PK) / 4
a, b, c, d, m, n = 1, -1, 2, 2, 1, 1; s, t = a * c / n, a * d / m
def ket(**amp):
    v = np.zeros(9)
    for k, x in amp.items(): v[3 * int(k[1]) + int(k[2])] = x
    return v
vs = [ket(k00=m, k02=s, k11=n), ket(k01=a, k10=b, k12=c), ket(k00=n, k11=-m, k20=t), ket(k01=b, k10=-a, k21=d)]
rho_chess = sum(np.outer(v, v) for v in vs); rho_chess /= np.trace(rho_chess)
u, w = phi / np.sqrt(1 + phi ** 2), 1 / np.sqrt(1 + phi ** 2)
OA = np.array([[-u, -w, 0], [0, 0, -1], [-w, u, 0]]); OB = np.array([[w, 0, u], [0, -1, 0], [-u, 0, w]])
O = np.kron(OA, OB); res = O @ rho_ico @ O.T - rho_chess
ptA = lambda r: r.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(9, 9)
R = lambda r: r.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)
out = {"O_A orthogonal": bool(np.allclose(OA @ OA.T, np.eye(3))), "O_B orthogonal": bool(np.allclose(OB @ OB.T, np.eye(3))),
       "max |(O_A x O_B) rho_ico (O_A x O_B)^T - rho_chess|": float(np.abs(res).max()),
       "max |rho_chess^{T_A} - rho_chess|": float(np.abs(ptA(rho_chess) - rho_chess).max()),
       "spectrum of rho_chess": np.round(np.linalg.eigvalsh(rho_chess), 12).tolist(),
       "singular values of R(rho_chess)": np.round(np.linalg.svd(R(rho_chess), compute_uv=False), 12).tolist()}
assert out["max |(O_A x O_B) rho_ico (O_A x O_B)^T - rho_chess|"] < 1e-12
o = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(o, exist_ok=True)
json.dump(out, open(os.path.join(o, "chessboard_equivalence.json"), "w"), indent=1); print(json.dumps(out, indent=1))
