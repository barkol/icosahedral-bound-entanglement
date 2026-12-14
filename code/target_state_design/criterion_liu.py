"""Liu criterion and others (PRL 129, 260501 (2022), vol. C76): correlation matrix M = R(rho) - vec(rho_A) vec(rho_B)^T,
E = sqrt(S2(M)^3 / S4(M)) <= ||M||_1 <= sqrt((1 - Tr rho_A^2)(1 - Tr rho_B^2)) for separable settings.
S2(M), S4(M) expanded into continuous contractions (each = one destructive circuit with Bell measurements):
  S2R (2 copies), S4R (4), t1 = a^T R b (3), t2 = a^T R R^T R b (5), t3 = b^T R^T R b (4), t4 = a^T R R^T a (4), PA, PB (2)."""
import numpy as np

NAMES = ["S2R", "S4R", "t1", "t2", "t3", "t4", "PA", "PB"]
COPIES = dict(S2R=2, S4R=4, t1=3, t2=5, t3=4, t4=4, PA=2, PB=2)


def terms(r, dA=3, dB=3):
    from states import realign
    R = realign(r, dA, dB).real
    r4 = r.reshape(dA, dB, dA, dB)
    a = np.einsum("ijkj->ik", r4).real.reshape(-1)
    b = np.einsum("ijil->jl", r4).real.reshape(-1)
    return dict(S2R=np.trace(R @ R.T), S4R=np.trace(R @ R.T @ R @ R.T), t1=a @ R @ b, t2=a @ R @ R.T @ R @ b,
                t3=b @ R.T @ R @ b, t4=a @ R @ R.T @ a, PA=a @ a, PB=b @ b)


def S2S4(T):
    S2 = T["S2R"] - 2 * T["t1"] + T["PA"] * T["PB"]
    S4 = (T["S4R"] - 4 * T["t2"] + 2 * T["t1"] ** 2 + 2 * T["PA"] * T["t3"] + 2 * T["PB"] * T["t4"]
          - 4 * T["PA"] * T["PB"] * T["t1"] + (T["PA"] * T["PB"]) ** 2)
    return S2, S4


def margin(T):
    S2, S4 = S2S4(T)
    return np.sqrt(S2 ** 3 / S4) - np.sqrt((1 - T["PA"]) * (1 - T["PB"]))


def check(r):
    from states import realign
    T = terms(r)
    R = realign(r, 3, 3).real
    a = np.einsum("ijkj->ik", r.reshape(3, 3, 3, 3)).reshape(-1); b = np.einsum("ijil->jl", r.reshape(3, 3, 3, 3)).reshape(-1)
    M = R - np.outer(a, b).real
    s = np.linalg.svd(M, compute_uv=False)
    S2, S4 = S2S4(T)
    assert abs(S2 - (s ** 2).sum()) < 1e-12 and abs(S4 - (s ** 4).sum()) < 1e-12
    return s
