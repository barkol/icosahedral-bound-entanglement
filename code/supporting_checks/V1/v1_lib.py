"""V1 adversarial verifier: shared library written from the manuscript definitions (no author code)."""
import numpy as np

d = 3


def realign(rho, d=3):
    # R_{(i,k),(j,l)} = rho_{(i,j),(k,l)}
    t = rho.reshape(d, d, d, d)  # i j k l  (rho_{(i,j),(k,l)})
    return t.transpose(0, 2, 1, 3).reshape(d * d, d * d)


def pt_A(rho, d=3):
    t = rho.reshape(d, d, d, d)
    return t.transpose(2, 1, 0, 3).reshape(d * d, d * d)


def pt_B(rho, d=3):
    t = rho.reshape(d, d, d, d)
    return t.transpose(0, 3, 2, 1).reshape(d * d, d * d)


def G(rho, k):
    R = realign(rho)
    return np.real(np.trace(np.linalg.matrix_power(R, k)))


def dG(rho, k):
    return G(rho, k) - G(pt_A(rho), k)


def swapP(d=3):
    P = np.zeros((d * d, d * d))
    for i in range(d):
        for k in range(d):
            P[k * d + i, i * d + k] = 1
    return P


def Rminus(rho, d=3):
    R = realign(rho)
    P = swapP(d)
    Pm = (np.eye(d * d) - P) / 2
    return Pm @ R @ Pm


def chessboard(a, b, c, dd, m, n):
    s = a * c / n
    t = a * dd / m
    V = [np.array([[m, 0, s], [0, n, 0], [0, 0, 0]]),
         np.array([[0, a, 0], [b, 0, c], [0, 0, 0]]),
         np.array([[n, 0, 0], [0, -m, 0], [t, 0, 0]]),
         np.array([[0, b, 0], [-a, 0, 0], [0, dd, 0]])]
    rho = sum(np.outer(v.reshape(-1), v.reshape(-1).conj()) for v in V)
    return rho / np.trace(rho)


def upb_state(vecs):
    P = sum(np.outer(v, v.conj()) for v in vecs)
    rho = np.eye(9) - P
    return rho / np.trace(rho)


def tiles():
    e = np.eye(3)
    s = lambda x, y, sg=1: (x + sg * y) / np.sqrt(2)
    vs = [np.kron(e[0], s(e[0], e[1], -1)), np.kron(s(e[0], e[1], -1), e[2]),
          np.kron(e[2], s(e[1], e[2], -1)), np.kron(s(e[1], e[2], -1), e[0]),
          np.kron((e[0] + e[1] + e[2]) / np.sqrt(3), (e[0] + e[1] + e[2]) / np.sqrt(3))]
    return upb_state(vs)


def rand_product(rng, real=False):
    def v():
        x = rng.normal(size=3) + (0 if real else 1j * rng.normal(size=3))
        return x / np.linalg.norm(x)
    return np.kron(v(), v())
