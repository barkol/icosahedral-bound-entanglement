"""
Shared quantum state generators used across the project.

Provides functions for generating random density matrices, separable states,
and well-known entangled state families (Horodecki, TILES UPB).

Usage:
    from grobner_negativity_chirality.common.state_generators import (
        random_density_matrix, random_separable, horodecki_3x3, tiles_3x3_upb
    )
"""

import numpy as np


def random_density_matrix(dim, rng=None):
    """Generate random density matrix via Ginibre ensemble (G @ G†).

    Guaranteed properties: Hermitian, positive semidefinite, trace one.

    Parameters
    ----------
    dim : int
        Hilbert space dimension.
    rng : numpy.random.Generator or None
        Random number generator. If None, uses default.

    Returns
    -------
    ndarray, shape (dim, dim)
        Random density matrix.
    """
    if rng is None:
        rng = np.random.default_rng()
    G = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    rho = G @ G.conj().T
    rho = (rho + rho.conj().T) / 2  # ensure exact Hermiticity
    return rho / np.trace(rho)


def random_separable(dA, dB, n_terms=5, rng=None):
    """Random separable state as mixture of product states.

    Parameters
    ----------
    dA, dB : int
        Subsystem dimensions.
    n_terms : int
        Number of product state terms in the mixture.
    rng : numpy.random.Generator or None
        Random number generator.

    Returns
    -------
    ndarray, shape (dA*dB, dA*dB)
        Random separable density matrix.
    """
    if rng is None:
        rng = np.random.default_rng()
    rho = np.zeros((dA * dB, dA * dB), dtype=complex)
    weights = rng.dirichlet(np.ones(n_terms))
    for w in weights:
        psi_A = rng.standard_normal(dA) + 1j * rng.standard_normal(dA)
        psi_A /= np.linalg.norm(psi_A)
        psi_B = rng.standard_normal(dB) + 1j * rng.standard_normal(dB)
        psi_B /= np.linalg.norm(psi_B)
        psi = np.kron(psi_A, psi_B)
        rho += w * np.outer(psi, psi.conj())
    return rho


def horodecki_3x3(a):
    """Horodecki 3x3 bound entangled state family.

    PPT but entangled for 0 < a < 1. This is the canonical example of
    bound entanglement in 3x3 systems.

    Reference: Horodecki, P. (1997). Separability criterion and inseparable
    mixed states with positive partial transposition. Phys. Lett. A, 232, 333.

    Parameters
    ----------
    a : float
        Parameter in (0, 1).

    Returns
    -------
    ndarray, shape (9, 9)
        Horodecki state density matrix (PPT, entangled).
    """
    M = np.zeros((9, 9), dtype=complex)
    # Diagonal: first 6 entries = a, last 3 = (1+a)/2
    for i in [0, 1, 2, 3, 4, 5, 7]:
        M[i, i] = a
    M[6, 6] = (1 + a) / 2
    M[8, 8] = (1 + a) / 2
    # Off-diagonal: cyclic structure
    M[0, 4] = M[4, 0] = a
    M[0, 8] = M[8, 0] = a
    M[4, 8] = M[8, 4] = a
    # The key off-diagonal that makes it entangled despite PPT
    M[6, 8] = M[8, 6] = np.sqrt(1 - a**2) / 2
    return M / (8 * a + 1)


def tiles_3x3_upb():
    """TILES unextendible product basis for 3x3 systems.

    Returns
    -------
    list of ndarray
        Five UPB state vectors in C^9.
    """
    dim = 9
    upb_states = []

    psi1 = np.zeros(dim, dtype=complex)
    psi1[0] = 1 / np.sqrt(2)
    psi1[1] = -1 / np.sqrt(2)
    upb_states.append(psi1)

    psi2 = np.zeros(dim, dtype=complex)
    psi2[7] = 1 / np.sqrt(2)
    psi2[8] = -1 / np.sqrt(2)
    upb_states.append(psi2)

    psi3 = np.zeros(dim, dtype=complex)
    psi3[2] = 1 / np.sqrt(2)
    psi3[5] = -1 / np.sqrt(2)
    upb_states.append(psi3)

    psi4 = np.zeros(dim, dtype=complex)
    psi4[3] = 1 / np.sqrt(2)
    psi4[6] = -1 / np.sqrt(2)
    upb_states.append(psi4)

    psi5 = np.ones(dim, dtype=complex) / 3.0
    upb_states.append(psi5)

    return upb_states


def tiles_3x3_be_state():
    """Construct the TILES bound entangled state from UPB complement.

    Returns
    -------
    ndarray, shape (9, 9)
        Bound entangled state rho = (I - P_UPB) / (9 - 5).
    """
    upb = tiles_3x3_upb()
    P_upb = sum(np.outer(psi, psi.conj()) for psi in upb)
    rho = (np.eye(9) - P_upb) / 4
    return rho


def chessboard_3x3(a, b, c, d_param, m, n):
    """Bruss-Peres chessboard state for 3x3 system.

    Rank-4, PPT, entangled iff m*n != a*b (generically).

    Parameters
    ----------
    a, b, c, d_param, m, n : complex
        Construction parameters.

    Returns
    -------
    ndarray, shape (9, 9)
        Normalized chessboard density matrix.
    """
    s = a * np.conj(c) / np.conj(n)
    t = a * d_param / m
    vs = [
        np.array([m, 0, s, 0, n, 0, 0, 0, 0], dtype=complex),
        np.array([0, a, 0, b, 0, c, 0, 0, 0], dtype=complex),
        np.array([np.conj(n), 0, 0, 0, -np.conj(m), 0, t, 0, 0], dtype=complex),
        np.array([0, np.conj(b), 0, -np.conj(a), 0, 0, 0, d_param, 0], dtype=complex),
    ]
    rho = sum(np.outer(v, v.conj()) for v in vs)
    tr = np.trace(rho)
    return rho / tr if abs(tr) > 1e-15 else rho


def maximally_entangled(d):
    """Maximally entangled state |Phi+> in d x d system.

    Parameters
    ----------
    d : int
        Local dimension.

    Returns
    -------
    ndarray, shape (d**2, d**2)
        Density matrix |Phi+><Phi+|.
    """
    psi = np.zeros(d * d, dtype=complex)
    for i in range(d):
        psi[i * d + i] = 1 / np.sqrt(d)
    return np.outer(psi, psi.conj())
