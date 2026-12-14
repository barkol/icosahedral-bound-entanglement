"""
Shared quantum operations used across the project.

These functions are extracted from multiple modules where they were duplicated
(analysis scripts, classifiers, validation, tests). Import from here instead
of reimplementing.

Usage:
    from grobner_negativity_chirality.common.quantum_ops import (
        partial_transpose, realignment, compute_Sk, compute_Gk,
        is_ppt, negativity
    )
"""

import numpy as np
from scipy import linalg


def partial_transpose(rho, dA, dB):
    """Partial transpose w.r.t. subsystem B.

    Parameters
    ----------
    rho : ndarray, shape (dA*dB, dA*dB)
        Density matrix of bipartite system.
    dA, dB : int
        Dimensions of subsystems A and B.

    Returns
    -------
    ndarray, shape (dA*dB, dA*dB)
        Partially transposed density matrix.
    """
    return rho.reshape(dA, dB, dA, dB).transpose(0, 3, 2, 1).reshape(dA * dB, dA * dB)


def realignment(rho, dA, dB):
    """Compute realignment (reshuffling) matrix R(rho).

    Parameters
    ----------
    rho : ndarray, shape (dA*dB, dA*dB)
        Density matrix.
    dA, dB : int
        Dimensions of subsystems A and B.

    Returns
    -------
    ndarray, shape (dA**2, dB**2)
        Realignment matrix.
    """
    return rho.reshape(dA, dB, dA, dB).transpose(0, 2, 1, 3).reshape(dA**2, dB**2)


def compute_Sk(R, k):
    """Singular value moment S_k = sum(sigma_i^k).

    Parameters
    ----------
    R : ndarray
        Matrix (typically the realignment matrix).
    k : int or float
        Power of singular values.

    Returns
    -------
    float
        Sum of singular values raised to power k.
    """
    return np.sum(linalg.svdvals(R) ** k)


def compute_Gk(R, k):
    """Eigenvalue moment G_k = Re(Tr[R^k]).

    Only defined for square matrices.

    Parameters
    ----------
    R : ndarray
        Square matrix.
    k : int
        Power.

    Returns
    -------
    float or None
        Re(Tr[R^k]), or None if R is not square.
    """
    if R.shape[0] != R.shape[1]:
        return None
    return np.real(np.trace(np.linalg.matrix_power(R, k)))


def is_ppt(rho, dA, dB, tol=1e-10):
    """Check if state satisfies PPT (positive partial transpose) criterion.

    Parameters
    ----------
    rho : ndarray
        Density matrix.
    dA, dB : int
        Subsystem dimensions.
    tol : float
        Numerical tolerance for eigenvalue check.

    Returns
    -------
    bool
        True if all eigenvalues of partial transpose are >= -tol.
    """
    return np.min(linalg.eigvalsh(partial_transpose(rho, dA, dB))) >= -tol


def negativity(rho, dA, dB):
    """Compute entanglement negativity N = (||rho^{T_B}||_1 - 1) / 2.

    Parameters
    ----------
    rho : ndarray
        Density matrix.
    dA, dB : int
        Subsystem dimensions.

    Returns
    -------
    float
        Negativity (0 for separable/PPT states, >0 for NPT entangled).
    """
    eigs = linalg.eigvalsh(partial_transpose(rho, dA, dB))
    return (np.sum(np.abs(eigs)) - 1) / 2
