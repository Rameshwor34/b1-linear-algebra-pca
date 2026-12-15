"""LU factorisation with partial pivoting: ``PA = LU`` (spec §03, §13).

Gaussian elimination with row pivoting, vectorised as rank-1 updates
(``A[k+1:, k+1:] -= outer(l, u)``) per the pitfall note in spec §15.
Cost: ``(2/3) n^3`` flops.  LAPACK's ``dgetrf`` is the oracle in tests.
"""

from __future__ import annotations

import numpy as np

from .utils import (
    SingularMatrixError,
    as_float_array,
    back_substitution,
    forward_substitution,
    permutation_sign,
)

__all__ = [
    "determinant",
    "growth_factor",
    "inverse",
    "lu_det",
    "lu_factor",
    "lu_inverse",
    "lu_solve",
    "solve",
    "wilkinson_growth_matrix",
]


def _validate_square(A, name="A"):
    A = as_float_array(A, name=name, ndim=2)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"{name} must be square, got shape {A.shape}")
    return A


def lu_factor(A, pivoting=True):
    """Factor ``A`` as ``P, L, U`` with ``P @ A == L @ U``.

    Parameters
    ----------
    A : (n, n) array_like
    pivoting : bool, default True
        Partial (row) pivoting: at step ``k`` swap in the row with the
        largest ``|A[i, k]|`` for ``i >= k``.  ``pivoting=False`` runs plain
        Gaussian elimination (kept for the Wilkinson growth-factor study,
        experiment E3).

    Returns
    -------
    P : (n, n) permutation matrix, L : unit lower-triangular, U : upper-triangular

    Raises
    ------
    SingularMatrixError
        If an exact zero pivot is encountered.
    """
    A = _validate_square(A)
    n = A.shape[0]
    LU = A.copy()
    P = np.eye(n)
    if n == 0:
        return P, np.empty((0, 0)), np.empty((0, 0))
    for k in range(n - 1):
        if pivoting:
            p = k + int(np.argmax(np.abs(LU[k:, k])))
            if p != k:
                LU[[k, p], :] = LU[[p, k], :]
                P[[k, p], :] = P[[p, k], :]
        pivot = LU[k, k]
        if pivot == 0.0:
            raise SingularMatrixError(
                f"LU factorisation: zero pivot at step {k}",
                iterations=k,
                residual=float(abs(pivot)),
            )
        LU[k + 1 :, k] /= pivot
        LU[k + 1 :, k + 1 :] -= np.outer(LU[k + 1 :, k], LU[k, k + 1 :])
    if LU[n - 1, n - 1] == 0.0:
        raise SingularMatrixError(
            "LU factorisation: zero final pivot (matrix is singular)",
            iterations=n - 1,
            residual=0.0,
        )
    L = np.tril(LU, -1) + np.eye(n)
    U = np.triu(LU)
    return P, L, U


def lu_solve(P, L, U, b):
    """Solve ``A x = b`` from the factorisation ``PA = LU``."""
    P = as_float_array(P, name="P", ndim=2)
    L = as_float_array(L, name="L", ndim=2)
    U = as_float_array(U, name="U", ndim=2)
    b = as_float_array(b, name="b")
    n = U.shape[0]
    if b.ndim == 1:
        if b.shape[0] != n:
            raise ValueError(f"b has length {b.shape[0]}, expected {n}")
        Pb = P @ b
        y = forward_substitution(L, Pb)
        return back_substitution(U, y)
    if b.ndim != 2 or b.shape[0] != n:
        raise ValueError(f"b must have shape ({n},) or ({n}, k), got {b.shape}")
    Pb = P @ b
    y = forward_substitution(L, Pb)
    return back_substitution(U, y)


def solve(A, b, pivoting=True):
    """Solve ``A x = b`` via LU with partial pivoting (reference oracle in tests)."""
    A = _validate_square(A)
    P, L, U = lu_factor(A, pivoting=pivoting)
    return lu_solve(P, L, U, b)


def lu_det(P, L, U):
    """Determinant from ``PA = LU``: ``det(A) = det(P) * prod(diag(U))`` (L is unit)."""
    sign = permutation_sign(P)
    return float(sign * np.prod(np.diag(U)))


def determinant(A):
    """``det(A)`` via LU with partial pivoting."""
    A = _validate_square(A)
    if A.shape[0] == 0:
        return 1.0
    P, L, U = lu_factor(A, pivoting=True)
    return lu_det(P, L, U)


def lu_inverse(P, L, U):
    """Inverse from the factorisation: solve against the identity columns."""
    n = U.shape[0]
    return lu_solve(P, L, U, np.eye(n))


def inverse(A):
    """``A^{-1}`` via LU (column-by-column through the triangular solves)."""
    A = _validate_square(A)
    if A.shape[0] == 0:
        return np.empty((0, 0))
    P, L, U = lu_factor(A, pivoting=True)
    return lu_inverse(P, L, U)


def growth_factor(A, pivoting=True):
    """Wilkinson growth factor ``max|U| / max|A|`` for the elimination of ``A``."""
    A = _validate_square(A)
    scale = float(np.max(np.abs(A))) if A.size else 0.0
    if scale == 0.0:
        raise SingularMatrixError("growth factor undefined for the zero matrix", residual=0.0)
    _, _, U = lu_factor(A, pivoting=pivoting)
    return float(np.max(np.abs(U)) / scale)


def wilkinson_growth_matrix(n):
    """Classic Wilkinson matrix whose growth factor without pivoting is ``2**(n-1)``.

    Ones on the diagonal, ``-1`` below the diagonal, and ones in the last
    column.  Used in experiment E3 (spec §03/§08).
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    A = np.eye(n)
    for i in range(1, n):
        A[i, :i] = -1.0
    A[:, n - 1] = 1.0
    return A
