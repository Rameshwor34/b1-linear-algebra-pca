"""QR factorisations: classical/modified Gram--Schmidt, Householder, Givens.

``A = Q R`` with ``Q`` orthonormal and ``R`` upper-trapezoidal.
``mode="reduced"`` gives ``Q (m, k), R (k, n)``; ``mode="full"`` gives
``Q (m, m), R (m, n)`` where ``k = min(m, n)`` (LAPACK ``dgeqrf`` oracle).

Stability (experiment E2, spec §07): CGS loses orthogonality like
``kappa^2 * eps``, MGS like ``kappa * eps``, Householder stays at
``~eps`` independent of ``kappa`` -- Householder is the production default.
"""

from __future__ import annotations

import numpy as np

from .utils import (
    SingularMatrixError,
    apply_givens_left,
    apply_householder_left,
    as_float_array,
    back_substitution,
    givens_rotation,
    householder_vector,
    orthonormal_complement,
    vec_norm,
)

__all__ = [
    "least_squares",
    "qr",
    "qr_cgs",
    "qr_givens",
    "qr_householder",
    "qr_mgs",
]


def _validate_mode(mode):
    if mode not in ("reduced", "full"):
        raise ValueError(f"mode must be 'reduced' or 'full', got {mode!r}")
    return mode


def _finish(Q, R, mode):
    """Given reduced ``Q (m, k)`` and ``R (k, n)``, return the requested mode."""
    m = Q.shape[0]
    n = R.shape[1]
    k = Q.shape[1]
    if mode == "reduced":
        return Q.copy(), R.copy()
    if k < m:
        Q_full = np.hstack([Q, orthonormal_complement(Q, m)])
    else:
        Q_full = Q.copy()
    R_full = np.zeros((m, n))
    R_full[:k, :] = R
    return Q_full, R_full


def qr_cgs(A, mode="reduced"):
    """Classical Gram--Schmidt.  Unstable for ill-conditioned ``A`` (see E2)."""
    A = as_float_array(A, name="A", ndim=2)
    _validate_mode(mode)
    m, n = A.shape
    k = min(m, n)
    Q = np.zeros((m, k))
    R = np.zeros((k, n))
    for j in range(n):
        r = min(j, k)
        if r:
            R[:r, j] = Q[:, :r].T @ A[:, j]
            w = A[:, j] - Q[:, :r] @ R[:r, j]
        else:
            w = A[:, j].copy()
        if j < k:
            R[j, j] = vec_norm(w)
            if R[j, j] == 0.0:
                raise SingularMatrixError(
                    f"CGS: column {j} is linearly dependent on previous columns",
                    iterations=j,
                    residual=0.0,
                )
            Q[:, j] = w / R[j, j]
    return _finish(Q, R, mode)


def qr_mgs(A, mode="reduced"):
    """Modified Gram--Schmidt: subtract each projection as soon as it is known."""
    A = as_float_array(A, name="A", ndim=2)
    _validate_mode(mode)
    m, n = A.shape
    k = min(m, n)
    Q = np.zeros((m, k))
    R = np.zeros((k, n))
    V = A.copy()
    for j in range(n):
        for i in range(min(j, k)):
            R[i, j] = float(np.dot(Q[:, i], V[:, j]))
            V[:, j] -= R[i, j] * Q[:, i]
        if j < k:
            R[j, j] = vec_norm(V[:, j])
            if R[j, j] == 0.0:
                raise SingularMatrixError(
                    f"MGS: column {j} is linearly dependent on previous columns",
                    iterations=j,
                    residual=0.0,
                )
            Q[:, j] = V[:, j] / R[j, j]
    return _finish(Q, R, mode)


def qr_householder(A, mode="reduced"):
    """Householder QR.  ``Hx = -sign(x1)||x|| e1`` per column; backward stable.

    Reflectors are applied with rank-1 updates and never formed as
    ``m x m`` matrices (spec §06); ``Q`` is accumulated at the end from
    the stored reflectors, applying them in reverse order on the left.
    """
    A = as_float_array(A, name="A", ndim=2)
    _validate_mode(mode)
    m, n = A.shape
    k = min(m, n)
    R = A.copy()
    reflectors = []
    for j in range(k):
        v, beta = householder_vector(R[j:, j])
        reflectors.append((v, beta))
        if beta != 0.0:
            apply_householder_left(R, v, beta, row_start=j, col_start=j)
            R[j + 1 :, j] = 0.0
    Q_full = np.eye(m)
    for j in range(k - 1, -1, -1):
        v, beta = reflectors[j]
        if beta == 0.0:
            continue
        sub = Q_full[j:, :]
        sub -= beta * np.outer(v, v @ sub)
        Q_full[j:, :] = sub
    R = np.triu(R)
    if mode == "reduced":
        return Q_full[:, :k].copy(), R[:k, :].copy()
    return Q_full, R


def qr_givens(A, mode="reduced"):
    """QR by Givens rotations (each rotation zeroes one subdiagonal entry)."""
    A = as_float_array(A, name="A", ndim=2)
    _validate_mode(mode)
    m, n = A.shape
    k = min(m, n)
    R = A.copy()
    Q_full = np.eye(m)
    for j in range(k):
        for i in range(m - 1, j, -1):
            if R[i, j] == 0.0:
                continue
            c, s, _r = givens_rotation(R[i - 1, j], R[i, j])
            apply_givens_left(R, i - 1, i, c, s, col_start=j)
            col_a = Q_full[:, i - 1].copy()
            col_b = Q_full[:, i].copy()
            Q_full[:, i - 1] = c * col_a + s * col_b
            Q_full[:, i] = -s * col_a + c * col_b
            R[i, j] = 0.0
    R = np.triu(R)
    if mode == "reduced":
        return Q_full[:, :k].copy(), R[:k, :].copy()
    return Q_full, R


def qr(A, method="householder", mode="reduced"):
    """Dispatch to :func:`qr_householder` / :func:`qr_mgs` / :func:`qr_cgs` / :func:`qr_givens`."""
    methods = {
        "householder": qr_householder,
        "mgs": qr_mgs,
        "cgs": qr_cgs,
        "givens": qr_givens,
    }
    if method not in methods:
        raise ValueError(f"unknown QR method {method!r}; choices: {sorted(methods)}")
    return methods[method](A, mode=mode)


def least_squares(A, b, method="householder"):
    """Least-squares ``min ||A x - b||`` via QR: solve ``R x = Q^T b``.

    Requires ``m >= n`` and full column rank; rank deficiency surfaces
    as a zero diagonal in ``R`` and raises :class:`SingularMatrixError`.
    """
    A = as_float_array(A, name="A", ndim=2)
    b = as_float_array(b, name="b")
    m, n = A.shape
    if m < n:
        raise ValueError(f"least_squares requires m >= n, got shape {A.shape}")
    single = b.ndim == 1
    B = b.reshape(m, -1) if single else b
    if B.shape[0] != m:
        raise ValueError(f"b has {B.shape[0]} rows, expected {m}")
    Q, R = qr(A, method=method, mode="reduced")
    diag = np.abs(np.diag(R))
    rank_tol = float(np.finfo(float).eps) * max(m, n) * (float(np.max(diag)) if diag.size else 0.0)
    if diag.size and float(np.min(diag)) <= rank_tol:
        raise SingularMatrixError(
            "least_squares: R has a (numerically) zero diagonal (A is rank-deficient)",
            residual=float(np.min(diag)),
        )
    X = back_substitution(R, Q.T @ B)
    return X.ravel() if single else X
