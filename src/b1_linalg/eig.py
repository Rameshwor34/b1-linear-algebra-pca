"""Symmetric eigendecomposition ``S = V Lambda V^T`` (spec §03, §13).

Pipeline of :func:`eigh_qr`: Householder tridiagonalisation followed by
Wilkinson-shifted QR steps on the tridiagonal block (Givens rotations,
deflation on negligible subdiagonals) -- the structure of LAPACK's
``dsyev`` in miniature.  :func:`eigh_jacobi` (cyclic Jacobi rotations) is
the independent cross-check, and :func:`power_iteration` /
:func:`rayleigh_quotient_iteration` cover the classical eigenvalue finders.

Eigenvectors are sign-canonicalised (largest-magnitude entry positive);
eigenvalues are returned in ascending order.
"""

from __future__ import annotations

import numpy as np

from .lu import solve as lu_solve_matrix
from .utils import (
    ConvergenceError,
    SingularMatrixError,
    apply_givens_left,
    as_float_array,
    canonical_signs,
    fro_norm,
    givens_rotation,
    householder_vector,
    vec_norm,
)

__all__ = [
    "eigh",
    "eigh_jacobi",
    "eigh_qr",
    "power_iteration",
    "rayleigh_quotient_iteration",
    "tridiagonalize",
    "wilkinson_shift",
]


def _symmetric(S, name="S"):
    A = as_float_array(S, name=name, ndim=2)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"{name} must be square, got shape {A.shape}")
    n = A.shape[0]
    if n == 0:
        return A
    scale = max(1.0, float(np.max(np.abs(A))))
    asymmetry = float(np.max(np.abs(A - A.T))) if n else 0.0
    if asymmetry > 1e-8 * scale:
        raise ValueError(
            f"{name} must be symmetric (|S-S^T|_max = {asymmetry:.3e} > 1e-8 * scale)"
        )
    return 0.5 * (A + A.T)


def wilkinson_shift(a, b, c):
    """Eigenvalue of ``[[a, b], [b, c]]`` closest to ``c`` (the Wilkinson shift)."""
    if b == 0.0:
        return float(c)
    delta = 0.5 * (a - c)
    sign = 1.0 if delta >= 0 else -1.0
    mu = c - sign * b * b / (abs(delta) + np.hypot(delta, b))
    return float(mu)


def tridiagonalize(S):
    """Reduce symmetric ``S`` to tridiagonal ``T = V^T S V`` via Householder reflectors."""
    A = _symmetric(S)
    n = A.shape[0]
    T = A.copy()
    V = np.eye(n)
    for k in range(n - 2):
        x = T[k + 1 :, k].copy()
        if vec_norm(x[1:]) == 0.0:
            continue
        v, beta = householder_vector(x)
        if beta == 0.0:
            continue
        sub = T[k + 1 :, k:]
        sub -= beta * np.outer(v, v @ sub)
        T[k + 1 :, k:] = sub
        sub2 = T[:, k + 1 :]
        sub2 -= beta * np.outer(sub2 @ v, v)
        T[:, k + 1 :] = sub2
        Vsub = V[:, k + 1 :]
        Vsub -= beta * np.outer(Vsub @ v, v)
        V[:, k + 1 :] = Vsub
        T[k + 2 :, k] = 0.0
        T[k, k + 2 :] = 0.0
    d = np.diag(T).copy()
    e = np.array([0.5 * (T[i + 1, i] + T[i, i + 1]) for i in range(n - 1)]) if n > 1 else np.empty(0)
    T = np.diag(d)
    if n > 1:
        T += np.diag(e, 1) + np.diag(e, -1)
    return T, V


def _offdiag_norm(T):
    if T.shape[0] < 2:
        return 0.0
    off = T - np.diag(np.diag(T))
    return fro_norm(off)


def _shifted_qr_step(T, V, lo, hi, mu):
    """One explicit shifted-QR step on the tridiagonal block ``T[lo:hi+1, lo:hi+1]``."""
    m = hi - lo + 1
    B = T[lo : hi + 1, lo : hi + 1].copy()
    for i in range(m):
        B[i, i] -= mu
    Qb = np.eye(m)
    for i in range(m - 1):
        if B[i + 1, i] == 0.0:
            continue
        c, s, _r = givens_rotation(B[i, i], B[i + 1, i])
        apply_givens_left(B, i, i + 1, c, s, col_start=i)
        B[i + 1, i] = 0.0
        col_a = Qb[:, i].copy()
        col_b = Qb[:, i + 1].copy()
        Qb[:, i] = c * col_a + s * col_b
        Qb[:, i + 1] = -s * col_a + c * col_b
    Tnew = B @ Qb
    for i in range(m):
        Tnew[i, i] += mu
    d = np.diag(Tnew).copy()
    block = np.diag(d)
    if m > 1:
        e = np.array([0.5 * (Tnew[i + 1, i] + Tnew[i, i + 1]) for i in range(m - 1)])
        block += np.diag(e, 1) + np.diag(e, -1)
    T[lo : hi + 1, lo : hi + 1] = block
    V[:, lo : hi + 1] = V[:, lo : hi + 1] @ Qb
    return T, V


def eigh_qr(S, tol=1e-12, max_iter=None):
    """Eigendecomposition of a symmetric matrix by tridiagonal + shifted QR.

    Returns ``(lam, V)`` with eigenvalues ascending and ``S = V diag(lam) V^T``
    up to ``~tol * ||S||``.  Raises :class:`ConvergenceError` (carrying the
    iteration count and off-diagonal residual) if deflation stalls.
    """
    A = _symmetric(S)
    n = A.shape[0]
    if n == 0:
        return np.empty(0), np.empty((0, 0))
    if n == 1:
        return np.array([A[0, 0]]), np.eye(1)
    if max_iter is None:
        max_iter = 100 * n
    T, V = tridiagonalize(A)
    fro = max(1.0, fro_norm(A))
    hi = n - 1
    iterations = 0
    while hi > 0:
        for i in range(1, hi + 1):
            if abs(T[i, i - 1]) <= tol * (abs(T[i - 1, i - 1]) + abs(T[i, i])) + 1e-300:
                T[i, i - 1] = 0.0
                T[i - 1, i] = 0.0
        if T[hi, hi - 1] == 0.0:
            hi -= 1
            continue
        lo = hi
        while lo > 0 and T[lo, lo - 1] != 0.0:
            lo -= 1
        if lo == hi:
            hi -= 1
            continue
        mu = wilkinson_shift(T[hi - 1, hi - 1], T[hi, hi - 1], T[hi, hi])
        _shifted_qr_step(T, V, lo, hi, mu)
        iterations += 1
        if iterations > max_iter:
            raise ConvergenceError(
                "eigh_qr did not converge within max_iter",
                iterations=iterations,
                residual=_offdiag_norm(T) / fro,
            )
    lam = np.diag(T).copy()
    order = np.argsort(lam)
    lam = lam[order]
    V = canonical_signs(V[:, order])
    return lam, V


def eigh_jacobi(S, tol=1e-12, max_sweeps=100):
    """Cyclic Jacobi eigendecomposition (independent cross-check of :func:`eigh_qr`)."""
    A = _symmetric(S)
    n = A.shape[0]
    if n == 0:
        return np.empty(0), np.empty((0, 0))
    if n == 1:
        return np.array([A[0, 0]]), np.eye(1)
    V = np.eye(n)
    scale = max(1.0, fro_norm(A))
    for _sweep in range(1, max_sweeps + 1):
        off = _offdiag_norm(A)
        if off <= tol * scale:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = A[p, q]
                if apq == 0.0:
                    continue
                tau = (A[q, q] - A[p, p]) / (2.0 * apq)
                if tau >= 0:
                    t = 1.0 / (tau + np.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + np.sqrt(1.0 + tau * tau))
                c = 1.0 / np.sqrt(1.0 + t * t)
                s = t * c
                col_p = A[:, p].copy()
                col_q = A[:, q].copy()
                A[:, p] = c * col_p - s * col_q
                A[:, q] = s * col_p + c * col_q
                row_p = A[p, :].copy()
                row_q = A[q, :].copy()
                A[p, :] = c * row_p - s * row_q
                A[q, :] = s * row_p + c * row_q
                v_p = V[:, p].copy()
                v_q = V[:, q].copy()
                V[:, p] = c * v_p - s * v_q
                V[:, q] = s * v_p + c * v_q
    else:
        raise ConvergenceError(
            "eigh_jacobi did not converge within max_sweeps",
            iterations=max_sweeps,
            residual=_offdiag_norm(A) / scale,
        )
    lam = np.diag(A).copy()
    order = np.argsort(lam)
    return lam[order], canonical_signs(V[:, order])


def eigh(S, method="qr", tol=1e-12):
    """Dispatch: ``method="qr"`` (default) or ``method="jacobi"``."""
    if method == "qr":
        return eigh_qr(S, tol=tol)
    if method == "jacobi":
        return eigh_jacobi(S, tol=tol)
    raise ValueError(f"unknown eigh method {method!r}; choices: ['jacobi', 'qr']")


def power_iteration(A, tol=1e-12, max_iter=10000, v0=None):
    """Dominant eigenpair by power iteration.  Returns ``(lam, v)`` (unit ``v``).

    Convergence is linear with rate ``|lam2/lam1|``; on exhaustion raises
    :class:`ConvergenceError` with the final eigen-residual.
    """
    A = as_float_array(A, name="A", ndim=2)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be square, got shape {A.shape}")
    n = A.shape[0]
    if n == 0:
        raise ValueError("power_iteration requires a non-empty matrix")
    if v0 is None:
        v = np.ones(n) / np.sqrt(n)
    else:
        v = as_float_array(v0, name="v0").ravel()
        if v.size != n:
            raise ValueError(f"v0 has length {v.size}, expected {n}")
        nv = vec_norm(v)
        if nv == 0.0:
            raise ValueError("v0 must be non-zero")
        v = v / nv
    lam = 0.0
    for it in range(1, max_iter + 1):
        w = A @ v
        nw = vec_norm(w)
        if nw == 0.0:
            raise SingularMatrixError(
                "power iteration: A v = 0 (v lies in the null space)",
                iterations=it,
                residual=0.0,
            )
        v_new = w / nw
        if float(np.dot(v_new, v)) < 0:
            v_new = -v_new
        lam_new = float(v_new @ (A @ v_new))
        residual = vec_norm(A @ v_new - lam_new * v_new)
        v = v_new
        lam = lam_new
        if residual <= tol * max(1.0, abs(lam)):
            idx = int(np.argmax(np.abs(v)))
            if v[idx] < 0:
                v = -v
            return lam, v
    residual = vec_norm(A @ v - lam * v)
    raise ConvergenceError(
        "power_iteration did not converge within max_iter",
        iterations=max_iter,
        residual=float(residual),
    )


def rayleigh_quotient_iteration(A, tol=1e-12, max_iter=100, v0=None, mu0=None):
    """Eigenpair nearest the start by Rayleigh quotient iteration (cubic near a simple eigenvalue).

    Each step solves ``(A - mu I) w = v`` with our LU solver, normalises,
    and updates ``mu`` to the Rayleigh quotient.  Works for symmetric ``A``
    (the matrix is symmetrised by validation only through the quotient).
    """
    A = as_float_array(A, name="A", ndim=2)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be square, got shape {A.shape}")
    n = A.shape[0]
    if v0 is None:
        v = np.ones(n) / np.sqrt(n)
    else:
        v = as_float_array(v0, name="v0").ravel()
        nv = vec_norm(v)
        if nv == 0.0:
            raise ValueError("v0 must be non-zero")
        v = v / nv
    mu = float(v @ (A @ v)) if mu0 is None else float(mu0)
    for it in range(1, max_iter + 1):
        shifted = A - mu * np.eye(n)
        try:
            w = lu_solve_matrix(shifted, v)
        except SingularMatrixError:
            w = v + 1e-8 * np.eye(n)[int(np.argmax(np.abs(v)))]
        nw = vec_norm(w)
        if nw == 0.0:
            raise SingularMatrixError(
                "Rayleigh iteration: solve returned the zero vector",
                iterations=it,
                residual=0.0,
            )
        v_new = w / nw
        if float(np.dot(v_new, v)) < 0:
            v_new = -v_new
        mu_new = float(v_new @ (A @ v_new))
        residual = vec_norm(A @ v_new - mu_new * v_new)
        v, mu = v_new, mu_new
        if residual <= tol * max(1.0, abs(mu)):
            idx = int(np.argmax(np.abs(v)))
            if v[idx] < 0:
                v = -v
            return mu, v
    raise ConvergenceError(
        "rayleigh_quotient_iteration did not converge within max_iter",
        iterations=max_iter,
        residual=float(vec_norm(A @ v - mu * v)),
    )
