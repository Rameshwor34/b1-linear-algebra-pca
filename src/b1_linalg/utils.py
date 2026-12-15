"""Shared building blocks: norms, reflectors, rotations and triangular solves.

This module is the foundation of the package.  Everything here is written
with plain NumPy array arithmetic and explicit loops -- no reference-library
calls anywhere in the library (LAPACK is used only as a test oracle).

Failure policy (spec §10): routines fail loudly.  :class:`SingularMatrixError`
and :class:`ConvergenceError` carry the iteration count and residual that
caused the failure so a caller can see *how close* the algorithm got.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "ConvergenceError",
    "NotFittedError",
    "SingularMatrixError",
    "apply_givens_left",
    "apply_givens_right",
    "apply_householder_left",
    "apply_householder_symmetric",
    "as_float_array",
    "back_substitution",
    "canonical_signs",
    "forward_substitution",
    "fro_norm",
    "givens_rotation",
    "householder_vector",
    "inf_norm",
    "mat_inf_norm",
    "one_norm",
    "orthonormal_complement",
    "permutation_sign",
    "sign_canonical",
    "solve_triangular_lower",
    "solve_triangular_upper",
    "vec_norm",
]

EPS = float(np.finfo(float).eps)


class SingularMatrixError(Exception):
    """Raised when a matrix is (numerically) singular.

    Attributes
    ----------
    iterations : int | None
        Iteration at which singularity was detected (0 for a direct
        factorisation).
    residual : float | None
        The offending pivot magnitude or residual.
    """

    def __init__(self, message="Matrix is singular", iterations=None, residual=None):
        super().__init__(message)
        self.iterations = iterations
        self.residual = residual


class ConvergenceError(RuntimeError):
    """Raised when an iterative algorithm does not converge in budget.

    Attributes
    ----------
    iterations : int
        Number of iterations / sweeps performed.
    residual : float
        Final residual (off-diagonal norm, orthogonality defect, ...).
    """

    def __init__(self, message="Iteration did not converge", iterations=0, residual=np.inf):
        super().__init__(message)
        self.iterations = int(iterations)
        self.residual = float(residual)


class NotFittedError(ValueError, AttributeError):
    """Raised when ``transform``/``inverse_transform`` is called before ``fit``."""


def as_float_array(A, *, name="A", ndim=None):
    """Return ``A`` as a fresh float64 NumPy array, validating dimensionality."""
    arr = np.array(A, dtype=float, copy=True)
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def vec_norm(x, ord=2):
    """Vector norm: ``ord`` in {1, 2, inf} (``ord=None`` aliases 2)."""
    x = np.asarray(x, dtype=float).ravel()
    if ord is None or ord == 2:
        scale = float(np.max(np.abs(x))) if x.size else 0.0
        if scale == 0.0:
            return 0.0
        scaled = x / scale
        return float(scale * np.sqrt(np.dot(scaled, scaled)))
    if ord == 1:
        return float(np.sum(np.abs(x)))
    if ord == np.inf:
        return float(np.max(np.abs(x))) if x.size else 0.0
    raise ValueError(f"unsupported vector norm order: {ord!r}")


def fro_norm(A):
    """Frobenius norm ``sqrt(sum(A**2))`` (scaled to avoid over/underflow)."""
    A = np.asarray(A, dtype=float)
    scale = float(np.max(np.abs(A))) if A.size else 0.0
    if scale == 0.0:
        return 0.0
    scaled = A / scale
    return float(scale * np.sqrt(np.sum(scaled * scaled)))


def one_norm(A):
    """Matrix 1-norm: maximum absolute column sum."""
    A = np.asarray(A, dtype=float)
    if A.size == 0:
        return 0.0
    return float(np.max(np.sum(np.abs(A), axis=0)))


def inf_norm(A):
    """Vector infinity-norm (alias kept for readability at call sites)."""
    return vec_norm(A, ord=np.inf)


def mat_inf_norm(A):
    """Matrix infinity-norm: maximum absolute row sum."""
    A = np.asarray(A, dtype=float)
    if A.size == 0:
        return 0.0
    return float(np.max(np.sum(np.abs(A), axis=1)))


def householder_vector(x):
    """Householder vector ``v`` with ``H = I - 2 v v^T / (v^T v)`` mapping ``x`` to ``-sign(x0)||x|| e1``.

    Returns ``(v, beta)`` where applying the reflector is
    ``A <- A - beta * v (v^T A)`` on the relevant rows.  For ``x == 0`` the
    identity reflector is returned as ``(x-copy, 0.0)``.
    """
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if n == 0:
        raise ValueError("householder_vector requires a non-empty vector")
    scale = float(np.max(np.abs(x)))
    if scale == 0.0:
        return x.copy(), 0.0
    xs = x / scale
    norm_xs = vec_norm(xs)
    alpha = -np.copysign(norm_xs, xs[0]) if xs[0] != 0.0 else -norm_xs
    v = xs.copy()
    v[0] -= alpha
    vv = float(np.dot(v, v))
    if vv == 0.0:
        return xs.copy(), 0.0
    return v, 2.0 / vv


def apply_householder_left(A, v, beta, row_start=0, col_start=0):
    """In-place left application ``A[row_start:, col_start:] -= beta * v (v^T A)``."""
    if beta == 0.0:
        return A
    sub = A[row_start:, col_start:]
    sub -= beta * np.outer(v, v @ sub)
    return A


def apply_householder_symmetric(A, v, beta, start=0):
    """In-place symmetric application ``H A H`` on the trailing block from ``start``."""
    if beta == 0.0:
        return A
    sub = A[start:, start:]
    sub -= beta * np.outer(v, v @ sub)
    sub -= beta * np.outer(sub @ v, v)
    return A


def givens_rotation(a, b):
    """Return ``(c, s, r)`` with ``[[c, s], [-s, c]] @ [a, b] = [r, 0]``, ``r >= 0``."""
    a = float(a)
    b = float(b)
    if b == 0.0:
        return 1.0, 0.0, abs(a) if a != 0 else 0.0
    if a == 0.0:
        return 0.0, 1.0, abs(b)
    r = float(np.hypot(a, b))
    return a / r, b / r, r


def apply_givens_left(A, i, j, c, s, col_start=0):
    """In-place left rotation on rows ``i, j``: ``rows <- [[c, s], [-s, c]] @ rows``."""
    row_i = A[i, col_start:].copy()
    row_j = A[j, col_start:].copy()
    A[i, col_start:] = c * row_i + s * row_j
    A[j, col_start:] = -s * row_i + c * row_j
    return A


def apply_givens_right(A, i, j, c, s, row_end=None):
    """In-place right rotation on columns ``i, j`` with the transposed Givens matrix."""
    if row_end is None:
        row_end = A.shape[0]
    col_i = A[:row_end, i].copy()
    col_j = A[:row_end, j].copy()
    A[:row_end, i] = c * col_i - s * col_j
    A[:row_end, j] = s * col_i + c * col_j
    return A


def forward_substitution(L, b):
    """Solve ``L x = b`` for lower-triangular ``L`` (``b`` may be a matrix)."""
    L = as_float_array(L, name="L", ndim=2)
    b = as_float_array(b, name="b")
    n = L.shape[0]
    if L.shape != (n, n):
        raise ValueError(f"L must be square, got {L.shape}")
    single = b.ndim == 1
    B = b.reshape(n, -1) if b.shape[0:1] == (n,) else b
    if B.shape[0] != n:
        raise ValueError(f"b has {B.shape[0]} rows, expected {n}")
    X = np.zeros_like(B)
    for i in range(n):
        if L[i, i] == 0.0:
            raise SingularMatrixError(
                f"forward substitution: zero diagonal at ({i},{i})",
                iterations=i,
                residual=0.0,
            )
        X[i] = (B[i] - L[i, :i] @ X[:i]) / L[i, i]
    return X.ravel() if single else X


def back_substitution(U, b):
    """Solve ``U x = b`` for upper-triangular ``U`` (``b`` may be a matrix)."""
    U = as_float_array(U, name="U", ndim=2)
    b = as_float_array(b, name="b")
    n = U.shape[0]
    if U.shape != (n, n):
        raise ValueError(f"U must be square, got {U.shape}")
    single = b.ndim == 1
    B = b.reshape(n, -1) if b.shape[0:1] == (n,) else b
    if B.shape[0] != n:
        raise ValueError(f"b has {B.shape[0]} rows, expected {n}")
    X = np.zeros_like(B)
    for i in range(n - 1, -1, -1):
        if U[i, i] == 0.0:
            raise SingularMatrixError(
                f"back substitution: zero diagonal at ({i},{i})",
                iterations=i,
                residual=0.0,
            )
        X[i] = (B[i] - U[i, i + 1 :] @ X[i + 1 :]) / U[i, i]
    return X.ravel() if single else X


def solve_triangular_lower(L, b):
    """Alias with an explicit name (used by QR least squares and tests)."""
    return forward_substitution(L, b)


def solve_triangular_upper(U, b):
    """Alias with an explicit name (used by QR least squares and tests)."""
    return back_substitution(U, b)


def permutation_sign(P):
    """Sign (+1/-1) of the permutation matrix ``P``, via cycle decomposition."""
    P = np.asarray(P, dtype=float)
    perm = np.argmax(np.abs(P), axis=1)
    n = P.shape[0]
    seen = np.zeros(n, dtype=bool)
    sign = 1.0
    for i in range(n):
        if seen[i]:
            continue
        cycle_len = 0
        j = i
        while not seen[j]:
            seen[j] = True
            j = int(perm[j])
            cycle_len += 1
        if cycle_len % 2 == 0:
            sign = -sign
    return sign


def orthonormal_complement(columns, dim):
    """Orthonormal basis of the orthogonal complement of ``columns`` in ``R^dim``.

    ``columns`` is a ``(dim, k)`` array of (assumed orthonormal) vectors.
    Modified Gram--Schmidt against the existing columns and previously
    generated complement vectors, sweeping the standard basis.  Residual
    directions with norm ``<= 1e-10`` are skipped as dependent.
    """
    Q = np.array(columns, dtype=float, copy=True).reshape(dim, -1)
    basis = [Q[:, i].copy() for i in range(Q.shape[1])]
    out = []
    for j in range(dim):
        if len(basis) >= dim:
            break
        w = np.zeros(dim)
        w[j] = 1.0
        for _ in range(2):
            for q in basis:
                w -= float(np.dot(q, w)) * q
        nw = vec_norm(w)
        if nw > 1e-10:
            w /= nw
            basis.append(w)
            out.append(w)
    if out:
        return np.column_stack(out)
    return np.empty((dim, 0))


def sign_canonical(v):
    """Flip ``v`` so its largest-magnitude entry is positive (deterministic sign)."""
    v = np.asarray(v, dtype=float).ravel()
    if v.size == 0:
        return v.copy()
    idx = int(np.argmax(np.abs(v)))
    if v[idx] < 0:
        return -v
    return v.copy()


def canonical_signs(V, axis=0):
    """Canonicalise the sign of every column (axis=0) or row of ``V`` in place-copy."""
    V = np.array(V, dtype=float, copy=True)
    if V.ndim != 2:
        raise ValueError("canonical_signs expects a 2-D array")
    if axis == 0:
        for j in range(V.shape[1]):
            if V[int(np.argmax(np.abs(V[:, j]))), j] < 0:
                V[:, j] = -V[:, j]
    else:
        for i in range(V.shape[0]):
            if V[i, int(np.argmax(np.abs(V[i, :])))] < 0:
                V[i, :] = -V[i, :]
    return V
