"""Backward-error metrics and invariants (spec §08 E1, §10).

Every metric here is an *invariant*, not a comparison of raw vectors:
eigen/singular vectors are sign- and subspace-ambiguous, so we measure
residuals (``||PA - LU||``, ``||A - QR||``, ``||AV - V Lambda||``,
``||A - U Sigma V^T||``), orthogonality (``||Q^T Q - I||``) and subspace
alignment (``|cos theta|``).  Tolerances scale like ``c * n * eps`` for
backward errors and ``c * n * eps * kappa`` for forward (solve) errors.
"""

from __future__ import annotations

import numpy as np

from .utils import as_float_array, fro_norm, vec_norm

__all__ = [
    "abs_cos",
    "condition_number",
    "eigh_backward_error",
    "lu_backward_error",
    "orthogonality_error",
    "qr_backward_error",
    "subspace_cos",
    "svd_backward_error",
]


def lu_backward_error(P, L, U, A):
    """``||P A - L U||_F / ||A||_F`` for an LU factorisation."""
    A = as_float_array(A, name="A", ndim=2)
    scale = fro_norm(A)
    if scale == 0:
        return fro_norm(np.asarray(P) @ A - np.asarray(L) @ np.asarray(U))
    return float(fro_norm(np.asarray(P) @ A - np.asarray(L) @ np.asarray(U)) / scale)


def qr_backward_error(Q, R, A):
    """``||A - Q R||_F / ||A||_F`` for a QR factorisation."""
    A = as_float_array(A, name="A", ndim=2)
    scale = fro_norm(A)
    resid = fro_norm(A - np.asarray(Q) @ np.asarray(R))
    return float(resid / scale) if scale else float(resid)


def eigh_backward_error(S, lam, V):
    """``||S V - V Lambda||_F / ||S||_F`` for a symmetric eigendecomposition."""
    S = as_float_array(S, name="S", ndim=2)
    lam = np.asarray(lam, dtype=float)
    V = np.asarray(V, dtype=float)
    scale = fro_norm(S)
    resid = fro_norm(S @ V - V * lam)
    return float(resid / scale) if scale else float(resid)


def svd_backward_error(A, U, s, Vt):
    """``||A - U Sigma Vt||_F / ||A||_F`` (handles full and reduced shapes)."""
    A = as_float_array(A, name="A", ndim=2)
    U = np.asarray(U, dtype=float)
    Vt = np.asarray(Vt, dtype=float)
    s = np.asarray(s, dtype=float)
    Sigma = np.zeros((U.shape[1], Vt.shape[0]))
    k = min(len(s), Sigma.shape[0], Sigma.shape[1])
    Sigma[:k, :k] = np.diag(s[:k])
    scale = fro_norm(A)
    resid = fro_norm(A - U @ Sigma @ Vt)
    return float(resid / scale) if scale else float(resid)


def orthogonality_error(Q):
    """``||Q^T Q - I||_F`` -- the quantity that blows up for CGS in E2."""
    Q = np.asarray(Q, dtype=float)
    if Q.ndim != 2:
        raise ValueError("Q must be 2-D")
    G = Q.T @ Q
    return float(fro_norm(G - np.eye(G.shape[0])))


def condition_number(s):
    """2-norm condition number ``sigma_max / sigma_min`` from singular values."""
    s = np.asarray(s, dtype=float).ravel()
    if s.size == 0:
        raise ValueError("condition_number requires at least one singular value")
    if s[-1] == 0.0:
        return float(np.inf)
    return float(s[0] / s[-1])


def abs_cos(a, b):
    """``|cos theta|`` between two vectors (sign-invariant alignment)."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    na, nb = vec_norm(a), vec_norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(abs(float(np.dot(a, b))) / (na * nb))


def subspace_cos(V1, V2):
    """Smallest cos(principal angles) between column spaces of ``V1`` and ``V2``.

    For orthonormal bases this is the smallest singular value of ``V1^T V2``
    (1 iff the subspaces coincide).  Singular values come from our own
    :func:`b1_linalg.svd_jacobi`; no LAPACK is involved.
    """
    V1 = np.asarray(V1, dtype=float)
    V2 = np.asarray(V2, dtype=float)
    if V1.ndim == 1:
        V1 = V1.reshape(-1, 1)
    if V2.ndim == 1:
        V2 = V2.reshape(-1, 1)
    M = V1.T @ V2
    if M.size == 1:
        return float(abs(M.ravel()[0]))
    # Singular values of M via its Gram eigenvalues is numerically weaker;
    # the public helper below is preferred when an SVD is available.
    from .svd import svd_jacobi

    _, s, _ = svd_jacobi(M, full_matrices=False)
    return float(s[-1]) if s.size else 1.0
