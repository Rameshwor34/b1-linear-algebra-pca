"""Singular value decomposition ``A = U Sigma V^T`` (spec §03, §13).

Two independent implementations:

* :func:`svd_jacobi` -- one-sided Jacobi: orthogonalise the columns of
  ``A`` by rotations until ``W = A V`` has pairwise orthogonal columns;
  then ``sigma_j = ||w_j||`` and ``u_j = w_j / sigma_j``.  Default; does
  not form ``A^T A``, so small singular values keep full accuracy (E5).
* :func:`svd_golub_kahan` -- Householder bidiagonalisation (the first
  phase of the Golub--Kahan algorithm) followed by Wilkinson-shifted QR
  on the augmented symmetric tridiagonal ``[[0, B], [B^T, 0]]``, whose
  positive eigenvalues are the singular values (reference oracle in tests).

Plus the Eckart--Young toolkit: ``pinv``, ``matrix_rank`` (from singular
values), ``truncated_svd`` and ``low_rank_approximation`` (best rank-k
approximation in the 2- and Frobenius-norms; Frobenius error is
``sqrt(sum_{i>k} sigma_i^2)``).
"""

from __future__ import annotations

import numpy as np

from .eig import eigh_qr
from .utils import (
    EPS,
    ConvergenceError,
    apply_householder_left,
    as_float_array,
    householder_vector,
    orthonormal_complement,
    vec_norm,
)

__all__ = [
    "bidiagonalize",
    "eckart_young_error",
    "low_rank_approximation",
    "matrix_rank",
    "pinv",
    "svd",
    "svd_golub_kahan",
    "svd_jacobi",
    "truncated_svd",
]


def _canonicalise_pair(U, Vt):
    """Flip paired sign of each ``U`` column / ``Vt`` row (largest entry of the Vt row > 0)."""
    U = U.copy()
    Vt = Vt.copy()
    for j in range(Vt.shape[0]):
        row = Vt[j]
        idx = int(np.argmax(np.abs(row))) if row.size else 0
        if row.size and row[idx] < 0:
            Vt[j] = -row
            if j < U.shape[1]:
                U[:, j] = -U[:, j]
    return U, Vt


def _complete_to(U, s, dim_rows, extra_cols):
    """Pad orthonormal columns with the orthogonal complement as needed."""
    k_needed = U.shape[1] + extra_cols
    if U.shape[1] >= k_needed:
        return U
    comp = orthonormal_complement(U, dim_rows)
    take = comp[:, :extra_cols]
    return np.hstack([U, take]) if take.shape[1] else U


def svd_jacobi(A, full_matrices=False, tol=1e-14, max_sweeps=100):
    """SVD by one-sided Jacobi rotations.  Returns ``U, s, Vt``.

    ``full_matrices=False`` (default): ``U (m, k)``, ``s (k,)``, ``Vt (k, n)``
    with ``k = min(m, n)``.  ``full_matrices=True`` squares ``U`` and ``Vt``.
    Singular values are descending; signs are canonicalised on ``Vt`` rows.
    """
    A = as_float_array(A, name="A", ndim=2)
    m, n = A.shape
    k = min(m, n)
    if m == 0 or n == 0:
        U = np.empty((m, m if full_matrices else k))
        Vt = np.empty(((n if full_matrices else k), n))
        return U, np.empty(k), Vt
    if m < n:
        U_t, s_t, Vt_t = svd_jacobi(
            A.T.copy(), full_matrices=full_matrices, tol=tol, max_sweeps=max_sweeps
        )
        U_out = Vt_t.T.copy()
        Vt_out = U_t.T.copy()
        U_out, Vt_out = _canonicalise_pair(U_out, Vt_out)
        return U_out, s_t, Vt_out
    W = A.copy()
    V = np.eye(n)
    for _sweep in range(1, max_sweeps + 1):
        col_norms = np.array([vec_norm(W[:, j]) for j in range(n)])
        smax_now = float(np.max(col_norms)) if n else 0.0
        if smax_now > 0:
            for j in range(n):
                if col_norms[j] <= 100.0 * EPS * smax_now:
                    W[:, j] = 0.0
        rotated = False
        max_gamma = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                wp = W[:, p]
                wq = W[:, q]
                alpha = float(np.dot(wp, wp))
                beta = float(np.dot(wq, wq))
                gamma = float(np.dot(wp, wq))
                if alpha == 0.0 or beta == 0.0:
                    continue
                denom = np.sqrt(alpha * beta)
                if denom == 0.0:
                    continue
                max_gamma = max(max_gamma, abs(gamma) / denom)
                if abs(gamma) <= tol * denom:
                    continue
                rotated = True
                tau = (beta - alpha) / (2.0 * gamma)
                if tau >= 0:
                    t = 1.0 / (tau + np.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + np.sqrt(1.0 + tau * tau))
                c = 1.0 / np.sqrt(1.0 + t * t)
                s_rot = t * c
                wp_new = c * wp - s_rot * wq
                wq_new = s_rot * wp + c * wq
                W[:, p] = wp_new
                W[:, q] = wq_new
                vp = V[:, p].copy()
                vq = V[:, q].copy()
                V[:, p] = c * vp - s_rot * vq
                V[:, q] = s_rot * vp + c * vq
        if not rotated:
            break
    else:
        raise ConvergenceError(
            "svd_jacobi did not converge within max_sweeps",
            iterations=max_sweeps,
            residual=float(max_gamma),
        )
    s_all = np.array([vec_norm(W[:, j]) for j in range(n)])
    order = np.argsort(-s_all)
    W = W[:, order]
    V = V[:, order]
    s_all = s_all[order]
    s = s_all[:k].copy()
    U = np.zeros((m, k))
    for j in range(k):
        if s[j] > 0.0:
            U[:, j] = W[:, j] / s[j]
    zero_cols = [j for j in range(k) if s[j] == 0.0]
    if zero_cols:
        nonzero = U[:, [j for j in range(k) if s[j] > 0.0]]
        comp = orthonormal_complement(nonzero, m)
        for idx, j in enumerate(zero_cols):
            if idx < comp.shape[1]:
                U[:, j] = comp[:, idx]
    Vt = V[:, :k].T.copy()
    U, Vt = _canonicalise_pair(U, Vt)
    if not full_matrices:
        return U, s, Vt
    U_full = _complete_to(U, s, m, m - k)
    if k < n:
        Vt_full = np.vstack([Vt, V[:, k:].T.copy()])
    else:
        Vt_full = Vt.copy()
    return U_full, s, Vt_full


def bidiagonalize(A):
    """Householder bidiagonalisation: ``A = U B V^T`` with ``B`` upper bidiagonal.

    Returns ``(U, B, V)`` with ``U (m, m)``, ``B (m, n)``, ``V (n, n)``.
    This is the first phase of the Golub--Kahan SVD algorithm
    (Golub & Van Loan, *Matrix Computations*, §8.6).
    """
    A = as_float_array(A, name="A", ndim=2)
    m, n = A.shape
    B = A.copy()
    U = np.eye(m)
    V = np.eye(n)
    for j in range(min(m, n)):
        if j + 1 < m:
            x = B[j:, j].copy()
            if vec_norm(x[1:]) > 0.0:
                v, beta = householder_vector(x)
                if beta != 0.0:
                    apply_householder_left(B, v, beta, row_start=j, col_start=j)
                    B[j + 1 :, j] = 0.0
                    Usub = U[:, j:]
                    Usub -= beta * np.outer(Usub @ v, v)
                    U[:, j:] = Usub
        if j + 2 < n:
            y = B[j, j + 1 :].copy()
            if vec_norm(y[1:]) > 0.0:
                v, beta = householder_vector(y)
                if beta != 0.0:
                    sub = B[:, j + 1 :]
                    sub -= beta * np.outer(sub @ v, v)
                    B[:, j + 1 :] = sub
                    B[j, j + 2 :] = 0.0
                    Vsub = V[:, j + 1 :]
                    Vsub -= beta * np.outer(Vsub @ v, v)
                    V[:, j + 1 :] = Vsub
    B_bidiag = np.zeros_like(B)
    d = min(m, n)
    for i in range(d):
        B_bidiag[i, i] = B[i, i]
        if i + 1 < n:
            B_bidiag[i, i + 1] = B[i, i + 1]
    return U, B_bidiag, V


def svd_golub_kahan(A, full_matrices=False, tol=1e-12):
    """SVD via Golub--Kahan bidiagonalisation + shifted QR on the augmented matrix.

    The bidiagonal ``B`` is diagonalised through the symmetric augmented
    tridiagonal ``M = [[0, B], [B^T, 0]]``: its positive eigenvalues are
    the singular values, and its eigenvectors ``[u; v]/sqrt(2)`` split
    into left/right singular vectors.  No ``A^T A`` is ever formed, so
    (like implicit GK bulge-chasing, of which this is the explicit form)
    small singular values are not degraded by ``kappa^2``.
    """
    A = as_float_array(A, name="A", ndim=2)
    m, n = A.shape
    k = min(m, n)
    if m == 0 or n == 0:
        U = np.empty((m, m if full_matrices else k))
        Vt = np.empty(((n if full_matrices else k), n))
        return U, np.empty(k), Vt
    Ub, B, Vb = bidiagonalize(A)
    N = m + n
    M = np.zeros((N, N))
    M[:m, m:] = B
    M[m:, :m] = B.T
    lam, Z = eigh_qr(M, tol=tol)
    smax = float(lam[-1]) if lam.size else 0.0
    cutoff = EPS * N * smax if smax > 0 else 0.0
    pos_idx = [i for i in range(N) if lam[i] > cutoff]
    pos_idx.sort(key=lambda i: -lam[i])
    pos_idx = pos_idx[:k]
    s_pos = [float(lam[i]) for i in pos_idx]
    U_cols = []
    V_cols = []
    for i in pos_idx:
        z = Z[:, i]
        u_vec = z[:m].copy()
        v_vec = z[m:].copy()
        nu = vec_norm(u_vec)
        nv = vec_norm(v_vec)
        if nu == 0.0 or nv == 0.0:
            continue
        U_cols.append(u_vec / nu)
        V_cols.append(v_vec / nv)
    # Keep s aligned with successfully extracted pairs.
    s_vals = s_pos[: len(U_cols)]
    while len(s_vals) < k:
        s_vals.append(0.0)
    s = np.array(s_vals[:k], dtype=float)
    U_aug = np.column_stack(U_cols) if U_cols else np.empty((m, 0))
    V_aug = np.column_stack(V_cols) if V_cols else np.empty((n, 0))
    if U_aug.shape[1] < k:
        U_aug = np.hstack([U_aug, orthonormal_complement(U_aug, m)[:, : k - U_aug.shape[1]]])
    if V_aug.shape[1] < k:
        V_aug = np.hstack([V_aug, orthonormal_complement(V_aug, n)[:, : k - V_aug.shape[1]]])
    U_red = Ub @ U_aug
    V_red = Vb @ V_aug
    Vt_red = V_red.T.copy()
    U_red, Vt_red = _canonicalise_pair(U_red, Vt_red)
    if not full_matrices:
        return U_red, s, Vt_red
    U_aug_full = np.hstack([U_aug, orthonormal_complement(U_aug, m)])
    V_aug_full = np.hstack([V_aug, orthonormal_complement(V_aug, n)])
    U_full = Ub @ U_aug_full
    Vt_full = (Vb @ V_aug_full).T.copy()
    U_full, Vt_full = _canonicalise_pair(U_full, Vt_full)
    return U_full, s, Vt_full


def svd(A, method="jacobi", full_matrices=False, tol=1e-14):
    """Dispatch: ``method="jacobi"`` (default) or ``method="golub_kahan"``."""
    if method == "jacobi":
        return svd_jacobi(A, full_matrices=full_matrices, tol=tol)
    if method == "golub_kahan":
        return svd_golub_kahan(A, full_matrices=full_matrices)
    raise ValueError(f"unknown SVD method {method!r}; choices: ['golub_kahan', 'jacobi']")


def pinv(A, rcond=None):
    """Moore--Penrose pseudoinverse ``V Sigma^+ U^T`` from our SVD.

    Singular values ``<= cutoff`` are treated as zero, with
    ``cutoff = rcond * sigma_max`` if ``rcond`` is given, else
    ``max(m, n) * eps * sigma_max``.
    """
    A = as_float_array(A, name="A", ndim=2)
    m, n = A.shape
    if m == 0 or n == 0:
        return np.zeros((n, m))
    U, s, Vt = svd_jacobi(A, full_matrices=False)
    if s.size == 0 or s[0] == 0.0:
        return np.zeros((n, m))
    cutoff = (rcond * s[0]) if rcond is not None else EPS * max(m, n) * s[0]
    inv_s = np.where(s > cutoff, 1.0 / np.where(s > cutoff, s, 1.0), 0.0)
    return (Vt.T * inv_s) @ U.T


def matrix_rank(A, tol=None):
    """Numerical rank: number of singular values above ``tol`` (default ``max(m,n)*eps*smax``)."""
    A = as_float_array(A, name="A", ndim=2)
    m, n = A.shape
    if m == 0 or n == 0:
        return 0
    _, s, _ = svd_jacobi(A, full_matrices=False)
    if s.size == 0 or s[0] == 0.0:
        return 0
    cutoff = tol if tol is not None else EPS * max(m, n) * s[0]
    return int(np.sum(s > cutoff))


def truncated_svd(A, k):
    """Best rank-``k`` components: ``(U_k, s_k, Vt_k)`` (Eckart--Young)."""
    A = as_float_array(A, name="A", ndim=2)
    m, n = A.shape
    kmax = min(m, n)
    if not (0 <= int(k) <= kmax):
        raise ValueError(f"k must satisfy 0 <= k <= {kmax}, got {k}")
    U, s, Vt = svd_jacobi(A, full_matrices=False)
    return U[:, :k].copy(), s[:k].copy(), Vt[:k, :].copy()


def low_rank_approximation(A, k):
    """Best rank-``k`` approximation ``U_k Sigma_k Vt_k`` (Eckart--Young theorem)."""
    U_k, s_k, Vt_k = truncated_svd(A, k)
    if k == 0:
        return np.zeros_like(as_float_array(A, name="A", ndim=2))
    return (U_k * s_k) @ Vt_k


def eckart_young_error(A, k):
    """Exact Frobenius error of the best rank-``k`` approximation: ``sqrt(sum_{i>k} sigma_i^2)``."""
    A = as_float_array(A, name="A", ndim=2)
    kmax = min(A.shape)
    if not (0 <= int(k) <= kmax):
        raise ValueError(f"k must satisfy 0 <= k <= {kmax}, got {k}")
    _, s, _ = svd_jacobi(A, full_matrices=False)
    tail = s[int(k) :]
    return float(np.sqrt(np.sum(tail * tail)))
