"""Ill-conditioned suites (Hilbert, Vandermonde, Lauchli) and metrics (E1-E3)."""

import numpy as np
import pytest

from b1_linalg import (
    eigh_qr,
    growth_factor,
    lu_factor,
    qr_cgs,
    qr_householder,
    qr_mgs,
    solve,
    svd_jacobi,
    wilkinson_growth_matrix,
)
from b1_linalg.metrics import (
    abs_cos,
    condition_number,
    eigh_backward_error,
    lu_backward_error,
    orthogonality_error,
    qr_backward_error,
    subspace_cos,
    svd_backward_error,
)

EPS = np.finfo(float).eps


def hilbert(n):
    i, j = np.indices((n, n))
    return 1.0 / (i + j + 1.0)


def vandermonde(n):
    x = np.linspace(0.05, 1.0, n)
    return np.vander(x, increasing=True)


def lauchli(n, eps):
    A = np.zeros((n + 1, n))
    A[0, :] = 1.0
    A[1:, :] = eps * np.eye(n)
    return A


@pytest.mark.parametrize("n", [5, 8, 10])
def test_hilbert_backward_errors(n):
    H = hilbert(n)
    P, L, U = lu_factor(H)
    assert lu_backward_error(P, L, U, H) < 100 * n * EPS
    lam, V = eigh_qr(H)
    assert eigh_backward_error(H, lam, V) < 100 * n * EPS
    U_svd, s, Vt = svd_jacobi(H)
    assert svd_backward_error(H, U_svd, s, Vt) < 100 * n * EPS
    assert np.allclose(lam, np.linalg.eigvalsh(H), atol=1e-8)


@pytest.mark.parametrize("n", [6, 8])
def test_vandermonde_backward_errors(n):
    A = vandermonde(n)
    P, L, U = lu_factor(A)
    assert lu_backward_error(P, L, U, A) < 200 * n * EPS
    Q, R = qr_householder(A)
    assert qr_backward_error(Q, R, A) < 200 * n * EPS
    b = A @ np.ones(n)
    x = solve(A, b)
    assert np.linalg.norm(A @ x - b) / np.linalg.norm(b) < 1e-8


def test_lauchli_orthogonality_ordering():
    # E2: loss of orthogonality ~ kappa^2 (CGS), kappa (MGS), eps (Householder)
    for exponent in [4, 6, 8]:
        eps = 10.0 ** (-exponent)
        A = lauchli(6, eps)
        Q_cgs, _ = qr_cgs(A)
        Q_mgs, _ = qr_mgs(A)
        Q_hh, _ = qr_householder(A)
        e_cgs = orthogonality_error(Q_cgs)
        e_mgs = orthogonality_error(Q_mgs)
        e_hh = orthogonality_error(Q_hh)
        assert e_hh < 1e-12
        assert e_mgs < e_cgs or exponent <= 4
    eps = 1e-8
    A = lauchli(6, eps)
    assert orthogonality_error(qr_cgs(A)[0]) > 1e-3
    assert orthogonality_error(qr_householder(A)[0]) < 1e-13


def test_lauchli_householder_stays_at_machine_precision():
    for exponent in [2, 4, 6, 8, 10, 12]:
        A = lauchli(6, 10.0 ** (-exponent))
        Q, R = qr_householder(A)
        assert orthogonality_error(Q) < 1e-12
        assert qr_backward_error(Q, R, A) < 1e-12


def test_wilkinson_growth_doubles_without_pivoting():
    for n in [5, 8, 12]:
        A = wilkinson_growth_matrix(n)
        assert growth_factor(A, pivoting=False) == pytest.approx(2.0 ** (n - 1), rel=1e-12)
        assert growth_factor(A, pivoting=True) <= 2.0 ** (n - 1)


def test_near_singular_backward_small_forward_grows():
    rng = np.random.default_rng(0)
    n = 8
    U0, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V0, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.logspace(0, -10, n)
    A = (U0 * s) @ V0
    P, L, U = lu_factor(A)
    assert lu_backward_error(P, L, U, A) < 100 * n * EPS
    b = rng.standard_normal(n)
    x_resid = np.linalg.norm(A @ solve(A, b) - b) / np.linalg.norm(b)
    # forward residual may grow like kappa * eps (~1e-6 here); the backward
    # error above is the quantity that must stay at n*eps level.
    assert x_resid < 1e-6


def test_metrics_on_exact_factors():
    rng = np.random.default_rng(3)
    A = rng.standard_normal((6, 6)) + 6 * np.eye(6)
    P, L, U = lu_factor(A)
    assert lu_backward_error(P, L, U, A) < 1e-14
    assert orthogonality_error(np.eye(4)) == 0.0
    assert condition_number(np.array([10.0, 1.0])) == 10.0
    assert np.isinf(condition_number(np.array([1.0, 0.0])))
    with pytest.raises(ValueError):
        condition_number(np.array([]))
    assert abs_cos(np.array([1.0, 0.0]), np.array([-2.0, 0.0])) == 1.0
    assert abs_cos(np.zeros(3), np.ones(3)) == 0.0
    Q, _ = qr_householder(A)
    assert subspace_cos(Q, Q) == pytest.approx(1.0, abs=1e-9)
    e1 = np.eye(4)[:, :2]
    e2 = np.eye(4)[:, 2:]
    assert subspace_cos(e1, e2) == pytest.approx(0.0, abs=1e-12)
    assert subspace_cos(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.0
