"""SVD tests: both algorithms, Eckart-Young, pinv/rank, ill-conditioning."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from b1_linalg import (
    ConvergenceError,
    eckart_young_error,
    eigh_qr,
    low_rank_approximation,
    matrix_rank,
    pinv,
    svd,
    svd_golub_kahan,
    svd_jacobi,
    truncated_svd,
)
from b1_linalg.metrics import svd_backward_error


def recon(U, s, Vt):
    Sigma = np.zeros((U.shape[1], Vt.shape[0]))
    k = min(len(s), Sigma.shape[0], Sigma.shape[1])
    Sigma[:k, :k] = np.diag(s[:k])
    return U @ Sigma @ Vt


@pytest.mark.parametrize("shape", [(5, 3), (3, 5), (4, 4), (1, 4), (4, 1), (6, 6)])
@pytest.mark.parametrize("method", [svd_jacobi, svd_golub_kahan])
@pytest.mark.parametrize("full", [False, True])
def test_svd_invariants_and_oracle(shape, method, full):
    rng = np.random.default_rng(shape[0] * 13 + shape[1])
    A = rng.standard_normal(shape)
    U, s, Vt = method(A, full_matrices=full)
    m, n = shape
    k = min(m, n)
    assert len(s) == k
    assert np.all(np.diff(s) <= 0)
    assert svd_backward_error(A, U, s, Vt) < 1e-12
    assert np.linalg.norm(U.T @ U - np.eye(U.shape[1])) < 1e-10
    assert np.linalg.norm(Vt @ Vt.T - np.eye(Vt.shape[0])) < 1e-10
    s_ref = np.linalg.svd(A, compute_uv=False)
    assert np.allclose(s, s_ref, atol=1e-10, rtol=1e-9)


def test_svd_dispatcher_and_errors():
    A = np.eye(3)
    for method in ["jacobi", "golub_kahan"]:
        U, s, Vt = svd(A, method=method)
        assert np.allclose(s, [1, 1, 1])
    with pytest.raises(ValueError):
        svd(A, method="nope")
    with pytest.raises(ConvergenceError) as exc:
        svd_jacobi(np.random.default_rng(0).standard_normal((5, 5)), max_sweeps=1)
    assert exc.value.iterations == 1


def test_known_singular_values():
    A = np.diag([3.0, 0.0, 1.0])
    U, s, Vt = svd_jacobi(A)
    assert np.allclose(s, [3, 1, 0])
    assert np.linalg.norm(recon(U, s, Vt) - A) < 1e-12


def test_zero_matrix():
    U, s, Vt = svd_jacobi(np.zeros((3, 4)))
    assert np.allclose(s, [0, 0, 0])
    assert np.linalg.norm(U.T @ U - np.eye(3)) < 1e-12
    U2, s2, Vt2 = svd_golub_kahan(np.zeros((2, 2)))
    assert np.allclose(s2, [0, 0])
    assert np.linalg.norm(recon(U2, s2, Vt2)) < 1e-12


def test_eckart_young_every_k():
    rng = np.random.default_rng(21)
    B = rng.standard_normal((7, 3))
    C = rng.standard_normal((3, 5))
    A = B @ C
    _, s_ref, _ = np.linalg.svd(A, full_matrices=False)
    for k in range(0, 4):
        approx = low_rank_approximation(A, k)
        err = np.linalg.norm(A - approx)
        expected = float(np.sqrt(np.sum(s_ref[k:] ** 2)))
        assert err == pytest.approx(expected, rel=1e-8, abs=1e-10)
        assert eckart_young_error(A, k) == pytest.approx(expected, rel=1e-8, abs=1e-10)
        U_k, s_k, Vt_k = truncated_svd(A, k)
        assert U_k.shape == (7, k) and Vt_k.shape == (k, 5)
        assert np.linalg.norm(recon(U_k, s_k, Vt_k) - approx) < 1e-10
    with pytest.raises(ValueError):
        low_rank_approximation(A, 6)
    with pytest.raises(ValueError):
        eckart_young_error(A, -1)


def test_pinv_moore_penrose_and_rank():
    rng = np.random.default_rng(31)
    A = rng.standard_normal((6, 4))
    assert np.allclose(pinv(A), np.linalg.pinv(A), atol=1e-10)
    B = rng.standard_normal((5, 2)) @ rng.standard_normal((2, 4))
    P = pinv(B)
    assert np.linalg.norm(B @ P @ B - B) < 1e-10
    assert np.linalg.norm(P @ B @ P - P) < 1e-10
    assert matrix_rank(B) == 2
    assert matrix_rank(A) == 4
    assert matrix_rank(np.zeros((3, 3))) == 0
    assert matrix_rank(A, tol=1e3) == 0
    assert np.allclose(pinv(np.zeros((2, 3))), np.zeros((3, 2)))
    assert pinv(np.empty((0, 3))).shape == (3, 0)
    assert matrix_rank(np.empty((0, 3))) == 0


def test_bidiagonalize_structure():
    from b1_linalg.svd import bidiagonalize

    rng = np.random.default_rng(4)
    for shape in [(5, 3), (3, 5), (4, 4)]:
        A = rng.standard_normal(shape)
        U, B, V = bidiagonalize(A)
        assert np.linalg.norm(U @ B @ V.T - A) < 1e-11
        m, n = shape
        for i in range(m):
            for j in range(n):
                if j < i or j > i + 1:
                    assert B[i, j] == 0.0


def test_empty_shapes():
    U, s, Vt = svd_jacobi(np.empty((0, 3)))
    assert s.shape == (0,)
    U, s, Vt = svd_golub_kahan(np.empty((3, 0)))
    assert s.shape == (0,)


def test_small_singular_values_jacobi_beats_normal_equations():
    rng = np.random.default_rng(12)
    n = 6
    U0, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V0, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s_true = np.logspace(0, -8, n)
    A = (U0 * s_true) @ V0
    _, s_jac, _ = svd_jacobi(A)
    rel_jac = abs(s_jac[-1] - s_true[-1]) / s_true[-1]
    lam, _ = eigh_qr(A.T @ A)
    s_ata = np.sqrt(max(lam[0], 0.0))
    rel_ata = abs(s_ata - s_true[-1]) / s_true[-1]
    assert rel_jac < 1e-6
    assert rel_jac < rel_ata


@st.composite
def small_rectangles(draw):
    m = draw(st.integers(min_value=1, max_value=5))
    n = draw(st.integers(min_value=1, max_value=5))
    entries = draw(
        st.lists(
            st.lists(st.floats(min_value=-2, max_value=2, allow_nan=False, allow_infinity=False), min_size=n, max_size=n),
            min_size=m,
            max_size=m,
        )
    )
    return np.array(entries, dtype=float)


@given(small_rectangles())
@settings(max_examples=25, deadline=None)
def test_hypothesis_svd_reconstruction(A):
    U, s, Vt = svd_jacobi(A)
    assert svd_backward_error(A, U, s, Vt) < 1e-10
    s_ref = np.linalg.svd(A, compute_uv=False)
    assert np.allclose(s, s_ref, atol=1e-8, rtol=1e-8)
