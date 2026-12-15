"""LU tests: invariants PA = LU, solves/det/inverse vs LAPACK oracle, failures."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from b1_linalg import (
    SingularMatrixError,
    determinant,
    growth_factor,
    inverse,
    lu_det,
    lu_factor,
    lu_inverse,
    lu_solve,
    solve,
    wilkinson_growth_matrix,
)
from b1_linalg.metrics import lu_backward_error
from b1_linalg.utils import (
    back_substitution,
    forward_substitution,
    solve_triangular_lower,
    solve_triangular_upper,
)

EPS = np.finfo(float).eps


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
def test_pa_equals_lu_and_structure(n):
    rng = np.random.default_rng(n)
    A = rng.standard_normal((n, n)) + n * np.eye(n)
    P, L, U = lu_factor(A)
    assert lu_backward_error(P, L, U, A) < 1e-12
    assert np.allclose(L, np.tril(L), atol=0)
    assert np.allclose(np.diag(L), np.ones(n))
    assert np.allclose(U, np.triu(U), atol=0)
    assert np.allclose(P @ P.T, np.eye(n))
    assert set(np.unique(P)) <= {-0.0, 0.0, 1.0}


@pytest.mark.parametrize("n", [1, 2, 4, 7, 10])
def test_solve_det_inverse_against_oracle(n):
    rng = np.random.default_rng(100 + n)
    A = rng.standard_normal((n, n)) + 2 * n * np.eye(n)
    x_true = rng.standard_normal(n)
    b = A @ x_true
    x = solve(A, b)
    assert np.linalg.norm(x - x_true) < 1e-10 * n
    assert np.allclose(solve(A, b), np.linalg.solve(A, b), atol=1e-9)
    assert determinant(A) == pytest.approx(np.linalg.det(A), rel=1e-9, abs=1e-9)
    P, L, U = lu_factor(A)
    assert lu_det(P, L, U) == pytest.approx(np.linalg.det(A), rel=1e-9, abs=1e-9)
    assert np.linalg.norm(A @ inverse(A) - np.eye(n)) < 1e-10 * n
    assert np.linalg.norm(A @ lu_inverse(P, L, U) - np.eye(n)) < 1e-10 * n
    B = rng.standard_normal((n, 3))
    assert np.allclose(lu_solve(P, L, U, B), np.linalg.solve(A, B), atol=1e-9)


def test_1x1_and_negative_determinant():
    assert determinant([[-4.0]]) == -4.0
    assert np.allclose(solve([[2.0]], [6.0]), [3.0])
    P, L, U = lu_factor([[0.0, 1.0], [1.0, 0.0]])
    assert determinant([[0.0, 1.0], [1.0, 0.0]]) == pytest.approx(-1.0)


def test_singular_matrix_fails_loudly():
    with pytest.raises(SingularMatrixError) as exc:
        lu_factor(np.zeros((3, 3)))
    assert exc.value.residual == 0.0
    assert exc.value.iterations is not None
    with pytest.raises(SingularMatrixError):
        solve(np.array([[1.0, 2.0], [2.0, 4.0]]), np.array([1.0, 2.0]))
    with pytest.raises(SingularMatrixError):
        inverse(np.zeros((2, 2)))


def test_no_pivoting_zero_pivot_fails():
    with pytest.raises(SingularMatrixError):
        lu_factor(np.array([[0.0, 1.0], [1.0, 1.0]]), pivoting=False)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        lu_factor(np.ones((2, 3)))
    with pytest.raises(ValueError):
        lu_factor([[np.inf, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        solve(np.eye(3), np.ones(2))
    with pytest.raises(ValueError):
        lu_solve(np.eye(2), np.eye(2), np.eye(2), np.ones((3, 2)))


def test_wilkinson_growth_factor():
    for n in [4, 6, 8, 10]:
        A = wilkinson_growth_matrix(n)
        g_no_pivot = growth_factor(A, pivoting=False)
        assert g_no_pivot == pytest.approx(2.0 ** (n - 1), rel=1e-12)
        # partial-pivoting ties on this matrix mean growth can match the bound
        assert growth_factor(A, pivoting=True) <= g_no_pivot
    with pytest.raises(ValueError):
        wilkinson_growth_matrix(0)
    with pytest.raises(SingularMatrixError):
        growth_factor(np.zeros((3, 3)))


def test_epsilon_pivot_failure_and_rescue():
    eps = 1e-12
    A = np.array([[eps, 1.0], [1.0, 1.0]])
    b = np.array([1.0, 2.0])
    x_pivot = solve(A, b, pivoting=True)
    x_no_pivot = solve(A, b, pivoting=False)
    res_pivot = np.linalg.norm(A @ x_pivot - b)
    res_no_pivot = np.linalg.norm(A @ x_no_pivot - b)
    assert res_pivot < 1e-10
    assert res_no_pivot > 100 * res_pivot


def test_triangular_solves():
    rng = np.random.default_rng(7)
    n = 6
    L = np.tril(rng.standard_normal((n, n))) + n * np.eye(n)
    U = np.triu(rng.standard_normal((n, n))) + n * np.eye(n)
    b = rng.standard_normal(n)
    assert np.allclose(forward_substitution(L, b), np.linalg.solve(L, b))
    assert np.allclose(back_substitution(U, b), np.linalg.solve(U, b))
    assert np.allclose(solve_triangular_lower(L, b), np.linalg.solve(L, b))
    assert np.allclose(solve_triangular_upper(U, b), np.linalg.solve(U, b))
    B = rng.standard_normal((n, 2))
    assert np.allclose(forward_substitution(L, B), np.linalg.solve(L, B))
    with pytest.raises(SingularMatrixError):
        forward_substitution(np.array([[0.0, 0.0], [1.0, 1.0]]), np.ones(2))
    with pytest.raises(SingularMatrixError):
        back_substitution(np.array([[1.0, 1.0], [0.0, 0.0]]), np.ones(2))
    with pytest.raises(ValueError):
        forward_substitution(np.ones((2, 3)), np.ones(2))


def test_empty_matrix():
    P, L, U = lu_factor(np.empty((0, 0)))
    assert determinant(np.empty((0, 0))) == 1.0
    assert inverse(np.empty((0, 0))).shape == (0, 0)


@st.composite
def dominant_matrices(draw):
    n = draw(st.integers(min_value=1, max_value=5))
    entries = draw(
        st.lists(
            st.lists(st.floats(min_value=-2, max_value=2, allow_nan=False, allow_infinity=False), min_size=n, max_size=n),
            min_size=n,
            max_size=n,
        )
    )
    A = np.array(entries, dtype=float) + (2 * n + 1) * np.eye(n)
    return A


@given(dominant_matrices())
@settings(max_examples=40, deadline=None)
def test_hypothesis_pa_lu_and_solve(A):
    n = A.shape[0]
    P, L, U = lu_factor(A)
    assert lu_backward_error(P, L, U, A) < 1e-12
    x_true = np.ones(n)
    assert np.linalg.norm(solve(A, A @ x_true) - x_true) < 1e-9 * max(1, n)


def test_backward_error_scales_with_n_not_kappa():
    rng = np.random.default_rng(3)
    for n in [10, 30]:
        A = rng.standard_normal((n, n))
        U0, _ = np.linalg.qr(A)
        V0, _ = np.linalg.qr(rng.standard_normal((n, n)))
        s = np.logspace(0, -6, n)
        A_ill = (U0 * s) @ V0
        P, L, U = lu_factor(A_ill)
        assert lu_backward_error(P, L, U, A_ill) < 50 * n * EPS
