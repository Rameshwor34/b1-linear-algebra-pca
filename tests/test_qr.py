"""QR tests: CGS/MGS/Householder/Givens invariants, least squares, utils."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import linalg as sla

from b1_linalg import (
    SingularMatrixError,
    least_squares,
    qr,
    qr_cgs,
    qr_givens,
    qr_householder,
    qr_mgs,
)
from b1_linalg.metrics import qr_backward_error
from b1_linalg.utils import (
    apply_givens_left,
    apply_givens_right,
    apply_householder_symmetric,
    canonical_signs,
    fro_norm,
    givens_rotation,
    householder_vector,
    inf_norm,
    mat_inf_norm,
    one_norm,
    sign_canonical,
    vec_norm,
)

METHODS = [qr_cgs, qr_mgs, qr_householder, qr_givens]
SHAPES = [(5, 3), (3, 5), (4, 4), (1, 3), (3, 1), (6, 2), (2, 6)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("mode", ["reduced", "full"])
def test_qr_invariants(shape, method, mode):
    rng = np.random.default_rng(shape[0] * 31 + shape[1])
    A = rng.standard_normal(shape)
    Q, R = method(A, mode=mode)
    m, n = shape
    k = min(m, n)
    if mode == "reduced":
        assert Q.shape == (m, k) and R.shape == (k, n)
        assert np.linalg.norm(Q.T @ Q - np.eye(k)) < 1e-10
    else:
        assert Q.shape == (m, m) and R.shape == (m, n)
        assert np.linalg.norm(Q.T @ Q - np.eye(m)) < 1e-10
    assert qr_backward_error(Q, R, A) < 1e-12
    for i in range(R.shape[0]):
        for j in range(min(i, R.shape[1])):
            assert R[i, j] == 0.0


@pytest.mark.parametrize("shape", [(6, 3), (5, 5), (8, 4)])
def test_householder_matches_scipy_oracle(shape):
    rng = np.random.default_rng(11)
    A = rng.standard_normal(shape)
    Q, R = qr_householder(A)
    Q_ref, R_ref = sla.qr(A, mode="economic")
    assert np.allclose(np.abs(np.diag(R)), np.abs(np.diag(R_ref)), rtol=1e-10, atol=1e-12)
    assert np.linalg.norm(Q @ R - A) < 1e-12
    assert np.linalg.norm(Q_ref @ R_ref - A) < 1e-12


def test_qr_dispatcher_and_errors():
    A = np.eye(3)
    for name in ["householder", "mgs", "cgs", "givens"]:
        Q, R = qr(A, method=name)
        assert np.allclose(Q @ R, A)
    with pytest.raises(ValueError):
        qr(A, method="nope")
    with pytest.raises(ValueError):
        qr_householder(A, mode="thin")
    with pytest.raises(ValueError):
        qr_cgs(A, mode="thin")


def test_least_squares_against_oracle():
    rng = np.random.default_rng(5)
    A = rng.standard_normal((20, 5))
    x_true = rng.standard_normal(5)
    b = A @ x_true + 0.01 * rng.standard_normal(20)
    for method in ["householder", "mgs", "givens"]:
        x = least_squares(A, b, method=method)
        x_ref, *_ = sla.lstsq(A, b)
        assert np.allclose(x, x_ref, atol=1e-8)
    B = rng.standard_normal((20, 2))
    assert np.allclose(least_squares(A, B), sla.lstsq(A, B)[0], atol=1e-8)
    assert np.linalg.norm(A @ least_squares(A, b) - b) <= np.linalg.norm(
        A @ x_true - b
    ) + 1e-9


def test_least_squares_failures():
    A = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    with pytest.raises(SingularMatrixError):
        least_squares(A, np.ones(3))
    with pytest.raises(ValueError):
        least_squares(np.ones((2, 3)), np.ones(2))
    with pytest.raises(ValueError):
        least_squares(np.eye(3), np.ones(2))


def test_gram_schmidt_zero_column_raises():
    A = np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    with pytest.raises(SingularMatrixError):
        qr_cgs(A)
    with pytest.raises(SingularMatrixError):
        qr_mgs(A.copy())


def test_householder_vector_reflects_to_first_axis():
    x = np.array([2.1, 1.3, -0.4])
    v, beta = householder_vector(x)
    Hx = x - beta * v * float(v @ x)
    assert np.allclose(Hx, [-np.linalg.norm(x), 0, 0], atol=1e-12)
    v0, beta0 = householder_vector(np.zeros(3))
    assert beta0 == 0.0 and np.allclose(v0, 0)
    with pytest.raises(ValueError):
        householder_vector(np.array([]))


def test_householder_symmetric_application():
    rng = np.random.default_rng(2)
    A = rng.standard_normal((5, 5))
    A = A + A.T
    v, beta = householder_vector(rng.standard_normal(3))
    H = np.eye(3) - beta * np.outer(v, v)
    B = A.copy()
    apply_householder_symmetric(B, v, beta, start=2)
    expected = A.copy()
    expected[2:, 2:] = H @ A[2:, 2:] @ H
    # border entries (row/col 2 against 0..1) are untouched by the trailing helper
    assert np.allclose(B[2:, 2:], expected[2:, 2:], atol=1e-12)


def test_givens_utilities():
    c, s, r = givens_rotation(3.0, 4.0)
    assert (c, s, r) == (0.6, 0.8, 5.0)
    assert givens_rotation(2.0, 0.0) == (1.0, 0.0, 2.0)
    assert givens_rotation(0.0, -3.0) == (0.0, 1.0, 3.0)
    assert givens_rotation(0.0, 0.0) == (1.0, 0.0, 0.0)
    A = np.array([[3.0, 1.0], [4.0, 1.0]])
    apply_givens_left(A, 0, 1, c, s)
    assert np.allclose(A, [[5.0, 1.4], [0.0, -0.2]], atol=1e-14)
    B = np.eye(3)
    apply_givens_right(B, 0, 1, c, s)
    G = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    # apply_givens_right right-multiplies by [[c, s], [-s, c]] on columns (0, 1)
    assert np.allclose(B, G, atol=1e-14)


def test_norms_and_sign_utilities():
    x = np.array([3.0, -4.0])
    assert vec_norm(x) == 5.0
    assert vec_norm(x, ord=1) == 7.0
    assert vec_norm(x, ord=np.inf) == 4.0
    assert inf_norm(x) == 4.0
    assert fro_norm(np.array([[3.0, 4.0]])) == 5.0
    A = np.array([[1.0, -2.0], [3.0, 4.0]])
    assert one_norm(A) == 6.0
    assert mat_inf_norm(A) == 7.0
    assert one_norm(np.empty((0, 0))) == 0.0
    with pytest.raises(ValueError):
        vec_norm(x, ord=3)
    assert np.allclose(sign_canonical(np.array([-2.0, 1.0])), [2.0, -1.0])
    assert np.allclose(sign_canonical(np.array([2.0, -1.0])), [2.0, -1.0])
    V = np.array([[-1.0, 2.0], [0.1, -3.0]])
    assert np.allclose(canonical_signs(V, axis=0), [[1.0, -2.0], [-0.1, 3.0]])
    assert np.allclose(canonical_signs(V, axis=1), [[-1.0, 2.0], [-0.1, 3.0]])


@st.composite
def small_matrices(draw):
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


@given(small_matrices())
@settings(max_examples=30, deadline=None)
def test_hypothesis_householder_qr_invariants(A):
    m, n = A.shape
    k = min(m, n)
    Q, R = qr_householder(A, mode="reduced")
    assert np.linalg.norm(Q @ R - A) < 1e-9 * max(1.0, np.linalg.norm(A))
    assert np.linalg.norm(Q.T @ Q - np.eye(k)) < 1e-9
    if m >= n and np.linalg.matrix_rank(A) == n:
        Q2, R2 = qr_mgs(A, mode="reduced")
        assert np.linalg.norm(Q2 @ R2 - A) < 1e-9 * max(1.0, np.linalg.norm(A))
