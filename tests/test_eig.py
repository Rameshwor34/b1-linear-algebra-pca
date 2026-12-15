"""Eigen tests: QR algorithm and Jacobi cross-check, power/Rayleigh, failures."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from b1_linalg import (
    ConvergenceError,
    eigh,
    eigh_jacobi,
    eigh_qr,
    power_iteration,
    rayleigh_quotient_iteration,
    wilkinson_growth_matrix,
)
from b1_linalg.eig import tridiagonalize, wilkinson_shift
from b1_linalg.metrics import eigh_backward_error


def symmetric(rng, n):
    B = rng.standard_normal((n, n))
    return B + B.T


@pytest.mark.parametrize("n", [1, 2, 3, 5, 10, 20])
@pytest.mark.parametrize("solver", [eigh_qr, eigh_jacobi])
def test_eigh_invariants_and_oracle(n, solver):
    rng = np.random.default_rng(n * 7)
    S = symmetric(rng, n) if n > 1 else np.array([[3.5]])
    lam, V = solver(S)
    assert np.all(np.diff(lam) >= 0)
    assert eigh_backward_error(S, lam, V) < 1e-12
    assert np.linalg.norm(V.T @ V - np.eye(n)) < 1e-12
    assert np.max(np.abs(lam - np.linalg.eigvalsh(S))) < 1e-9 * max(1.0, np.linalg.norm(S))


def test_clustered_and_repeated_eigenvalues():
    S = np.diag([5.0, 1.0, 2.0, 1.0, 2.0, 1.0])
    for solver in [eigh_qr, eigh_jacobi]:
        lam, V = solver(S)
        assert np.allclose(lam, [1, 1, 1, 2, 2, 5])
        assert eigh_backward_error(S, lam, V) < 1e-12


def test_qr_and_jacobi_agree():
    rng = np.random.default_rng(4)
    S = symmetric(rng, 12)
    lam_qr, _ = eigh_qr(S)
    lam_jac, _ = eigh_jacobi(S)
    assert np.allclose(lam_qr, lam_jac, atol=1e-10)


def test_tridiagonalize_reconstruction_and_structure():
    rng = np.random.default_rng(9)
    S = symmetric(rng, 9)
    T, V = tridiagonalize(S)
    assert np.linalg.norm(S - V @ T @ V.T) < 1e-12
    for i in range(9):
        for j in range(9):
            if abs(i - j) > 1:
                assert T[i, j] == 0.0


def test_diagonal_matrix_known_spectrum():
    S = np.diag([3.0, -1.0, 2.0])
    lam, V = eigh_qr(S)
    assert np.allclose(lam, [-1, 2, 3])
    assert np.allclose(np.abs(V), np.eye(3)[:, [1, 2, 0]], atol=1e-12)


def test_psd_via_btb():
    rng = np.random.default_rng(6)
    B = rng.standard_normal((10, 6))
    S = B.T @ B
    lam, V = eigh_qr(S)
    assert np.all(lam >= -1e-10)
    assert eigh_backward_error(S, lam, V) < 1e-12


def test_non_symmetric_and_bad_method_raise():
    with pytest.raises(ValueError):
        eigh_qr(np.array([[1.0, 2.0], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        eigh_jacobi(np.ones((2, 3)))
    with pytest.raises(ValueError):
        eigh(np.eye(2), method="power")


def test_eigh_dispatcher():
    S = np.diag([2.0, 1.0])
    assert np.allclose(eigh(S, method="jacobi")[0], [1, 2])
    assert np.allclose(eigh(S)[0], [1, 2])


def test_power_iteration_dominant():
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    S = (Q * np.array([5.0, 2.0, 1.0, 0.5, 0.1, -1.0])) @ Q.T
    lam, v = power_iteration(S)
    assert lam == pytest.approx(5.0, abs=1e-8)
    assert np.linalg.norm(S @ v - lam * v) < 1e-8
    assert abs(v @ Q[:, 0]) == pytest.approx(1.0, abs=1e-6)


def test_power_iteration_negative_dominant_and_failures():
    lam, v = power_iteration(np.diag([-4.0, 1.0, 0.5]))
    assert lam == pytest.approx(-4.0, abs=1e-10)
    with pytest.raises(ConvergenceError) as exc:
        power_iteration(np.diag([1.0, -1.0, 0.5]), tol=1e-14, max_iter=3)
    assert exc.value.iterations == 3
    assert np.isfinite(exc.value.residual)
    with pytest.raises(ValueError):
        power_iteration(np.ones((2, 3)))
    with pytest.raises(ValueError):
        power_iteration(np.eye(3), v0=np.zeros(3))
    from b1_linalg import SingularMatrixError

    with pytest.raises(SingularMatrixError):
        power_iteration(np.zeros((3, 3)))


def test_rayleigh_quotient_iteration():
    rng = np.random.default_rng(8)
    S = symmetric(rng, 6)
    lam, v = rayleigh_quotient_iteration(S)
    assert np.linalg.norm(S @ v - lam * v) < 1e-9
    spectrum = np.linalg.eigvalsh(S)
    assert min(abs(lam - value) for value in spectrum) < 1e-8
    with pytest.raises(ValueError):
        rayleigh_quotient_iteration(np.ones((2, 3)))


def test_rayleigh_exact_shift_branch():
    A = np.diag([2.0, 1.0])
    lam, v = rayleigh_quotient_iteration(A, v0=np.array([1.0, 0.0]), mu0=2.0)
    assert lam == pytest.approx(2.0, abs=1e-10)
    with pytest.raises(ValueError):
        rayleigh_quotient_iteration(np.eye(2), v0=np.zeros(2))


def test_wilkinson_shift_properties():
    assert wilkinson_shift(1.0, 0.0, 3.0) == 3.0
    mu = wilkinson_shift(0.0, 1.0, 0.0)
    assert mu == pytest.approx(-1.0, abs=1e-12)
    mu2 = wilkinson_shift(4.0, 1.0, 1.0)
    eigs = np.linalg.eigvalsh(np.array([[4.0, 1.0], [1.0, 1.0]]))
    assert min(abs(mu2 - e) for e in eigs) < 1e-12


def test_convergence_error_carries_diagnostics():
    rng = np.random.default_rng(0)
    S = symmetric(rng, 8)
    with pytest.raises(ConvergenceError) as exc:
        eigh_qr(S, max_iter=1)
    assert exc.value.iterations >= 1
    assert np.isfinite(exc.value.residual)
    with pytest.raises(ConvergenceError) as exc2:
        eigh_jacobi(S, max_sweeps=1, tol=1e-15)
    assert exc2.value.iterations == 1


def test_wilkinson_matrix_is_eigen_illuminating():
    A = wilkinson_growth_matrix(6)
    lam, V = eigh_qr(A + A.T)
    S = A + A.T
    assert eigh_backward_error(S, lam, V) < 1e-12


@st.composite
def symmetric_matrices(draw):
    n = draw(st.integers(min_value=1, max_value=6))
    entries = draw(
        st.lists(
            st.lists(st.floats(min_value=-2, max_value=2, allow_nan=False, allow_infinity=False), min_size=n, max_size=n),
            min_size=n,
            max_size=n,
        )
    )
    B = np.array(entries, dtype=float)
    return B + B.T


@given(symmetric_matrices())
@settings(max_examples=30, deadline=None)
def test_hypothesis_eigh_invariants(S):
    lam, V = eigh_qr(S)
    n = S.shape[0]
    assert np.all(np.diff(lam) >= -1e-12)
    assert eigh_backward_error(S, lam, V) < 1e-10
    assert np.linalg.norm(V.T @ V - np.eye(n)) < 1e-9
    assert np.max(np.abs(lam - np.linalg.eigvalsh(S))) < 1e-8 * max(1.0, np.linalg.norm(S))
