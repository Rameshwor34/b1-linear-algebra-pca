"""PCA tests: three solvers agree, whitening identities, sklearn oracle (E6)."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.datasets import load_digits, load_iris, load_wine

from b1_linalg import PCA
from b1_linalg.utils import NotFittedError


def correlated_data(seed=0, n=300, d=5):
    rng = np.random.default_rng(seed)
    mix = np.eye(d)
    mix[0, 1] = 1.6
    mix[1, 2] = 0.8
    mix[3, 4] = 1.1
    scales = mix * np.array([2.0, 1.0, 0.6, 1.4, 0.3])
    return rng.standard_normal((n, d)) @ scales


def cov(Z):
    return np.cov(Z, rowvar=False)


@pytest.mark.parametrize("solver", ["svd", "covariance", "power"])
def test_pca_solver_attributes(solver):
    X = correlated_data()
    pca = PCA(solver=solver).fit(X)
    assert pca.components_.shape == (5, 5)
    assert pca.explained_variance_.shape == (5,)
    assert np.all(np.diff(pca.explained_variance_) <= 1e-12)
    assert pca.explained_variance_ratio_.sum() == pytest.approx(1.0, abs=1e-10)
    assert np.allclose(pca.mean_, X.mean(axis=0))
    scores = pca.transform(X)
    C = cov(scores)
    lam = np.diag(C)
    off = C - np.diag(lam)
    assert np.max(np.abs(off)) < 1e-8 * max(1.0, np.max(lam))
    assert np.allclose(lam, pca.explained_variance_, rtol=1e-8, atol=1e-10)


def test_solvers_agree_up_to_sign():
    X = correlated_data(seed=3)
    fits = {s: PCA(solver=s).fit(X) for s in ["svd", "covariance", "power"]}
    base = fits["svd"]
    for name, fit in fits.items():
        assert np.allclose(fit.explained_variance_ratio_, base.explained_variance_ratio_, atol=1e-9), name
        for i in range(5):
            cos = abs(float(fit.components_[i] @ base.components_[i]))
            assert cos > 0.9999, (name, i, cos)


@pytest.mark.parametrize("whiten", ["pca", "zca"])
def test_whitening_gives_identity_covariance(whiten):
    X = correlated_data(seed=5)
    pca = PCA(solver="svd", whiten=whiten).fit(X)
    Z = pca.transform(X)
    Cz = cov(Z)
    assert np.linalg.norm(Cz - np.eye(Cz.shape[0])) < 1e-10


def test_pca_whiten_shapes_and_inverse_roundtrip():
    X = correlated_data(seed=7)
    pca = PCA(whiten="pca").fit(X)
    Z = pca.transform(X)
    assert Z.shape == X.shape
    assert np.linalg.norm(pca.inverse_transform(Z) - X) < 1e-9
    pca_z = PCA(whiten="zca").fit(X)
    Zz = pca_z.transform(X)
    assert Zz.shape == X.shape
    assert np.linalg.norm(pca_z.inverse_transform(Zz) - X) < 1e-9


def test_zca_transform_is_symmetric_operator():
    rng = np.random.default_rng(2)
    half = rng.standard_normal((100, 4))
    X = np.vstack([half, -half])
    assert np.allclose(X.mean(axis=0), 0)
    pca = PCA(whiten="zca").fit(X)
    W = pca.transform(np.eye(4))
    assert np.allclose(W, W.T, atol=1e-10)
    ev = np.linalg.eigvalsh(W)
    assert np.all(ev > 0)


def test_zca_closest_to_original_among_rotations():
    X = correlated_data(seed=11)
    pca = PCA(whiten="zca").fit(X)
    Z = pca.transform(X)
    Xc = X - pca.mean_
    d_zca = np.linalg.norm(Z - Xc)
    Qmix = np.array([[0.0, 1.0, 0, 0, 0], [1.0, 0, 0, 0, 0], [0, 0, -1.0, 0, 0], [0, 0, 0, 0, 1.0], [0, 0, 0, 1.0, 0]])
    d_mix = np.linalg.norm(Z @ Qmix.T - Xc)
    assert d_zca <= d_mix + 1e-9


@pytest.mark.parametrize("ncomp", [1, 2, 5])
def test_n_components_int(ncomp):
    X = correlated_data(seed=13)
    pca = PCA(n_components=ncomp, solver="svd").fit(X)
    assert pca.n_components_ == ncomp
    assert pca.components_.shape == (ncomp, 5)
    assert pca.transform(X).shape == (300, ncomp)


def test_n_components_float_threshold():
    X = correlated_data(seed=17)
    pca = PCA(n_components=0.95, solver="svd").fit(X)
    assert pca.explained_variance_ratio_.sum() >= 0.95 - 1e-12
    if pca.n_components_ > 1:
        assert pca.explained_variance_ratio_[:-1].sum() < 0.95


def test_truncated_reconstruction_error_identity():
    X = correlated_data(seed=19)
    full = PCA().fit(X)
    k = 2
    part = PCA(n_components=k).fit(X)
    Xr = part.inverse_transform(part.transform(X))
    err_sq = float(np.sum((X - Xr) ** 2))
    expected = (X.shape[0] - 1) * float(np.sum(full.explained_variance_[k:]))
    assert err_sq == pytest.approx(expected, rel=1e-8)


def test_fit_transform_and_1d_data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 1)) * 3 + 2
    pca = PCA()
    Z = pca.fit_transform(X)
    assert Z.shape == (50, 1)
    assert pca.explained_variance_[0] == pytest.approx(float(np.var(X, ddof=1)), rel=1e-10)
    assert np.linalg.norm(pca.inverse_transform(Z) - X) < 1e-10


def test_constant_data_degenerate():
    X = np.tile(np.array([1.0, 2.0, 3.0]), (20, 1))
    pca = PCA(solver="power").fit(X)
    Z = pca.transform(X)
    assert np.allclose(Z, 0)
    assert np.allclose(pca.explained_variance_, 0)


def test_errors_fail_loudly():
    with pytest.raises(NotFittedError):
        PCA().transform(np.ones((3, 2)))
    with pytest.raises(NotFittedError):
        PCA().inverse_transform(np.ones((3, 2)))
    with pytest.raises(ValueError):
        PCA().fit(np.ones((1, 3)))
    with pytest.raises(ValueError):
        PCA(solver="nope").fit(np.ones((5, 2)))
    with pytest.raises(ValueError):
        PCA(whiten="nope")
    with pytest.raises(ValueError):
        PCA(n_components=0).fit(np.ones((5, 2)))
    with pytest.raises(ValueError):
        PCA(n_components=1.5).fit(np.ones((5, 2)))
    with pytest.raises(ValueError):
        PCA(n_components="2").fit(np.ones((5, 2)))
    with pytest.raises(ValueError):
        PCA(n_components=True).fit(np.ones((5, 2)))
    pca = PCA().fit(correlated_data(seed=1, n=40))
    with pytest.raises(ValueError):
        pca.transform(np.ones((3, 4)))
    with pytest.raises(ValueError):
        pca.inverse_transform(np.ones((3, 2)))
    pca_z = PCA(whiten="zca").fit(correlated_data(seed=1, n=40))
    with pytest.raises(ValueError):
        pca_z.inverse_transform(np.ones((3, 2)))


@pytest.mark.parametrize("dataset", ["iris", "wine", "digits"])
def test_against_sklearn_oracle(dataset):
    if dataset == "iris":
        X = load_iris().data
    elif dataset == "wine":
        X = load_wine().data
    else:
        X = load_digits().data
    from sklearn.decomposition import PCA as SklearnPCA

    ours = PCA(solver="svd").fit(X)
    ref = SklearnPCA().fit(X)
    assert np.max(np.abs(ours.explained_variance_ratio_ - ref.explained_variance_ratio_)) < 1e-10
    significant = ref.explained_variance_ > 1e-12 * float(np.max(ref.explained_variance_))
    for i in np.nonzero(significant)[0]:
        cos = abs(float(ours.components_[i] @ ref.components_[i]))
        assert cos > 0.9999, (dataset, i, cos)
    if np.any(~significant):
        from b1_linalg.metrics import subspace_cos

        tail_ours = ours.components_[~significant].T
        tail_ref = ref.components_[~significant].T
        assert subspace_cos(tail_ours, tail_ref) > 0.9999


@st.composite
def pca_datasets(draw):
    n = draw(st.integers(min_value=20, max_value=60))
    d = draw(st.integers(min_value=2, max_value=5))
    entries = draw(
        st.lists(
            st.lists(st.floats(min_value=-3, max_value=3, allow_nan=False, allow_infinity=False), min_size=d, max_size=d),
            min_size=n,
            max_size=n,
        )
    )
    return np.array(entries, dtype=float)


@given(pca_datasets())
@settings(max_examples=15, deadline=None)
def test_hypothesis_pca_ratios_sum_to_one(X):
    pca = PCA(solver="svd").fit(X)
    if np.all(X == X[0]):
        assert np.allclose(pca.explained_variance_ratio_, 0)
        return
    assert pca.explained_variance_ratio_.sum() == pytest.approx(1.0, abs=1e-9)
    assert np.all(pca.explained_variance_ >= 0)
