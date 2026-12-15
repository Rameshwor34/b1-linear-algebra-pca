"""PCA and whitening built on our own SVD / eigendecomposition (spec §04, §05, §13).

For centred ``X (n x d)``: ``X^T X / (n-1) = V (Sigma^2/(n-1)) V^T`` --
principal axes are the right singular vectors and explained variance is
``sigma_i^2 / (n-1)``.  Three solvers, all cross-checked in the tests:

============  =======================================================
``"svd"``     SVD of centred ``X`` (stable default; no ``X^T X`` formed)
``"covariance"``  eigendecomposition of ``X^T X/(n-1)`` (best when ``d << n``)
``"power"``   power iteration + deflation with re-orthogonalisation (top-k)
============  =======================================================

Whitening divides each PC score by ``sigma_i / sqrt(n-1)`` so
``Cov(Z) = I``.  ``whiten="pca"`` returns whitened scores ``(n, k)``;
``whiten="zca"`` rotates back with ``V Sigma^{-1} V^T`` so the result
stays in the original ``d``-space, closest to ``X`` itself.
"""

from __future__ import annotations

import numpy as np

from .eig import eigh_qr, power_iteration
from .svd import svd_jacobi
from .utils import (
    ConvergenceError,
    NotFittedError,
    SingularMatrixError,
    as_float_array,
    canonical_signs,
    fro_norm,
    orthonormal_complement,
    vec_norm,
)

__all__ = ["PCA"]


def _normalise_whiten(whiten):
    if whiten is None or whiten is False or whiten == "none":
        return None
    if whiten is True or whiten == "pca":
        return "pca"
    if whiten == "zca":
        return "zca"
    raise ValueError(f"whiten must be False, 'pca' or 'zca', got {whiten!r}")


class PCA:
    """Principal Component Analysis with optional PCA/ZCA whitening.

    Parameters
    ----------
    n_components : int, float or None, default None
        Number of components to keep.  ``None`` keeps ``min(n, d)``; an int
        keeps exactly that many; a float in ``(0, 1]`` keeps the smallest
        number of components whose cumulative explained-variance ratio
        reaches the threshold (e.g. ``0.95``).
    solver : {"svd", "covariance", "power"}, default "svd"
    whiten : {False, "pca", "zca"}, default False
        ``True`` is accepted as an alias for ``"pca"``.
    tol : float, default 1e-12
        Tolerance forwarded to the power-iteration solver.

    Attributes (conventional estimator-style names)
    --------------------------------
    mean_, components_ (k x d; rows are PCs), explained_variance_,
    explained_variance_ratio_, singular_values_, n_components_,
    n_features_in_, noise_variance_, eigenvalues_ (computed spectrum,
    descending; length is ``d`` for the svd/covariance solvers).
    """

    def __init__(self, n_components=None, solver="svd", whiten=False, tol=1e-12):
        self.n_components = n_components
        self.solver = solver
        self.whiten = _normalise_whiten(whiten)
        self.tol = tol
        self._is_fitted = False

    def _check_fitted(self):
        if not self._is_fitted:
            raise NotFittedError(
                "This PCA instance is not fitted yet. Call fit(X) before transform."
            )

    def _solve_svd(self, Xc):
        n, d = Xc.shape
        _, s, Vt = svd_jacobi(Xc, full_matrices=False)
        lam = (s * s) / (n - 1)
        if Vt.shape[0] < d:
            comp_pad = orthonormal_complement(Vt.T, d)
            components = np.vstack([Vt, comp_pad.T]) if comp_pad.shape[1] else Vt
            lam_full = np.zeros(d)
            lam_full[: lam.size] = lam
            lam = lam_full
        else:
            components = Vt
        return components, lam

    def _solve_covariance(self, Xc):
        n, d = Xc.shape
        C = (Xc.T @ Xc) / (n - 1)
        lam_asc, V = eigh_qr(C, tol=min(self.tol, 1e-12) if self.tol else 1e-12)
        lam = np.clip(lam_asc[::-1], 0.0, None)
        components = V[:, ::-1].T.copy()
        return components, lam

    def _solve_power(self, Xc, max_needed):
        n, d = Xc.shape
        C = (Xc.T @ Xc) / (n - 1)
        C = 0.5 * (C + C.T)
        trace = float(np.sum(np.diag(C)))
        if trace <= 0.0:
            return np.eye(d), np.zeros(d)
        components = []
        eigenvalues = []
        C_def = C.copy()
        cumulative = 0.0
        for _ in range(d):
            if fro_norm(C_def) <= 1e-14 * max(1.0, trace):
                break
            lam = None
            v = None
            last_error = None
            starts = [None]
            starts += [np.eye(d)[j] for j in range(d)]
            for v0 in starts:
                try:
                    lam_try, v_try = power_iteration(
                        C_def, tol=self.tol, max_iter=10000, v0=v0
                    )
                    lam, v = lam_try, v_try
                    break
                except (ConvergenceError, SingularMatrixError) as exc:
                    last_error = exc
                    continue
            if v is None:
                raise ConvergenceError(
                    "PCA power solver failed to find a component",
                    iterations=10000,
                    residual=float(last_error.residual) if last_error is not None else np.inf,
                )
            for _ in range(2):
                if components:
                    Qprev = np.array(components).T
                    v = v - Qprev @ (Qprev.T @ v)
                nv = vec_norm(v)
                if nv == 0.0:
                    break
                v = v / nv
            lam = float(v @ (C @ v))
            if lam < 0 and lam > -1e-12 * trace:
                lam = 0.0
            components.append(v.copy())
            eigenvalues.append(float(lam))
            cumulative += lam
            C_def = C_def - lam * np.outer(v, v)
            C_def = 0.5 * (C_def + C_def.T)
            if isinstance(self.n_components, float) and cumulative / trace >= self.n_components:
                break
            if len(components) >= max_needed and not isinstance(self.n_components, float):
                break
        if not components:
            return np.eye(d), np.zeros(d)
        return np.array(components), np.array(eigenvalues)

    def fit(self, X):
        """Fit on ``X (n, d)`` with ``n >= 2``.  Returns ``self``."""
        X = as_float_array(X, name="X", ndim=2)
        n, d = X.shape
        if n < 2:
            raise ValueError(f"PCA requires at least 2 samples, got n={n}")
        if d < 1:
            raise ValueError("PCA requires at least 1 feature")
        if self.solver not in ("svd", "covariance", "power"):
            raise ValueError(
                f"solver must be 'svd', 'covariance' or 'power', got {self.solver!r}"
            )
        max_k = min(n, d)
        if isinstance(self.n_components, bool):
            raise ValueError("n_components must be an int, a float in (0, 1] or None")
        if isinstance(self.n_components, (int, np.integer)):
            if not (1 <= int(self.n_components) <= max_k):
                raise ValueError(
                    f"n_components={self.n_components} must satisfy 1 <= k <= min(n, d)={max_k}"
                )
            max_needed = int(self.n_components)
        elif isinstance(self.n_components, float):
            if not (0.0 < self.n_components <= 1.0):
                raise ValueError(
                    f"float n_components must lie in (0, 1], got {self.n_components}"
                )
            max_needed = d
        elif self.n_components is None:
            max_needed = max_k
        else:
            raise ValueError(
                f"n_components must be an int, a float in (0, 1] or None, got {self.n_components!r}"
            )

        self.mean_ = np.sum(X, axis=0) / n
        Xc = X - self.mean_
        total_variance = float(np.sum(Xc * Xc)) / (n - 1)

        if self.solver == "svd":
            components_all, lam_all = self._solve_svd(Xc)
        elif self.solver == "covariance":
            components_all, lam_all = self._solve_covariance(Xc)
        else:
            components_all, lam_all = self._solve_power(Xc, max_needed)
        components_all = canonical_signs(np.atleast_2d(components_all), axis=1)

        if self.n_components is None:
            k = max_k
        elif isinstance(self.n_components, (int, np.integer)):
            k = int(self.n_components)
        else:
            if total_variance <= 0.0:
                k = 1
            else:
                ratios = np.clip(lam_all, 0.0, None) / total_variance
                reached = np.nonzero(np.cumsum(ratios) >= self.n_components)[0]
                k = int(reached[0]) + 1 if reached.size else int(lam_all.size)
        k = max(1, min(k, components_all.shape[0] if self.solver == "power" else d))
        if components_all.shape[0] < k:
            pad = orthonormal_complement(components_all.T, d)
            components_all = np.vstack([components_all, pad.T[:, : k - components_all.shape[0]]])
            lam_all = np.pad(lam_all, (0, k - lam_all.size))

        self.n_components_ = k
        self.n_features_in_ = d
        self.n_samples_ = n
        self.components_ = components_all[:k].copy()
        self.eigenvalues_ = np.clip(np.array(lam_all, dtype=float), 0.0, None)
        self.explained_variance_ = self.eigenvalues_[:k].copy()
        if total_variance > 0:
            self.explained_variance_ratio_ = self.explained_variance_ / total_variance
        else:
            self.explained_variance_ratio_ = np.zeros(k)
        self.singular_values_ = np.sqrt(self.explained_variance_ * (n - 1))
        discarded = self.eigenvalues_[k:]
        if discarded.size:
            self.noise_variance_ = float(np.mean(discarded))
        elif d > k and total_variance > 0:
            self.noise_variance_ = float(
                (total_variance - np.sum(self.explained_variance_)) / (d - k)
            )
        else:
            self.noise_variance_ = 0.0
        self.total_variance_ = total_variance
        scales = np.zeros(k)
        smax = self.singular_values_[0] if k else 0.0
        for j in range(k):
            sj = self.singular_values_[j]
            if sj > 0 and (smax == 0.0 or sj > 1e-15 * max(1.0, smax)):
                scales[j] = np.sqrt(n - 1) / sj
        self._whiten_scales = scales
        self._is_fitted = True
        return self

    def transform(self, X):
        """Project ``X`` onto the PCs (whitened if ``whiten`` is set)."""
        self._check_fitted()
        X = as_float_array(X, name="X", ndim=2)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}"
            )
        Xc = X - self.mean_
        scores = Xc @ self.components_.T
        if self.whiten == "pca":
            return scores * self._whiten_scales
        if self.whiten == "zca":
            return (scores * self._whiten_scales) @ self.components_
        return scores

    def fit_transform(self, X, y=None):
        """Fit and transform in one call (``y`` ignored)."""
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        """Map scores back to the original feature space (plus ``mean_``).

        With ``whiten="zca"`` the input is expected in original ``d``-space
        (the output of :meth:`transform`); with ``whiten="pca"`` it is the
        ``(n, k)`` whitened scores.
        """
        self._check_fitted()
        Z = as_float_array(Z, name="Z", ndim=2)
        inv_scales = np.where(
            self._whiten_scales > 0,
            1.0 / np.where(self._whiten_scales > 0, self._whiten_scales, 1.0),
            0.0,
        )
        if self.whiten == "zca":
            if Z.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"ZCA inverse expects d={self.n_features_in_} columns, got {Z.shape[1]}"
                )
            coeffs = Z @ self.components_.T
            return (coeffs * inv_scales) @ self.components_ + self.mean_
        if Z.shape[1] != self.n_components_:
            raise ValueError(
                f"Z has {Z.shape[1]} columns, expected n_components={self.n_components_}"
            )
        scores = Z * inv_scales if self.whiten == "pca" else Z
        return scores @ self.components_ + self.mean_
