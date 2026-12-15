"""E7 - Covariance heat-maps (raw -> PCA -> whitened) and reconstructions."""

from __future__ import annotations

import numpy as np

from b1_linalg import PCA

from .common import save_figure, write_csv


def _cov(X):
    Xc = X - X.mean(axis=0)
    return (Xc.T @ Xc) / (X.shape[0] - 1)


def run(quick=False):
    rng = np.random.default_rng(23)
    n = 800 if quick else 3000
    cov_true = np.array([[2.94, 1.79], [1.79, 1.53]])
    chol = np.linalg.cholesky(cov_true)
    X = rng.standard_normal((n, 2)) @ chol.T + np.array([1.0, -2.0])
    models = {
        "raw": X,
        "pca_scores": PCA(solver="svd").fit(X).transform(X),
        "pca_whitened": PCA(whiten="pca").fit(X).transform(X),
        "zca_whitened": PCA(whiten="zca").fit(X).transform(X),
    }
    covs = {name: _cov(values) for name, values in models.items()}
    rows = []
    for name, C in covs.items():
        rows.append(
            {
                "experiment": "E7",
                "representation": name,
                "cov_00": float(C[0, 0]),
                "cov_01": float(C[0, 1]),
                "cov_11": float(C[1, 1]),
                "offdiag_abs": float(abs(C[0, 1])),
                "dist_to_identity_fro": float(np.linalg.norm(C - np.eye(2))),
            }
        )
    for whiten in [False, "pca", "zca"]:
        pca = PCA(whiten=whiten).fit(X)
        Z = pca.transform(X)
        Xr = pca.inverse_transform(Z)
        row = {
            "experiment": "E7",
            "representation": f"full_inverse_{whiten}",
            "cov_00": np.nan,
            "cov_01": np.nan,
            "cov_11": np.nan,
            "offdiag_abs": np.nan,
            "dist_to_identity_fro": float(np.linalg.norm(X - Xr)),
        }
        rows.append(row)
    pca1 = PCA(n_components=1).fit(X)
    Xr1 = pca1.inverse_transform(pca1.transform(X))
    rows.append(
        {
            "experiment": "E7",
            "representation": "rank1_reconstruction_error",
            "cov_00": np.nan,
            "cov_01": np.nan,
            "cov_11": np.nan,
            "offdiag_abs": np.nan,
            "dist_to_identity_fro": float(np.linalg.norm(X - Xr1)),
        }
    )
    write_csv("e7_whitening.csv", rows)
    _plot(models, covs, rows)
    return rows


def _plot(models, covs, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, (name, C) in zip(axes, covs.items(), strict=False):
        im = ax.imshow(C, cmap="RdBu_r")
        ax.set_title(name.replace("_", " "), fontsize=10, fontweight="bold")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle("E7 - Covariance: raw (correlated) -> PCA rotated -> whitened (Cov = I)", fontweight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_figure(fig, "e7_whitening_covariance")
    plt.close(fig)


if __name__ == "__main__":
    run()
