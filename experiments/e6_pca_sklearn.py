"""E6 - PCA vs scikit-learn on Iris, Wine, digits (+ optional MNIST)."""

from __future__ import annotations

import os

import numpy as np

from b1_linalg import PCA
from b1_linalg.metrics import subspace_cos

from .common import save_figure, style_axis, write_csv


def _compare(name, X):
    from sklearn.decomposition import PCA as SklearnPCA

    ours = PCA(solver="svd").fit(X)
    ref = SklearnPCA().fit(X)
    significant = ref.explained_variance_ > 1e-12 * float(np.max(ref.explained_variance_))
    cosines = [
        abs(float(ours.components_[i] @ ref.components_[i]))
        for i in np.nonzero(significant)[0]
    ]
    tail_cos = 1.0
    if np.any(~significant):
        tail_cos = subspace_cos(ours.components_[~significant].T, ref.components_[~significant].T)
    return {
        "experiment": "E6",
        "dataset": name,
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "max_ratio_abs_diff": float(np.max(np.abs(ours.explained_variance_ratio_ - ref.explained_variance_ratio_))),
        "min_abs_cos_significant": float(min(cosines)) if cosines else 1.0,
        "n_significant": int(np.sum(significant)),
        "tail_subspace_cos": float(tail_cos),
        "status": "ok",
    }


def _mnist_row():
    if os.environ.get("B1_FETCH_MNIST") != "1":
        return {
            "experiment": "E6",
            "dataset": "mnist_openml_subsample",
            "n_samples": 0,
            "n_features": 0,
            "max_ratio_abs_diff": np.nan,
            "min_abs_cos_significant": np.nan,
            "n_significant": 0,
            "tail_subspace_cos": np.nan,
            "status": "skipped_set_B1_FETCH_MNIST_1_to_fetch",
        }
    try:
        from sklearn.datasets import fetch_openml

        data = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
        X = data.data[:2000].astype(float)
        return _compare("mnist_openml_subsample", X)
    except Exception as exc:
        return {
            "experiment": "E6",
            "dataset": "mnist_openml_subsample",
            "n_samples": 0,
            "n_features": 0,
            "max_ratio_abs_diff": np.nan,
            "min_abs_cos_significant": np.nan,
            "n_significant": 0,
            "tail_subspace_cos": np.nan,
            "status": f"fetch_failed_{type(exc).__name__}",
        }


def run(quick=False):
    from sklearn.datasets import load_digits, load_iris, load_wine

    datasets = [("iris", load_iris().data), ("wine", load_wine().data)]
    if not quick:
        datasets.append(("digits", load_digits().data))
    rng = np.random.default_rng(5)
    synthetic = rng.standard_normal((500, 6)) @ np.diag([3.0, 2.0, 1.0, 0.7, 0.4, 0.1])
    datasets.append(("synthetic_gaussian", synthetic))
    rows = [_compare(name, X) for name, X in datasets]
    rows.append(_mnist_row())
    write_csv("e6_pca_vs_sklearn.csv", rows)
    _plot(rows)
    return rows


def _plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [r for r in rows if r["status"] == "ok"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    names = [r["dataset"] for r in ok]
    ax.bar(names, [r["min_abs_cos_significant"] for r in ok], color="#2471a3")
    ax.set_ylim(0.999, 1.0005)
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    style_axis(ax, None, "|cos theta| (significant PCs)", "E6 - Component alignment vs sklearn")
    for i, r in enumerate(ok):
        ax.text(i, r["min_abs_cos_significant"] - 0.0002, f"{r['min_abs_cos_significant']:.6f}", ha="center", fontsize=7)
    ax = axes[1]
    ax.bar(names, [r["max_ratio_abs_diff"] for r in ok], color="#229954")
    ax.set_yscale("log")
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    style_axis(ax, None, "max |ratio diff|", "Explained-variance ratios agree")
    fig.tight_layout()
    save_figure(fig, "e6_pca_vs_sklearn")
    plt.close(fig)


if __name__ == "__main__":
    run()
