"""E1 - Backward errors ~ n*eps, independent of kappa(A)."""

from __future__ import annotations

import numpy as np

from b1_linalg import eigh_qr, lu_factor, qr_householder, svd_jacobi
from b1_linalg.metrics import (
    eigh_backward_error,
    lu_backward_error,
    qr_backward_error,
    svd_backward_error,
)

from .common import save_figure, style_axis, write_csv


def hilbert(n):
    i, j = np.indices((n, n))
    return 1.0 / (i + j + 1.0)


def vandermonde(n):
    x = np.linspace(0.05, 1.0, n)
    return np.vander(x, increasing=True)


def run(quick=False):
    rng = np.random.default_rng(42)
    rows = []
    families = []
    lu_sizes = [8, 16, 32, 64] if quick else [8, 16, 32, 64, 100, 200]
    for n in lu_sizes:
        families.append((f"random{n}", rng.standard_normal((n, n)), n, n <= 64))
    for n in ([8, 16, 32] if quick else [8, 16, 32, 48]):
        families.append((f"hilbert{n}", hilbert(n), n, n <= 32))
    for n in ([8, 12, 16] if quick else [8, 12, 16, 24, 32]):
        families.append((f"vandermonde{n}", vandermonde(n), n, False))
    for name, A, n, do_spectral in families:
        kappa = float(np.linalg.cond(A))
        row = {
            "experiment": "E1",
            "matrix": name,
            "n": n,
            "kappa": kappa,
            "lu_backward": np.nan,
            "qr_backward": np.nan,
            "eigh_backward": np.nan,
            "svd_backward": np.nan,
        }
        P, L, U = lu_factor(A)
        row["lu_backward"] = lu_backward_error(P, L, U, A)
        if A.shape[0] == A.shape[1]:
            Q, R = qr_householder(A)
            row["qr_backward"] = qr_backward_error(Q, R, A)
        if do_spectral:
            S = A @ A.T if A.shape[0] != A.shape[1] else A + A.T
            S = 0.5 * (S + S.T)
            lam, V = eigh_qr(S)
            row["eigh_backward"] = eigh_backward_error(S, lam, V)
            U_s, s, Vt = svd_jacobi(A)
            row["svd_backward"] = svd_backward_error(A, U_s, s, Vt)
        rows.append(row)
    write_csv("e1_backward_errors.csv", rows)
    _plot(rows)
    return rows


def _plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for key, label in [
        ("lu_backward", "LU"),
        ("qr_backward", "QR (Householder)"),
        ("eigh_backward", "Eig (shifted QR)"),
        ("svd_backward", "SVD (one-sided Jacobi)"),
    ]:
        pts = [(r["n"], r[key]) for r in rows if np.isfinite(r[key])]
        if pts:
            ns, es = zip(*pts, strict=False)
            ax.plot(ns, es, "o-", label=label, markersize=4, linewidth=1.4)
    ns = np.array([r["n"] for r in rows], dtype=float)
    ax.plot(ns, ns * np.finfo(float).eps, "k--", linewidth=1, label=r"$n\varepsilon$ reference")
    ax.set_xscale("log")
    ax.set_yscale("log")
    style_axis(ax, "n", "backward error (relative)", "E1 - Backward errors stay ~ n·eps")
    ax.legend(fontsize=8, framealpha=0.9)
    ax = axes[1]
    for key, label in [("lu_backward", "LU"), ("eigh_backward", "Eig"), ("svd_backward", "SVD")]:
        pts = [(r["kappa"], r[key]) for r in rows if np.isfinite(r[key])]
        if pts:
            ks, es = zip(*pts, strict=False)
            ax.plot(ks, es, "o", label=label, markersize=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    style_axis(ax, "kappa(A) (oracle)", "backward error (relative)", "Independent of conditioning")
    ax.legend(fontsize=8, framealpha=0.9)
    fig.tight_layout()
    save_figure(fig, "e1_backward_errors")
    plt.close(fig)


if __name__ == "__main__":
    run()
