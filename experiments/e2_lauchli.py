"""E2 - Orthogonality loss on the Lauchli matrix (headline figure)."""

from __future__ import annotations

import numpy as np

from b1_linalg import qr_cgs, qr_householder, qr_mgs
from b1_linalg.metrics import orthogonality_error

from .common import save_figure, style_axis, write_csv


def lauchli(n, eps):
    A = np.zeros((n + 1, n))
    A[0, :] = 1.0
    A[1:, :] = eps * np.eye(n)
    return A


def run(quick=False):
    exponents = [2, 4, 6, 8] if quick else list(range(1, 13))
    rows = []
    for e in exponents:
        eps = 10.0 ** (-e)
        A = lauchli(6, eps)
        row = {
            "experiment": "E2",
            "neg_log10_epsilon": e,
            "epsilon": eps,
            "kappa_approx": 1.0 / eps,
            "cgs_orthogonality": orthogonality_error(qr_cgs(A)[0]),
            "mgs_orthogonality": orthogonality_error(qr_mgs(A)[0]),
            "householder_orthogonality": orthogonality_error(qr_householder(A)[0]),
        }
        rows.append(row)
    write_csv("e2_lauchli_orthogonality.csv", rows)
    _plot(rows)
    return rows


def _plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [r["neg_log10_epsilon"] for r in rows]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(x, [r["cgs_orthogonality"] for r in rows], "o-", color="#c0392b", label="Classical GS (slope 2, kappa^2)")
    ax.plot(x, [r["mgs_orthogonality"] for r in rows], "s-", color="#e67e22", label="Modified GS (slope 1, kappa)")
    ax.plot(x, [r["householder_orthogonality"] for r in rows], "^-", color="#2471a3", label="Householder (~eps, slope 0)")
    ax.axhline(np.finfo(float).eps, color="gray", linestyle="--", linewidth=1, label="machine eps")
    ax.set_yscale("log")
    style_axis(
        ax,
        r"$-log_{10}\ \epsilon$  (condition number $\kappa \approx 1/\epsilon$)",
        r"$\|Q^TQ-I\|_F$",
        "E2 - Loss of orthogonality (Lauchli matrix, n=6)",
    )
    ax.legend(fontsize=9, framealpha=0.95)
    ax.annotate(
        "CGS collapses once eps^2 < eps_mach",
        xy=(8, rows[-5]["cgs_orthogonality"] if len(rows) > 5 else rows[-1]["cgs_orthogonality"]),
        fontsize=8,
        color="#c0392b",
    )
    fig.tight_layout()
    save_figure(fig, "e2_lauchli_orthogonality", svg_alias="e2_lauchli")
    plt.close(fig)


if __name__ == "__main__":
    run()
