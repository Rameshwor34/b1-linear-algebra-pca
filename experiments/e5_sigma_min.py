"""E5 - sigma_min: SVD route vs the A^T A (normal equations) route."""

from __future__ import annotations

import numpy as np

from b1_linalg import eigh_qr, svd_golub_kahan, svd_jacobi

from .common import save_figure, style_axis, write_csv


def run(quick=False):
    rng = np.random.default_rng(9)
    n = 8 if quick else 12
    exponents = [4, 6, 8] if quick else [4, 5, 6, 7, 8, 9]
    rows = []
    for e in exponents:
        kappa = 10.0**e
        U0, _ = np.linalg.qr(rng.standard_normal((n, n)))
        V0, _ = np.linalg.qr(rng.standard_normal((n, n)))
        s_true = np.logspace(0, -e, n)
        A = (U0 * s_true) @ V0
        _, s_jac, _ = svd_jacobi(A)
        _, s_gk, _ = svd_golub_kahan(A)
        lam, _ = eigh_qr(A.T @ A)
        s_ata = float(np.sqrt(max(lam[0], 0.0)))
        s_ata_oracle = float(np.sqrt(max(np.linalg.eigvalsh(A.T @ A)[0], 0.0)))
        row = {
            "experiment": "E5",
            "n": n,
            "kappa": kappa,
            "sigma_min_true": float(s_true[-1]),
            "sigma_min_jacobi": float(s_jac[-1]),
            "sigma_min_golub_kahan": float(s_gk[-1]),
            "sigma_min_ata_ours": s_ata,
            "sigma_min_ata_oracle": s_ata_oracle,
            "relerr_jacobi": float(abs(s_jac[-1] - s_true[-1]) / s_true[-1]),
            "relerr_golub_kahan": float(abs(s_gk[-1] - s_true[-1]) / s_true[-1]),
            "relerr_ata": float(abs(s_ata - s_true[-1]) / s_true[-1]),
        }
        rows.append(row)
    write_csv("e5_sigma_min.csv", rows)
    _plot(rows)
    return rows


def _plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ks = [r["kappa"] for r in rows]
    ax.plot(ks, [r["relerr_jacobi"] for r in rows], "o-", color="#2471a3", label="SVD one-sided Jacobi (ours)")
    ax.plot(ks, [r["relerr_golub_kahan"] for r in rows], "s-", color="#229954", label="SVD Golub-Kahan route (ours)")
    ax.plot(ks, [max(r["relerr_ata"], 1e-300) for r in rows], "^-", color="#c0392b", label=r"$\sqrt{eig(A^TA)}$ route (error $\propto \kappa^2\varepsilon$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    style_axis(
        ax,
        r"condition number $\kappa(A)$",
        r"relative error in $\sigma_{min}$",
        "E5 - Smallest singular value: never form A^T A",
    )
    ax.legend(fontsize=9, framealpha=0.95)
    fig.tight_layout()
    save_figure(fig, "e5_sigma_min", svg_alias="e5_sigma_min")
    plt.close(fig)


if __name__ == "__main__":
    run()
