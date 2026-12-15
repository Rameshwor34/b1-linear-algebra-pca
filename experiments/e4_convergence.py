"""E4 - Convergence per iteration: power, unshifted QR, shifted QR, Jacobi."""

from __future__ import annotations

import numpy as np

from b1_linalg import qr_householder
from b1_linalg.eig import wilkinson_shift
from b1_linalg.utils import fro_norm, vec_norm

from .common import save_figure, style_axis, write_csv


def _offdiag(A):
    return fro_norm(A - np.diag(np.diag(A)))


def power_history(S, max_iter=300, tol=1e-13):
    n = S.shape[0]
    v = np.ones(n) / np.sqrt(n)
    hist = []
    for it in range(1, max_iter + 1):
        w = S @ v
        v = w / vec_norm(w)
        lam = float(v @ (S @ v))
        res = vec_norm(S @ v - lam * v)
        hist.append((it, res))
        if res <= tol:
            break
    return hist


def qr_history(S, shifted, max_iter=120, tol=1e-13):
    A = S.copy()
    hist = [(0, _offdiag(A))]
    for it in range(1, max_iter + 1):
        if shifted:
            mu = wilkinson_shift(A[-2, -2], A[-1, -2], A[-1, -1])
            Q, R = qr_householder(A - mu * np.eye(A.shape[0]))
            A = R @ Q + mu * np.eye(A.shape[0])
        else:
            Q, R = qr_householder(A)
            A = R @ Q
        A = 0.5 * (A + A.T)
        off = _offdiag(A)
        hist.append((it, off))
        if off <= tol:
            break
    return hist


def jacobi_history(S, max_sweeps=30, tol=1e-13):
    A = S.copy()
    n = A.shape[0]
    hist = [(0, _offdiag(A))]
    for sweep in range(1, max_sweeps + 1):
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = A[p, q]
                if apq == 0.0:
                    continue
                tau = (A[q, q] - A[p, p]) / (2.0 * apq)
                t = 1.0 / (tau + np.sqrt(1 + tau * tau)) if tau >= 0 else -1.0 / (-tau + np.sqrt(1 + tau * tau))
                c = 1.0 / np.sqrt(1 + t * t)
                s = t * c
                col_p = A[:, p].copy()
                col_q = A[:, q].copy()
                A[:, p] = c * col_p - s * col_q
                A[:, q] = s * col_p + c * col_q
                row_p = A[p, :].copy()
                row_q = A[q, :].copy()
                A[p, :] = c * row_p - s * row_q
                A[q, :] = s * row_p + c * row_q
        off = _offdiag(A)
        hist.append((sweep, off))
        if off <= tol:
            break
    return hist


def run(quick=False):
    rng = np.random.default_rng(7)
    n = 10 if quick else 16
    Q0, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eigs = np.exp(np.linspace(np.log(0.1), np.log(10.0), n))
    S = (Q0 * eigs) @ Q0.T
    S = 0.5 * (S + S.T)
    histories = {
        "power_residual": power_history(S),
        "qr_unshifted_offdiag": qr_history(S, shifted=False),
        "qr_wilkinson_offdiag": qr_history(S, shifted=True),
        "jacobi_offdiag_per_sweep": jacobi_history(S),
    }
    rows = []
    for method, hist in histories.items():
        for iteration, value in hist:
            rows.append({"experiment": "E4", "method": method, "iteration": iteration, "value": value})
    write_csv("e4_convergence.csv", rows)
    checks = {
        method: hist[-1][1] if hist else np.nan for method, hist in histories.items()
    }
    rows.append({"experiment": "E4", "method": "_summary_final_values", "iteration": -1, "value": checks["qr_wilkinson_offdiag"]})
    _plot(histories)
    return rows


def _plot(histories):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.2))
    labels = {
        "power_residual": ("Power iteration (eigen-residual, linear)", "#7d6608"),
        "qr_unshifted_offdiag": ("QR algorithm, unshifted (off-diag)", "#935116"),
        "qr_wilkinson_offdiag": ("QR algorithm, Wilkinson shift (off-diag)", "#2471a3"),
        "jacobi_offdiag_per_sweep": ("Cyclic Jacobi (off-diag, per sweep)", "#229954"),
    }
    for key, (label, color) in labels.items():
        hist = histories[key]
        xs = [h[0] for h in hist]
        ys = [max(h[1], 1e-300) for h in hist]
        ax.plot(xs, ys, "o-", label=label, color=color, markersize=3.5, linewidth=1.5)
    ax.set_yscale("log")
    style_axis(
        ax,
        "iteration (Jacobi: sweeps)",
        "residual / off-diagonal norm",
        "E4 - Eigenvalue convergence per iteration (n=16)",
    )
    ax.legend(fontsize=9, framealpha=0.95)
    ax.annotate(
        "shifted QR: quadratic/cubic\ndeflation at the bottom-right",
        xy=(15, 1e-10),
        xytext=(35, 1e-8),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "#2471a3"},
        color="#2471a3",
    )
    fig.tight_layout()
    save_figure(fig, "e4_convergence", svg_alias="e4_convergence")
    plt.close(fig)


if __name__ == "__main__":
    run()
