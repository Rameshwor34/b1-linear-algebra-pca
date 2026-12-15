"""E3 - Wilkinson growth factor and the epsilon-pivot 2x2 failure."""

from __future__ import annotations

import numpy as np

from b1_linalg import growth_factor, solve, wilkinson_growth_matrix

from .common import save_figure, style_axis, write_csv


def run(quick=False):
    rows = []
    for n in range(2, 17):
        A = wilkinson_growth_matrix(n)
        rows.append(
            {
                "experiment": "E3",
                "kind": "wilkinson_growth",
                "n": n,
                "growth_no_pivoting": growth_factor(A, pivoting=False),
                "growth_partial_pivoting": growth_factor(A, pivoting=True),
                "theory_2_pow_n_minus_1": float(2 ** (n - 1)),
                "epsilon": np.nan,
                "residual_no_pivoting": np.nan,
                "residual_pivoting": np.nan,
            }
        )
    for exponent in [4, 8, 12, 14]:
        eps = 10.0 ** (-exponent)
        A = np.array([[eps, 1.0], [1.0, 1.0]])
        b = np.array([1.0, 2.0])
        res_no = float(np.linalg.norm(A @ solve(A, b, pivoting=False) - b))
        res_piv = float(np.linalg.norm(A @ solve(A, b, pivoting=True) - b))
        rows.append(
            {
                "experiment": "E3",
                "kind": "epsilon_pivot_2x2",
                "n": 2,
                "growth_no_pivoting": np.nan,
                "growth_partial_pivoting": np.nan,
                "theory_2_pow_n_minus_1": np.nan,
                "epsilon": eps,
                "residual_no_pivoting": res_no,
                "residual_pivoting": res_piv,
            }
        )
    write_csv("e3_growth_and_epsilon_pivot.csv", rows)
    _plot(rows)
    return rows


def _plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    growth = [r for r in rows if r["kind"] == "wilkinson_growth"]
    pivot = [r for r in rows if r["kind"] == "epsilon_pivot_2x2"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    ns = [r["n"] for r in growth]
    ax.plot(ns, [r["growth_no_pivoting"] for r in growth], "o-", color="#c0392b", label="no pivoting")
    ax.plot(ns, [r["growth_partial_pivoting"] for r in growth], "s--", color="#2471a3", label="partial pivoting")
    ax.plot(ns, [r["theory_2_pow_n_minus_1"] for r in growth], "k:", label=r"$2^{n-1}$")
    ax.set_yscale("log", base=2)
    style_axis(ax, "n", "growth factor max|U|/max|A|", "Wilkinson matrix: growth = 2^(n-1)")
    ax.legend(fontsize=8, framealpha=0.9)
    ax = axes[1]
    x = np.arange(len(pivot))
    labels = [rf"$10^{{-{int(-np.log10(r['epsilon']))}}}$" for r in pivot]
    ax.bar(x - 0.2, [r["residual_no_pivoting"] for r in pivot], width=0.4, color="#c0392b", label="no pivoting")
    ax.bar(x + 0.2, [r["residual_pivoting"] for r in pivot], width=0.4, color="#2471a3", label="partial pivoting")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    style_axis(ax, "epsilon in [[eps,1],[1,1]]", "solve residual ||Ax-b||", "Epsilon pivot: pivoting rescues accuracy")
    ax.legend(fontsize=8, framealpha=0.9)
    fig.tight_layout()
    save_figure(fig, "e3_growth_pivot")
    plt.close(fig)


if __name__ == "__main__":
    run()
