"""E8 - Runtime n=32..1024: ours (NumPy loops) vs Numba vs LAPACK."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from b1_linalg import lu_factor, lu_solve  # noqa: E402
from bench.numba_kernels import lu_solve_numba  # noqa: E402
from experiments.common import save_figure, style_axis, write_csv  # noqa: E402


def _timeit(fn, reps):
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def run(quick=False):
    from scipy.linalg import lu_factor as scipy_lu_factor
    from scipy.linalg import lu_solve as scipy_lu_solve

    rng = np.random.default_rng(17)
    sizes = [32, 64, 128] if quick else [32, 64, 128, 256, 512, 1024]
    rows = []
    has_numba = lu_solve_numba is not None
    if has_numba:
        lu_solve_numba(np.eye(4), np.ones(4))
    for n in sizes:
        A = rng.standard_normal((n, n)) + np.eye(n)
        b = rng.standard_normal(n)
        reps = 5 if n <= 128 else (3 if n <= 256 else (2 if n <= 512 else 1))

        def ours(A=A, b=b):
            P, L, U = lu_factor(A)
            return lu_solve(P, L, U, b)

        def lapack(A=A, b=b):
            lu, piv = scipy_lu_factor(A)
            return scipy_lu_solve((lu, piv), b)

        ours()
        lapack()
        entry = {
            "experiment": "E8",
            "operation": "lu_solve_square",
            "n": n,
            "reps": reps,
            "ours_numpy_seconds": _timeit(ours, reps),
            "lapack_scipy_seconds": _timeit(lapack, reps),
            "numba_seconds": np.nan,
            "numba_status": "unavailable" if not has_numba else "ok",
        }
        if has_numba:
            lu_solve_numba(A, b)
            entry["numba_seconds"] = _timeit(lambda A=A, b=b: lu_solve_numba(A, b), reps)
        rows.append(entry)
        print(f"E8 n={n}: ours={entry['ours_numpy_seconds']:.4f}s lapack={entry['lapack_scipy_seconds']:.4f}s numba={entry['numba_seconds']}")
    write_csv("e8_runtime.csv", rows)
    _plot(rows)
    return rows


def _plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ns = [r["n"] for r in rows]
    ax.plot(ns, [r["ours_numpy_seconds"] for r in rows], "o-", color="#2471a3", label="Ours - NumPy rank-1 updates")
    ax.plot(ns, [r["lapack_scipy_seconds"] for r in rows], "s-", color="#c0392b", label="LAPACK via SciPy (blocked, SIMD)")
    if any(np.isfinite(r["numba_seconds"]) for r in rows):
        ax.plot(ns, [r["numba_seconds"] for r in rows], "^-", color="#229954", label="Numba compiled loops")
    ns_arr = np.array(ns, dtype=float)
    ref = rows[0]["ours_numpy_seconds"] * (ns_arr / ns[0]) ** 3
    ax.plot(ns_arr, ref, "k:", label=r"$O(n^3)$ reference")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    style_axis(
        ax,
        "n",
        "seconds (best of reps)",
        "E8 - LU solve runtime: same algorithm, three technologies",
    )
    ax.legend(fontsize=9, framealpha=0.95)
    fig.tight_layout()
    save_figure(fig, "e8_runtime")
    plt.close(fig)


if __name__ == "__main__":
    run()
