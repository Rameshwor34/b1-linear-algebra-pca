"""Run experiments E1-E8, write bench/results/*.csv and bench/figures/*.png.

Usage:
    python bench/run_bench.py                 # all experiments, full sizes
    python bench/run_bench.py --only E2,E5    # selected experiments
    python bench/run_bench.py --quick         # smoke sizes (CI)
    python bench/run_bench.py --only E2 --quick

Exits non-zero if a headline expectation fails (spec §08): Householder
orthogonality on Lauchli, Jacobi sigma_min beating the A^T A route,
PCA-vs-sklearn alignment, and backward errors at n*eps scale.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments import (  # noqa: E402
    e1_backward,
    e2_lauchli,
    e3_growth,
    e4_convergence,
    e5_sigma_min,
    e6_pca_sklearn,
    e7_whitening,
    e8_runtime,
)

EXPERIMENTS = {
    "E1": e1_backward.run,
    "E2": e2_lauchli.run,
    "E3": e3_growth.run,
    "E4": e4_convergence.run,
    "E5": e5_sigma_min.run,
    "E6": e6_pca_sklearn.run,
    "E7": e7_whitening.run,
    "E8": e8_runtime.run,
}


def check_headlines(results):
    failures = []
    if "E1" in results:
        worst = max(
            max(r["lu_backward"] / (r["n"]) for r in results["E1"]),
            max(r["qr_backward"] / (r["n"]) for r in results["E1"] if r["qr_backward"] == r["qr_backward"]),
        )
        if worst > 100 * 2.22e-16:
            failures.append(f"E1 backward/n worst={worst:.3e} exceeds 100*eps scale")
    if "E2" in results:
        worst_hh = max(r["householder_orthogonality"] for r in results["E2"])
        if worst_hh > 1e-12:
            failures.append(f"E2 Householder orthogonality worst={worst_hh:.3e} > 1e-12")
    if "E5" in results:
        row = max(results["E5"], key=lambda r: r["kappa"])
        if not row["relerr_jacobi"] < row["relerr_ata"]:
            failures.append("E5 Jacobi sigma_min did not beat the A^T A route at max kappa")
    if "E6" in results:
        for row in results["E6"]:
            if row["status"] == "ok" and row["min_abs_cos_significant"] <= 0.9999:
                failures.append(f"E6 {row['dataset']} min|cos|={row['min_abs_cos_significant']:.6f} <= 0.9999")
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=None, help="comma-separated experiment ids, e.g. E2,E5")
    parser.add_argument("--quick", action="store_true", help="reduced sizes for smoke runs")
    args = parser.parse_args(argv)
    selected = list(EXPERIMENTS)
    if args.only:
        selected = [item.strip().upper() for item in args.only.split(",") if item.strip()]
        unknown = [item for item in selected if item not in EXPERIMENTS]
        if unknown:
            parser.error(f"unknown experiments: {unknown}")
    results = {}
    for name in selected:
        print(f"Running {name} ...", flush=True)
        results[name] = EXPERIMENTS[name](quick=args.quick)
        print(f"{name} done: {len(results[name])} rows")
    failures = check_headlines(results)
    if failures:
        print("HEADLINE CHECK FAILURES:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("All headline checks passed.")
    print(f"CSV results in {ROOT / 'bench' / 'results'}")
    print(f"Figures in {ROOT / 'bench' / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
