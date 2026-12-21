<div align="center">

# 🔺 B1 · Linear Algebra & PCA *from scratch*

**LU · QR · Eigen · SVD · PCA · Whitening**

Dense factorizations built with **NumPy arrays and loops only** — then verified against LAPACK.
Every routine ships with property-based tests, a numerical-stability study, and an honest benchmark.

[![CI](https://github.com/Rameshwor34/b1-linear-algebra-pca/actions/workflows/ci.yml/badge.svg)](https://github.com/Rameshwor34/b1-linear-algebra-pca/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-93.8%25-brightgreen)](#testing)
![Python](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)
![Tests](https://img.shields.io/badge/tests-179%20passing-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Pages](https://img.shields.io/badge/GitHub%20Pages-live-success)](https://rameshwor34.github.io/b1-linear-algebra-pca/)

[**🌐 Live documentation site**](https://rameshwor34.github.io/b1-linear-algebra-pca/) · [**📐 Theory**](docs/theory.md) · [**📉 Stability study**](docs/stability.md)


[Research & protocol](https://rameshwor34.github.io/b1-linear-algebra-pca/research.html)

</div>

---

> **The claim this repository must prove**
>
> *“Every routine matches LAPACK to a stated tolerance, and I can explain — with plots — where and why mine is slower or less stable.”*

**No `np.linalg.*`, no `scipy.linalg.*`, no `sklearn.decomposition` inside the library.** Reference libraries are oracles in tests and benchmarks only — you can verify with one command:

```bash
grep -rn "np\.linalg\|scipy\|sklearn" src/   # → no matches
```

## ⚡ Quickstart

```bash
git clone https://github.com/Rameshwor34/b1-linear-algebra-pca.git
cd b1-linear-algebra-pca
make all        # install → lint → tests + coverage → experiments E1–E8 → docs assets
```

No `make` installed (Windows)? The equivalent is:

```powershell
python -m pip install -e ".[test,bench,dev]"
python -m ruff check src tests experiments bench scripts
python -m pytest --cov=b1_linalg --cov-report=term-missing -q
python bench/run_bench.py
python scripts/make_doc_assets.py
```

Or with Docker: `docker build -t b1 . && docker run b1 python -m pytest -q`

## 🎯 Target interface

```python
from b1_linalg import lu_factor, qr_householder, eigh_qr, svd_jacobi, PCA

P, L, U  = lu_factor(A)                        # PA = LU
Q, R     = qr_householder(A, mode="reduced")
lam, V   = eigh_qr(S, tol=1e-12)               # S symmetric
U, s, Vt = svd_jacobi(A, full_matrices=False)
pca = PCA(n_components=0.95, solver="svd", whiten="zca").fit(X)
Z   = pca.transform(X)
```

## 🏗️ Architecture

```mermaid
flowchart LR
    U["utils<br/>norms · Householder · Givens<br/>triangular solves"] --> LU["lu.py<br/>PA = LU"]
    U --> QR["qr.py<br/>CGS · MGS · Householder · Givens"]
    QR --> EIG["eig.py<br/>tridiagonal + Wilkinson QR"]
    QR --> SVD["svd.py<br/>one-sided Jacobi · Golub–Kahan"]
    EIG --> PCA["pca.py<br/>PCA + whitening"]
    SVD --> PCA
    MET["metrics.py<br/>backward errors · |cos θ|"] -.->|verified by| TESTS["tests/<br/>pytest + hypothesis"]
```

`utils` = norms, Householder reflectors, Givens rotations, triangular solves. QR feeds the eigen-solvers and SVD; both feed PCA.

![SVD geometry: rotate · stretch · rotate](docs/assets/svd_geometry.svg)

## 📦 Modules

| File | What | Highlights |
|---|---|---|
| `src/b1_linalg/lu.py` | LU with partial pivoting | `PA = LU` (⅔n³), solve / det / inverse, Wilkinson growth factor |
| `src/b1_linalg/qr.py` | QR four ways | CGS, MGS, **Householder**, Givens; reduced & full; least squares `Rx = Qᵀb` |
| `src/b1_linalg/eig.py` | Symmetric eigendecomposition | power / Rayleigh → tridiagonal + Wilkinson-shifted QR; Jacobi cross-check |
| `src/b1_linalg/svd.py` | SVD two ways | one-sided Jacobi & Golub–Kahan bidiagonalisation; `pinv`, rank, low-rank approximation |
| `src/b1_linalg/pca.py` | PCA + whitening | solvers `svd` / `covariance` / `power`; PCA & ZCA whitening; variance-based *k* |
| `src/b1_linalg/utils.py` | Building blocks | scaled norms, Householder/Givens applicators, triangular solves, loud failures |
| `src/b1_linalg/metrics.py` | Invariants | backward errors `‖PA−LU‖`, `‖A−QR‖`, `‖AV−VΛ‖`, `‖A−UΣVᵀ‖`; orthogonality; subspace alignment |

## 📊 Results — eight experiments, each with a stated expectation

| ID | Setup | Expected | **Measured** |
|---|---|---|---|
| E1 | Backward errors on random / Hilbert / Vandermonde, n = 8…200 | ≈ n·ε, indep. of κ | worst LU backward error **0.11 × nε** (κ up to 5×10¹⁸) |
| E2 | Orthogonality loss, Läuchli, κ = 10¹…10¹² | slopes 2, 1, 0 | at ε=10⁻⁸: CGS **2.236**, MGS **1.29×10⁻⁸**, Householder **3.7×10⁻¹⁶** |
| E3 | Growth factor ± pivoting; ε-pivot 2×2 | pivoting rescues accuracy | growth = 2ⁿ⁻¹ exactly (no pivoting); ε-pivot residual **2.2×10⁻⁵ → 0.0** with pivoting |
| E4 | Off-diagonal norm per iteration | linear → quadratic/cubic | Wilkinson-shifted QR deflates in tens of steps; power/unshifted crawl |
| E5 | σ_min: SVD vs √(eig(AᵀA)), κ = 10⁴…10⁹ | error ∝ κ²ε for AᵀA route | κ=10⁹: Jacobi rel. err **1.5×10⁻⁸**, AᵀA route **1.0** (value destroyed) |
| E6 | PCA vs scikit-learn: Iris · Wine · digits | \|cos θ\| > 0.9999, ratios to 10⁻¹⁰ | min \|cos θ\| = **1.0**, max ratio diff ≈ **1.6×10⁻¹⁵** |
| E7 | Covariance heat-maps; PCA vs ZCA | Cov → I; ZCA closest to X | off-diag 1.85 → ~0 → **Cov = I** (dist ~10⁻¹⁵) |
| E8 | Runtime n = 32…1024: NumPy vs Numba vs LAPACK | O(n³) slope; gap explained | LAPACK (blocked/SIMD) wins — the goal is clarity + verified accuracy, not beating it |

Raw data: [`bench/results/*.csv`](bench/results) · Re-run: `python bench/run_bench.py` (add `--quick` for smoke sizes, `--only E2,E5` to select).

### Headline figures

| E2 — orthogonality loss | E4 — convergence per iteration |
|---|---|
| <img src="bench/figures/e2_lauchli_orthogonality.png" width="100%"> | <img src="bench/figures/e4_convergence.png" width="100%"> |

| E5 — σ_min and the AᵀA trap | E7 — whitening covariances |
|---|---|
| <img src="bench/figures/e5_sigma_min.png" width="100%"> | <img src="bench/figures/e7_whitening_covariance.png" width="100%"> |

## 🧪 Testing

Non-negotiables (spec §10): **compare invariants, not raw outputs** — eigen/singular vectors are sign- and subspace-ambiguous, so tests assert `Av = λv`, orthogonality, reconstruction and `|cos θ|`. Tolerances scale with the problem (`c·n·ε` backward, `c·n·ε·κ` forward). Hypothesis strategies cover tall/wide/square, rank-deficient, near-singular, PSD via `BᵀB`, clustered eigenvalues, and 1×1/2×2. Failures are loud: `SingularMatrixError` / `ConvergenceError` carry iteration count and residual.

```bash
python -m pytest --cov=b1_linalg --cov-report=term-missing -q
# 179 tests · coverage 93.8% (gate: >= 90%) · CI matrix: Python 3.10 / 3.11 / 3.12
```

Suites: `test_lu` · `test_qr` · `test_eig` · `test_svd` · `test_pca` · `test_ill_conditioned` (Hilbert, Vandermonde, Läuchli).

## 📓 Notebooks

| Notebook | Contents |
|---|---|
| [`notebooks/01_lu_qr.ipynb`](notebooks/01_lu_qr.ipynb) | `PA = LU`, Wilkinson growth, QR stability (E2 in miniature), least squares |
| [`notebooks/02_eig_svd.ipynb`](notebooks/02_eig_svd.ipynb) | shifted-QR vs Jacobi, power/Rayleigh, σ_min trap (E5), Eckart–Young |
| [`notebooks/03_pca_whitening.ipynb`](notebooks/03_pca_whitening.ipynb) | three PCA solvers agree, whitening → `I`, scree selection, Iris oracle check |

## 🗂️ Repository layout

```
b1-linear-algebra-pca/
├─ src/b1_linalg/   lu · qr · eig · svd · pca · utils · metrics
├─ tests/           test_lu · test_qr · test_eig · test_svd · test_pca · test_ill_conditioned
├─ notebooks/       01_lu_qr · 02_eig_svd · 03_pca_whitening
├─ experiments/     E1–E8 (each writes CSV + figure, checks its expectation)
├─ bench/           run_bench.py · numba_kernels.py · results/*.csv · figures/*.png
├─ docs/            index.html (GitHub Pages) · assets/*.svg · theory.md · stability.md
└─ pyproject.toml · Dockerfile · Makefile · .github/workflows/ci.yml · README.md
```

## ⚖️ Honest limitations

- **Speed.** Python-loop factorizations with vectorised rank-1 updates are clear, not fast. LAPACK is blocked, cache-aware and SIMD-vectorised (E8); a Numba kernel is included to show exactly how much of the gap is interpreter overhead vs memory bandwidth.
- **Golub–Kahan SVD** here = Householder bidiagonalisation + Wilkinson-shifted QR on the augmented symmetric tridiagonal `[[0,B],[Bᵀ,0]]` (the explicit form of implicit bulge-chasing). It never forms `AᵀA`, and E5 verifies κ=10⁹ σ_min accuracy — but it is `O((m+n)³)`-ish per sweep, so one-sided Jacobi is the default.
- **Power-iteration PCA** converges linearly (`|λ₂/λ₁|`) and struggles with clustered eigenvalues; re-orthogonalisation against previous components is applied, and the `svd` solver remains the default.
- **MNIST (E6)** is opt-in (`B1_FETCH_MNIST=1 python bench/run_bench.py --only E6`) because it needs network access; the default run records it as *skipped*, not silently omitted.

Stretch goals (spec §16, future work): randomised SVD (Halko–Martinsson–Tropp), incremental PCA, kernel PCA, C++/pybind11 LU & QR. This feeds forward into B2 (Newton needs LU solves), B3 (Gaussian sampling), and embedding PCA/whitening work.

## ✅ Definition of done

- ✔ 8 experiments reproduced (`bench/results/*.csv`, `bench/figures/*.png`)
- ✔ ≥ 90% coverage — **93.8%**, gated in CI
- ✔ README results table + headline figures E2, E4, E5 (above)
- ✔ Fresh clone reproduces everything with `make all`
- ✔ Published on GitHub Pages: <https://rameshwor34.github.io/b1-linear-algebra-pca/>

## 📚 References

Trefethen & Bau, *Numerical Linear Algebra* (SIAM 1997) · Golub & Van Loan, *Matrix Computations*, 4th ed. · Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed. · Halko, Martinsson & Tropp, *Finding Structure with Randomness* (SIAM Review 2011). See [`docs/theory.md`](docs/theory.md) and [`docs/stability.md`](docs/stability.md).

---

<div align="center">

**Rameshwor Poudel** · [github.com/Rameshwor34](https://github.com/Rameshwor34) · MIT License

*“Every routine matches LAPACK to a stated tolerance — and I can show you the plots.”*

</div>
