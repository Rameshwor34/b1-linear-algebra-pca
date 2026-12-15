# Theory — the mathematics behind B1

*Companion to the spec's §14 ("math to have ready") and §02–§07.*

## Conditioning: κ, forward vs backward error, lost digits

For the 2-norm, `κ₂(A) = σ_max / σ_min`. Perturbing `b` by `δb` perturbs the
solution of `Ax = b` by up to

    ||δx|| / ||x||  ≲  κ(A) · (||δb|| / ||b|| + ||δA|| / ||A||).

A *backward-stable* algorithm computes the exact answer for a slightly
perturbed problem `A + δA`, `b + δb` with `||δA||, ||δb|| ~ n·ε·||A||`
(`ε ≈ 2.2×10⁻¹⁶`). The forward error is then `~κ·n·ε`: **you lose about
`log₁₀ κ` decimal digits**. Experiment E1 checks exactly this: backward
errors stay at `~n·ε` even for Hilbert/Vandermonde matrices with
`κ` up to `10¹⁸`, while forward error is *allowed* to grow with `κ`.

## Orthogonal transforms: Householder and Givens

A Householder reflector `H = I − 2vvᵀ/(vᵀv)` is symmetric, orthogonal and
its own inverse. Choosing `v = x + sign(x₁)||x||e₁` gives
`Hx = −sign(x₁)||x||e₁`: all of `x`'s norm lands on the first axis.
Applying `H` costs `O(mn)` and *never forms the m×m matrix* — it is the
rank-1 update `A −= βv(vᵀA)`. Givens rotations annihilate one entry at a
time with a `2×2` orthogonal matrix. Both are backward stable because
orthogonal transformations preserve norms: error made in them cannot be
amplified by the transformation itself. They are the building blocks of
QR (this repo), Hessenberg/tridiagonal reduction (eig), and
bidiagonalisation (SVD).

## LU with partial pivoting

Gaussian elimination with row pivoting factors `PA = LU` in `(2/3)n³`
flops. Stability is governed by the **growth factor**
`ρ = max|U| / max|A|`: the backward error carries a factor `ρ`. Without
pivoting `ρ` can be `2^{n−1}` (Wilkinson's matrix, E3). Partial pivoting
bounds `ρ ≤ 2^{n−1}` in the worst case (the bound is sharp — Wilkinson's
matrix attains it under pivot ties), and in practice `ρ` stays small;
complete pivoting is rarely worth its cost.

## Spectral theorem and the symmetric QR algorithm

A real symmetric matrix admits `S = VΛVᵀ` with orthonormal `V` and real
`Λ`. Our `eigh_qr`:

1. Reduce `S` to tridiagonal `T` by Householder similarities
   (`T = VᵀSV`, `V` orthogonal — backward stable throughout).
2. Iterate shifted QR on `T`: with the Wilkinson shift `μ` (the eigenvalue
   of the trailing `2×2` block closest to `T_nn`), factor
   `T − μI = QR` by Givens rotations and set `T ← RQ + μI = QᵀTQ`.
   Deflate whenever a subdiagonal satisfies
   `|T_{i,i−1}| ≤ tol·(|T_{i−1,i−1}| + |T_{i,i}|)`.
   Convergence is ultimately cubic; eigenvalues appear one by one at the
   bottom-right corner.

Cyclic Jacobi (rotate `2×2` blocks until the off-diagonals vanish) is the
independent cross-check — slower, but simple and also backward stable.

## SVD, Eckart–Young, and why AᵀA is a trap

Every real `A = UΣVᵀ` with `Σ = diag(σ₁ ≥ … ≥ σ_k ≥ 0)`. The best rank-`k`
approximation in both `‖·‖₂` and `‖·‖_F` is the truncated SVD
(Eckart–Young), with Frobenius error `sqrt(Σ_{i>k} σᵢ²)` — implemented in
`low_rank_approximation` / `eckart_young_error` and verified for every `k`
in the tests.

The normal-equations route `eig(AᵀA)` squares the condition number:
singular values below `~sqrt(ε)·σ_max` are destroyed (E5 shows
`σ_min` relative error `= 1.0` at `κ = 10⁹` via `AᵀA`, vs `1.5×10⁻⁸` for
one-sided Jacobi). Hence both of our SVD algorithms work on `A` itself:
one-sided Jacobi orthogonalises the *columns* of `A` by rotations; the
Golub–Kahan route bidiagonalises `A` by Householder reflectors and
diagonalises the augmented symmetric tridiagonal
`[[0,B],[Bᵀ,0]]`, whose positive eigenvalues are the singular values.

## PCA and whitening

For centred `X (n×d)` with SVD `X = UΣVᵀ`:

    XᵀX/(n−1) = V (Σ²/(n−1)) Vᵀ        ⇒        Cov(X) = V diag(λ) Vᵀ,  λᵢ = σᵢ²/(n−1).

Principal axes are the columns of `V` (rows of our `components_`); scores
are `Z = X_c V_k`; reconstruction error of the rank-`k` fit is
`Σ_{i>k} σᵢ²` (Frobenius²). Whitening rescales each score by
`√(n−1)/σᵢ` so `Cov(Z) = I` ("PCA whitening"); ZCA additionally rotates
back with `V diag(√(n−1)/σ) Vᵀ`, the whitened representation closest to
the original data in Frobenius norm.

The three solvers trade cost against conditioning exactly as the
eigen/SVD theory predicts: the `svd` solver never forms `XᵀX`, the
`covariance` solver is cheapest when `d ≪ n` but inherits the `κ²`
penalty, and `power` (iteration + deflation with re-orthogonalisation) is
the honest baseline for top-`k` extraction.

## References

- Trefethen & Bau, *Numerical Linear Algebra* (SIAM, 1997) — Ch. 5 (LU),
  Ch. 7–8 (QR/Gram–Schmidt), Ch. 25–29 (eig, SVD).
- Golub & Van Loan, *Matrix Computations*, 4th ed. — Alg. 5.1.1 (MGS),
  8.3–8.6 (QR algorithm, SVD).
- Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.
- Halko, Martinsson & Tropp, *Finding Structure with Randomness*
  (SIAM Review, 2011) — randomised SVD (stretch goal, §16 of the spec).
