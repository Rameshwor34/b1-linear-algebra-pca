"""B1 - Linear Algebra & PCA from scratch.

Dense factorizations (LU, QR, symmetric eigendecomposition, SVD) and PCA /
whitening built with NumPy arrays and loops only -- no reference-library
calls inside the library.  Reference
libraries appear only as oracles in tests and benchmarks.

Target interface (spec §13)::

    from b1_linalg import lu_factor, qr_householder, eigh_qr, svd_jacobi, PCA
    P, L, U = lu_factor(A)                        # PA = LU
    Q, R = qr_householder(A, mode="reduced")
    lam, V = eigh_qr(S, tol=1e-12)                # S symmetric
    U, s, Vt = svd_jacobi(A, full_matrices=False)
    pca = PCA(n_components=0.95, solver="svd", whiten="zca").fit(X)
    Z = pca.transform(X)
"""

from __future__ import annotations

from . import metrics, utils
from .eig import eigh, eigh_jacobi, eigh_qr, power_iteration, rayleigh_quotient_iteration
from .lu import (
    determinant,
    growth_factor,
    inverse,
    lu_det,
    lu_factor,
    lu_inverse,
    lu_solve,
    solve,
    wilkinson_growth_matrix,
)
from .pca import PCA
from .qr import least_squares, qr, qr_cgs, qr_givens, qr_householder, qr_mgs
from .svd import (
    bidiagonalize,
    eckart_young_error,
    low_rank_approximation,
    matrix_rank,
    pinv,
    svd,
    svd_golub_kahan,
    svd_jacobi,
    truncated_svd,
)
from .utils import (
    ConvergenceError,
    NotFittedError,
    SingularMatrixError,
)

__version__ = "1.0.0"

__all__ = [
    "ConvergenceError",
    "NotFittedError",
    "PCA",
    "SingularMatrixError",
    "bidiagonalize",
    "determinant",
    "eckart_young_error",
    "eigh",
    "eigh_jacobi",
    "eigh_qr",
    "growth_factor",
    "inverse",
    "least_squares",
    "low_rank_approximation",
    "lu_det",
    "lu_factor",
    "lu_inverse",
    "lu_solve",
    "matrix_rank",
    "metrics",
    "pinv",
    "power_iteration",
    "qr",
    "qr_cgs",
    "qr_givens",
    "qr_householder",
    "qr_mgs",
    "rayleigh_quotient_iteration",
    "solve",
    "svd",
    "svd_golub_kahan",
    "svd_jacobi",
    "truncated_svd",
    "utils",
    "wilkinson_growth_matrix",
]
