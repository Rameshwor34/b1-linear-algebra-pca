"""Optional Numba LU kernel for experiment E8 (benchmark code only).

The library itself needs only NumPy; this kernel exists so the benchmark
can honestly compare three implementation technologies for the same
algorithm (partial-pivoting LU): vectorised NumPy rank-1 updates,
compiled Numba loops, and LAPACK via SciPy.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover - exercised only without numba installed
    njit = None


if njit is not None:

    @njit(cache=True)
    def lu_solve_numba(A, b):
        n = A.shape[0]
        LU = A.copy()
        perm = np.empty(n, dtype=np.int64)
        for i in range(n):
            perm[i] = i
        for k in range(n - 1):
            p = k
            piv = abs(LU[k, k])
            for i in range(k + 1, n):
                if abs(LU[i, k]) > piv:
                    piv = abs(LU[i, k])
                    p = i
            if p != k:
                for j in range(n):
                    tmp = LU[k, j]
                    LU[k, j] = LU[p, j]
                    LU[p, j] = tmp
                tmp = perm[k]
                perm[k] = perm[p]
                perm[p] = tmp
            for i in range(k + 1, n):
                LU[i, k] /= LU[k, k]
                factor = LU[i, k]
                for j in range(k + 1, n):
                    LU[i, j] -= factor * LU[k, j]
        y = np.empty(n)
        for i in range(n):
            s = b[perm[i]]
            for j in range(i):
                s -= LU[i, j] * y[j]
            y[i] = s
        x = np.empty(n)
        for i in range(n - 1, -1, -1):
            s = y[i]
            for j in range(i + 1, n):
                s -= LU[i, j] * x[j]
            x[i] = s / LU[i, i]
        return x

else:  # pragma: no cover
    lu_solve_numba = None
