FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir -e ".[test,bench]" \
    && pip install --no-cache-dir ruff

COPY tests ./tests
COPY experiments ./experiments
COPY bench ./bench
COPY scripts ./scripts

# Default: smoke-run the package. Override with e.g.
#   docker run b1 python -m pytest -q
#   docker run b1 python bench/run_bench.py --quick
CMD ["python", "-c", "from b1_linalg import lu_factor, qr_householder, eigh_qr, svd_jacobi, PCA; print('b1_linalg imports OK')"]
