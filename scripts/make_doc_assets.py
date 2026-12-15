"""Generate the two schematic SVG assets for the docs site.

1. ``svd_geometry.svg`` - the unit circle becoming an ellipse:
   V^T rotates, Sigma stretches, U rotates (sigma = 1.849, 0.809).
2. ``householder.svg`` - Hx = -sign(x1)||x|| e1 for x = (2.1, 1.3).

Run:  python scripts/make_doc_assets.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from b1_linalg.utils import householder_vector  # noqa: E402


def rotation(theta):
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def svd_geometry():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / "docs" / "assets"
    out.mkdir(parents=True, exist_ok=True)
    s = np.array([1.849, 0.809])
    Vt = rotation(-0.6)
    U = rotation(0.9)
    A = U @ np.diag(s) @ Vt
    t = np.linspace(0, 2 * np.pi, 200)
    circle = np.vstack([np.cos(t), np.sin(t)])
    stages = [
        ("unit circle", circle, np.eye(2), "e1, e2"),
        (r"(1) $V^T$ rotate", Vt @ circle, Vt, ""),
        (r"(2) $\Sigma$ stretch", np.diag(s) @ Vt @ circle, np.diag(s) @ Vt, r"$\sigma_1=1.849,\ \sigma_2=0.809$"),
        (r"(3) $U$ rotate $= A$", A @ circle, A, r"$\kappa = 2.29$"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, (title, pts, transform, note) in zip(axes, stages, strict=False):
        ax.plot(pts[0], pts[1], color="#2471a3", lw=2)
        for spoke in [np.array([1.0, 0.0]), np.array([0.0, 1.0])]:
            mapped_spoke = transform @ spoke
            norm = float(np.sqrt(mapped_spoke @ mapped_spoke))
            direction = mapped_spoke / norm if norm else mapped_spoke
            ax.plot([0, direction[0]], [0, direction[1]], color="gray", lw=1.2, alpha=0.8)
        ax.set_title(title + (("\n" + note) if note else ""), fontsize=10, fontweight="bold")
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(r"SVD geometry:  $A = U\Sigma V^T$  (rotate · stretch · rotate)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(out / "svd_geometry.svg", bbox_inches="tight")
    plt.close(fig)


def householder():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / "docs" / "assets"
    out.mkdir(parents=True, exist_ok=True)
    x = np.array([2.1, 1.3])
    v, beta = householder_vector(x)
    Hx = x - beta * v * float(v @ x)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot([0, x[0]], [0, x[1]], "o-", color="#2471a3", lw=2, label="x = (2.1, 1.3)")
    ax.plot([0, Hx[0]], [0, Hx[1]], "s-", color="#c0392b", lw=2, label=r"$Hx = -||x|| e_1$")
    ax.plot([0, v[0]], [0, v[1]], "^--", color="#229954", lw=1.5, label="v (mirror normal)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    ax.set_title(r"Householder reflection:  $H = I - 2vv^T/(v^Tv)$,  $||Hx|| = ||x||$", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "householder.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    svd_geometry()
    householder()
    print("wrote docs/assets/svd_geometry.svg and docs/assets/householder.svg")
