"""Shared helpers for experiments E1-E8: paths, CSV output, plot style."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
FIGURES = ROOT / "bench" / "figures"
DOC_ASSETS = ROOT / "docs" / "assets"


def ensure_dirs():
    for path in (RESULTS, FIGURES, DOC_ASSETS):
        path.mkdir(parents=True, exist_ok=True)


def write_csv(name, rows):
    ensure_dirs()
    path = RESULTS / name
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_figure(fig, stem, svg_alias=None):
    ensure_dirs()
    png = FIGURES / f"{stem}.png"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    if svg_alias:
        fig.savefig(DOC_ASSETS / f"{svg_alias}.svg", bbox_inches="tight")
    return png


def style_axis(ax, xlabel=None, ylabel=None, title=None):
    ax.grid(True, which="both", alpha=0.25, linewidth=0.6)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    return ax
