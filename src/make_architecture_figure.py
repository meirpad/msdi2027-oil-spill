"""Create schematic architecture and evaluation-protocol figures with matplotlib.

These are conceptual schematics for the manuscript, not layer-by-layer exports.
No model or GPU is required.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def box(ax, x, y, w, h, title, body="", face="#EEF3FA", edge="#3B5B7A", title_size=10, body_size=8):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=1.2",
        linewidth=1.2, edgecolor=edge, facecolor=face, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=title_size, fontweight="bold", zorder=3)
    if body:
        ax.text(x + w / 2, y + h / 2 - 2.0, body, ha="center", va="center", fontsize=body_size, color="#263238", zorder=3)


def arrow(ax, start, end, text="", curve=0.0, color="#37474F"):
    arrow_patch = FancyArrowPatch(
        start, end,
        arrowstyle="-|>", mutation_scale=13, linewidth=1.3,
        connectionstyle=f"arc3,rad={curve}", color=color, zorder=1,
    )
    ax.add_patch(arrow_patch)
    if text:
        ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 1.6, text, ha="center", va="bottom", fontsize=7.5, color="#455A64")


def draw_architecture(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.set_xlim(0, 136)
    ax.set_ylim(0, 42)
    ax.axis("off")

    box(ax, 3, 17, 18, 12, "SAR tile", "oil-spill\nimage ($H\\times W$)", face="#E8F5E9", edge="#2E7D32")
    box(ax, 27, 17, 22, 12, "Backbone", "CNN feature\nextractor")
    box(ax, 55, 17, 22, 12, "Neck", "multi-scale features\nP3 / P4 / P5")
    box(ax, 84, 26, 27, 10, "Segment26 head", "box + class + mask coefficients", face="#FFF3E0", edge="#EF6C00", title_size=9.5)
    box(ax, 84, 8, 27, 10, "Proto", "mask prototypes\n(H1: legacy single-scale; shim used)", face="#F3E5F5", edge="#6A1B9A", title_size=9.5, body_size=7.5)
    box(ax, 116, 9, 18, 24, "Post-\nprocess", "NMS + mask\nassembly", face="#E3F2FD", edge="#1565C0")

    arrow(ax, (21, 23), (27, 23))
    arrow(ax, (49, 23), (55, 23))
    arrow(ax, (77, 24), (84, 30))
    arrow(ax, (77, 22), (84, 13))
    arrow(ax, (111, 31), (116, 28))
    arrow(ax, (111, 13), (116, 18))

    ax.text(
        68, 3.4,
        "H1 inference schematic (not layer-exact).  Output: instance masks → semantic binary oil mask → confidence threshold (E01: 0.25; E03: 0.10 calibrated).",
        ha="center", va="center", fontsize=8.4, color="#37474F",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig_architecture_H1.png", dpi=240, bbox_inches="tight")
    fig.savefig(out_dir / "fig_architecture_H1.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_pipeline(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.2))
    ax.set_xlim(0, 140)
    ax.set_ylim(0, 38)
    ax.axis("off")

    box(ax, 3, 21, 22, 11, "H1 checkpoint", "YOLO26s-seg\nseed 0.25 baseline", face="#E8F5E9", edge="#2E7D32")
    box(ax, 31, 21, 23, 11, "Validation", "960 tiles\nsame preprocessing")
    box(ax, 60, 21, 25, 11, "Threshold sweep", "0.05–0.50\nmean image Dice")
    box(ax, 91, 21, 23, 11, "Locked test", "1,615 tiles\none final evaluation")
    box(ax, 118, 21, 19, 11, "Report", "Dice / IoU\nP / R / F1", face="#FFF3E0", edge="#EF6C00")

    box(ax, 60, 3, 25, 10, "Select threshold", "max validation mean Dice\n(E03: 0.10)", face="#F3E5F5", edge="#6A1B9A")
    box(ax, 91, 3, 23, 10, "Error analysis", "sensor / spill size\nlabel audit", face="#E3F2FD", edge="#1565C0")

    arrow(ax, (25, 26.5), (31, 26.5))
    arrow(ax, (54, 26.5), (60, 26.5))
    arrow(ax, (85, 26.5), (91, 26.5))
    arrow(ax, (114, 26.5), (118, 26.5))
    arrow(ax, (72.5, 21), (72.5, 13), "selection only")
    arrow(ax, (102.5, 21), (102.5, 13))

    ax.text(
        70, 0.3,
        "Evaluation protocol: hyperparameter/operating-point selection uses validation only; the test split is read once for the final comparison.",
        ha="center", va="bottom", fontsize=8.5, color="#37474F",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig_evaluation_protocol.png", dpi=240, bbox_inches="tight")
    fig.savefig(out_dir / "fig_evaluation_protocol.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    draw_architecture(out_dir)
    draw_pipeline(out_dir)
    print(f"Wrote architecture and protocol figures to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
