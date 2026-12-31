"""Extra CPU-only analyses: oil-area error and whole-tile label sensitivity.

Reads E01/E03 per-image CSVs; no images, model, or GPU are required.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FULL_TILE_PX = 65536


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--calibrated", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def read_rows(path: str) -> list[dict]:
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            rows.append(
                {
                    "image": r["image"],
                    "has_oil_gt": int(r["has_oil_gt"]),
                    "has_oil_pred": int(r["has_oil_pred"]),
                    "area_gt_px": int(r["area_gt_px"]),
                    "area_pred_px": int(r["area_pred_px"]),
                    "dice": float(r["dice"]),
                    "iou": float(r["iou"]),
                }
            )
    return rows


def summarize(rows: list[dict]) -> dict:
    positives = [r for r in rows if r["area_gt_px"] > 0]
    negatives = [r for r in rows if r["area_gt_px"] == 0]
    missed = [r for r in positives if r["has_oil_pred"] == 0]
    fps = [r for r in negatives if r["has_oil_pred"] == 1]
    return {
        "n_total": len(rows),
        "n_positive": len(positives),
        "n_negative": len(negatives),
        "mean_dice_all": float(np.mean([r["dice"] for r in rows])) if rows else None,
        "mean_dice_positive": float(np.mean([r["dice"] for r in positives])) if positives else None,
        "mean_iou_positive": float(np.mean([r["iou"] for r in positives])) if positives else None,
        "missed_positive_images": len(missed),
        "false_positive_images": len(fps),
        "image_recall": (len(positives) - len(missed)) / len(positives) if positives else None,
    }


def size_bin(area: int) -> str:
    if area < 1000:
        return "<1k"
    if area < 10000:
        return "1k-10k"
    if area < 30000:
        return "10k-30k"
    if area < 50000:
        return "30k-50k"
    return ">=50k"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_fig(fig, out_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "E01": read_rows(args.baseline),
        "E03": read_rows(args.calibrated),
    }
    colors = {"E01": "#4C72B0", "E03": "#DD8452"}

    # Area estimation on positive images with at least 100 ground-truth pixels.
    area_rows = []
    bin_rows = []
    for name in ("E01", "E03"):
        positives = [r for r in data[name] if r["area_gt_px"] >= 100]
        gt = np.array([r["area_gt_px"] for r in positives], dtype=float)
        pred = np.array([r["area_pred_px"] for r in positives], dtype=float)
        signed = pred - gt
        abs_err = np.abs(signed)
        rel_abs = abs_err / gt * 100.0
        rel_signed = signed / gt * 100.0
        area_rows.append(
            {
                "setting": name,
                "n_images_gt_ge_100px": len(positives),
                "mean_gt_px": float(gt.mean()),
                "mean_pred_px": float(pred.mean()),
                "mean_signed_error_px": float(signed.mean()),
                "mean_absolute_error_px": float(abs_err.mean()),
                "median_absolute_error_px": float(np.median(abs_err)),
                "mean_absolute_relative_error_pct": float(rel_abs.mean()),
                "median_absolute_relative_error_pct": float(np.median(rel_abs)),
                "mean_signed_relative_error_pct": float(rel_signed.mean()),
                "relative_bias_pct": float((pred.sum() - gt.sum()) / gt.sum() * 100.0),
            }
        )
        for bin_name in ["<1k", "1k-10k", "10k-30k", "30k-50k", ">=50k"]:
            members = [r for r in positives if size_bin(r["area_gt_px"]) == bin_name]
            if not members:
                continue
            g = np.array([r["area_gt_px"] for r in members], dtype=float)
            p = np.array([r["area_pred_px"] for r in members], dtype=float)
            bin_rows.append(
                {
                    "setting": name,
                    "size_bin_gt_px": bin_name,
                    "n_images": len(members),
                    "mean_absolute_relative_error_pct": float(np.mean(np.abs(p - g) / g * 100.0)),
                    "median_absolute_relative_error_pct": float(np.median(np.abs(p - g) / g * 100.0)),
                    "relative_bias_pct": float((p.sum() - g.sum()) / g.sum() * 100.0),
                }
            )
    write_csv(out_dir / "area_error_table.csv", area_rows)
    write_csv(out_dir / "area_error_by_size.csv", bin_rows)

    # Scatter plot of estimated vs ground-truth area (log-log), positives >=100 px.
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7), sharex=True, sharey=True)
    for ax, name in zip(axes, ("E01", "E03")):
        positives = [r for r in data[name] if r["area_gt_px"] >= 100]
        gt = np.array([r["area_gt_px"] for r in positives], dtype=float)
        pred = np.array([r["area_pred_px"] for r in positives], dtype=float)
        ax.scatter(gt, pred, s=10, alpha=0.35, color=colors[name], edgecolors="none")
        limits = [80, 90000]
        ax.plot(limits, limits, color="0.35", linestyle="--", linewidth=1.0, label="identity")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_xlabel("Ground-truth oil area (pixels)")
        ax.set_title(f"{name} (n={len(positives)} with GT≥100 px)")
        if name == "E01":
            ax.set_ylabel("Predicted oil area (pixels)")
        ax.legend(frameon=False, loc="upper left")
    save_fig(fig, out_dir, "fig_area_estimation")

    # Area relative error by size bin.
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bins = ["<1k", "1k-10k", "10k-30k", "30k-50k", ">=50k"]
    x = np.arange(len(bins))
    width = 0.36
    for offset, name in [(-width / 2, "E01"), (width / 2, "E03")]:
        values = []
        for b in bins:
            match = [r for r in bin_rows if r["setting"] == name and r["size_bin_gt_px"] == b]
            values.append(match[0]["mean_absolute_relative_error_pct"] if match else np.nan)
        ax.bar(x + offset, values, width, color=colors[name], label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_xlabel("Ground-truth oil area per image (pixels)")
    ax.set_ylabel("Mean absolute relative area error (%)")
    ax.set_title("Oil-area estimation error by spill size")
    ax.legend(frameon=False)
    save_fig(fig, out_dir, "fig_area_error_by_size")

    # Whole-tile sensitivity analysis.
    sensitivity_sets = {
        "all_test": lambda r: True,
        "exclude_full_tile_65536": lambda r: r["area_gt_px"] != FULL_TILE_PX,
        "exclude_ge_50000": lambda r: r["area_gt_px"] < 50000,
    }
    sensitivity_rows = []
    for name in ("E01", "E03"):
        for label, keep in sensitivity_sets.items():
            rows = [r for r in data[name] if keep(r)]
            summary = summarize(rows)
            summary.update({"setting": name, "subset": label})
            sensitivity_rows.append(summary)
    write_csv(out_dir / "sensitivity_table.csv", sensitivity_rows)

    # Diagnostic table: counts of full-tile and large masks in each setting.
    diagnostic_rows = []
    for name in ("E01", "E03"):
        rows = data[name]
        positives = [r for r in rows if r["area_gt_px"] > 0]
        diagnostic_rows.append(
            {
                "setting": name,
                "positive_images": len(positives),
                "whole_tile_65536": sum(r["area_gt_px"] == FULL_TILE_PX for r in positives),
                "ge_50000": sum(r["area_gt_px"] >= 50000 for r in positives),
                "missed_whole_tile_65536": sum(r["area_gt_px"] == FULL_TILE_PX and r["has_oil_pred"] == 0 for r in positives),
                "missed_ge_50000": sum(r["area_gt_px"] >= 50000 and r["has_oil_pred"] == 0 for r in positives),
            }
        )
    write_csv(out_dir / "label_audit_counts.csv", diagnostic_rows)

    out = {
        "note": "Sensitivity subsets are post-hoc diagnostics, not new independent test sets. Area errors use positive images with GT >=100 pixels.",
        "area_error_table": area_rows,
        "sensitivity_table": sensitivity_rows,
        "label_audit_counts": diagnostic_rows,
    }
    (out_dir / "extra_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote extra offline analyses to {out_dir}")
    for row in area_rows:
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
