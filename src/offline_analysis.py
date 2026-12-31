"""Offline analysis and publication-style figures from saved E01/E03 CSVs.

No model, GPU, or dataset images are needed. The script reads the per-image
predictions and validation-calibration table already saved by the Colab runs.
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

SENSORS = ["sentinel", "palsar", "other"]
SIZE_BINS = ["<1k", "1k-10k", "10k-30k", "30k-50k", ">=50k"]
COLORS = {"E01": "#4C72B0", "E03": "#DD8452"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="E01 full-test per_image.csv")
    parser.add_argument("--calibrated", required=True, help="E03 calibrated full-test per_image.csv")
    parser.add_argument("--calibration", required=True, help="E03 validation calibration.csv")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    return parser.parse_args()


def read_per_image(path: str) -> list[dict]:
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                {
                    "image": raw["image"],
                    "has_oil_gt": int(raw["has_oil_gt"]),
                    "has_oil_pred": int(raw["has_oil_pred"]),
                    "area_gt_px": int(raw["area_gt_px"]),
                    "area_pred_px": int(raw["area_pred_px"]),
                    "dice": float(raw["dice"]),
                    "iou": float(raw["iou"]),
                }
            )
    return rows


def read_calibration(path: str) -> list[dict]:
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                {
                    "threshold": float(raw["threshold"]),
                    "mean_image_dice": float(raw["mean_image_dice"]),
                    "mean_image_iou": float(raw["mean_image_iou"]),
                    "image_precision": float(raw["image_precision"]),
                    "image_recall": float(raw["image_recall"]),
                    "image_f1": float(raw["image_f1"]),
                    "image_fp": int(raw["image_fp"]),
                    "image_fn": int(raw["image_fn"]),
                    "image_tp": int(raw["image_tp"]),
                }
            )
    return rows


def sensor_of(image: str) -> str:
    prefix = image.split("_", 1)[0].lower()
    return prefix if prefix in {"sentinel", "palsar"} else "other"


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


def summarize_group(rows: list[dict]) -> dict:
    positives = [row for row in rows if row["area_gt_px"] > 0]
    negatives = [row for row in rows if row["area_gt_px"] == 0]
    missed = [row for row in positives if row["has_oil_pred"] == 0]
    false_positives = [row for row in negatives if row["has_oil_pred"] == 1]
    zero_iou = [row for row in positives if row["iou"] == 0.0]
    return {
        "n_total": len(rows),
        "n_positive": len(positives),
        "n_negative": len(negatives),
        "mean_image_dice_positive": float(np.mean([r["dice"] for r in positives])) if positives else None,
        "mean_image_iou_positive": float(np.mean([r["iou"] for r in positives])) if positives else None,
        "zero_iou_rate_positive": len(zero_iou) / len(positives) if positives else None,
        "missed_positive_images": len(missed),
        "image_recall": (len(positives) - len(missed)) / len(positives) if positives else None,
        "false_positive_images": len(false_positives),
        "mean_dice_all": float(np.mean([r["dice"] for r in rows])) if rows else None,
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, out_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def bootstrap_ci(base: np.ndarray, cal: np.ndarray, n_boot: int, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(base)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        index = rng.integers(0, n, n)
        diffs[i] = cal[index].mean() - base[index].mean()
    observed = float(cal.mean() - base.mean())
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "observed_difference": observed,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_bootstrap": n_boot,
        "seed": seed,
    }


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "E01": read_per_image(args.baseline),
        "E03": read_per_image(args.calibrated),
    }
    calibration = read_calibration(args.calibration)
    summary: dict = {"settings": {}}

    # Overall summaries from per-image data.
    for name, rows in data.items():
        summary["settings"][name] = summarize_group(rows)

    # Align by image ID for paired comparisons.
    base_by_image = {row["image"]: row for row in data["E01"]}
    cal_by_image = {row["image"]: row for row in data["E03"]}
    common = sorted(set(base_by_image) & set(cal_by_image))
    if len(common) != len(data["E01"]) or len(common) != len(data["E03"]):
        raise RuntimeError("E01 and E03 do not contain the same image IDs")
    base_dice = np.array([base_by_image[name]["dice"] for name in common])
    cal_dice = np.array([cal_by_image[name]["dice"] for name in common])
    base_iou = np.array([base_by_image[name]["iou"] for name in common])
    cal_iou = np.array([cal_by_image[name]["iou"] for name in common])

    summary["paired_bootstrap"] = {
        "mean_image_dice": bootstrap_ci(base_dice, cal_dice, args.bootstrap),
        "mean_image_iou": bootstrap_ci(base_iou, cal_iou, args.bootstrap),
        "dice_wins_for_E03": int(np.sum(cal_dice > base_dice + 1e-12)),
        "dice_losses_for_E03": int(np.sum(cal_dice < base_dice - 1e-12)),
        "dice_ties": int(np.sum(np.isclose(cal_dice, base_dice))),
        "iou_wins_for_E03": int(np.sum(cal_iou > base_iou + 1e-12)),
        "iou_losses_for_E03": int(np.sum(cal_iou < base_iou - 1e-12)),
        "iou_ties": int(np.sum(np.isclose(cal_iou, base_iou))),
    }

    # Size-bin table: positive images only.
    size_rows = []
    for name in ("E01", "E03"):
        for bin_name in SIZE_BINS:
            rows = [r for r in data[name] if r["area_gt_px"] > 0 and size_bin(r["area_gt_px"]) == bin_name]
            if not rows:
                continue
            size_rows.append(
                {
                    "setting": name,
                    "size_bin_gt_px": bin_name,
                    "n_positive": len(rows),
                    "mean_image_dice": float(np.mean([r["dice"] for r in rows])),
                    "mean_image_iou": float(np.mean([r["iou"] for r in rows])),
                    "zero_iou_images": int(sum(r["iou"] == 0.0 for r in rows)),
                    "zero_iou_rate": float(np.mean([r["iou"] == 0.0 for r in rows])),
                    "missed_images": int(sum(r["has_oil_pred"] == 0 for r in rows)),
                }
            )
    write_csv(out_dir / "size_bin_table.csv", size_rows)

    # Sensor table: all images grouped by filename sensor prefix.
    sensor_rows = []
    for name in ("E01", "E03"):
        for sensor in SENSORS:
            rows = [r for r in data[name] if sensor_of(r["image"]) == sensor]
            if not rows:
                continue
            group = summarize_group(rows)
            sensor_rows.append(
                {
                    "setting": name,
                    "sensor": sensor,
                    "n_total": group["n_total"],
                    "n_positive": group["n_positive"],
                    "n_negative": group["n_negative"],
                    "mean_image_dice_positive": group["mean_image_dice_positive"],
                    "mean_image_iou_positive": group["mean_image_iou_positive"],
                    "zero_iou_rate_positive": group["zero_iou_rate_positive"],
                    "missed_positive_images": group["missed_positive_images"],
                    "image_recall": len([r for r in rows if r["area_gt_px"] > 0])
                    and (1.0 - group["missed_positive_images"] / group["n_positive"])
                    if group["n_positive"]
                    else None,
                    "false_positive_images": group["false_positive_images"],
                }
            )
    write_csv(out_dir / "sensor_table.csv", sensor_rows)

    # Comparison table for manuscript.
    comparison_rows = []
    for name in ("E01", "E03"):
        group = summary["settings"][name]
        comparison_rows.append(
            {
                "setting": name,
                "confidence": 0.25 if name == "E01" else 0.10,
                "images": group["n_total"],
                "positive_images": group["n_positive"],
                "negative_images": group["n_negative"],
                "mean_image_dice_all": group["mean_dice_all"],
                "mean_image_dice_positive": group["mean_image_dice_positive"],
                "mean_image_iou_positive": group["mean_image_iou_positive"],
                "zero_iou_positive_images": int(round((group["zero_iou_rate_positive"] or 0) * group["n_positive"])),
                "missed_positive_images": group["missed_positive_images"],
                "image_recall": 1.0 - group["missed_positive_images"] / group["n_positive"],
                "false_positive_images": group["false_positive_images"],
            }
        )
    write_csv(out_dir / "comparison_table.csv", comparison_rows)

    # Figure 1: validation calibration curves.
    thresholds = np.array([row["threshold"] for row in calibration])
    val_dice = np.array([row["mean_image_dice"] for row in calibration])
    val_iou = np.array([row["mean_image_iou"] for row in calibration])
    val_precision = np.array([row["image_precision"] for row in calibration])
    val_recall = np.array([row["image_recall"] for row in calibration])
    val_f1 = np.array([row["image_f1"] for row in calibration])
    selected = thresholds[np.argmax(val_dice)]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    axes[0].plot(thresholds, val_dice, "o-", label="Mean image Dice")
    axes[0].plot(thresholds, val_iou, "s--", label="Mean image IoU")
    axes[0].axvline(selected, color="0.45", linestyle=":", linewidth=1.2)
    axes[0].set_xlabel("Confidence threshold (validation)")
    axes[0].set_ylabel("Score")
    axes[0].set_title("(a) Mask overlap on validation (n=960)")
    axes[0].set_ylim(0.4, 1.0)
    axes[0].legend(frameon=False)
    axes[1].plot(thresholds, val_precision, "o-", label="Precision")
    axes[1].plot(thresholds, val_recall, "s--", label="Recall")
    axes[1].plot(thresholds, val_f1, "^:", label="F1")
    axes[1].axvline(selected, color="0.45", linestyle=":", linewidth=1.2)
    axes[1].set_xlabel("Confidence threshold (validation)")
    axes[1].set_ylabel("Image-level score")
    axes[1].set_title("(b) Image-level detection on validation")
    axes[1].set_ylim(0.75, 1.01)
    axes[1].legend(frameon=False, loc="lower left")
    save_figure(fig, out_dir, "fig_calibration_curves")

    # Figure 2: per-image Dice histogram and ECDF on positive test images.
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    bins = np.linspace(0, 1, 21)
    for name in ("E01", "E03"):
        values = np.array([r["dice"] for r in data[name] if r["area_gt_px"] > 0])
        axes[0].hist(values, bins=bins, histtype="step", linewidth=1.8, label=f"{name} (mean {values.mean():.3f})", color=COLORS[name])
        xs = np.sort(values)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        axes[1].plot(xs, ys, linewidth=1.8, label=name, color=COLORS[name])
    axes[0].set_xlabel("Per-image Dice (positive images)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("(a) Dice distribution")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_xlabel("Per-image Dice (positive images)")
    axes[1].set_ylabel("Empirical CDF")
    axes[1].set_title("(b) Cumulative distribution")
    axes[1].legend(frameon=False)
    save_figure(fig, out_dir, "fig_dice_distribution")

    # Figure 3: size-bin performance.
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(SIZE_BINS))
    width = 0.36
    for offset, name in [(-width / 2, "E01"), (width / 2, "E03")]:
        values = []
        labels = []
        for bin_name in SIZE_BINS:
            match = [row for row in size_rows if row["setting"] == name and row["size_bin_gt_px"] == bin_name]
            if match:
                values.append(match[0]["mean_image_dice"])
                labels.append(match[0]["n_positive"])
            else:
                values.append(0.0)
                labels.append(0)
        bars = ax.bar(x + offset, values, width, label=name, color=COLORS[name])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={labels_E03})" for b, labels_E03 in zip(SIZE_BINS, [
        next((r["n_positive"] for r in size_rows if r["setting"] == "E03" and r["size_bin_gt_px"] == b), 0) for b in SIZE_BINS
    ])])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Ground-truth oil area per image (pixels)")
    ax.set_ylabel("Mean per-image Dice")
    ax.set_title("Detection-quality trade-off across spill sizes (positive images)")
    ax.legend(frameon=False)
    save_figure(fig, out_dir, "fig_size_breakdown")

    # Figure 4: sensor breakdown.
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    x = np.arange(len(SENSORS))
    width = 0.36
    for offset, name in [(-width / 2, "E01"), (width / 2, "E03")]:
        values = []
        for sensor in SENSORS:
            match = [row for row in sensor_rows if row["setting"] == name and row["sensor"] == sensor]
            values.append(match[0]["mean_image_dice_positive"] if match else 0.0)
        ax.bar(x + offset, values, width, label=name, color=COLORS[name])
        for i, value in enumerate(values):
            if value:
                ax.text(x[i] + offset, value + 0.015, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in SENSORS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean per-image Dice (positive images)")
    ax.set_xlabel("Filename sensor prefix")
    ax.set_title("Per-sensor breakdown of the full test set")
    ax.legend(frameon=False)
    save_figure(fig, out_dir, "fig_sensor_breakdown")

    # Figure 5: image-level confusion counts.
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    categories = ["TP", "TN", "FP", "FN"]
    x = np.arange(len(categories))
    width = 0.36
    for offset, name in [(-width / 2, "E01"), (width / 2, "E03")]:
        rows = data[name]
        counts = [
            sum(r["has_oil_gt"] == 1 and r["has_oil_pred"] == 1 for r in rows),
            sum(r["has_oil_gt"] == 0 and r["has_oil_pred"] == 0 for r in rows),
            sum(r["has_oil_gt"] == 0 and r["has_oil_pred"] == 1 for r in rows),
            sum(r["has_oil_gt"] == 1 and r["has_oil_pred"] == 0 for r in rows),
        ]
        bars = ax.bar(x + offset, counts, width, label=name, color=COLORS[name])
        for bar, value in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 20, str(value), ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel("Number of images (log scale)")
    ax.set_title("Image-level confusion counts (full test, n=1615)")
    ax.legend(frameon=False)
    save_figure(fig, out_dir, "fig_image_level_counts")

    summary["selected_threshold"] = float(selected)
    summary["calibration_table"] = calibration
    summary["size_bin_table"] = size_rows
    summary["sensor_table"] = sensor_rows
    (out_dir / "offline_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote offline analysis to {out_dir}")
    print(f"Selected validation threshold: {selected}")
    print(f"Bootstrap Dice difference: {summary['paired_bootstrap']['mean_image_dice']}")
    print(f"Bootstrap IoU difference: {summary['paired_bootstrap']['mean_image_iou']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
