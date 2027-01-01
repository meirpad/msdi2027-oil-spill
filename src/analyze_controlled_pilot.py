"""Paired statistical analysis of the HNC control/treatment pilot outputs.

Reads the per-image CSVs produced by train_hardneg_pilot.py and reports:

* semantic binary Dice/IoU paired differences at each confidence threshold;
* image-level oil detection changes;
* held-out look-alike false-alarm-rate changes;
* paired bootstrap confidence intervals and exact McNemar tests.

No GPU or model inference is required.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", required=True)
    parser.add_argument("--treatment-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1))
    return min(1.0, 2.0 * tail / (2**n))


def paired_bootstrap(values_a: np.ndarray, values_b: np.ndarray, rng: np.random.Generator, n_boot: int) -> dict:
    diff = values_b - values_a
    n = len(diff)
    indices = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[indices].mean(axis=1)
    return {
        "mean_control": float(values_a.mean()),
        "mean_treatment": float(values_b.mean()),
        "delta_treatment_minus_control": float(diff.mean()),
        "bootstrap_ci95_low": float(np.percentile(boot_means, 2.5)),
        "bootstrap_ci95_high": float(np.percentile(boot_means, 97.5)),
        "wins_for_treatment": int((diff > 0).sum()),
        "losses_for_treatment": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
    }


def threshold_key(value: float) -> str:
    return f"{value:.2f}"


def paired_validation(control_rows: list[dict], treatment_rows: list[dict], thresholds: list[str], rng, n_boot: int) -> dict:
    control_by_key = {(row["image"], row["threshold"]): row for row in control_rows}
    treatment_by_key = {(row["image"], row["threshold"]): row for row in treatment_rows}
    if set(control_by_key) != set(treatment_by_key):
        raise RuntimeError("Validation per-image keys differ between control and treatment")

    result = {}
    for threshold in thresholds:
        keys = sorted(key for key in control_by_key if key[1] == threshold)
        images = [key[0] for key in keys]
        control_dice = np.asarray([float(control_by_key[key]["dice"]) for key in keys])
        treatment_dice = np.asarray([float(treatment_by_key[key]["dice"]) for key in keys])
        control_iou = np.asarray([float(control_by_key[key]["iou"]) for key in keys])
        treatment_iou = np.asarray([float(treatment_by_key[key]["iou"]) for key in keys])
        control_pred = np.asarray([int(control_by_key[key]["has_oil_pred"]) for key in keys])
        treatment_pred = np.asarray([int(treatment_by_key[key]["has_oil_pred"]) for key in keys])
        gt_has = np.asarray([int(control_by_key[key]["has_oil_gt"]) for key in keys])
        if not np.array_equal(gt_has, np.asarray([int(treatment_by_key[key]["has_oil_gt"]) for key in keys])):
            raise RuntimeError("Validation GT flags differ between control and treatment")

        b = int(((control_pred == 1) & (treatment_pred == 0)).sum())
        c = int(((control_pred == 0) & (treatment_pred == 1)).sum())
        result[threshold] = {
            "images": len(images),
            "dice": paired_bootstrap(control_dice, treatment_dice, rng, n_boot),
            "iou": paired_bootstrap(control_iou, treatment_iou, rng, n_boot),
            "image_level_detection": {
                "ground_truth_positive_images": int(gt_has.sum()),
                "control_detected": int(control_pred.sum()),
                "treatment_detected": int(treatment_pred.sum()),
                "control_missed": int((gt_has == 1).sum() - (control_pred & (gt_has == 1)).sum()),
                "treatment_missed": int((gt_has == 1).sum() - (treatment_pred & (gt_has == 1)).sum()),
                "discordant_control_only": b,
                "discordant_treatment_only": c,
                "mcnemar_exact_p": exact_mcnemar(b, c),
            },
        }
    return result


def paired_lookalike(control_rows: list[dict], treatment_rows: list[dict], thresholds: list[str], rng, n_boot: int) -> dict:
    control = {row["image"]: float(row["max_detection_confidence"]) for row in control_rows}
    treatment = {row["image"]: float(row["max_detection_confidence"]) for row in treatment_rows}
    if set(control) != set(treatment):
        raise RuntimeError("Look-alike image sets differ between control and treatment")
    images = sorted(control)
    control_conf = np.asarray([control[name] for name in images])
    treatment_conf = np.asarray([treatment[name] for name in images])

    result = {}
    for threshold in thresholds:
        control_fp = control_conf >= float(threshold)
        treatment_fp = treatment_conf >= float(threshold)
        b = int((control_fp & ~treatment_fp).sum())
        c = int((~control_fp & treatment_fp).sum())
        result[threshold] = {
            "images": len(images),
            "control_fp_images": int(control_fp.sum()),
            "treatment_fp_images": int(treatment_fp.sum()),
            "control_false_alarm_rate": float(control_fp.mean()),
            "treatment_false_alarm_rate": float(treatment_fp.mean()),
            "delta_rate_treatment_minus_control": float(treatment_fp.mean() - control_fp.mean()),
            "bootstrap_ci95_low": None,
            "bootstrap_ci95_high": None,
            "discordant_control_fp_only": b,
            "discordant_treatment_fp_only": c,
            "mcnemar_exact_p": exact_mcnemar(b, c),
        }
        # Paired bootstrap for a difference of proportions; computed on 0/1 indicators.
        indices = rng.integers(0, len(images), size=(n_boot, len(images)))
        differences = treatment_fp[indices].mean(axis=1) - control_fp[indices].mean(axis=1)
        result[threshold]["bootstrap_ci95_low"] = float(np.percentile(differences, 2.5))
        result[threshold]["bootstrap_ci95_high"] = float(np.percentile(differences, 97.5))
    return result


def main() -> int:
    args = parse_args()
    control_dir = Path(args.control_dir)
    treatment_dir = Path(args.treatment_dir)
    rng = np.random.default_rng(args.seed)

    control_metrics = json.loads((control_dir / "pilot_metrics.json").read_text(encoding="utf-8"))
    treatment_metrics = json.loads((treatment_dir / "pilot_metrics.json").read_text(encoding="utf-8"))
    control_manifest = json.loads((control_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    treatment_manifest = json.loads((treatment_dir / "pilot_manifest.json").read_text(encoding="utf-8"))

    def source_names(manifest: dict, key: str) -> list[str]:
        return [entry["source_image"] for entry in manifest["splits"][key]]

    control_key_map = {
        "train_positive": "train_base" if "train_base" in control_manifest["splits"] else "train_positive",
        "val_positive": "val_base" if "val_base" in control_manifest["splits"] else "val_positive",
        "heldout_lookalike": "heldout_lookalike",
    }
    treatment_key_map = {
        "train_positive": "train_base" if "train_base" in treatment_manifest["splits"] else "train_positive",
        "val_positive": "val_base" if "val_base" in treatment_manifest["splits"] else "val_positive",
        "heldout_lookalike": "heldout_lookalike",
    }
    matched = {}
    for key in ("train_positive", "val_positive", "heldout_lookalike"):
        control_names = source_names(control_manifest, control_key_map[key])
        treatment_names = source_names(treatment_manifest, treatment_key_map[key])
        if control_names != treatment_names:
            raise RuntimeError(f"{key} differs between control and treatment")
        matched[key] = len(control_names)
    training_negatives = set(source_names(treatment_manifest, "train_hard_negative"))
    heldout = set(source_names(control_manifest, "heldout_lookalike"))
    heldout_train_overlap = sorted(training_negatives & heldout)
    if heldout_train_overlap:
        raise RuntimeError(f"Held-out look-alikes overlap training negatives: {heldout_train_overlap[:5]}")
    matched["heldout_train_overlap"] = len(heldout_train_overlap)

    control_binary = read_csv(control_dir / "validation_binary_per_image.csv")
    treatment_binary = read_csv(treatment_dir / "validation_binary_per_image.csv")
    control_lookalike = read_csv(control_dir / "lookalike_per_image.csv")
    treatment_lookalike = read_csv(treatment_dir / "lookalike_per_image.csv")

    thresholds = sorted({row["threshold"] for row in control_binary})
    validation = paired_validation(control_binary, treatment_binary, thresholds, rng, args.bootstrap)
    lookalike = paired_lookalike(control_lookalike, treatment_lookalike, thresholds, rng, args.bootstrap)

    payload = {
        "experiment_id": "HNC_controlled_pilot_e5_paired_analysis",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "AI-generated paired analysis for researcher review",
        "control_experiment": control_metrics["experiment_id"],
        "treatment_experiment": treatment_metrics["experiment_id"],
        "control_counts": control_metrics["pilot_counts"],
        "treatment_counts": treatment_metrics["pilot_counts"],
        "validation_counts": control_metrics["pilot_counts"].get(
            "val_base", control_metrics["pilot_counts"].get("val_positive")
        ),
        "heldout_lookalike_counts": control_metrics["pilot_counts"]["heldout_lookalike"],
        "matched_dataset_checks": matched,
        "bootstrap_resamples": args.bootstrap,
        "bootstrap_seed": args.seed,
        "validation_binary_mask": validation,
        "lookalike_holdout": lookalike,
        "interpretation_cautions": [
            "This is a single-seed pilot with 600 training positives and 5 epochs.",
            "The 1,000 OSD Class_0 images are shared by both arms and disjoint from the 150 training negatives.",
            "A large FPR drop can reflect changed confidence calibration as well as better discrimination; compare at matched oil recall and report both mIoU and FPR.",
            "The numbers are from pilot validation and a held-out OSD negative set, not the 1,615-image Refined SOS test set.",
            "McNemar tests treat images as independent; scene/tile dependence may make p-values optimistic.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Validation (binary oil mask):")
    for threshold, item in validation.items():
        print(
            f"  conf>={threshold}: mIoU {item['iou']['mean_control']:.4f} -> {item['iou']['mean_treatment']:.4f} "
            f"(delta {item['iou']['delta_treatment_minus_control']:+.4f}, "
            f"95% CI [{item['iou']['bootstrap_ci95_low']:+.4f}, {item['iou']['bootstrap_ci95_high']:+.4f}]); "
            f"Dice {item['dice']['mean_control']:.4f} -> {item['dice']['mean_treatment']:.4f} "
            f"(delta {item['dice']['delta_treatment_minus_control']:+.4f}); "
            f"detected {item['image_level_detection']['control_detected']}/{item['images']} -> "
            f"{item['image_level_detection']['treatment_detected']}/{item['images']}"
        )
    print("Look-alike holdout (image-level false alarms):")
    for threshold, item in lookalike.items():
        print(
            f"  conf>={threshold}: {item['control_fp_images']}/{item['images']} -> "
            f"{item['treatment_fp_images']}/{item['images']} "
            f"({item['control_false_alarm_rate'] * 100:.2f}% -> {item['treatment_false_alarm_rate'] * 100:.2f}%); "
            f"McNemar p={item['mcnemar_exact_p']:.3g}"
        )
    print("Saved:", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
