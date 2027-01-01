"""Aggregate final full-test metrics for the matched 3-seed control/treatment runs.

Reads ``metrics.json`` produced by smoke_eval.py for each arm and seed, verifies
that all runs used the same test split, image size and operating threshold, and
reports mean/sample-SD plus per-seed treatment-minus-control deltas.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path


METRICS = {
    "test_mean_image_dice": ("binary_mask_metrics", "mean_image_dice"),
    "test_mean_image_iou": ("binary_mask_metrics", "mean_image_iou"),
    "test_pooled_dice": ("binary_mask_metrics", "pooled_dice"),
    "test_pooled_iou": ("binary_mask_metrics", "pooled_iou"),
    "test_mask_mAP50": ("ultralytics_val_metrics", "metrics/mAP50(M)"),
    "test_mask_mAP50_95": ("ultralytics_val_metrics", "metrics/mAP50-95(M)"),
    "test_mask_precision": ("ultralytics_val_metrics", "metrics/precision(M)"),
    "test_mask_recall": ("ultralytics_val_metrics", "metrics/recall(M)"),
    "test_image_precision": ("image_level_detection", "precision"),
    "test_image_recall": ("image_level_detection", "recall"),
    "test_image_f1": ("image_level_detection", "f1"),
    "test_image_tp": ("image_level_detection", "tp"),
    "test_image_fp": ("image_level_detection", "fp"),
    "test_image_fn": ("image_level_detection", "fn"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--control-pattern", default="control_seed{seed}")
    parser.add_argument("--treatment-pattern", default="treatment_seed{seed}")
    parser.add_argument("--expected-images", type=int, default=1615)
    parser.add_argument("--expected-conf", type=float, default=0.10)
    parser.add_argument("--expected-img-size", type=int, default=640)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def scalar(metrics: dict, path: tuple[str, ...]):
    node = metrics
    for key in path:
        node = node[key]
    return float(node)


def summarize(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "values_by_seed": values,
    }


def main() -> int:
    args = parse_args()
    root = Path(args.runs_root)
    seeds = list(args.seeds)
    if len(seeds) < 2:
        raise ValueError("At least two seeds are required")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Seeds must be unique: {seeds}")

    seed_metrics: dict[str, dict] = {}
    verification: list[dict] = []
    for seed in seeds:
        control_dir = root / args.control_pattern.format(seed=seed)
        treatment_dir = root / args.treatment_pattern.format(seed=seed)
        control = json.loads((control_dir / "metrics.json").read_text(encoding="utf-8"))
        treatment = json.loads((treatment_dir / "metrics.json").read_text(encoding="utf-8"))
        for label, metrics in (("control", control), ("treatment", treatment)):
            if int(metrics["images_evaluated"]) != args.expected_images:
                raise RuntimeError(f"{label} seed {seed}: expected {args.expected_images} images, got {metrics['images_evaluated']}")
            if abs(float(metrics["conf_threshold"]) - args.expected_conf) > 1e-9:
                raise RuntimeError(f"{label} seed {seed}: expected conf {args.expected_conf}, got {metrics['conf_threshold']}")
            if int(metrics["img_size"]) != args.expected_img_size:
                raise RuntimeError(f"{label} seed {seed}: expected img_size {args.expected_img_size}, got {metrics['img_size']}")
            if not metrics.get("ultralytics_val_metrics"):
                raise RuntimeError(f"{label} seed {seed}: ultralytics_val_metrics is empty")
        verification.append(
            {
                "seed": seed,
                "control_images": control["images_evaluated"],
                "treatment_images": treatment["images_evaluated"],
                "control_conf": control["conf_threshold"],
                "treatment_conf": treatment["conf_threshold"],
            }
        )
        control_values = {name: scalar(control, path) for name, path in METRICS.items()}
        treatment_values = {name: scalar(treatment, path) for name, path in METRICS.items()}
        seed_metrics[str(seed)] = {
            "control_dir": str(control_dir),
            "treatment_dir": str(treatment_dir),
            "control_checkpoint_sha256": control.get("model_sha256"),
            "treatment_checkpoint_sha256": treatment.get("model_sha256"),
            "control": control_values,
            "treatment": treatment_values,
            "delta_treatment_minus_control": {
                name: treatment_values[name] - control_values[name] for name in METRICS
            },
        }

    summary = {"control": {}, "treatment": {}, "delta_treatment_minus_control": {}}
    for name in METRICS:
        summary["control"][name] = summarize([seed_metrics[str(s)]["control"][name] for s in seeds])
        summary["treatment"][name] = summarize([seed_metrics[str(s)]["treatment"][name] for s in seeds])
        summary["delta_treatment_minus_control"][name] = summarize(
            [seed_metrics[str(s)]["delta_treatment_minus_control"][name] for s in seeds]
        )

    payload = {
        "experiment_id": "HNF3_final_test_1615_aggregate",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "AI-generated final-test aggregate for researcher review",
        "seeds": seeds,
        "operating_point": {"confidence_threshold": args.expected_conf, "img_size": args.expected_img_size},
        "expected_images": args.expected_images,
        "verification": verification,
        "seed_metrics": seed_metrics,
        "summary": summary,
        "notes": [
            "This is the single final evaluation on the 1,615-image Refined SOS test split after selecting checkpoints and threshold on validation.",
            "Mean and sample SD are computed across training seeds.",
            "Mean-image Dice/IoU include images with empty labels; empty GT and empty prediction scores Dice=IoU=1, matching the earlier H1 E01/E03 evaluation convention.",
            "No threshold or checkpoint selection was performed on this test split.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_path = out_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "metric", "control_mean", "control_sd", "treatment_mean", "treatment_sd",
                "delta_mean", "delta_sd", "delta_min",
                "delta_max",
            ]
            + [f"delta_seed{seed}" for seed in seeds]
        )
        for name in METRICS:
            c = summary["control"][name]
            t = summary["treatment"][name]
            d = summary["delta_treatment_minus_control"][name]
            writer.writerow(
                [
                    name, c["mean"], c["sample_sd"], t["mean"], t["sample_sd"],
                    d["mean"], d["sample_sd"], d["min"], d["max"],
                ]
                + [seed_metrics[str(seed)]["delta_treatment_minus_control"][name] for seed in seeds]
            )

    print(f"Seeds: {seeds}; test images per run: {args.expected_images}; conf: {args.expected_conf}")
    print(f"{'metric':24s} {'control mean+/-SD':>22s} {'treatment mean+/-SD':>23s} {'delta mean+/-SD':>22s}")
    print("-" * 96)
    for name in METRICS:
        c = summary["control"][name]
        t = summary["treatment"][name]
        d = summary["delta_treatment_minus_control"][name]
        print(
            f"{name:24s} {c['mean']:.4f} +/- {c['sample_sd']:.4f}       "
            f"{t['mean']:.4f} +/- {t['sample_sd']:.4f}        "
            f"{d['mean']:+.4f} +/- {d['sample_sd']:.4f}"
        )
    print("Saved:", out_path)
    print("Saved:", csv_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
