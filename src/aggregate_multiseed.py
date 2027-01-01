"""Aggregate matched control/treatment runs trained with multiple seeds.

The three seeds must share the same training positives, validation set,
look-alike holdout and training negatives; only the training RNG seed should
change. The script verifies the manifests, then reports mean/sample-SD and
per-seed treatment-minus-control deltas for the key metrics.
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
    "val_mIoU_conf010": ("validation_binary_mask", "thresholds", "0.10", "mean_image_iou"),
    "val_mIoU_conf025": ("validation_binary_mask", "thresholds", "0.25", "mean_image_iou"),
    "val_Dice_conf010": ("validation_binary_mask", "thresholds", "0.10", "mean_image_dice"),
    "val_Dice_conf025": ("validation_binary_mask", "thresholds", "0.25", "mean_image_dice"),
    "mask_mAP50": ("validation_mask", "mask_map50"),
    "mask_mAP50_95": ("validation_mask", "mask_map50_95"),
    "box_mAP50": ("validation_mask", "box_map50"),
    "box_mAP50_95": ("validation_mask", "box_map50_95"),
    "lookalike_FPR_conf010": ("lookalike_holdout", "image_false_alarm", "0.10", "false_alarm_rate"),
    "lookalike_FPR_conf025": ("lookalike_holdout", "image_false_alarm", "0.25", "false_alarm_rate"),
    "lookalike_FPR_conf050": ("lookalike_holdout", "image_false_alarm", "0.50", "false_alarm_rate"),
    "val_seg_loss": ("validation_mask", "val_seg_loss_from_results_csv"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--control-pattern", default="control_seed{seed}")
    parser.add_argument("--treatment-pattern", default="treatment_seed{seed}")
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


def source_names(manifest: dict, base_key: str, legacy_key: str) -> list[str]:
    key = base_key if base_key in manifest["splits"] else legacy_key
    return [entry["source_image"] for entry in manifest["splits"][key]]


def main() -> int:
    args = parse_args()
    root = Path(args.runs_root)
    seeds = list(args.seeds)
    if len(seeds) < 2:
        raise ValueError("At least two seeds are required")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Seeds must be unique: {seeds}")

    runs: dict[int, dict] = {}
    all_manifests: list[dict] = []
    starting_hashes = set()
    for seed in seeds:
        control_dir = root / args.control_pattern.format(seed=seed)
        treatment_dir = root / args.treatment_pattern.format(seed=seed)
        control_metrics = json.loads((control_dir / "pilot_metrics.json").read_text(encoding="utf-8"))
        treatment_metrics = json.loads((treatment_dir / "pilot_metrics.json").read_text(encoding="utf-8"))
        for label, metrics in (("control", control_metrics), ("treatment", treatment_metrics)):
            if int(metrics["train_config"]["seed"]) != seed:
                raise RuntimeError(f"{label} seed {seed} has train_config.seed={metrics['train_config']['seed']}")
            if metrics.get("status") != "pilot_mask_ok":
                raise RuntimeError(f"{label} seed {seed} has status={metrics.get('status')}")
            starting_hashes.add(metrics.get("starting_checkpoint_sha256"))
        if control_metrics["starting_checkpoint_sha256"] != treatment_metrics["starting_checkpoint_sha256"]:
            raise RuntimeError(f"Starting checkpoints differ for seed {seed}")

        control_manifest = json.loads((control_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
        treatment_manifest = json.loads((treatment_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
        all_manifests.extend([control_manifest, treatment_manifest])

        runs[seed] = {
            "control_dir": str(control_dir),
            "treatment_dir": str(treatment_dir),
            "control_metrics": control_metrics,
            "treatment_metrics": treatment_metrics,
            "control_manifest": control_manifest,
            "treatment_manifest": treatment_manifest,
        }

    if len(starting_hashes) != 1:
        raise RuntimeError(f"Different starting checkpoints across runs: {starting_hashes}")

    # All seeds/arms must use identical base train/val data and look-alike holdout.
    reference_manifest = all_manifests[0]
    reference_sources = {
        "train_base": source_names(reference_manifest, "train_base", "train_positive"),
        "val_base": source_names(reference_manifest, "val_base", "val_positive"),
        "heldout_lookalike": source_names(reference_manifest, "heldout_lookalike", "heldout_lookalike"),
    }
    for manifest in all_manifests[1:]:
        for key, base_key, legacy_key in (
            ("train_base", "train_base", "train_positive"),
            ("val_base", "val_base", "val_positive"),
            ("heldout_lookalike", "heldout_lookalike", "heldout_lookalike"),
        ):
            if source_names(manifest, base_key, legacy_key) != reference_sources[key]:
                raise RuntimeError(f"{key} differs across seeds/arms")

    # Negative count is the only planned data difference between the two arms.
    negative_counts = {
        "control": {int(r["control_manifest"]["counts"]["train_hard_negative"]) for r in runs.values()},
        "treatment": {int(r["treatment_manifest"]["counts"]["train_hard_negative"]) for r in runs.values()},
    }
    if negative_counts["control"] != {0}:
        raise RuntimeError(f"Control negative counts are not zero: {negative_counts['control']}")
    if len(negative_counts["treatment"]) != 1 or 0 in negative_counts["treatment"]:
        raise RuntimeError(f"Treatment negative counts are inconsistent: {negative_counts['treatment']}")
    treatment_negative_count = next(iter(negative_counts["treatment"]))
    treatment_negative_sets = [
        source_names(run["treatment_manifest"], "train_hard_negative", "train_hard_negative")
        for run in runs.values()
    ]
    if any(negative_set != treatment_negative_sets[0] for negative_set in treatment_negative_sets[1:]):
        raise RuntimeError("Treatment training-negative lists differ across seeds")
    if set(source_names(reference_manifest, "heldout_lookalike", "heldout_lookalike")) & set(
        treatment_negative_sets[0]
    ):
        raise RuntimeError("Treatment training negatives overlap the look-alike holdout")

    seed_metrics: dict[str, dict] = {}
    for seed in seeds:
        run = runs[seed]
        c = run["control_metrics"]
        t = run["treatment_metrics"]
        control_values = {name: scalar(c, path) for name, path in METRICS.items()}
        treatment_values = {name: scalar(t, path) for name, path in METRICS.items()}
        seed_metrics[str(seed)] = {
            "control_dir": run["control_dir"],
            "treatment_dir": run["treatment_dir"],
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
        "experiment_id": "HNF3_controlled_full_3seed_aggregate",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "AI-generated multi-seed aggregate for researcher review",
        "seeds": seeds,
        "training_seed_policy": (
            "Same fixed train/validation/negative/holdout data for all seeds; only the training RNG seed changes."
        ),
        "starting_checkpoint_sha256": next(iter(starting_hashes)),
        "treatment_training_negative_count": treatment_negative_count,
        "data_checks": {
            "matched_train_base": len(reference_sources["train_base"]),
            "matched_validation_base": len(reference_sources["val_base"]),
            "matched_heldout_lookalike": len(reference_sources["heldout_lookalike"]),
            "heldout_train_negative_overlap": 0,
            "all_starting_checkpoints_identical": True,
        },
        "seed_metrics": seed_metrics,
        "summary": summary,
        "notes": [
            "Mean and sample standard deviation are computed across training seeds, not across images.",
            "Per-seed image-level paired bootstrap/McNemar results are stored in each seed's statistical_analysis.json.",
            "All seeds share the same 1,000-image look-alike holdout, so FPR error estimates across seeds are not independent.",
            "No use of the 1,615-image Refined SOS test set for checkpoint or threshold selection.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_path = out_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = [
            "metric", "control_mean", "control_sd", "treatment_mean", "treatment_sd",
            "delta_mean", "delta_sd", "delta_min", "delta_max",
        ] + [f"delta_seed{seed}" for seed in seeds]
        writer.writerow(header)
        for name in METRICS:
            c = summary["control"][name]
            t = summary["treatment"][name]
            d = summary["delta_treatment_minus_control"][name]
            writer.writerow(
                [
                    name, c["mean"], c["sample_sd"], t["mean"], t["sample_sd"],
                    d["mean"], d["sample_sd"], d["min"], d["max"],
                ] + [seed_metrics[str(seed)]["delta_treatment_minus_control"][name] for seed in seeds]
            )

    print(f"Seeds: {seeds}; treatment negatives per seed: {treatment_negative_count}")
    print("Data checks:", json.dumps(payload["data_checks"], ensure_ascii=False))
    print(f"{'metric':26s} {'control mean+/-SD':>22s} {'treatment mean+/-SD':>23s} {'delta mean+/-SD':>22s}")
    print("-" * 98)
    for name in METRICS:
        c = summary["control"][name]
        t = summary["treatment"][name]
        d = summary["delta_treatment_minus_control"][name]
        print(
            f"{name:26s} {c['mean']:.4f} +/- {c['sample_sd']:.4f}       "
            f"{t['mean']:.4f} +/- {t['sample_sd']:.4f}        "
            f"{d['mean']:+.4f} +/- {d['sample_sd']:.4f}"
        )
    print("Saved:", out_path)
    print("Saved:", csv_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
