"""Train and evaluate one arm of the official-YOLO hard-negative pilot.

The starting checkpoint is the public COCO-pretrained ``yolo26s-seg.pt``. This
script intentionally does not load H1 or apply any legacy Proto shim: the point
of the pilot is to verify that the standard, trainable mask head learns. It may
be run with Refined SOS positives only (control) or with all-background
look-alike negatives (treatment).

Two metric families are reported:

* Ultralytics mask/box mAP, precision and recall (instance segmentation);
* custom semantic binary-mask Dice/IoU after merging instance masks at fixed
  confidence operating points (comparable in definition to the H1 E01/E03
  evaluation, though not necessarily on the same split).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from metrics import (
    binary_metrics,
    detection_metrics,
    instances_to_mask,
    metrics_from_counts,
    read_label_mask,
)
from smoke_eval import format_duration, git_commit, numeric_dict, sha256_file

LOOKALIKE_CONF_MIN = 0.05
LOOKALIKE_THRESHOLDS = (0.10, 0.25, 0.50)
BINARY_THRESHOLDS = (0.10, 0.25, 0.50)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", default="/content/oil_hardneg_pilot")
    parser.add_argument("--model", default="yolo26s-seg.pt", help="Official Ultralytics segmentation checkpoint")
    parser.add_argument("--run-project", default="/content/hardneg_pilot_runs")
    parser.add_argument(
        "--out-dir",
        default="/content/drive/MyDrive/MSDI2027_OilSpill/06_Experiments/hardneg_pilot_e1",
    )
    parser.add_argument("--experiment-id", default="HNP01_official_yolo26s_hardneg_pilot_e1")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=1e-4)
    parser.add_argument("--lrf", type=float, default=0.1)
    parser.add_argument("--optimizer", default="auto", help="Ultralytics optimizer; use AdamW to honor lr0")
    parser.add_argument("--freeze", type=int, default=10, help="Number of initial layers to freeze; 0 disables")
    parser.add_argument("--warmup-epochs", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--iou-nms", type=float, default=0.7)
    return parser.parse_args()


def write_progress(path: Path, status: str, stage: str, started: float) -> None:
    payload = {
        "status": status,
        "stage": stage,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": time.perf_counter() - started,
        "elapsed_hms": format_duration(time.perf_counter() - started),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def normalize_row(row: dict) -> dict[str, str]:
    return {str(key).strip(): ("" if value is None else str(value).strip()) for key, value in row.items() if key is not None}


def read_last_results_row(path: Path) -> dict[str, str] | None:
    if not path.exists():
        return None
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = [normalize_row(row) for row in csv.DictReader(handle)]
    return rows[-1] if rows else None


def as_float(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float, np.floating, np.integer)):
        value = float(value)
        return value if math.isfinite(value) else None
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def pick_mask_metric(metrics: dict, suffix: str) -> float | None:
    """Pick a segmentation metric such as exactly ``metrics/mAP50(M)``."""
    wanted = suffix.casefold()
    for key, value in metrics.items():
        if str(key).strip().casefold().endswith(wanted):
            return as_float(value)
    return None


def find_result_value(row: dict[str, str] | None, column: str) -> float | None:
    if not row:
        return None
    wanted = column.casefold()
    for key, value in row.items():
        if key.casefold() == wanted:
            return as_float(value)
    return None


def evaluate_positive_validation(
    model: YOLO,
    pilot_dir: Path,
    out_dir: Path,
    args,
    log,
) -> dict:
    """Compute semantic binary-mask Dice/IoU on the validation split.

    Ultralytics reports instance mask mAP. To compare with the H1 E01/E03
    pipeline we also merge instance masks into one binary oil mask and compute
    mean-image/pooled Dice and IoU at fixed confidence operating points.
    """
    images_dir = pilot_dir / "images" / "val"
    labels_dir = pilot_dir / "labels" / "val"
    image_paths = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No validation images found in {images_dir}")

    log(
        f"Evaluating binary mask Dice/IoU on {len(image_paths)} validation images at "
        f"confidence thresholds {list(BINARY_THRESHOLDS)}"
    )
    predictor = model.predict(
        source=str(images_dir),
        stream=True,
        imgsz=args.img_size,
        conf=min(BINARY_THRESHOLDS),
        iou=args.iou_nms,
        retina_masks=True,
        save=False,
        verbose=False,
    )

    accumulators = {
        threshold: {
            "dice": [],
            "iou": [],
            "tp_px": 0,
            "fp_px": 0,
            "fn_px": 0,
            "det_tp": 0,
            "det_fp": 0,
            "det_fn": 0,
        }
        for threshold in BINARY_THRESHOLDS
    }
    rows: list[dict] = []

    for index, result in enumerate(predictor, start=1):
        image_path = Path(result.path)
        label_path = labels_dir / f"{image_path.stem}.txt"
        height, width = result.orig_shape
        gt_mask = read_label_mask(label_path, height, width, class_id=0)

        if result.masks is not None and result.boxes is not None and len(result.boxes) > 0:
            confidences = result.boxes.conf.detach().cpu().numpy().astype(float)
            mask_data = result.masks.data.detach().cpu().numpy()
            count = min(len(confidences), len(mask_data))
            confidences = confidences[:count]
            mask_data = mask_data[:count]
        else:
            confidences = np.zeros((0,), dtype=float)
            mask_data = None

        for threshold in BINARY_THRESHOLDS:
            if confidences.size and mask_data is not None:
                selected = mask_data[confidences >= threshold]
            else:
                selected = None
            pred_mask = instances_to_mask(
                selected if selected is not None and len(selected) else None,
                height,
                width,
                threshold=0.5,
            )
            metrics = binary_metrics(pred_mask, gt_mask)
            accumulator = accumulators[threshold]
            accumulator["dice"].append(metrics["dice"])
            accumulator["iou"].append(metrics["iou"])
            accumulator["tp_px"] += metrics["tp"]
            accumulator["fp_px"] += metrics["fp"]
            accumulator["fn_px"] += metrics["fn"]

            gt_has = metrics["area_gt"] > 0
            pred_has = metrics["area_pred"] > 0
            if gt_has and pred_has:
                accumulator["det_tp"] += 1
            elif not gt_has and pred_has:
                accumulator["det_fp"] += 1
            elif gt_has and not pred_has:
                accumulator["det_fn"] += 1

            rows.append(
                {
                    "image": image_path.name,
                    "threshold": f"{threshold:.2f}",
                    "has_oil_gt": int(gt_has),
                    "has_oil_pred": int(pred_has),
                    "area_gt_px": metrics["area_gt"],
                    "area_pred_px": metrics["area_pred"],
                    "dice": metrics["dice"],
                    "iou": metrics["iou"],
                    "tp_px": metrics["tp"],
                    "fp_px": metrics["fp"],
                    "fn_px": metrics["fn"],
                }
            )

        if index % 50 == 0 or index == len(image_paths):
            log(f"Binary validation inference {index}/{len(image_paths)}")

    thresholds: dict[str, dict] = {}
    for threshold in BINARY_THRESHOLDS:
        accumulator = accumulators[threshold]
        pooled = metrics_from_counts(
            tp=accumulator["tp_px"],
            fp=accumulator["fp_px"],
            fn=accumulator["fn_px"],
        )
        detection = detection_metrics(
            tp=accumulator["det_tp"],
            fp=accumulator["det_fp"],
            fn=accumulator["det_fn"],
        )
        thresholds[f"{threshold:.2f}"] = {
            "threshold": threshold,
            "images": len(image_paths),
            "mean_image_dice": float(np.mean(accumulator["dice"])),
            "mean_image_iou": float(np.mean(accumulator["iou"])),
            "pooled_dice": pooled["dice"],
            "pooled_iou": pooled["iou"],
            "tp_px": accumulator["tp_px"],
            "fp_px": accumulator["fp_px"],
            "fn_px": accumulator["fn_px"],
            "image_level_detection": detection,
        }

    csv_path = out_dir / "validation_binary_per_image.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    primary = thresholds[f"{0.25:.2f}"]
    log(
        "Binary validation at conf>=0.25: "
        f"mean Dice={primary['mean_image_dice']:.4f}, mean IoU={primary['mean_image_iou']:.4f}, "
        f"pooled Dice={primary['pooled_dice']:.4f}, pooled IoU={primary['pooled_iou']:.4f}, "
        f"image recall={primary['image_level_detection']['recall']:.4f}"
    )
    return {
        "images": len(image_paths),
        "conf_min_used_for_inference": min(BINARY_THRESHOLDS),
        "evaluation": "semantic binary oil mask after merging instance masks; empty GT/pred pair scores Dice=IoU=1",
        "thresholds": thresholds,
        "primary_threshold": 0.25,
        "per_image_csv": str(csv_path),
    }


def evaluate_lookalike(model: YOLO, images_dir: Path, out_dir: Path, args, log) -> dict:
    """Measure image-level false alarms on held-out all-background OSD patches."""
    image_paths = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No held-out look-alike images found in {images_dir}")

    log(
        f"Evaluating held-out look-alike set: {len(image_paths)} images, "
        f"min_conf={LOOKALIKE_CONF_MIN} (rates derived at {list(LOOKALIKE_THRESHOLDS)})"
    )
    predictor = model.predict(
        source=str(images_dir),
        stream=True,
        imgsz=args.img_size,
        conf=LOOKALIKE_CONF_MIN,
        iou=args.iou_nms,
        retina_masks=True,
        save=False,
        verbose=False,
    )

    rows: list[dict] = []
    for index, result in enumerate(predictor, start=1):
        boxes = getattr(result, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            confidences = boxes.conf.detach().cpu().numpy().astype(float)
            max_conf = float(confidences.max()) if confidences.size else 0.0
            n_boxes = int(len(boxes))
        else:
            max_conf = 0.0
            n_boxes = 0
        rows.append(
            {
                "image": Path(result.path).name,
                "max_detection_confidence": max_conf,
                "n_boxes_at_min_conf": n_boxes,
            }
        )
        if index % 50 == 0 or index == len(image_paths):
            log(f"Look-alike inference {index}/{len(image_paths)}")

    csv_path = out_dir / "lookalike_per_image.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    by_threshold: dict[str, dict] = {}
    for threshold in LOOKALIKE_THRESHOLDS:
        false_alarm_images = sum(1 for row in rows if row["max_detection_confidence"] >= threshold)
        by_threshold[f"{threshold:.2f}"] = {
            "threshold": threshold,
            "false_alarm_images": false_alarm_images,
            "images": len(rows),
            "false_alarm_rate": false_alarm_images / len(rows),
        }
    return {
        "images": len(rows),
        "all_ground_truth_has_oil": False,
        "label_policy": "all images are OSD Class_0 or DARTIS no_oil; any positive prediction is an image-level false alarm",
        "conf_min_used_for_inference": LOOKALIKE_CONF_MIN,
        "image_false_alarm": by_threshold,
        "per_image_csv": str(csv_path),
    }


def run(args, out_dir: Path, pilot_dir: Path, log, log_lines: list[str], progress_path: Path, started: float) -> int:
    # A rerun must not leave previous results that could be mistaken for this run.
    for filename in (
        "best.pt",
        "last.pt",
        "train_results.csv",
        "train_args.yaml",
        "pilot_metrics.json",
        "pilot_summary.json",
        "lookalike_per_image.csv",
        "validation_binary_per_image.csv",
        "error.json",
    ):
        stale = out_dir / filename
        if stale.exists():
            stale.unlink()

    data_yaml = pilot_dir / "data.yaml"
    manifest_path = pilot_dir / "manifest.json"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Pilot data.yaml not found: {data_yaml}. Run prepare_hardneg_pilot.py first.")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Pilot manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    counts = manifest.get("counts", {})
    train_base_count = counts.get("train_base", counts.get("train_positive", 0))
    val_base_count = counts.get("val_base", counts.get("val_positive", 0))
    if train_base_count <= 0 or val_base_count <= 0:
        raise RuntimeError(f"Manifest has no usable base train/val data: {counts}")
    if counts.get("heldout_lookalike", 0) <= 0:
        raise RuntimeError(f"Pilot manifest has no held-out look-alike images: {counts}")
    if counts.get("train_hard_negative", 0) == 0:
        log("Control arm: zero training negatives; training uses Refined SOS positives only.")

    log(f"Pilot data: {json.dumps(counts, ensure_ascii=False)}")
    log(f"Pilot manifest: {manifest_path}")
    log(f"Output directory: {out_dir}")
    log(f"Starting checkpoint: {args.model}")
    log(
        "Training configuration: "
        f"epochs={args.epochs}, imgsz={args.img_size}, batch={args.batch}, lr0={args.lr0}, "
        f"lrf={args.lrf}, optimizer={args.optimizer}, warmup_epochs={args.warmup_epochs}, "
        f"freeze={args.freeze}, seed={args.seed}, workers={args.workers}"
    )

    model = YOLO(args.model)
    starting_ckpt = Path(str(getattr(model, "ckpt_path", args.model)))
    starting_sha = sha256_file(starting_ckpt) if starting_ckpt.is_file() else None
    model_names = {str(k): str(v) for k, v in getattr(model, "names", {}).items()}
    log(f"Starting model classes ({len(model_names)}): {model_names}")
    log(f"Starting checkpoint resolved path: {starting_ckpt} | sha256={starting_sha}")

    head = model.model.model[-1]
    proto = getattr(head, "proto", None)
    if proto is None:
        raise RuntimeError("The starting checkpoint has no mask prototype branch; expected a YOLO-seg checkpoint")
    if not hasattr(proto, "feat_refine"):
        raise RuntimeError(
            "The starting checkpoint appears to use the legacy single-scale Proto head. "
            "Do not fine-tune H1 with this trainer; use the official 'yolo26s-seg.pt' checkpoint."
        )
    log(f"Mask branch check: head={type(head).__name__}, proto={type(proto).__name__}, feat_refine=True")

    log("Training started. Progress is printed by Ultralytics and mirrored in progress.json.")
    write_progress(progress_path, "running", "training", started)
    training_started = time.perf_counter()
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.img_size,
        batch=args.batch,
        lr0=args.lr0,
        lrf=args.lrf,
        optimizer=args.optimizer,
        freeze=args.freeze if args.freeze > 0 else None,
        seed=args.seed,
        workers=args.workers,
        device=args.device,
        warmup_epochs=args.warmup_epochs,
        project=str(Path(args.run_project).expanduser().resolve()),
        name=args.experiment_id,
        exist_ok=True,
        plots=False,
        verbose=True,
        cache=False,
    )
    training_elapsed = time.perf_counter() - training_started
    log(f"Training finished in {format_duration(training_elapsed)}")

    save_dir = Path(getattr(model.trainer, "save_dir", Path(args.run_project) / args.experiment_id))
    best_ckpt = save_dir / "weights" / "best.pt"
    last_ckpt = save_dir / "weights" / "last.pt"
    if not best_ckpt.exists():
        if last_ckpt.exists():
            log("[warn] best.pt missing; falling back to last.pt")
            best_ckpt = last_ckpt
        else:
            raise FileNotFoundError(f"No trained checkpoint found in {save_dir / 'weights'}")
    source_results = save_dir / "results.csv"
    log(f"Ultralytics save_dir: {save_dir}")
    log(f"Copying best checkpoint: {best_ckpt}")
    saved_best = out_dir / "best.pt"
    shutil.copy2(best_ckpt, saved_best)
    if last_ckpt.exists():
        shutil.copy2(last_ckpt, out_dir / "last.pt")
    if source_results.exists():
        shutil.copy2(source_results, out_dir / "train_results.csv")
    if (save_dir / "args.yaml").exists():
        shutil.copy2(save_dir / "args.yaml", out_dir / "train_args.yaml")
    shutil.copy2(manifest_path, out_dir / "pilot_manifest.json")
    best_hash = sha256_file(saved_best)
    log(f"Fine-tuned checkpoint copied: {saved_best} | sha256={best_hash}")

    training_row = read_last_results_row(source_results)
    val_seg_loss = find_result_value(training_row, "val/seg_loss")
    log(f"Last training row val/seg_loss: {val_seg_loss}")

    # Re-load the copied checkpoint so the evaluation below is of the exact saved artifact.
    saved_model = YOLO(str(saved_best))
    log("Validating mask head on the pilot validation positives...")
    val_started = time.perf_counter()
    val = saved_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=args.img_size,
        batch=args.batch,
        conf=0.001,
        iou=args.iou_nms,
        workers=args.workers,
        device=args.device,
        project=str(Path(args.run_project).expanduser().resolve() / "val_runs"),
        name=args.experiment_id,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    val_metrics = numeric_dict(getattr(val, "results_dict", {}) or {})
    mask_map50 = pick_mask_metric(val_metrics, "mAP50(M)")
    mask_map50_95 = pick_mask_metric(val_metrics, "mAP50-95(M)")
    mask_precision = pick_mask_metric(val_metrics, "precision(M)")
    mask_recall = pick_mask_metric(val_metrics, "recall(M)")
    box_map50 = pick_mask_metric(val_metrics, "mAP50(B)")
    box_map50_95 = pick_mask_metric(val_metrics, "mAP50-95(B)")
    val_elapsed = time.perf_counter() - val_started
    log(
        f"Validation mask mAP50={mask_map50}, mAP50-95={mask_map50_95}, "
        f"precision={mask_precision}, recall={mask_recall}; elapsed {format_duration(val_elapsed)}"
    )
    log(f"Ultralytics val results_dict: {json.dumps(val_metrics, ensure_ascii=False)}")

    binary_validation = evaluate_positive_validation(
        saved_model,
        pilot_dir,
        out_dir,
        args,
        log,
    )

    lookalike = evaluate_lookalike(
        saved_model,
        pilot_dir / "lookalike_test" / "images",
        out_dir,
        args,
        log,
    )
    primary_lookalike = lookalike["image_false_alarm"][f"{0.25:.2f}"]
    log(
        "Held-out look-alike image false alarms: "
        + ", ".join(
            f"conf>={item['threshold']:.2f}: {item['false_alarm_images']}/{item['images']} ({item['false_alarm_rate'] * 100:.2f}%)"
            for item in lookalike["image_false_alarm"].values()
        )
    )

    mask_nonzero = bool(
        mask_map50 is not None
        and mask_map50_95 is not None
        and mask_map50 > 0
        and mask_map50_95 > 0
    )
    seg_loss_finite = val_seg_loss is not None and math.isfinite(val_seg_loss)
    status = "pilot_mask_ok" if (mask_nonzero and seg_loss_finite) else "pilot_mask_check_failed"
    if not mask_nonzero:
        log("[ALERT] Mask validation metrics are zero/missing; do NOT extend this run.")
    if not seg_loss_finite:
        log("[ALERT] val/seg_loss is missing or non-finite; do NOT extend this run.")
    if status == "pilot_mask_ok":
        log("PASS: mask head remained trainable and validation mask metrics are non-zero.")
    else:
        log(f"CHECK FAILED: status={status}")
    low_learning_signal_warning = None
    if status == "pilot_mask_ok" and (
        (mask_map50 is None or mask_map50 < 0.05)
        or (box_map50 is None or box_map50 < 0.05)
    ):
        low_learning_signal_warning = (
            "Technical head stability is OK, but mask mAP50 and/or box mAP50 is below 0.05. "
            "This run has NOT learned useful oil-spill segmentation and must not be used for paper claims."
        )
        log("[WARN] " + low_learning_signal_warning)

    elapsed = time.perf_counter() - started
    validation_summary = {
        "mask_map50": mask_map50,
        "mask_map50_95": mask_map50_95,
        "mask_precision": mask_precision,
        "mask_recall": mask_recall,
        "box_map50": box_map50,
        "box_map50_95": box_map50_95,
        "val_seg_loss_from_results_csv": val_seg_loss,
        "mask_metrics_nonzero": mask_nonzero,
        "val_seg_loss_finite": seg_loss_finite,
        "low_learning_signal_warning": low_learning_signal_warning,
        "elapsed_sec": val_elapsed,
    }
    training_summary = {
        "epochs_requested": args.epochs,
        "epochs_completed": args.epochs if source_results.exists() else None,
        "elapsed_sec": training_elapsed,
        "train_results_csv": "train_results.csv" if source_results.exists() else None,
        "last_results_row": training_row,
        "requested_optimizer": args.optimizer,
        "actual_optimizer": type(getattr(model.trainer, "optimizer", None)).__name__,
        "optimizer_param_group_lrs_after_training": [
            float(group.get("lr", 0.0))
            for group in getattr(getattr(model.trainer, "optimizer", None), "param_groups", [])
        ],
        "final_logged_lr_pg0": find_result_value(training_row, "lr/pg0"),
        "optimizer_note": (
            "Ultralytics optimizer='auto' may override lr0. Check final_logged_lr_pg0; "
            "use an explicit optimizer when a specific lr0 is required."
        ),
    }
    metrics = {
        "experiment_id": args.experiment_id,
        "status": status,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "role": "AI-generated pilot output for researcher review",
        "starting_checkpoint": str(args.model),
        "starting_checkpoint_resolved": str(starting_ckpt),
        "starting_checkpoint_sha256": starting_sha,
        "fine_tuned_checkpoint": str(saved_best),
        "fine_tuned_checkpoint_sha256": best_hash,
        "starting_model_classes": model_names,
        "train_config": {
            "epochs": args.epochs,
            "img_size": args.img_size,
            "batch": args.batch,
            "lr0": args.lr0,
            "lrf": args.lrf,
            "optimizer": args.optimizer,
            "warmup_epochs": args.warmup_epochs,
            "freeze": args.freeze,
            "seed": args.seed,
            "workers": args.workers,
            "iou_nms": args.iou_nms,
        },
        "pilot_data": str(pilot_dir),
        "pilot_counts": counts,
        "training": training_summary,
        "validation_mask": validation_summary,
        "validation_binary_mask": binary_validation,
        "validation_ultralytics_results_dict": val_metrics,
        "lookalike_holdout": lookalike,
        "primary_lookalike_threshold": 0.25,
        "primary_lookalike_false_alarm_rate": primary_lookalike["false_alarm_rate"],
        "low_learning_signal_warning": low_learning_signal_warning,
        "elapsed_sec": elapsed,
        "artifacts": {
            "best_checkpoint": str(saved_best),
            "last_checkpoint": str(out_dir / "last.pt") if (out_dir / "last.pt").exists() else None,
            "train_results_csv": str(out_dir / "train_results.csv") if (out_dir / "train_results.csv").exists() else None,
            "lookalike_per_image_csv": str(out_dir / "lookalike_per_image.csv"),
            "validation_binary_per_image_csv": str(out_dir / "validation_binary_per_image.csv"),
        },
        "interpretation": {
            "purpose": "One arm of the official YOLO-seg pilot: SOS positives with or without all-background look-alike negatives, using otherwise identical settings.",
            "not_the_final_method": "This artifact alone cannot isolate the effect of hard negatives. Use matched SOS-only and SOS-plus-negative runs with identical positives, validation, look-alike holdout and training configuration.",
            "caution": "A non-zero mask mAP validates the pipeline, not that look-alike false positives have been solved.",
        },
    }
    (out_dir / "pilot_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    compact = {
        "experiment_id": args.experiment_id,
        "status": status,
        "mask_map50": mask_map50,
        "mask_map50_95": mask_map50_95,
        "mask_precision": mask_precision,
        "mask_recall": mask_recall,
        "val_seg_loss": val_seg_loss,
        "val_miou_conf010": binary_validation["thresholds"][f"{0.10:.2f}"]["mean_image_iou"],
        "val_miou_conf025": binary_validation["thresholds"][f"{0.25:.2f}"]["mean_image_iou"],
        "val_miou_conf050": binary_validation["thresholds"][f"{0.50:.2f}"]["mean_image_iou"],
        "val_dice_conf010": binary_validation["thresholds"][f"{0.10:.2f}"]["mean_image_dice"],
        "val_dice_conf025": binary_validation["thresholds"][f"{0.25:.2f}"]["mean_image_dice"],
        "val_dice_conf050": binary_validation["thresholds"][f"{0.50:.2f}"]["mean_image_dice"],
        "lookalike_images": lookalike["images"],
        "lookalike_false_alarm_rate_conf010": lookalike["image_false_alarm"][f"{0.10:.2f}"]["false_alarm_rate"],
        "lookalike_false_alarm_rate_conf025": primary_lookalike["false_alarm_rate"],
        "lookalike_false_alarm_rate_conf050": lookalike["image_false_alarm"][f"{0.50:.2f}"]["false_alarm_rate"],
        "low_learning_signal_warning": low_learning_signal_warning,
        "fine_tuned_checkpoint": str(out_dir / "best.pt"),
        "fine_tuned_checkpoint_sha256": best_hash,
        "elapsed_sec": elapsed,
    }
    (out_dir / "pilot_summary.json").write_text(json.dumps(compact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "train.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"Saved pilot metrics: {out_dir / 'pilot_metrics.json'}")
    log(f"Total elapsed: {format_duration(elapsed)}")
    write_progress(progress_path, "completed" if status == "pilot_mask_ok" else "check_failed", "done", started)
    return 0


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    out_dir = Path(args.out_dir).expanduser().resolve()
    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "progress.json"
    log_lines: list[str] = []

    def log(message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log_lines.append(line)

    try:
        return run(args, out_dir, pilot_dir, log, log_lines, progress_path, started)
    except Exception as exc:
        log(f"ERROR: {type(exc).__name__}: {exc}")
        (out_dir / "train.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        (out_dir / "error.json").write_text(
            json.dumps(
                {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_sec": time.perf_counter() - started,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        write_progress(progress_path, "failed", "error", started)
        raise


if __name__ == "__main__":
    sys.exit(main())
