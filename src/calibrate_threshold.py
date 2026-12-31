"""Inference-only confidence-threshold calibration on the validation split.

Runs the H1 baseline once over validation images with a low prediction
confidence, then reuses the predicted instances to compute binary-mask Dice/IoU
and image-level detection metrics at several thresholds. The threshold is
selected on validation only. The test split is not read here.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from smoke_eval import (
    apply_legacy_proto_compatibility,
    binary_metrics,
    detection_metrics,
    find_dataset_root,
    format_duration,
    git_commit,
    instances_to_mask,
    metrics_from_counts,
    read_label_mask,
    sha256_file,
)
from finetune_eval import ensure_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/calibrate.json")
    parser.add_argument("--work-dir", default="/content/h1_smoke_work")
    parser.add_argument("--out-dir", default="/content/drive/MyDrive/MSDI2027_OilSpill/07_Results/E03_calibration")
    parser.add_argument("--img-size", type=int, default=None, help="Override image size (e.g. 640 or 768)")
    parser.add_argument("--augment", action="store_true", help="Use Ultralytics test-time augmentation (hflip TTA)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log_lines.append(line)

    started = time.perf_counter()
    thresholds = sorted({float(value) for value in config["thresholds"]})
    min_conf = float(config.get("min_conf", 0.01))
    if min_conf > min(thresholds):
        raise ValueError("config min_conf must be <= the smallest threshold")
    image_size = int(args.img_size) if args.img_size else int(config["img_size"])
    augment = bool(args.augment)
    iou_nms = float(config["iou_nms"])
    log("Starting inference-only threshold calibration on validation")
    log(f"thresholds={thresholds}; imgsz={image_size}; tta={augment}; iou_nms={iou_nms}; min_conf={min_conf}")

    stage_started = time.perf_counter()
    dataset_root = ensure_dataset(work_dir, config, log)
    val_images_dir = dataset_root / "val" / "images"
    val_labels_dir = dataset_root / "val" / "labels"
    image_files = sorted(
        p for p in val_images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    )
    if not image_files:
        raise FileNotFoundError(f"No validation images found in {val_images_dir}")
    log(f"Validation images: {len(image_files)}")
    log(f"Stage time (dataset ready): {format_duration(time.perf_counter() - stage_started)}")

    stage_started = time.perf_counter()
    model_path = Path(
        hf_hub_download(
            repo_id=config["model_repo"],
            filename=config["model_file"],
            local_dir=str(work_dir / "model"),
        )
    )
    model_hash = sha256_file(model_path)
    log(f"Model: {model_path} | sha256={model_hash}")
    log(f"Stage time (model ready): {format_duration(time.perf_counter() - stage_started)}")

    model = YOLO(str(model_path))
    apply_legacy_proto_compatibility(model, log)
    if len(getattr(model, "names", {})) != 1:
        raise RuntimeError(f"Expected one class, got: {getattr(model, 'names', {})}")

    stats = {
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
        for threshold in thresholds
    }

    log("Running predictions once at low confidence and evaluating all thresholds from the same predictions")
    prediction_started = time.perf_counter()
    predictor = model.predict(
        source=str(val_images_dir),
        stream=True,
        imgsz=image_size,
        conf=min_conf,
        iou=iou_nms,
        retina_masks=True,
        augment=augment,
        save=False,
        verbose=False,
    )

    total_images = len(image_files)
    progress_every = max(1, min(100, total_images // 10 or 1))
    for index, result in enumerate(predictor, start=1):
        image_path = Path(result.path)
        label_path = val_labels_dir / f"{image_path.stem}.txt"
        height, width = result.orig_shape
        gt_mask = read_label_mask(label_path, height, width, class_id=0)

        masks_data = None if result.masks is None else result.masks.data.detach().cpu().numpy()
        confidences = None
        if result.boxes is not None and result.boxes.conf is not None:
            confidences = result.boxes.conf.detach().cpu().numpy()

        if confidences is None or masks_data is None:
            for threshold in thresholds:
                m = binary_metrics(np.zeros((height, width), dtype=np.uint8), gt_mask)
                stats[threshold]["dice"].append(m["dice"])
                stats[threshold]["iou"].append(m["iou"])
                stats[threshold]["tp_px"] += m["tp"]
                stats[threshold]["fp_px"] += m["fp"]
                stats[threshold]["fn_px"] += m["fn"]
                if m["area_pred"] > 0 and m["area_gt"] > 0:
                    stats[threshold]["det_tp"] += 1
                elif m["area_pred"] > 0:
                    stats[threshold]["det_fp"] += 1
                elif m["area_gt"] > 0:
                    stats[threshold]["det_fn"] += 1
        else:
            if len(confidences) != masks_data.shape[0]:
                raise RuntimeError(
                    f"Mismatch between {len(confidences)} confidences and {masks_data.shape[0]} masks for {image_path.name}"
                )
            for threshold in thresholds:
                keep = confidences >= threshold
                selected = masks_data[keep] if keep.any() else None
                pred_mask = instances_to_mask(selected, height, width, threshold=0.5)
                m = binary_metrics(pred_mask, gt_mask)
                stats[threshold]["dice"].append(m["dice"])
                stats[threshold]["iou"].append(m["iou"])
                stats[threshold]["tp_px"] += m["tp"]
                stats[threshold]["fp_px"] += m["fp"]
                stats[threshold]["fn_px"] += m["fn"]
                if m["area_pred"] > 0 and m["area_gt"] > 0:
                    stats[threshold]["det_tp"] += 1
                elif m["area_pred"] > 0:
                    stats[threshold]["det_fp"] += 1
                elif m["area_gt"] > 0:
                    stats[threshold]["det_fn"] += 1

        if index % progress_every == 0 or index == total_images:
            elapsed = time.perf_counter() - prediction_started
            rate = index / elapsed if elapsed > 0 else 0.0
            remaining = (total_images - index) / rate if rate > 0 else 0.0
            log(
                f"Validation {index}/{total_images} | elapsed {format_duration(elapsed)} | ETA {format_duration(remaining)}"
            )

    rows = []
    for threshold in thresholds:
        s = stats[threshold]
        if not s["dice"]:
            raise RuntimeError("No validation images were evaluated")
        pooled = metrics_from_counts(s["tp_px"], s["fp_px"], s["fn_px"])
        detection = detection_metrics(s["det_tp"], s["det_fp"], s["det_fn"])
        rows.append(
            {
                "threshold": threshold,
                "mean_image_dice": float(np.mean(s["dice"])),
                "mean_image_iou": float(np.mean(s["iou"])),
                "pooled_dice": pooled["dice"],
                "pooled_iou": pooled["iou"],
                "image_tp": s["det_tp"],
                "image_fp": s["det_fp"],
                "image_fn": s["det_fn"],
                "image_precision": detection["precision"],
                "image_recall": detection["recall"],
                "image_f1": detection["f1"],
                "images_evaluated": len(s["dice"]),
            }
        )

    # Threshold is selected on validation only: maximize mean image Dice; tie-break toward higher threshold.
    selected = sorted(rows, key=lambda r: (r["mean_image_dice"], r["threshold"]), reverse=True)[0]

    with (out_dir / "calibration.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "experiment_id": config["experiment_id"],
        "status": "calibration_completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "dataset_repo": config["dataset_repo"],
        "dataset_file": config["dataset_file"],
        "split": "validation (val/images)",
        "images_evaluated": len(stats[thresholds[0]]["dice"]),
        "img_size": image_size,
        "tta": augment,
        "iou_nms": iou_nms,
        "min_conf_for_predictions": min_conf,
        "model_repo": config["model_repo"],
        "model_file": config["model_file"],
        "model_sha256": model_hash,
        "thresholds": thresholds,
        "selection_rule": "maximize validation mean image Dice; tie-break toward higher threshold",
        "selected_threshold": selected["threshold"],
        "selected_validation_metrics": selected,
        "rows": rows,
        "test_split_used": False,
        "elapsed_sec": time.perf_counter() - started,
        "note": "Threshold is selected from validation only. Test evaluation must use the selected threshold once.",
    }
    (out_dir / "calibration.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "calibration.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    log(f"Selected threshold (validation mean image Dice): {selected['threshold']:.3f}")
    log(f"Validation mean image Dice={selected['mean_image_dice']:.4f}; IoU={selected['mean_image_iou']:.4f}")
    log(f"Total elapsed: {format_duration(time.perf_counter() - started)}")
    log(f"Outputs: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
