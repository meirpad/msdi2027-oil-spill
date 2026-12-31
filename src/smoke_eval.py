"""Colab smoke test for the H1 YOLO26s-seg / Refined-SOS baseline.

What it does
-------------
1. Downloads the public H1 checkpoint and the YOLO-format Refined SOS dataset.
2. Builds a small, seeded evaluation subset (default: 100 test images).
3. Runs Ultralytics validation (mask mAP) on the subset.
4. Runs predictions and computes binary semantic-mask Dice/IoU.
5. Writes per-image CSV, aggregate metrics JSON and a one-row results CSV.

The script deliberately does not train or fine-tune. It is the reproducible
baseline step of the workflow.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import numbers
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from metrics import (
    binary_metrics,
    detection_metrics,
    instances_to_mask,
    metrics_from_counts,
    read_label_mask,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def format_duration(seconds: float) -> str:
    """Format elapsed seconds as h:mm:ss or m:ss for readable logs."""
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/smoke.json")
    parser.add_argument("--work-dir", default="/content/h1_smoke_work")
    parser.add_argument(
        "--out-dir",
        default="/content/drive/MyDrive/MSDI2027_OilSpill/07_Results/smoke_H1",
    )
    parser.add_argument("--smoke-n", type=int, default=None, help="Override config smoke_n; 0 means all test images")
    parser.add_argument("--skip-val", action="store_true", help="Skip Ultralytics model.val and only run custom metrics")
    parser.add_argument("--model-path", default=None, help="Use a local checkpoint instead of downloading H1")
    parser.add_argument("--experiment-id", default=None, help="Override experiment_id from config")
    parser.add_argument("--model-label", default=None, help="Override model label in results.csv")
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold from config")
    parser.add_argument("--img-size", type=int, default=None, help="Override image size from config")
    parser.add_argument("--augment", action="store_true", help="Use Ultralytics test-time augmentation (hflip TTA)")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def find_dataset_root(base: Path) -> Path:
    candidates = []
    for images_dir in base.rglob("images"):
        if not images_dir.is_dir() or images_dir.parent.name != "test":
            continue
        labels_dir = images_dir.parent / "labels"
        if labels_dir.is_dir():
            candidates.append(images_dir.parent.parent)
    if not candidates:
        raise FileNotFoundError(f"Could not find test/images and test/labels under {base}")
    return sorted(candidates, key=lambda p: len(p.parts))[0]


def build_eval_subset(
    dataset_root: Path,
    subset_root: Path,
    max_images: int,
    seed: int,
    log,
) -> list[Path]:
    images_dir = dataset_root / "test" / "images"
    labels_dir = dataset_root / "test" / "labels"
    image_files = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_files:
        raise FileNotFoundError(f"No images found in {images_dir}")

    if max_images and max_images > 0 and max_images < len(image_files):
        selected = random.Random(seed).sample(image_files, max_images)
    else:
        selected = image_files

    if subset_root.exists():
        shutil.rmtree(subset_root)
    (subset_root / "test" / "images").mkdir(parents=True, exist_ok=True)
    (subset_root / "test" / "labels").mkdir(parents=True, exist_ok=True)

    kept: list[Path] = []
    for img in selected:
        label = labels_dir / f"{img.stem}.txt"
        if not label.exists():
            log(f"[warn] missing label, skipped: {img.name}")
            continue
        os.symlink(img.resolve(), subset_root / "test" / "images" / img.name)
        os.symlink(label.resolve(), subset_root / "test" / "labels" / label.name)
        kept.append(img)

    if not kept:
        raise RuntimeError("No image/label pairs selected")

    yaml_path = subset_root / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f'path: "{subset_root.as_posix()}"',
                "train: test/images",
                "val: test/images",
                "test: test/images",
                "nc: 1",
                "names: ['oil_spill']",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return kept


def numeric_dict(data: dict) -> dict[str, float]:
    out = {}
    for key, value in data.items():
        if isinstance(value, numbers.Real):
            out[str(key)] = float(value)
    return out


def apply_legacy_proto_compatibility(model, log) -> int:
    """Bridge older YOLO26-seg checkpoints to newer Ultralytics heads.

    Some checkpoints store a single-scale Proto module while the newer Segment26
    head passes the full feature list to it. If the proto module has no
    ``feat_refine`` layers, it expects a single tensor (the P3 feature map).
    The class-level patch also survives trainer model reconstruction; normal
    multi-scale Proto26 models keep the original list-based call.
    """
    try:
        from ultralytics.nn.modules.head import Segment26

        if not getattr(Segment26._forward_proto, "_legacy_proto_safe", False):
            def _forward_proto_safe(self, x):
                if hasattr(self.proto, "feat_refine"):
                    return self.proto(x)
                return self.proto(x[0])

            _forward_proto_safe._legacy_proto_safe = True
            Segment26._forward_proto = _forward_proto_safe
    except Exception:
        pass

    patched = 0
    for module in model.model.modules():
        proto = getattr(module, "proto", None)
        if proto is None or not hasattr(module, "_forward_proto"):
            continue
        if hasattr(proto, "feat_refine"):
            continue
        module._forward_proto = MethodType(lambda self, x: self.proto(x[0]), module)
        patched += 1
    if patched:
        log(
            f"Applied legacy Proto compatibility to {patched} head(s): "
            "single-scale proto now receives feature map x[0]"
        )
    return patched


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        print(line, flush=True)
        log_lines.append(line)

    started = time.perf_counter()
    smoke_n = config["smoke_n"] if args.smoke_n is None else args.smoke_n
    experiment_id = args.experiment_id or config["experiment_id"]
    model_label = args.model_label or config.get("model_label", "YOLO26s-seg (H1)")
    image_size = int(args.img_size) if args.img_size else int(config["img_size"])
    augment = bool(args.augment)
    conf = float(args.conf) if args.conf is not None else float(config["conf"])
    iou_nms = float(config["iou_nms"])
    batch = int(config["batch"])
    seed = int(config["seed"])

    log("Starting H1 baseline smoke test")
    log(f"work_dir={work_dir}; out_dir={out_dir}; smoke_n={smoke_n}")

    stage_started = time.perf_counter()
    if args.model_path:
        model_path = Path(args.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {model_path}")
    else:
        model_dir = work_dir / "model"
        model_path = Path(
            hf_hub_download(
                repo_id=config["model_repo"],
                filename=config["model_file"],
                local_dir=str(model_dir),
            )
        )
    model_hash = sha256_file(model_path)
    log(f"Model downloaded: {model_path} | sha256={model_hash}")
    log(f"Stage time (model ready): {format_duration(time.perf_counter() - stage_started)}")

    stage_started = time.perf_counter()
    dataset_dir = work_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    try:
        dataset_root = find_dataset_root(dataset_dir)
        log(f"Dataset already extracted: {dataset_root}")
    except FileNotFoundError:
        archive_path = Path(
            hf_hub_download(
                repo_id=config["dataset_repo"],
                filename=config["dataset_file"],
                repo_type="dataset",
                local_dir=str(work_dir / "downloads"),
            )
        )
        log(f"Dataset archive downloaded: {archive_path} ({archive_path.stat().st_size / 1e6:.1f} MB)")
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(dataset_dir)
        dataset_root = find_dataset_root(dataset_dir)
        log(f"Dataset extracted to: {dataset_root}")
    log(f"Stage time (dataset ready): {format_duration(time.perf_counter() - stage_started)}")

    stage_started = time.perf_counter()
    subset_root = work_dir / "eval_subset"
    selected = build_eval_subset(dataset_root, subset_root, smoke_n, seed, log)
    yaml_path = subset_root / "data.yaml"
    log(f"Evaluation subset ready: {len(selected)} image/label pairs | yaml={yaml_path}")
    log(f"Stage time (subset): {format_duration(time.perf_counter() - stage_started)}")

    model = YOLO(str(model_path))
    apply_legacy_proto_compatibility(model, log)
    class_names = getattr(model, "names", {})
    log(f"Model classes: {class_names}")
    if len(class_names) != 1:
        raise RuntimeError(f"Expected one class for this smoke test, got: {class_names}")

    val_metrics: dict[str, float] = {}
    val_error = None
    if not args.skip_val:
        stage_started = time.perf_counter()
        try:
            log("Running Ultralytics model.val on the subset (confidence 0.001 for mAP)")
            val = model.val(
                data=str(yaml_path),
                split="test",
                imgsz=image_size,
                batch=batch,
                conf=0.001,
                iou=iou_nms,
                workers=2,
                project=str(work_dir / "val_runs"),
                name=experiment_id,
                exist_ok=True,
                plots=False,
                verbose=False,
            )
            val_metrics = numeric_dict(getattr(val, "results_dict", {}) or {})
            log(f"model.val returned {len(val_metrics)} numeric metrics")
        except Exception as exc:  # keep the custom evaluation useful even if Ultralytics val fails
            val_error = repr(exc)
            log(f"[warn] model.val failed; continuing with custom mask metrics: {val_error}")
        log(f"Stage time (model.val): {format_duration(time.perf_counter() - stage_started)}")

    log(f"Running predictions on the subset (confidence={conf}, iou={iou_nms}, imgsz={image_size})")
    prediction_started = time.perf_counter()
    images_dir = subset_root / "test" / "images"
    labels_dir = subset_root / "test" / "labels"

    rows: list[dict] = []
    infer_ms: list[float] = []
    total_tp = total_fp = total_fn = 0
    det_tp = det_fp = det_fn = 0

    predictor = model.predict(
        source=str(images_dir),
        stream=True,
        imgsz=image_size,
        conf=conf,
        iou=iou_nms,
        retina_masks=True,
        augment=augment,
        save=False,
        verbose=False,
    )
    progress_every = max(1, min(10, len(selected) // 10 or 1))
    for index, result in enumerate(predictor, start=1):
        image_path = Path(result.path)
        label_path = labels_dir / f"{image_path.stem}.txt"
        height, width = result.orig_shape
        gt_mask = read_label_mask(label_path, height, width, class_id=0)
        pred_data = None if result.masks is None else result.masks.data.detach().cpu().numpy()
        pred_mask = instances_to_mask(pred_data, height, width, threshold=0.5)
        m = binary_metrics(pred_mask, gt_mask)

        speed = getattr(result, "speed", {}) or {}
        ms = speed.get("inference")
        if isinstance(ms, numbers.Real):
            infer_ms.append(float(ms))

        gt_has = m["area_gt"] > 0
        pred_has = m["area_pred"] > 0
        if gt_has and pred_has:
            det_tp += 1
        elif not gt_has and pred_has:
            det_fp += 1
        elif gt_has and not pred_has:
            det_fn += 1

        rows.append(
            {
                "image": image_path.name,
                "has_oil_gt": int(gt_has),
                "has_oil_pred": int(pred_has),
                "area_gt_px": m["area_gt"],
                "area_pred_px": m["area_pred"],
                "dice": m["dice"],
                "iou": m["iou"],
                "tp_px": m["tp"],
                "fp_px": m["fp"],
                "fn_px": m["fn"],
                "inference_ms": "" if ms is None else float(ms),
            }
        )
        total_tp += m["tp"]
        total_fp += m["fp"]
        total_fn += m["fn"]

        if index % progress_every == 0 or index == len(selected):
            elapsed_pred = time.perf_counter() - prediction_started
            rate = index / elapsed_pred if elapsed_pred > 0 else 0.0
            remaining = (len(selected) - index) / rate if rate > 0 else 0.0
            log(
                f"Predicted {index}/{len(selected)} images | "
                f"elapsed {format_duration(elapsed_pred)} | ETA {format_duration(remaining)}"
            )

    if not rows:
        raise RuntimeError("No images were evaluated; inspect the dataset layout and logs")
    log(f"Stage time (predictions): {format_duration(time.perf_counter() - prediction_started)}")

    detection = detection_metrics(det_tp, det_fp, det_fn)
    mean_dice = float(np.mean([row["dice"] for row in rows]))
    mean_iou = float(np.mean([row["iou"] for row in rows]))
    pooled = metrics_from_counts(total_tp, total_fp, total_fn)

    per_image_path = out_dir / "per_image.csv"
    with per_image_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def get_val(*needles: str):
        for key, value in val_metrics.items():
            if any(needle in key for needle in needles):
                return value
        return None

    elapsed = time.perf_counter() - started
    summary = {
        "experiment_id": experiment_id,
        "status": "smoke_completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "model_repo": config["model_repo"],
        "model_file": config["model_file"],
        "model_sha256": model_hash,
        "model_classes": {str(k): str(v) for k, v in class_names.items()},
        "dataset_repo": config["dataset_repo"],
        "dataset_file": config["dataset_file"],
        "evaluation_split": "test subset (seeded)",
        "seed": seed,
        "smoke_n": smoke_n,
        "images_selected": len(selected),
        "images_evaluated": len(rows),
        "img_size": image_size,
        "tta": augment,
        "conf_threshold": conf,
        "iou_nms": iou_nms,
        "binary_mask_metrics": {
            "mean_image_dice": mean_dice,
            "mean_image_iou": mean_iou,
            "pooled_dice": pooled["dice"],
            "pooled_iou": pooled["iou"],
            "tp_px": total_tp,
            "fp_px": total_fp,
            "fn_px": total_fn,
        },
        "image_level_detection": detection,
        "ultralytics_val_metrics": val_metrics,
        "ultralytics_val_error": val_error,
        "inference_ms_mean": float(np.mean(infer_ms)) if infer_ms else None,
        "elapsed_sec": elapsed,
        "outputs": {
            "per_image_csv": str(per_image_path),
            "metrics_json": str(out_dir / "metrics.json"),
            "results_csv": str(out_dir / "results.csv"),
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    results_row = {
        "experiment_id": experiment_id,
        "date_utc": summary["created_utc"],
        "model": model_label,
        "checkpoint_source": config["model_repo"] + " :: " + config["model_file"],
        "checkpoint_sha256": model_hash,
        "dataset": config["dataset_repo"],
        "split": f"test_{len(rows)}of1615_seed{seed}",
        "seed": seed,
        "epochs": 0,
        "image_size": image_size,
        "conf_threshold": conf,
        "freeze": "",
        "learning_rate": "",
        "n_images": len(rows),
        "mean_image_dice": mean_dice,
        "mean_image_iou": mean_iou,
        "pooled_dice": pooled["dice"],
        "pooled_iou": pooled["iou"],
        "mask_map50": get_val("mAP50"),
        "mask_map50_95": get_val("mAP50-95"),
        "mask_precision": get_val("precision"),
        "mask_recall": get_val("recall"),
        "image_detection_f1": detection["f1"],
        "inference_ms_mean": summary["inference_ms_mean"],
        "git_commit": summary["git_commit"],
        "status": "smoke_completed",
        "notes": f"TTA={'on' if augment else 'off'}; checkpoint evaluated as supplied; see metrics.json for split and details",
    }
    results_path = out_dir / "results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results_row.keys()))
        writer.writeheader()
        writer.writerow(results_row)

    (out_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    log(f"Mean image Dice={mean_dice:.4f}; mean image IoU={mean_iou:.4f}")
    log(f"Pooled Dice={pooled['dice']:.4f}; pooled IoU={pooled['iou']:.4f}")
    log(f"Image-level detection F1={detection['f1']:.4f}")
    log(f"Outputs written to: {out_dir}")
    log(f"Total elapsed: {format_duration(elapsed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
