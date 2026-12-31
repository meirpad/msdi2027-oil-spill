"""Small, dependency-light segmentation metrics used by the smoke test.

The smoke test evaluates a one-class (oil spill) YOLO segmentation model.
Predictions and ground truth are converted to binary semantic masks before
computing Dice, IoU and pixel confusion counts.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def polygons_to_mask(
    lines: list[str],
    height: int,
    width: int,
    class_id: int = 0,
) -> np.ndarray:
    """Rasterize normalized YOLO polygon rows to a binary HxW mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        try:
            row_class = int(float(parts[0]))
        except (ValueError, IndexError):
            continue
        if row_class != class_id or len(parts) < 7:
            continue
        coords = np.asarray([float(x) for x in parts[1:]], dtype=np.float32)
        if coords.size < 6:
            continue
        coords = coords.reshape(-1, 2)
        poly = np.empty_like(coords, dtype=np.int32)
        poly[:, 0] = np.clip(np.rint(coords[:, 0] * width), 0, width - 1)
        poly[:, 1] = np.clip(np.rint(coords[:, 1] * height), 0, height - 1)
        cv2.fillPoly(mask, [poly], 1)
    return mask


def read_label_mask(
    label_path: str | Path,
    height: int,
    width: int,
    class_id: int = 0,
) -> np.ndarray:
    """Read a YOLO label file and rasterize the requested class."""
    path = Path(label_path)
    if not path.exists():
        return np.zeros((height, width), dtype=np.uint8)
    return polygons_to_mask(
        path.read_text(encoding="utf-8").splitlines(),
        height,
        width,
        class_id=class_id,
    )


def instances_to_mask(
    mask_data: np.ndarray | None,
    height: int,
    width: int,
    threshold: float = 0.5,
) -> np.ndarray:
    """Merge YOLO instance masks into one binary semantic mask.

    mask_data is the numpy array from ``result.masks.data`` with shape
    (N, H, W). If its spatial shape differs from the ground-truth mask,
    nearest-neighbour resizing is applied before taking the union.
    """
    if mask_data is None:
        return np.zeros((height, width), dtype=np.uint8)

    data = np.asarray(mask_data)
    if data.ndim == 2:
        data = data[None, :, :]
    if data.ndim != 3:
        raise ValueError(f"Unexpected mask shape: {data.shape}")

    merged = np.zeros((height, width), dtype=np.float32)
    for instance in data:
        if instance.shape != (height, width):
            instance = cv2.resize(
                instance.astype(np.float32),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
        merged = np.maximum(merged, instance.astype(np.float32))
    return (merged >= threshold).astype(np.uint8)


def binary_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float | int]:
    """Return Dice, IoU and pixel counts for two binary masks.

    Both masks empty is treated as a perfect match (Dice=IoU=1).
    One mask empty and the other non-empty gives Dice=IoU=0.
    """
    p = np.asarray(pred).astype(bool)
    g = np.asarray(gt).astype(bool)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: pred={p.shape}, gt={g.shape}")

    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    union = tp + fp + fn
    if union == 0:
        dice = 1.0
        iou = 1.0
    else:
        dice = 2.0 * tp / (2.0 * tp + fp + fn)
        iou = tp / union
    return {
        "dice": float(dice),
        "iou": float(iou),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "area_gt": int(g.sum()),
        "area_pred": int(p.sum()),
    }


def metrics_from_counts(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Pooled Dice/IoU from accumulated pixel counts."""
    denom_dice = 2 * tp + fp + fn
    denom_iou = tp + fp + fn
    return {
        "dice": float(2 * tp / denom_dice) if denom_dice else 1.0,
        "iou": float(tp / denom_iou) if denom_iou else 1.0,
    }


def detection_metrics(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    """Image-level spill/no-spill metrics (positive = at least one oil pixel)."""
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
