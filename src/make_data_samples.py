"""Create manuscript-style SAR sample panels and a spill-area distribution figure.

Runs on CPU. It reads the Refined SOS YOLO-format dataset (downloading it if
needed) and renders test tiles with ground-truth oil masks. No model inference is
performed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from finetune_eval import ensure_dataset
from metrics import read_label_mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/smoke.json")
    parser.add_argument("--work-dir", default="/content/h1_smoke_work")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def find_root(base: Path) -> Path:
    for images_dir in base.rglob("images"):
        if images_dir.is_dir() and images_dir.parent.name == "test" and (images_dir.parent / "labels").is_dir():
            return images_dir.parent.parent
    raise FileNotFoundError(f"Could not find test/images/labels under {base}")


def category(area: int) -> str:
    if area == 0:
        return "no_oil"
    if area < 1000:
        return "lt1k"
    if area < 10000:
        return "1k_10k"
    if area < 30000:
        return "10k_30k"
    if area < 50000:
        return "30k_50k"
    if area < 65536:
        return "50k_65535"
    return "whole_tile"


def label_for_categories() -> dict[str, tuple[str, str]]:
    return {
        "no_oil": ("No oil (GT area = 0)", "#2E7D32"),
        "lt1k": ("Small spill (< 1,000 px)", "#1565C0"),
        "1k_10k": ("1,000–10,000 px", "#6A1B9A"),
        "10k_30k": ("10,000–30,000 px", "#EF6C00"),
        "30k_50k": ("30,000–50,000 px", "#C62828"),
        "whole_tile": ("Whole-tile mask (65,536 px)", "#880E4F"),
    }


def main() -> int:
    args = parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_root = ensure_dataset(Path(args.work_dir), config, print)
    test_root = dataset_root / "test"
    images_dir = test_root / "images"
    labels_dir = test_root / "labels"

    image_paths = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"})
    entries = []
    counts = {
        "no_oil": 0,
        "lt1k": 0,
        "1k_10k": 0,
        "10k_30k": 0,
        "30k_50k": 0,
        "50k_65535": 0,
        "whole_tile": 0,
    }
    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"
        height, width = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE).shape[:2]
        mask = read_label_mask(label_path, height, width, class_id=0)
        area = int(mask.sum())
        cat = category(area)
        counts[cat] += 1
        entries.append({"image": image_path, "label": label_path, "area": area, "category": cat})

    # Sample one representative per requested category (seeded).
    rng = random.Random(args.seed)
    wanted = ["no_oil", "lt1k", "1k_10k", "10k_30k", "30k_50k", "whole_tile"]
    panels = []
    labels_cn = label_for_categories()
    for cat in wanted:
        candidates = [e for e in entries if e["category"] == cat]
        if not candidates:
            continue
        item = rng.choice(candidates)
        image_path = item["image"]
        label_path = item["label"]
        bgr = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        height, width = bgr.shape[:2]
        mask = read_label_mask(label_path, height, width, class_id=0)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB).astype(np.float32)
        if mask.any():
            overlay = rgb.copy()
            overlay[mask > 0] = (0.1 * 255, 0.8 * 255, 0.2 * 255)
            rgb = 0.62 * rgb + 0.38 * overlay
            contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb, contours, -1, (255, 255, 0), 1)
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        panels.append((rgb, image_path.name, item["area"], labels_cn[cat][0], labels_cn[cat][1]))

    # Panels: 2 rows x 3 columns.
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 8.2))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (img, name, area, title, color) in zip(axes.flat, panels):
        ax.imshow(img)
        ax.set_title(f"{title}\n{name} · GT={area:,} px", fontsize=9.0, color=color, pad=6)
    fig.suptitle("Refined SOS test tiles: SAR examples with ground-truth oil overlays", fontsize=12.5, y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_data_samples.png", dpi=220, bbox_inches="tight")
    fig.savefig(out_dir / "fig_data_samples.pdf", bbox_inches="tight")
    plt.close(fig)

    # Distribution of GT areas (mutually exclusive bins).
    order = ["no_oil", "lt1k", "1k_10k", "10k_30k", "30k_50k", "50k_65535", "whole_tile"]
    titles = {
        "no_oil": "No oil",
        "lt1k": "<1k",
        "1k_10k": "1k–10k",
        "10k_30k": "10k–30k",
        "30k_50k": "30k–50k",
        "50k_65535": "50k–65,535",
        "whole_tile": "Whole tile\n(65,536)",
    }
    values = [counts[k] for k in order]
    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    bars = ax.bar(np.arange(len(order)), values, color=["#9E9E9E", "#1565C0", "#6A1B9A", "#EF6C00", "#C62828", "#AD1457", "#4A148C"])
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([titles[k] for k in order], fontsize=8.5)
    ax.set_ylabel("Number of test tiles")
    ax.set_title("Ground-truth oil area per test tile (n = 1,615)")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 8, str(value), ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, max(values) * 1.15)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_data_area_distribution.png", dpi=220, bbox_inches="tight")
    fig.savefig(out_dir / "fig_data_area_distribution.pdf", bbox_inches="tight")
    plt.close(fig)

    (out_dir / "data_sample_summary.json").write_text(json.dumps({"counts": counts, "n_test": len(entries)}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote data sample figures to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
