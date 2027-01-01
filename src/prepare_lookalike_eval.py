"""Prepare an all-background look-alike test set for H1 inference.

The 1,000-image selection deliberately mirrors the shared holdout used by the
HNC control/treatment pilot: OSD Class_0 images are sorted, shuffled with seed
43 (HNC training seed 42 + 1), and the first 1,000 are reserved. No positive
Refined SOS data is downloaded because this script performs look-alike-only
evaluation.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from prepare_hardneg_pilot import collect_negative_images, select_negative_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default="/content/osd_lookalike_work")
    parser.add_argument("--negative-source", choices=["kaggle", "dartis"], default="kaggle")
    parser.add_argument("--negative-dir", default=None)
    parser.add_argument("--n-images", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=43, help="HNC used training seed 42 plus one for negatives")
    parser.add_argument("--dataset-name", default="OSD_lookalike")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()

    def log(message: str) -> None:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)

    work_dir = Path(args.work_dir).expanduser().resolve()
    dataset_root = work_dir / "dataset" / args.dataset_name
    test_dir = dataset_root / "test"
    images_dir = test_dir / "images"
    labels_dir = test_dir / "labels"
    manifest_path = dataset_root / "manifest.json"
    if dataset_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"Look-alike dataset already exists: {dataset_root}; pass --overwrite to rebuild")
        shutil.rmtree(dataset_root)
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    images, source_root = collect_negative_images(args.negative_source, args.negative_dir, log)
    _, heldout = select_negative_splits(images, n_train_neg=0, n_test_neg=args.n_images, seed=args.seed)
    if len(heldout) != args.n_images:
        raise RuntimeError(f"Expected {args.n_images} look-alike images, got {len(heldout)}")

    entries = []
    for index, image in enumerate(heldout, start=1):
        dst_image = images_dir / image.name
        if dst_image.exists():
            raise FileExistsError(f"Duplicate source filename in look-alike selection: {image.name}")
        shutil.copy2(image, dst_image)
        (labels_dir / f"{image.stem}.txt").write_text("", encoding="utf-8")
        entries.append({"image": f"test/images/{image.name}", "label": f"test/labels/{image.stem}.txt", "source_image": image.name})
        if index % 200 == 0:
            log(f"Copied look-alike images {index}/{len(heldout)}")

    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "H1 look-alike false-alarm evaluation on the exact HNC holdout selection",
        "negative_source": args.negative_source,
        "source_root": source_root,
        "selection": {
            "seed": args.seed,
            "n_images": args.n_images,
            "ordering": "sorted OSD Class_0 paths, shuffle with seed, take the first n_images (HNC holdout-first convention)",
        },
        "counts": {
            "images": len(entries),
            "positive_images": 0,
            "negative_images": len(entries),
            "non_empty_oil_labels": 0,
        },
        "images": entries,
        "elapsed_sec": time.perf_counter() - started,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"Wrote {len(entries)} look-alike images to {images_dir}")
    log(f"All labels are empty (background). Manifest: {manifest_path}")
    log(f"Elapsed: {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
