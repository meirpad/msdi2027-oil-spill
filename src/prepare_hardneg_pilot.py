"""Build a small YOLO-seg pilot with Refined SOS positives and hard negatives.

The pilot is deliberately small and deterministic. It takes positives only from
``train``/``val`` of Refined SOS and uses the OSD (CSIRO) Class_0 set, or a local
DARTIS no-oil directory, as all-background hard negatives. OSD Class_1 is never
read by this script.

Output layout::

    images/train, labels/train    # positives + hard negatives (empty labels)
    images/val, labels/val        # positives only, for mask-stability checks
    lookalike_test/images, labels # held-out hard negatives, never used for training
    data.yaml
    manifest.json
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
OSD_DATASET_HANDLE = "harikrishnacs/sentinel-1-sar-oil-spill-detection-dataset"
OSD_CLASS0_NAMES = {"class_0", "class-0", "class0"}
DARTIS_NO_OIL_NAMES = {"no_oil", "no-oil", "nooil"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/finetune.json", help="Refined SOS download config")
    parser.add_argument("--work-dir", default="/content/h1_smoke_work", help="Refined SOS cache/work directory")
    parser.add_argument("--out-dir", default="/content/oil_hardneg_pilot")
    parser.add_argument("--negative-source", choices=["kaggle", "dartis"], default="kaggle")
    parser.add_argument(
        "--negative-dir",
        default=None,
        help="Optional local source root. Kaggle: root containing Class_0; DARTIS: root containing no_oil",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train-pos", type=int, default=600)
    parser.add_argument("--n-val-pos", type=int, default=200)
    parser.add_argument("--n-train-neg", type=int, default=150)
    parser.add_argument("--n-test-neg", type=int, default=200)
    parser.add_argument(
        "--include-empty-labels",
        action="store_true",
        help="Include Refined SOS images whose label files are empty as background instead of dropping them",
    )
    parser.add_argument("--overwrite", action="store_true", help="Rebuild generated files in out-dir")
    return parser.parse_args()


def list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p.resolve()
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_is_positive(label_path: Path) -> bool:
    """Return True when the label has at least one usable polygon of class 0."""
    if not label_path.exists():
        return False
    try:
        lines = label_path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        lines = label_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for raw in lines:
        parts = raw.strip().split()
        if len(parts) < 7:
            continue
        try:
            class_id = int(float(parts[0]))
            coords = [float(value) for value in parts[1:]]
        except ValueError:
            continue
        if class_id == 0 and len(coords) >= 6:
            return True
    return False


def find_osd_class0_dirs(root: Path) -> list[Path]:
    """Find image-bearing Class_0 directories without ever looking at Class_1."""
    candidates = [
        p
        for p in root.rglob("*")
        if p.is_dir() and p.name.casefold() in OSD_CLASS0_NAMES and list_images(p)
    ]
    # If a parent Class_0 directory and a nested image directory both match, the
    # parent recursively covers the nested one. Keep the shortest paths.
    candidates.sort(key=lambda p: (len(p.parts), str(p).casefold()))
    kept: list[Path] = []
    for candidate in candidates:
        if any(candidate == parent or parent in candidate.parents for parent in kept):
            continue
        kept.append(candidate)
    return kept


def find_dartis_no_oil_dirs(root: Path) -> list[Path]:
    """Find no-oil directories; refusing to guess is safer than mixing in oil."""
    candidates = [
        p
        for p in root.rglob("*")
        if p.is_dir() and p.name.casefold() in DARTIS_NO_OIL_NAMES and list_images(p)
    ]
    candidates.sort(key=lambda p: (len(p.parts), str(p).casefold()))
    kept: list[Path] = []
    for candidate in candidates:
        if any(candidate == parent or parent in candidate.parents for parent in kept):
            continue
        kept.append(candidate)
    return kept


def collect_negative_images(source: str, negative_dir: str | None, log) -> tuple[list[Path], str]:
    if negative_dir:
        root = Path(negative_dir).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"negative-dir does not exist or is not a directory: {root}")
        root_label = f"local:{root}"
        log(f"Using local {source} negatives under: {root}")
    elif source == "kaggle":
        import kagglehub

        log(f"Downloading OSD via kagglehub: {OSD_DATASET_HANDLE}")
        root = Path(kagglehub.dataset_download(OSD_DATASET_HANDLE)).resolve()
        root_label = f"kagglehub:{OSD_DATASET_HANDLE}"
        log(f"OSD cache path: {root}")
    else:
        raise ValueError("--negative-source dartis requires --negative-dir pointing to the DARTIS download")

    if source == "kaggle":
        dirs = find_osd_class0_dirs(root)
        if not dirs and root.name.casefold() in OSD_CLASS0_NAMES and list_images(root):
            dirs = [root]
    else:
        dirs = find_dartis_no_oil_dirs(root)
        if not dirs and root.name.casefold() in DARTIS_NO_OIL_NAMES and list_images(root):
            dirs = [root]
    if not dirs:
        raise FileNotFoundError(
            f"No {'Class_0' if source == 'kaggle' else 'no_oil'} image directory found under {root}. "
            "Refusing to use an unknown or oil-labelled folder as negatives."
        )

    unique: dict[Path, Path] = {}
    for directory in dirs:
        for image in list_images(directory):
            unique[image] = image
    images = sorted(unique)
    if not images:
        raise FileNotFoundError(f"No images found in negative directories under {root}")
    log(f"Found {len(images)} no-oil/look-alike images in {len(dirs)} director(ies): {[str(d) for d in dirs]}")
    return images, root_label


def ensure_positive_pairs(
    dataset_root: Path,
    split: str,
    count: int,
    rng: random.Random,
    log,
    include_empty: bool = False,
) -> tuple[list[tuple[Path, Path]], dict]:
    images_dir = dataset_root / split / "images"
    labels_dir = dataset_root / split / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(f"Missing Refined SOS split: {images_dir} / {labels_dir}")
    pairs: list[tuple[Path, Path]] = []
    image_paths = list_images(images_dir)
    missing_labels = 0
    empty_labels = 0
    positive_labels = 0
    for image in image_paths:
        label = labels_dir / f"{image.stem}.txt"
        if not label.exists():
            missing_labels += 1
            continue
        has_polygon = label_is_positive(label)
        if has_polygon:
            positive_labels += 1
        else:
            empty_labels += 1
        if has_polygon or include_empty:
            pairs.append((image, label))
    log(
        f"Refined SOS {split}: images={len(image_paths)}, missing_labels={missing_labels}, "
        f"with_polygon={positive_labels}, empty_label={empty_labels}, "
        f"include_empty_labels={include_empty}, eligible={len(pairs)}"
    )
    if len(pairs) < count:
        raise RuntimeError(f"Requested {count} {split} base images but only {len(pairs)} are eligible")
    rng.shuffle(pairs)
    selected = pairs[:count]
    selected_positive = sum(1 for _, label in selected if label_is_positive(label))
    stats = {
        "images": len(image_paths),
        "missing_labels": missing_labels,
        "labels_with_polygon": positive_labels,
        "empty_labels": empty_labels,
        "selected": len(selected),
        "selected_with_polygon": selected_positive,
        "selected_empty_label": len(selected) - selected_positive,
        "include_empty_labels": include_empty,
    }
    return selected, stats


def select_negative_splits(
    negative_images: list[Path],
    n_train_neg: int,
    n_test_neg: int,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    """Reserve the held-out look-alike set first so it is identical across arms.

    The training-negative count may be zero (SOS-only control). The held-out
    selection depends only on the shuffled pool, the seed, and n_test_neg, not
    on how many negatives are used for training.
    """
    shuffled = list(negative_images)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) < n_train_neg + n_test_neg:
        raise RuntimeError(
            f"Requested {n_train_neg} training negatives and {n_test_neg} held-out "
            f"look-alike images, but only {len(shuffled)} are available"
        )
    heldout_negatives = shuffled[:n_test_neg]
    train_negatives = shuffled[n_test_neg : n_test_neg + n_train_neg]
    return train_negatives, heldout_negatives


def prepare_output_dir(out_dir: Path, overwrite: bool) -> None:
    generated = [out_dir / "images", out_dir / "labels", out_dir / "lookalike_test", out_dir / "data.yaml", out_dir / "manifest.json"]
    if any(path.exists() for path in generated):
        if not overwrite:
            raise FileExistsError(f"Pilot files already exist in {out_dir}; pass --overwrite to rebuild them")
        for path in generated:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    (out_dir / "lookalike_test" / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "lookalike_test" / "labels").mkdir(parents=True, exist_ok=True)


def copy_positive_pair(
    image: Path,
    label: Path,
    index: int,
    split: str,
    out_dir: Path,
    log,
) -> dict:
    new_stem = f"sos_{split}_{index:05d}"
    dst_image = out_dir / "images" / split / f"{new_stem}{image.suffix.lower()}"
    dst_label = out_dir / "labels" / split / f"{new_stem}.txt"
    shutil.copy2(image, dst_image)
    shutil.copy2(label, dst_label)
    return {
        "kind": "positive",
        "split": split,
        "image": f"images/{split}/{dst_image.name}",
        "label": f"labels/{split}/{dst_label.name}",
        "source_image": image.name,
        "source_label": label.name,
    }


def copy_negative(
    image: Path,
    index: int,
    source: str,
    prefix: str,
    out_dir: Path,
) -> dict:
    new_stem = f"neg_{source}_{prefix}_{index:05d}"
    if prefix == "train":
        image_rel_dir = Path("images") / "train"
        label_rel_dir = Path("labels") / "train"
    else:
        image_rel_dir = Path("lookalike_test") / "images"
        label_rel_dir = Path("lookalike_test") / "labels"
    dst_image = out_dir / image_rel_dir / f"{new_stem}{image.suffix.lower()}"
    dst_label = out_dir / label_rel_dir / f"{new_stem}.txt"
    shutil.copy2(image, dst_image)
    dst_label.write_text("", encoding="utf-8")
    return {
        "kind": "hard_negative",
        "split": "train" if prefix == "train" else "lookalike_test_holdout",
        "image": image_rel_dir.joinpath(dst_image.name).as_posix(),
        "label": label_rel_dir.joinpath(dst_label.name).as_posix(),
        "source_image": image.name,
        "label_policy": "empty file = background (no oil)",
    }


def main() -> int:
    args = parse_args()
    started = time.perf_counter()

    def log(message: str) -> None:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)

    for name in ("n_train_pos", "n_val_pos", "n_train_neg", "n_test_neg"):
        if getattr(args, name) < 0:
            raise ValueError(f"{name} must be non-negative")
    total_neg = args.n_train_neg + args.n_test_neg
    if total_neg == 0:
        raise ValueError("At least one hard-negative image is required for the pilot")

    out_dir = Path(args.out_dir).expanduser().resolve()
    prepare_output_dir(out_dir, args.overwrite)
    log(f"Output pilot: {out_dir}")
    log(
        "Requested: "
        f"{args.n_train_pos} train base images, {args.n_val_pos} val base images, "
        f"{args.n_train_neg} train negatives, {args.n_test_neg} held-out look-alike images"
    )
    log(f"Include Refined SOS empty labels as background: {args.include_empty_labels}")

    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path.resolve()}")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    from finetune_eval import ensure_dataset

    dataset_root = ensure_dataset(Path(args.work_dir).expanduser().resolve(), config, log)
    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)

    positives_rng = random.Random(args.seed)
    train_positive_pairs, train_base_stats = ensure_positive_pairs(
        dataset_root,
        "train",
        args.n_train_pos,
        positives_rng,
        log,
        include_empty=args.include_empty_labels,
    )
    val_positive_pairs, val_base_stats = ensure_positive_pairs(
        dataset_root,
        "val",
        args.n_val_pos,
        positives_rng,
        log,
        include_empty=args.include_empty_labels,
    )

    negative_images, negative_root_label = collect_negative_images(args.negative_source, args.negative_dir, log)
    try:
        train_negatives, heldout_negatives = select_negative_splits(
            negative_images,
            args.n_train_neg,
            args.n_test_neg,
            args.seed + 1,
        )
    except RuntimeError as exc:
        raise RuntimeError(
            f"{exc} from {negative_root_label}"
        ) from exc

    train_split_key = "train_base" if args.include_empty_labels else "train_positive"
    val_split_key = "val_base" if args.include_empty_labels else "val_positive"
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "experiment_role": (
            "training/evaluation dataset for the official-YOLO hard-negative experiment"
        ),
        "include_empty_base_labels": args.include_empty_labels,
        "base_label_policy": (
            "include empty Refined SOS label files as background"
            if args.include_empty_labels
            else "only images with at least one class-0 polygon"
        ),
        "positive_source": {
            "name": "Refined SOS YOLO-seg (berkimren/sar-oil-spill-refined-yoloseg)",
            "dataset_root": str(dataset_root),
            "train_split": "train/images + train/labels",
            "val_split": "val/images + val/labels",
            "test_split_used": False,
        },
        "negative_source": {
            "requested": args.negative_source,
            "root": negative_root_label,
            "label_policy": "all negative images have empty YOLO label files (all background)",
            "class1_or_oil_images_used": False,
            "sampling_order": (
                "shuffle with seed; reserve held-out look-alike first, then take training negatives; "
                "held-out list is identical for control and treatment arms when seed and n_test_neg match"
            ),
            "train_negatives": [str(p) for p in train_negatives],
            "heldout_lookalike": [str(p) for p in heldout_negatives],
        },
        "counts": {
            "train_base": len(train_positive_pairs),
            "train_positive": train_base_stats["selected_with_polygon"],
            "train_empty_label": train_base_stats["selected_empty_label"],
            "train_hard_negative": len(train_negatives),
            "val_base": len(val_positive_pairs),
            "val_positive": val_base_stats["selected_with_polygon"],
            "val_empty_label": val_base_stats["selected_empty_label"],
            "heldout_lookalike": len(heldout_negatives),
            "train_total": len(train_positive_pairs) + len(train_negatives),
        },
        "base_stats": {"train": train_base_stats, "val": val_base_stats},
        "train_negative_fraction": (
            len(train_negatives) / (len(train_positive_pairs) + len(train_negatives))
        ),
        "splits": {
            train_split_key: [],
            "train_hard_negative": [],
            val_split_key: [],
            "heldout_lookalike": [],
        },
    }

    log(f"Copying {len(train_positive_pairs)} train base images (empty labels stay empty when enabled)")
    for index, (image, label) in enumerate(train_positive_pairs, start=1):
        manifest["splits"][train_split_key].append(
            copy_positive_pair(image, label, index, "train", out_dir, log)
        )
        if index % 100 == 0:
            log(f"  copied train base images {index}/{len(train_positive_pairs)}")

    log(f"Copying {len(train_negatives)} train hard negatives (empty labels)")
    for index, image in enumerate(train_negatives, start=1):
        manifest["splits"]["train_hard_negative"].append(
            copy_negative(image, index, args.negative_source, "train", out_dir)
        )

    log(f"Copying {len(val_positive_pairs)} validation base images")
    for index, (image, label) in enumerate(val_positive_pairs, start=1):
        manifest["splits"][val_split_key].append(
            copy_positive_pair(image, label, index, "val", out_dir, log)
        )

    log(f"Copying {len(heldout_negatives)} held-out look-alike images (never trained on)")
    for index, image in enumerate(heldout_negatives, start=1):
        manifest["splits"]["heldout_lookalike"].append(
            copy_negative(
                image,
                index,
                args.negative_source,
                "holdout",
                out_dir,
            )
        )

    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f'path: "{out_dir.as_posix()}"',
                "train: images/train",
                "val: images/val",
                "nc: 1",
                "names: ['oil_spill']",
                "",
            ]
        ),
        encoding="utf-8",
    )
    manifest["data_yaml"] = str(data_yaml)
    manifest["elapsed_sec"] = time.perf_counter() - started
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Verify the generated tree, including that every negative label really is empty.
    train_images = list_images(out_dir / "images" / "train")
    val_images = list_images(out_dir / "images" / "val")
    heldout_images = list_images(out_dir / "lookalike_test" / "images")
    non_empty_negative_labels = [
        entry["label"]
        for entry in manifest["splits"]["train_hard_negative"] + manifest["splits"]["heldout_lookalike"]
        if (out_dir / entry["label"]).read_text(encoding="utf-8").strip()
    ]
    verification = {
        "train_images_on_disk": len(train_images),
        "train_labels_on_disk": len(list((out_dir / "labels" / "train").glob("*.txt"))),
        "val_images_on_disk": len(val_images),
        "val_labels_on_disk": len(list((out_dir / "labels" / "val").glob("*.txt"))),
        "heldout_lookalike_images_on_disk": len(heldout_images),
        "heldout_lookalike_labels_on_disk": len(list((out_dir / "lookalike_test" / "labels").glob("*.txt"))),
        "non_empty_negative_labels": len(non_empty_negative_labels),
    }
    expected = {
        "train_images_on_disk": len(train_positive_pairs) + len(train_negatives),
        "train_labels_on_disk": len(train_positive_pairs) + len(train_negatives),
        "val_images_on_disk": len(val_positive_pairs),
        "val_labels_on_disk": len(val_positive_pairs),
        "heldout_lookalike_images_on_disk": len(heldout_negatives),
        "heldout_lookalike_labels_on_disk": len(heldout_negatives),
        "non_empty_negative_labels": 0,
    }
    manifest["verification"] = verification
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"Verification: {verification}")
    if verification != expected:
        raise RuntimeError(f"Dataset verification failed. Expected {expected}, got {verification}")

    log("Training/evaluation dataset is ready.")
    log(
        "Counts: "
        f"train={len(train_images)} base images + {len(train_negatives)} OSD negatives, "
        f"val={len(val_images)} base images, look-alike holdout={len(heldout_images)}"
    )
    log(f"data.yaml={data_yaml}")
    log(f"manifest={manifest_path}")
    log(f"Elapsed: {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
