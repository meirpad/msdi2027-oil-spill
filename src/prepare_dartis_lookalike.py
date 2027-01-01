"""Prepare DARTIS no-oil look-alike patches for external false-alarm testing.

Source: Yang & Singha (2025), PANGAEA DOI 10.1594/PANGAEA.980773. Only rows with
image set ``nw`` (no oil / water) or ``nc`` (no oil / coast) are used. Each
image gets an empty YOLO label (all background). This dataset is never used for
training or threshold selection; it is an external look-alike test.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

METADATA_URL = "https://doi.pangaea.de/10.1594/PANGAEA.980773?format=textfile"
FILES_BASE_URL = "https://download.pangaea.de/dataset/980773/files/"
NO_OIL_SUBSETS = {"nw", "nc"}
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default="/content/dartis_lookalike_work")
    parser.add_argument("--dataset-name", default="DARTIS_no_oil")
    parser.add_argument("--max-images", type=int, default=0, help="0 = use all no-oil images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--metadata-file", default=None, help="Optional cached PANGAEA textfile")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def fetch_metadata(metadata_file: str | None, log) -> tuple[str, str]:
    if metadata_file:
        path = Path(metadata_file).expanduser().resolve()
        log(f"Reading DARTIS metadata from: {path}")
        text = path.read_text(encoding="utf-8", errors="replace")
        return text, str(path)
    log(f"Downloading DARTIS metadata: {METADATA_URL}")
    request = urllib.request.Request(METADATA_URL, headers={"User-Agent": "msdi2027-research/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        text = response.read().decode("utf-8", errors="replace")
    return text, METADATA_URL


def parse_no_oil_images(text: str) -> list[str]:
    lines = text.splitlines()
    header_index = next((i for i, line in enumerate(lines) if line.startswith("Image set")), None)
    if header_index is None:
        raise RuntimeError("Could not find the PANGAEA data-table header starting with 'Image set'")
    names: set[str] = set()
    for line in lines[header_index + 1 :]:
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        subset = parts[0].strip()
        filename = parts[1].strip()
        if subset in NO_OIL_SUBSETS and filename.lower().endswith(IMAGE_SUFFIXES):
            names.add(filename)
    return sorted(names)


def download_image(filename: str, images_dir: Path) -> tuple[str, str]:
    destination = images_dir / filename
    if destination.exists() and destination.stat().st_size > 0:
        return filename, "cached"
    url = FILES_BASE_URL + urllib.parse.quote(filename)
    last_error = None
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "msdi2027-research/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response:
                data = response.read()
            if len(data) < 200:
                raise RuntimeError(f"download too small ({len(data)} bytes)")
            temporary = destination.with_suffix(destination.suffix + ".part")
            temporary.write_bytes(data)
            temporary.replace(destination)
            return filename, "downloaded"
        except Exception as exc:  # retry with backoff
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {filename} from {url}: {last_error!r}")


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

    if dataset_root.exists() and manifest_path.exists() and not args.overwrite:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        on_disk = len([p for p in images_dir.iterdir() if p.is_file()]) if images_dir.exists() else 0
        if on_disk == int(manifest.get("counts", {}).get("images", -1)):
            log(f"DARTIS no-oil dataset already prepared: {dataset_root} ({on_disk} images)")
            return 0

    if dataset_root.exists() and args.overwrite:
        shutil.rmtree(dataset_root)
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    text, metadata_source = fetch_metadata(args.metadata_file, log)
    names = parse_no_oil_images(text)
    log(f"Found {len(names)} unique DARTIS no-oil images (nw/nc)")
    if args.max_images and args.max_images > 0:
        if args.max_images < len(names):
            selected = sorted(names)
            random.Random(args.seed).shuffle(selected)
            names = sorted(selected[: args.max_images])
            log(f"Selected {len(names)} images with seed {args.seed}")
    if not names:
        raise RuntimeError("No no-oil images were parsed from the metadata")

    started_download = time.perf_counter()
    status_counts: dict[str, int] = {"downloaded": 0, "cached": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download_image, name, images_dir): name for name in names}
        completed = 0
        for future in as_completed(futures):
            name, status = future.result()
            status_counts[status] = status_counts.get(status, 0) + 1
            completed += 1
            if completed % 200 == 0 or completed == len(names):
                elapsed = time.perf_counter() - started_download
                log(f"Downloaded/cached {completed}/{len(names)} images | elapsed {elapsed:.1f}s")

    selected_names = set(names)
    selected_labels = {f"{Path(name).stem}.txt" for name in names}
    for path in images_dir.iterdir():
        if path.is_file() and path.name not in selected_names:
            path.unlink()
    for path in labels_dir.iterdir():
        if path.is_file() and path.name not in selected_labels:
            path.unlink()

    entries = []
    for name in names:
        (labels_dir / f"{Path(name).stem}.txt").write_text("", encoding="utf-8")
        entries.append(
            {
                "image": f"test/images/{name}",
                "label": f"test/labels/{Path(name).stem}.txt",
                "source_image": name,
            }
        )

    non_empty_labels = [
        entry["label"]
        for entry in entries
        if (dataset_root / entry["label"]).read_text(encoding="utf-8").strip()
    ]
    if non_empty_labels:
        raise RuntimeError(f"{len(non_empty_labels)} DARTIS labels are unexpectedly non-empty")

    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "External all-background look-alike false-alarm evaluation; not used for training or threshold selection",
        "source": {
            "citation": "Yang, Y.-J.; Singha, S. (2025), PANGAEA DOI 10.1594/PANGAEA.980773",
            "metadata_url": METADATA_URL,
            "files_base_url": FILES_BASE_URL,
            "metadata_source_used": metadata_source,
            "license": "CC BY 4.0 (as stated in the PANGAEA textfile)",
        },
        "selection": {
            "subsets": sorted(NO_OIL_SUBSETS),
            "policy": "all unique no-oil images unless max-images > 0",
            "max_images": args.max_images,
            "seed": args.seed,
        },
        "counts": {
            "images": len(entries),
            "positive_images": 0,
            "negative_images": len(entries),
            "non_empty_labels": 0,
        },
        "download_status": status_counts,
        "images": entries,
        "elapsed_sec": time.perf_counter() - started,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    image_count = sum(1 for path in images_dir.iterdir() if path.is_file())
    log(f"DARTIS no-oil dataset ready: {images_dir} ({image_count} images)")
    log(f"Manifest: {manifest_path}")
    log(f"Elapsed: {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
