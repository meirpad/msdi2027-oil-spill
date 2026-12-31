"""Light fine-tuning of H1 on Refined SOS (R1-Lite E02).

The test split is never passed to this script. Training uses ``train/images`` and
``val/images`` only; the best checkpoint is selected by validation, then the
separate evaluation step checks it on the locked smoke subset.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from smoke_eval import (
    apply_legacy_proto_compatibility,
    find_dataset_root,
    git_commit,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/finetune.json")
    parser.add_argument("--work-dir", default="/content/h1_smoke_work")
    parser.add_argument(
        "--out-dir",
        default="/content/drive/MyDrive/MSDI2027_OilSpill/06_Experiments/R1L_E02_H1_finetune5",
    )
    parser.add_argument("--base-checkpoint", default=None, help="Optional local starting checkpoint")
    return parser.parse_args()


def ensure_dataset(work_dir: Path, config: dict, log) -> Path:
    dataset_dir = work_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    try:
        root = find_dataset_root(dataset_dir)
        log(f"Dataset already extracted: {root}")
        return root
    except FileNotFoundError:
        pass

    archive_path = Path(
        hf_hub_download(
            repo_id=config["dataset_repo"],
            filename=config["dataset_file"],
            repo_type="dataset",
            local_dir=str(work_dir / "downloads"),
        )
    )
    log(f"Dataset archive downloaded: {archive_path}")
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(dataset_dir)
    root = find_dataset_root(dataset_dir)
    log(f"Dataset extracted to: {root}")
    return root


def write_training_yaml(dataset_root: Path) -> Path:
    yaml_path = dataset_root / "training_data.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f'path: "{dataset_root.as_posix()}"',
                "train: train/images",
                "val: val/images",
                "test: test/images",
                "nc: 1",
                "names: ['oil_spill']",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path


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
    log("Starting H1 light fine-tuning")
    log(f"work_dir={work_dir}; out_dir={out_dir}")

    dataset_root = ensure_dataset(work_dir, config, log)
    data_yaml = write_training_yaml(dataset_root)

    if args.base_checkpoint:
        base_path = Path(args.base_checkpoint)
        if not base_path.exists():
            raise FileNotFoundError(base_path)
    else:
        base_path = Path(
            hf_hub_download(
                repo_id=config["model_repo"],
                filename=config["model_file"],
                local_dir=str(work_dir / "model"),
            )
        )
    base_hash = sha256_file(base_path)
    log(f"Starting checkpoint: {base_path} | sha256={base_hash}")

    model = YOLO(str(base_path))
    apply_legacy_proto_compatibility(model, log)

    project = work_dir / "train_runs"
    log(
        "Training: "
        f"epochs={config['epochs']}, imgsz={config['img_size']}, batch={config['batch']}, "
        f"lr0={config['lr0']}, freeze={config['freeze']}, seed={config['seed']}"
    )
    model.train(
        data=str(data_yaml),
        epochs=int(config["epochs"]),
        imgsz=int(config["img_size"]),
        batch=int(config["batch"]),
        lr0=float(config["lr0"]),
        lrf=float(config.get("lrf", 0.1)),
        freeze=config["freeze"],
        seed=int(config["seed"]),
        workers=2,
        device=0,
        patience=int(config.get("patience", 5)),
        project=str(project),
        name=config["experiment_id"],
        exist_ok=True,
        plots=False,
        verbose=True,
    )

    save_dir = Path(getattr(model.trainer, "save_dir", project / config["experiment_id"]))
    best_ckpt = save_dir / "weights" / "best.pt"
    if not best_ckpt.exists():
        raise FileNotFoundError(f"Fine-tuned best checkpoint not found: {best_ckpt}")

    saved_best = out_dir / "best.pt"
    shutil.copy2(best_ckpt, saved_best)
    train_results = save_dir / "results.csv"
    if train_results.exists():
        shutil.copy2(train_results, out_dir / "train_results.csv")

    best_hash = sha256_file(saved_best)
    elapsed = time.perf_counter() - started
    summary = {
        "experiment_id": config["experiment_id"],
        "status": "fine_tune_completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "base_checkpoint": str(base_path),
        "base_checkpoint_sha256": base_hash,
        "fine_tuned_checkpoint": str(saved_best),
        "fine_tuned_checkpoint_sha256": best_hash,
        "dataset_root": str(dataset_root),
        "training_split": "train/images",
        "validation_split": "val/images",
        "test_split_used_for_training_or_selection": False,
        "config": config,
        "ultralytics_save_dir": str(save_dir),
        "elapsed_sec": elapsed,
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "train.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"Fine-tuned checkpoint copied to: {saved_best}")
    log(f"SHA-256: {best_hash}")
    log(f"Done in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
