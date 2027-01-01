import shutil
import unittest
from pathlib import Path
import random

from src.prepare_hardneg_pilot import (
    copy_negative,
    ensure_positive_pairs,
    find_dartis_no_oil_dirs,
    find_osd_class0_dirs,
    label_is_positive,
    select_negative_splits,
)

TEST_TMP_ROOT = Path(__file__).resolve().parent.parent / ".tmp" / "test_hardneg"


class HardNegativePrepareTest(unittest.TestCase):
    def setUp(self):
        self.root = TEST_TMP_ROOT / self._testMethodName
        if self.root.exists():
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_positive_label_requires_class_zero_polygon(self):
        root = self.root
        valid = root / "valid.txt"
        valid.write_text("0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n", encoding="utf-8")
        other_class = root / "other.txt"
        other_class.write_text("1 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n", encoding="utf-8")
        empty = root / "empty.txt"
        empty.write_text("", encoding="utf-8")
        self.assertTrue(label_is_positive(valid))
        self.assertFalse(label_is_positive(other_class))
        self.assertFalse(label_is_positive(empty))

    def test_osd_class_zero_detection_never_uses_class_one(self):
        root = self.root
        class0 = root / "dataset" / "Class_0"
        class1 = root / "dataset" / "Class_1"
        class0.mkdir(parents=True)
        class1.mkdir(parents=True)
        (class0 / "negative.jpg").write_bytes(b"fake")
        (class1 / "oil.jpg").write_bytes(b"fake")
        found = find_osd_class0_dirs(root)
        self.assertEqual(found, [class0.resolve()])

    def test_dartis_detection_requires_no_oil_directory(self):
        root = self.root
        no_oil = root / "DARTIS" / "no_oil" / "coast"
        oil = root / "DARTIS" / "oil" / "coast"
        no_oil.mkdir(parents=True)
        oil.mkdir(parents=True)
        (no_oil / "negative.jpg").write_bytes(b"fake")
        (oil / "positive.jpg").write_bytes(b"fake")
        found = find_dartis_no_oil_dirs(root)
        self.assertEqual(found, [no_oil.parent.resolve()])

    def test_negative_copy_writes_empty_label_to_train_and_holdout(self):
        root = self.root
        out_dir = root / "pilot"
        for split in ("train", "val"):
            (out_dir / "images" / split).mkdir(parents=True)
            (out_dir / "labels" / split).mkdir(parents=True)
        (out_dir / "lookalike_test" / "images").mkdir(parents=True)
        (out_dir / "lookalike_test" / "labels").mkdir(parents=True)
        image = root / "negative.jpg"
        image.write_bytes(b"fake")

        train_entry = copy_negative(image, 1, "kaggle", "train", out_dir)
        holdout_entry = copy_negative(image, 1, "kaggle", "holdout", out_dir)

        self.assertEqual(train_entry["image"], "images/train/neg_kaggle_train_00001.jpg")
        self.assertEqual(train_entry["label"], "labels/train/neg_kaggle_train_00001.txt")
        self.assertEqual(holdout_entry["image"], "lookalike_test/images/neg_kaggle_holdout_00001.jpg")
        self.assertEqual(holdout_entry["label"], "lookalike_test/labels/neg_kaggle_holdout_00001.txt")
        self.assertEqual((out_dir / train_entry["label"]).read_text(encoding="utf-8"), "")
        self.assertEqual((out_dir / holdout_entry["label"]).read_text(encoding="utf-8"), "")

    def test_holdout_is_identical_for_control_and_treatment(self):
        images = [Path(f"image_{index:03d}.jpg") for index in range(20)]
        train_a, holdout_a = select_negative_splits(images, n_train_neg=0, n_test_neg=8, seed=43)
        train_b, holdout_b = select_negative_splits(images, n_train_neg=5, n_test_neg=8, seed=43)
        self.assertEqual(train_a, [])
        self.assertEqual(len(train_b), 5)
        self.assertEqual(holdout_a, holdout_b)
        self.assertTrue(set(train_b).isdisjoint(set(holdout_b)))

    def test_include_empty_labels_keeps_background_images(self):
        root = self.root / "dataset"
        (root / "train" / "images").mkdir(parents=True)
        (root / "train" / "labels").mkdir(parents=True)
        for name in ("with_oil.png", "background.png"):
            (root / "train" / "images" / name).write_bytes(b"")
        (root / "train" / "labels" / "with_oil.txt").write_text(
            "0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n", encoding="utf-8"
        )
        (root / "train" / "labels" / "background.txt").write_text("", encoding="utf-8")

        pairs, stats = ensure_positive_pairs(
            root, "train", count=2, rng=random.Random(42), log=lambda message: None, include_empty=True
        )
        self.assertEqual(len(pairs), 2)
        self.assertEqual(stats["selected_with_polygon"], 1)
        self.assertEqual(stats["selected_empty_label"], 1)

        positives_only, positive_stats = ensure_positive_pairs(
            root, "train", count=1, rng=random.Random(42), log=lambda message: None, include_empty=False
        )
        self.assertEqual(len(positives_only), 1)
        self.assertEqual(positive_stats["selected_with_polygon"], 1)
        self.assertEqual(positive_stats["selected_empty_label"], 0)


if __name__ == "__main__":
    unittest.main()
