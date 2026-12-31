import unittest

import numpy as np

from src.metrics import (
    binary_metrics,
    detection_metrics,
    instances_to_mask,
    metrics_from_counts,
    polygons_to_mask,
)


class MetricsTest(unittest.TestCase):
    def test_polygons_to_mask(self):
        mask = polygons_to_mask(
            ["0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8"],
            height=10,
            width=10,
        )
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(set(np.unique(mask)), {0, 1})
        self.assertEqual(mask[5, 5], 1)
        self.assertEqual(mask[0, 0], 0)
        self.assertEqual(int(mask.sum()), 49)

    def test_ignores_other_classes(self):
        mask = polygons_to_mask(
            ["1 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8"],
            height=10,
            width=10,
            class_id=0,
        )
        self.assertEqual(int(mask.sum()), 0)

    def test_both_empty_is_perfect(self):
        m = binary_metrics(np.zeros((4, 4)), np.zeros((4, 4)))
        self.assertEqual(m["dice"], 1.0)
        self.assertEqual(m["iou"], 1.0)

    def test_one_empty_is_zero(self):
        pred = np.zeros((4, 4), dtype=np.uint8)
        gt = np.zeros((4, 4), dtype=np.uint8)
        gt[0, 0] = 1
        m = binary_metrics(pred, gt)
        self.assertEqual(m["dice"], 0.0)
        self.assertEqual(m["iou"], 0.0)

    def test_known_counts(self):
        pred = np.array([[1, 1], [0, 0]], dtype=np.uint8)
        gt = np.array([[1, 0], [1, 0]], dtype=np.uint8)
        m = binary_metrics(pred, gt)
        self.assertAlmostEqual(m["dice"], 0.5)
        self.assertAlmostEqual(m["iou"], 1 / 3)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1, 1, 1))

    def test_pooled_metrics(self):
        pooled = metrics_from_counts(tp=2, fp=1, fn=1)
        self.assertAlmostEqual(pooled["dice"], 4 / 6)
        self.assertAlmostEqual(pooled["iou"], 2 / 4)

    def test_detection_metrics(self):
        m = detection_metrics(tp=2, fp=1, fn=1)
        self.assertAlmostEqual(m["precision"], 2 / 3)
        self.assertAlmostEqual(m["recall"], 2 / 3)
        self.assertAlmostEqual(m["f1"], 2 / 3)

    def test_instances_are_unioned(self):
        data = np.zeros((2, 8, 8), dtype=np.float32)
        data[0, 1:3, 1:3] = 1
        data[1, 5:7, 5:7] = 1
        mask = instances_to_mask(data, 8, 8)
        self.assertEqual(mask[2, 2], 1)
        self.assertEqual(mask[6, 6], 1)
        self.assertEqual(int(mask.sum()), 8)

    def test_instances_are_resized(self):
        data = np.ones((1, 4, 4), dtype=np.float32)
        mask = instances_to_mask(data, 8, 8)
        self.assertEqual(mask.shape, (8, 8))
        self.assertEqual(int(mask.sum()), 64)

    def test_none_instances_is_empty(self):
        mask = instances_to_mask(None, 8, 8)
        self.assertEqual(int(mask.sum()), 0)


if __name__ == "__main__":
    unittest.main()
