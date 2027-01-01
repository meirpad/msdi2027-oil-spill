import unittest

from src.aggregate_multiseed import summarize


class AggregateTest(unittest.TestCase):
    def test_summarize_uses_sample_standard_deviation(self):
        result = summarize([1.0, 2.0, 3.0])
        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["mean"], 2.0)
        self.assertAlmostEqual(result["sample_sd"], 1.0)
        self.assertEqual(result["min"], 1.0)
        self.assertEqual(result["max"], 3.0)
        self.assertEqual(result["values_by_seed"], [1.0, 2.0, 3.0])

    def test_summarize_single_value_has_zero_sample_sd(self):
        result = summarize([0.5])
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["mean"], 0.5)
        self.assertEqual(result["sample_sd"], 0.0)


if __name__ == "__main__":
    unittest.main()
