import unittest

from src.analyze_controlled_pilot import exact_mcnemar


class AnalysisTest(unittest.TestCase):
    def test_mcnemar_no_discordant_pairs(self):
        self.assertEqual(exact_mcnemar(0, 0), 1.0)

    def test_mcnemar_known_exact_values(self):
        self.assertAlmostEqual(exact_mcnemar(5, 0), 0.0625)
        self.assertAlmostEqual(exact_mcnemar(10, 0), 0.001953125)
        self.assertEqual(exact_mcnemar(1, 1), 1.0)

    def test_mcnemar_is_symmetric(self):
        self.assertAlmostEqual(exact_mcnemar(7, 2), exact_mcnemar(2, 7))


if __name__ == "__main__":
    unittest.main()
