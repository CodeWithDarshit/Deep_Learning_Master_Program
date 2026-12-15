import unittest

from lectures.day_001.practical_001 import classify_score, weighted_sum


class TestDay001Practical(unittest.TestCase):
    def test_weighted_sum(self):
        self.assertAlmostEqual(
            weighted_sum([1000, 2], [0.5, 0.8], 2.0),
            503.6,
        )

    def test_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            weighted_sum([1, 2], [0.5], 0.0)

    def test_threshold_classification(self):
        self.assertEqual(classify_score(500.0), "High Value Category")
        self.assertEqual(classify_score(499.9), "Low Value Category")


if __name__ == "__main__":
    unittest.main()
