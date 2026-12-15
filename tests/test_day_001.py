import importlib.util
import unittest
from pathlib import Path

PRACTICAL_PATH = (
    Path(__file__).resolve().parents[1]
    / "practicals"
    / "day-001"
    / "practical_001.py"
)

spec = importlib.util.spec_from_file_location("day_001_practical", PRACTICAL_PATH)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load practical module from {PRACTICAL_PATH}")

practical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practical)

class TestDay001Practical(unittest.TestCase):
    def test_weighted_sum(self):
        self.assertAlmostEqual(
            practical.weighted_sum([1000, 2], [0.5, 0.8], 2.0),
            503.6,
        )

    def test_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            practical.weighted_sum([1, 2], [0.5], 0.0)

    def test_threshold_classification(self):
        self.assertEqual(
            practical.classify_score(500.0), "High Value Category"
        )
        self.assertEqual(
            practical.classify_score(499.9), "Low Value Category"
        )

if __name__ == "__main__":
    unittest.main()
