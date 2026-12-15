import importlib.util
import unittest
from pathlib import Path


# The practical folder is named "day-002" (with a hyphen), so load the
# Python file by its filesystem path instead of using a dotted package import.
PRACTICAL_PATH = (
    Path(__file__).resolve().parents[1]
    / "practicals"
    / "day-002"
    / "perceptron_xor.py"
)
SPEC = importlib.util.spec_from_file_location("day_002_perceptron_xor", PRACTICAL_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Could not load practical module from: {PRACTICAL_PATH}")

PRACTICAL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PRACTICAL)
Perceptron = PRACTICAL.Perceptron
evaluate = PRACTICAL.evaluate


class TestDay002Perceptron(unittest.TestCase):
    def test_perceptron_learns_and(self):
        samples = [([0, 0], 0), ([0, 1], 0), ([1, 0], 0), ([1, 1], 1)]
        model = Perceptron()
        model.fit(samples)
        self.assertEqual(evaluate(model, samples), 4)

    def test_single_perceptron_does_not_solve_xor(self):
        samples = [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]
        model = Perceptron()
        model.fit(samples)
        self.assertLess(evaluate(model, samples), 4)


if __name__ == "__main__":
    unittest.main()
