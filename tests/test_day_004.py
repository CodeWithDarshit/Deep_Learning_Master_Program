"""Automated tests for DAY 004 calculus practical."""

import importlib.util
from pathlib import Path
import unittest

MODULE_PATH = Path(__file__).resolve().parents[1] / "practicals" / "day-004" / "calculus.py"
SPEC = importlib.util.spec_from_file_location("day004_calculus", MODULE_PATH)
calculus = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(calculus)


class TestDay004Calculus(unittest.TestCase):
    def test_square_value(self):
        self.assertEqual(calculus.square(3), 9)

    def test_cubic_value(self):
        self.assertEqual(calculus.cubic(2), 8)

    def test_derivative_of_square(self):
        self.assertAlmostEqual(calculus.central_difference(calculus.square, 3), 6, places=5)

    def test_derivative_of_cubic(self):
        self.assertAlmostEqual(calculus.central_difference(calculus.cubic, 2), 12, places=4)

    def test_central_difference_rejects_non_positive_step(self):
        with self.assertRaises(ValueError):
            calculus.central_difference(calculus.square, 2, h=0)

    def test_simple_loss(self):
        self.assertAlmostEqual(calculus.simple_loss(0.5, 2, 3), 0.5)

    def test_simple_loss_gradient(self):
        self.assertAlmostEqual(calculus.simple_loss_gradient(0.5, 2, 3), -2.0)

    def test_gradient_descent_update(self):
        self.assertAlmostEqual(calculus.gradient_descent_step(0.5, -2.0, 0.1), 0.7)

    def test_gradient_descent_rejects_non_positive_learning_rate(self):
        with self.assertRaises(ValueError):
            calculus.gradient_descent_step(0.5, 1.0, 0)


if __name__ == "__main__":
    unittest.main()
