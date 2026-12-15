import unittest

from practicals.day_002.perceptron_xor import Perceptron, evaluate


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
