"""Assistant-authored automated tests for DAY 005.

The learner writes practicals/day_005/chain_rule.py and runs these tests.
"""
import unittest

from practicals.day_005.chain_rule import forward_pass, chain_rule_derivative


class TestDay005(unittest.TestCase):
    def test_forward_pass_at_zero(self):
        self.assertEqual(forward_pass(0), (0, 2, 4))

    def test_forward_pass_at_two(self):
        self.assertEqual(forward_pass(2), (6, 8, 64))

    def test_forward_pass_at_negative_one(self):
        self.assertEqual(forward_pass(-1), (-3, -1, 1))

    def test_chain_rule_derivative_at_zero(self):
        self.assertEqual(chain_rule_derivative(0), 12)

    def test_chain_rule_derivative_at_two(self):
        self.assertEqual(chain_rule_derivative(2), 60)

    def test_chain_rule_derivative_at_negative_one(self):
        self.assertEqual(chain_rule_derivative(-1), 0)


if __name__ == "__main__":
    unittest.main()
