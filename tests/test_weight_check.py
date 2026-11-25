"""Tests for the net food weight decision."""

import unittest

from src.weight_check import check_weight, load_standards


class WeightCheckTests(unittest.TestCase):
    def test_confirmed_standards(self):
        settings = load_standards()
        self.assertTrue(settings['confirmed'])
        self.assertEqual((settings['min_g'], settings['target_g'], settings['max_g']), (55, 60, 70))

    def test_boundaries_and_outside_range(self):
        for weight, expected in ((54.0, "UNDERWEIGHT"), (55.0, "WITHIN RANGE"),
                                 (60.0, "WITHIN RANGE"), (70.0, "WITHIN RANGE"),
                                 (68.0, "WITHIN RANGE"), (70.01, "OVERWEIGHT"),
                                 (54.99, "UNDERWEIGHT"),
                                 (71.0, "OVERWEIGHT")):
            with self.subTest(weight=weight):
                self.assertEqual(check_weight(weight), expected)

    def test_invalid_inputs(self):
        for value in (0, -1, float("nan"), float("inf"), "60.0", None, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    check_weight(value)


if __name__ == "__main__":
    unittest.main()
