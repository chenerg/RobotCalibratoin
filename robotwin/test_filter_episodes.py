import unittest

import numpy as np

from filter_episodes import flagged_transitions


class FilterTest(unittest.TestCase):
    def setUp(self):
        self.s = np.zeros((4, 55))
        self.s[:, [20, 27]] = 1

    def test_translation_threshold_and_both_arms(self):
        self.s[1:, 14] = 0.05
        self.s[2:, 15] = 0.051
        self.s[3, 23] = -0.06
        self.assertEqual(flagged_transitions(self.s).tolist(), [1, 2])

    def test_rotation_normalization_and_sign(self):
        self.s[1:, 27] = -2
        for i, start, angle in [(2, 24, 11), (3, 24, 24), (1, 17, 13)]:
            theta = np.radians(angle / 2)
            self.s[i:, start:start + 4] = [np.sin(theta), 0, 0, np.cos(theta)]
        self.assertEqual(flagged_transitions(self.s).tolist(), [0, 2])
        self.assertEqual(flagged_transitions(self.s, degrees=14).tolist(), [])

    def test_single_frame_and_invalid_data(self):
        self.assertEqual(flagged_transitions(self.s[:1]).size, 0)
        for bad in [0, np.nan, np.inf]:
            self.s[1, 20] = bad
            with self.assertRaises(ValueError):
                flagged_transitions(self.s)


if __name__ == "__main__":
    unittest.main()
