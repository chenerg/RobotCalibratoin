"""Check full-episode sampling and stable per-task random selection."""

import unittest

from sample_tcp import choose_tasks, samples


class TaskSampling(unittest.TestCase):
    def test_midpoints(self):
        self.assertEqual(samples(0, 3405, 5), [340, 1021, 1702, 2383, 3064])
        self.assertEqual(samples(0, 100, 5), [10, 30, 50, 70, 90])
        self.assertEqual(samples(0, 4, 5), [0, 1, 2, 3])

    def test_tasks(self):
        rows = {2: [{"episode_index": 6}], 1: [{"episode_index": 4}, {"episode_index": 3}]}
        a = list(choose_tasks(rows, 20261220))
        b = list(choose_tasks({1: rows[1][::-1], 2: rows[2]}, 20261220))
        self.assertEqual(a, b)
        self.assertEqual(len(a), 2)
        self.assertIn(a[0][0], rows[1])
        self.assertEqual(a[1][0], rows[2][0])


if __name__ == "__main__":
    unittest.main()
