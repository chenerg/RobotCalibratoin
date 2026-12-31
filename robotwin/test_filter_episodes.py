import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from filter_episodes import (directional_turn, discover_datasets, episode_hits,
                             flagged_transitions, has_full_turn, large_loop, scan)


class DiscoveryTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def dataset(self, name):
        path = self.root / name
        (path / "meta").mkdir(parents=True)
        (path / "meta/info.json").write_text("{}")
        return path

    def test_direct_children_and_mixed_layout(self):
        second = self.dataset("task_b")
        first = self.dataset("task_a")
        self.assertEqual(discover_datasets(self.root), [first, second])
        randomized = self.dataset("RoboTwin__test/randomized")
        clean = self.dataset("RoboTwin__test/clean")
        self.assertEqual(discover_datasets(self.root), [clean, randomized, first, second])

    def test_root_and_unrelated_directories(self):
        (self.root / "logs").mkdir()
        self.assertEqual(discover_datasets(self.root), [])
        dataset = self.dataset("custom")
        self.dataset("custom/nested")
        self.assertEqual(discover_datasets(dataset), [dataset])
        self.assertEqual(discover_datasets(self.root), [dataset])


class ScanTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "meta").mkdir()
        info = dict(fps=30, total_episodes=2, total_frames=10, splits={"train": "0:2"})
        (self.root / "meta/info.json").write_text(json.dumps(info))
        self.write("meta/episodes", dict(episode_index=[0, 1], length=[5, 5]))
        self.obs = np.zeros((10, 14))
        self.obs[5:, 7] = np.radians([0, 95, 190, 285, 380])
        self.state = np.zeros((10, 55))
        self.mask = np.zeros_like(self.state)
        self.mask[:, np.r_[0:6, 7:13, 28:30]] = 1

    def write(self, folder, columns):
        import pyarrow as pa
        import pyarrow.parquet as pq

        chunk = self.root / folder / "chunk-000"
        chunk.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns), chunk / "file-000.parquet")

    def run_scan(self, **columns):
        columns["observation.state"] = self.obs.tolist()
        columns.update(episode_index=[0]*5 + [1]*5, frame_index=list(range(5))*2)
        self.write("data", columns)
        return scan(self.root, 5, 12)

    def test_joint_only_layouts(self):
        for columns in ({}, dict(state_unified=self.state.tolist()),
                        dict(state_unified=self.state.tolist(), mask_state=self.mask.tolist())):
            with self.subTest(fields=list(columns)):
                kept, excluded = self.run_scan(**columns)
                self.assertEqual(kept["episodes"], [0])
                self.assertEqual([e["episode_index"] for e in excluded], [1])
                self.assertEqual([h["rule"] for h in excluded[0]["hits"]], ["R1", "R2", "R3", "R4"])

    def test_mixed_episodes_and_invalid_pose(self):
        self.mask[:5, 14:28] = 1
        with self.assertRaisesRegex(ValueError, "zero quaternion"):
            self.run_scan(state_unified=self.state.tolist(), mask_state=self.mask.tolist())
        self.state[:5, [20, 27]] = 1
        self.state[1:5, 14] = .06
        _, excluded = self.run_scan(state_unified=self.state.tolist(), mask_state=self.mask.tolist())
        self.assertEqual([[h["rule"] for h in e["hits"]] for e in excluded], [["R1"], ["R1", "R2", "R3", "R4"]])
        self.mask[0, 14] = 0
        with self.assertRaisesRegex(ValueError, "mask"):
            self.run_scan(state_unified=self.state.tolist(), mask_state=self.mask.tolist())

    def test_invalid_joint_only_data(self):
        self.obs[3, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite joint"):
            self.run_scan()


class JointRangeTest(unittest.TestCase):
    def test_full_turn_in_either_direction(self):
        for joint in (*range(6), *range(7, 13)):
            with self.subTest(joint=joint):
                state = np.zeros((5, 14))
                state[:, joint] = np.radians([0, 90, -180, -90, 0])
                self.assertFalse(has_full_turn(state[:-1]))
                self.assertTrue(has_full_turn(state))
                self.assertTrue(has_full_turn(-state))

    def test_reversal_and_grippers(self):
        state = np.zeros((6, 14))
        state[:, [6, 13]] = np.arange(6)[:, None] * 2
        state[:, 0] = np.radians([0, 100, 50, 170, 290, 365])
        self.assertFalse(has_full_turn(state[:-1]))
        self.assertTrue(has_full_turn(state))

    def test_back_and_forth_and_wrap_boundary(self):
        state = np.zeros((5, 14))
        state[:, 12] = np.radians([170, -170, -20, -170, 170])
        state[:, 5] = np.radians([0, 120, 0, 120, 0])
        self.assertFalse(has_full_turn(state))

    def test_invalid_observations(self):
        for state in (np.zeros((0, 14)), np.zeros((2, 13)), np.full((2, 14), np.nan)):
            with self.assertRaises(ValueError):
                has_full_turn(state)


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


class MotionTest(unittest.TestCase):
    def test_turn_limits_and_reversal(self):
        self.assertIsNone(directional_turn(np.linspace(0, 300, 122)))
        self.assertIsNone(directional_turn(np.linspace(0, 299, 121)))
        self.assertIsNone(directional_turn(np.array([0, 100, 60, 180, 300])))
        x = np.r_[np.zeros(10), np.linspace(0, -300, 121)]
        self.assertEqual(directional_turn(x),
                         dict(start=10, end=130, net_deg=-300, consistency=1))

    def test_fk_base_link6(self):
        obs = np.zeros((2, 14))
        obs[1, 7] = np.pi / 2
        hits = episode_hits(None, obs)
        self.assertEqual([(h["arm"], h["rule"]) for h in hits], [("right", "R1"), ("right", "R2")])
        # Link 6 is about 10.57 cm from the waist axis at zero angles.
        self.assertAlmostEqual(hits[0]["distance_cm"], 14.95, delta=.01)
        self.assertAlmostEqual(hits[1]["angle_deg"], 90)

    def test_fk_loop_and_gripper(self):
        obs = np.zeros((101, 14))
        obs[:, 2] = np.pi / 2  # ~30 cm radius around the waist axis
        obs[:, 0] = np.radians(np.linspace(0, 310, len(obs)))
        self.assertEqual([h["rule"] for h in episode_hits(None, obs)], ["R4", "R5"])
        obs[50:, 6] = 1
        self.assertEqual([h["rule"] for h in episode_hits(None, obs)], ["R4"])

    def test_joint_selection_and_wrap(self):
        state = np.zeros((101, 30))
        state[:, [20, 27]] = 1
        obs = np.zeros((101, 14))
        x = np.linspace(0, 320, 101)
        obs[:] = np.radians((x[:, None] + 180) % 360 - 180)
        hits = episode_hits(state, obs)
        self.assertEqual([(h["rule"], h["arm"], h["joint"]) for h in hits],
                         [("R4", arm, j) for arm in ("left", "right") for j in (1, 4, 6)])

    def setUp(self):
        self.base = np.linspace(0, 200, 101)
        theta = np.radians(np.linspace(0, 300, 101))
        self.pos = 20 * np.column_stack((np.cos(theta), np.zeros(101), np.sin(theta)))
        self.grip = np.zeros(101)

    def test_loop_requires_same_window_and_gripper_state(self):
        hit = large_loop(self.pos, self.grip, -self.base)
        self.assertAlmostEqual(hit["sweep_deg"], 300, delta=0.01)
        self.assertAlmostEqual(hit["base_deg"], -200)
        self.assertIsNone(large_loop(self.pos, self.grip, self.base * .89))
        self.assertIsNone(large_loop(self.pos * .5, self.grip, self.base))
        self.assertIsNone(large_loop(self.pos, self.grip, np.r_[0, np.full(100, 179)]))
        self.grip[50:] = 1
        self.assertIsNone(large_loop(self.pos, self.grip, self.base))

    def test_base_motion_outside_arc(self):
        pos = np.vstack((self.pos, np.tile(self.pos[-1], (100, 1))))
        base = np.r_[np.zeros(100), self.base]
        self.assertIsNone(large_loop(pos, np.zeros(len(base)), base))

    def test_evidence_for_all_rules(self):
        state = np.zeros((101, 30))
        state[:, [20, 27]] = 1
        state[1:, 14] = .06
        state[1:, 17:21] = [0, 1, 0, 0]
        state[:, 21:24] = self.pos / 100
        obs = np.zeros((101, 14))
        obs[:, 7] = np.radians(self.base * 2)
        hits = episode_hits(state, obs)
        self.assertEqual([h["rule"] for h in hits], ["R1", "R2", "R3", "R4", "R5"])
        self.assertEqual([h["arm"] for h in hits], ["left"] * 2 + ["right"] * 3)
        self.assertEqual(hits[-1]["end"], 100)
        self.assertEqual(hits[0]["distance_cm"], 6)


if __name__ == "__main__":
    unittest.main()
