"""Offline checks. Optionally verify a converted dataset against its source."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from convert import BLOCK, SHORT_WINDOW, WINDOW, jobs, selection, window_issue
from kinematics import FIELDS, JOINTS, MODEL, pack
from scipy.spatial.transform import Rotation


def reference(joints, camera, arm):
    t = np.array(camera["T_top_optical_from_left_base_m"])
    shift = np.eye(4)
    shift[1, 3] = -arm * camera["spacing_mm"] / 1000
    t = t @ shift
    for angle, (xyz, rpy, axis) in zip(joints, MODEL["joints_xyz_rpy_axis"]):
        u = np.eye(4)
        u[:3, 3] = xyz
        u[:3, :3] = (
            Rotation.from_euler("xyz", rpy) * Rotation.from_rotvec(angle * np.array(axis))
        ).as_matrix()
        t = t @ u
    t[:3, 3] += t[:3, 2] * MODEL["tcp_z_m"]
    return t


class TestConversion(unittest.TestCase):
    def test_window_length(self):
        for length in (23, 25, 26, 27, 28, 31, 32):
            self.assertEqual(window_issue(0, length, length), SHORT_WINDOW)
        self.assertEqual(window_issue(100, 132, 500), SHORT_WINDOW)
        self.assertIsNone(window_issue(100, 133, 500))
        self.assertEqual(window_issue(20, 40, 39), "invalid_window")

    def test_snapshot(self):
        rows, cameras = selection()
        self.assertEqual(sum(int(v["length"]) for v in rows.values()), 73637929)
        self.assertEqual(list(selection([8, 0])[0]), [0, 8])
        with self.assertRaises(ValueError):
            selection([next(i for i in range(32234) if i not in rows)])
        for c in cameras.values():
            r = np.array(c["T_top_optical_from_left_base_m"])[:3, :3]
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-9)
            self.assertAlmostEqual(np.linalg.det(r), 1)
            self.assertEqual(c["resolution"], [640, 360])

    def test_publisher_id(self):
        rows, _ = selection([7133])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "meta").mkdir()
            ep = {
                "episode_index": 7133,
                "source_episode_id": 7134,
                "length": 3348,
                "tasks": ["Pack container"],
            }
            for name in ("meta/episodes.jsonl", WINDOW, "episode-qc.jsonl"):
                (root / name).write_text(json.dumps(ep))
            [job] = list(jobs(root, rows))
            self.assertEqual(job[3]["episode_index"], 7133)
            self.assertEqual(job[4]["source_episode_id"], 7134)
            (root / WINDOW).write_text(json.dumps({**ep, "source_episode_id": 7133}))
            with self.assertRaises(ValueError):
                list(jobs(root, rows))

    def test_kinematics(self):
        s, a = np.random.default_rng(7).uniform(-2, 2, (2, 9, 55))
        s[:, 28:30] = [0, 1]
        a[:, 28:30] = [1, 0]
        s[1] = s[0]
        s[1, 28:30] = [1, 0]
        continuous = np.ones(8, bool)
        continuous[4] = False
        for c in selection()[1].values():
            out = pack([s, a, np.ones_like(s), np.ones_like(s)], c, continuous)
            state, action, sm, am = [out[k] for k in FIELDS]
            np.testing.assert_array_equal(state[0, 14:28], state[1, 14:28])
            for arm in range(2):
                tcp = 14 + 7 * arm
                t = reference(s[3, arm * 7 : arm * 7 + 6], c, arm)
                np.testing.assert_allclose(state[3, tcp : tcp + 3], t[:3, 3], atol=2e-7)
                q = state[:, tcp + 3 : tcp + 7]
                np.testing.assert_allclose(Rotation.from_quat(q[3]).as_matrix(), t[:3, :3], atol=4e-7)
                self.assertTrue(((q[1:] * q[:-1]).sum(1) >= 0).all())
            self.assertTrue(np.all(action[4, 14:28] == 0) and not am[4, 14:28].any())
            np.testing.assert_array_equal(action[-1, 14:28], state[-1, 14:28])
            np.testing.assert_array_equal(action[:4, 14:28], state[1:5, 14:28])
            for before, after in ((s, state), (a, action)):
                keep = np.r_[JOINTS, 28:30]
                np.testing.assert_array_equal(before[:, keep].astype("f"), after[:, keep])
            for arr in (state, action, sm, am):
                self.assertFalse(arr[:, np.r_[6, 13, 30:55]].any())


def verify(out):
    src = Path(json.loads((out / "summary.json").read_text())["source"])
    rows, cameras = selection()
    root = out / "yam"
    assert (root / "videos").is_symlink() and (root / "videos").resolve() == (src / "videos").resolve()
    assert not list(out.glob("action_*.yaml"))
    assert (root / "meta/causal_action_stats.json").is_file()
    windows = {v["episode_index"]: v for v in map(json.loads, (root / WINDOW).open())}
    valid, offset = [], 0
    for m in map(json.loads, (out / "episode_mapping.jsonl").open()):
        i = m["episode_index"]
        assert i == m["source_episode_index"] and m["camera_class"] == rows[i]["class"]
        if m["train"]:
            lo, hi = windows[i]["window"]
            assert hi - lo > BLOCK
            valid.append(i)
        b = pq.read_table(root / m["data_path"])
        assert len(b) == int(rows[i]["length"])
        np.testing.assert_array_equal(b["index"].to_numpy(), np.arange(offset, offset + len(b)))
        offset += len(b)
        assert windows[i]["source_episode_id"] == m["source_episode_id"]
        assert windows[i]["data_path"] == m["data_path"] and windows[i]["row_group"] == 0
        with pq.ParquetFile(src / m["source_data_path"]) as f:
            raw = f.read_row_group(m["source_row_group"])
            raw = raw.filter(raw["episode_index"].to_numpy() == i)
        for k in ("frame_index", "episode_index", "task_index", "subtask_index", "timestamp"):
            assert b[k].equals(raw[k])
        for k in FIELDS:
            keep = np.r_[JOINTS, 28:30]
            a, v = [x[k].combine_chunks().flatten().to_numpy().reshape(-1, 55) for x in (raw, b)]
            np.testing.assert_allclose(a[:, keep], v[:, keep], atol=1e-6)
        state, action = [b[k].combine_chunks().flatten().to_numpy().reshape(-1, 55) for k in FIELDS[:2]]
        np.testing.assert_array_equal(action[-1, 14:28], state[-1, 14:28])
        if m["train"]:
            np.testing.assert_array_equal(action[:-1, 14:28], state[1:, 14:28])
            for j in (0, len(b) // 2, len(b) - 1):
                for arm in (0, 1):
                    t = reference(state[j, 7 * arm : 7 * arm + 6], cameras[m["camera_class"]], arm)
                    np.testing.assert_allclose(
                        t[:3, 3], state[j, 14 + 7 * arm : 17 + 7 * arm], atol=2e-7
                    )
    [entry] = json.loads((out / "train.json").read_text())
    assert Path(entry["lerobot_path"]).resolve() == root.resolve() and entry["episodes"] == valid
    print("Verified", len(windows), "episodes,", offset, "frames")


if __name__ == "__main__":
    if len(sys.argv) == 2 and Path(sys.argv[1]).is_dir():
        verify(Path(sys.argv[1]).resolve())
    else:
        unittest.main()
