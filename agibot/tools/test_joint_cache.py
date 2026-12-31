"""Small local regression tests. No OBS, standard_v3 mount or videos needed."""
import argparse
from pathlib import Path
import tarfile
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from joint_cache import trajectories


class JointCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = argparse.Namespace(task=357, cache_dir=root/"cache", joints=None, legacy_cache=None,
                                       source=root/"standard", joint_source=str(root/"observations"))
        self.raw = root/"observations/task_357/data/chunk-000/episode_000023.parquet"
        self.raw.parent.mkdir(parents=True)
        self.cache = root/"cache/357.npz"
        src = self.args.source/"task_357"
        src.mkdir(parents=True)
        self.records = {23: dict(frames=4)}
        self.index = {23: dict(data_path="input.parquet", row_group=0, source_episode_id=23)}
        state = np.arange(4*55, dtype=np.float32).reshape(4, 55)
        pq.write_table(pa.table({"episode_index": [23]*4, "source.state_unified":
                        pa.FixedSizeListArray.from_arrays(pa.array(state.ravel()), 55)}), src/"input.parquet")
        self.obs = {"episode_index": [23]*4, "frame_index": list(range(4))}
        for key, v in dict(joint=state[:, :14], effector=state[:, 28:30], head=state[:, :2]).items():
            self.obs[f"observation.states.{key}.position"] = v.tolist()

    def fetch(self):
        return trajectories(self.args, self.records, self.index)

    def test_canonical_preferred_over_outer_task(self):
        task = self.args.source / "task_357"
        canonical = task / "canonical_55d"
        canonical.mkdir()
        (task / "input.parquet").rename(canonical / "input.parquet")
        (task / "input.parquet").write_bytes(b"wrong layout")
        pq.write_table(pa.table(self.obs), self.raw)
        data, _, _ = self.fetch()
        self.assertEqual(data[23].shape, (4, 2))

    def test_cache_repair_then_offline(self):
        self.cache.parent.mkdir()
        self.cache.write_bytes(b"invalid")
        pq.write_table(pa.table(self.obs), self.raw)
        data, audit, path = self.fetch()
        self.assertEqual(path, self.cache)
        self.assertEqual(data[23].shape, (4, 2))
        with np.load(path, allow_pickle=False) as cache:
            np.testing.assert_array_equal(cache["q"], data[23])
        self.assertEqual(audit[23]["reasons"], [])
        self.raw.unlink()
        cached, again, _ = self.fetch()
        np.testing.assert_array_equal(cached[23], data[23])
        self.assertEqual(again, audit)

    def test_legacy_cache_only_requires_valid_head_angles(self):
        self.cache.parent.mkdir()
        head = np.arange(8, dtype=np.float32).reshape(4, 2)
        q = np.column_stack((head, np.full((4, 2), np.nan)))
        np.savez(self.cache, keys=[[23, 4]], q=q, errors="[]")
        cached, _, _ = self.fetch()
        np.testing.assert_array_equal(cached[23], head)

    def test_invalid_head_never_published(self):
        self.obs["observation.states.head.position"][0][1] = np.nan
        pq.write_table(pa.table(self.obs), self.raw)
        with self.assertRaisesRegex(ValueError, "Invalid head states"):
            self.fetch()
        self.assertFalse(self.cache.exists())

    def test_tar_and_break(self):
        self.obs["frame_index"] = [0, 1, 0, 1]
        self.obs["episode_index"] = [23, 23, 24, 24]
        pq.write_table(pa.table(self.obs), self.raw)
        base = Path(self.args.joint_source)
        with tarfile.open(base/"task_357.tar.gz", "w:gz") as tar:
            tar.add(self.raw, arcname=str(self.raw.relative_to(base)))
        self.raw.unlink()
        _, audit, _ = self.fetch()
        self.assertEqual(audit[23]["breaks"], [1])
        self.assertEqual(audit[23]["reasons"], ["mixed_source_episodes"])

    def test_wrong_gripper_never_published(self):
        self.obs["observation.states.effector.position"][1][0] = 0
        pq.write_table(pa.table(self.obs), self.raw)
        with self.assertRaisesRegex(ValueError, "Arm/gripper mismatch"):
            self.fetch()
        self.assertFalse(self.cache.exists())


if __name__ == "__main__":
    unittest.main()
