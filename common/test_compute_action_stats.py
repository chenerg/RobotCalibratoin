"""Exercise exact statistics on a small YAM-style training window."""

from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .compute_action_stats import BinnedColumn, ROTATIONS, append_actions, summarize, unit
else:
    from compute_action_stats import BinnedColumn, ROTATIONS, append_actions, summarize, unit


class StatisticsTest(unittest.TestCase):
    def test_exact_bins(self):
        rng = np.random.default_rng(73)
        cases = [
            [3.5], [-1.0, 5.0], [-0.0, 0.0, -1e-45, 1e-45],
            np.full(101, -4.5), np.arange(-50, 51), np.arange(100),
            np.repeat([-1e8, -3, 0, 0.25, 3e7], [1, 2, 100, 2, 1]),
            rng.uniform(-1e-12, 1e-12, 10007),
            rng.normal(size=600017),
            rng.uniform(1, 1.0001, 13000),
        ]
        with ThreadPoolExecutor(3) as pool:
            for values in cases:
                x = np.asarray(values, dtype=np.float32)
                with self.subTest(n=len(x)):
                    column = BinnedColumn(pool)
                    for chunk in np.array_split(x, 7):
                        column.extend(chunk.data.cast("B"))
                    column.begin_second_pass()
                    self.assertLessEqual(len(column.fine), 4)
                    column.extend(x.data.cast("B"))
                    actual = summarize(column, 0)
                    expected = summarize(bytearray(x.tobytes()), 0)
                    self.assertEqual(actual[:4], expected[:4])
                    self.assertEqual(actual[6:], expected[6:])
                    np.testing.assert_allclose(actual[4:6], expected[4:6], rtol=1e-13, atol=1e-16)

    def test_changed_bucket_rejected(self):
        with ThreadPoolExecutor(1) as pool:
            col = BinnedColumn(pool)
            col.extend(np.ones(100, dtype="f").tobytes())
            col.begin_second_pass()
            col.extend(np.zeros(100, dtype="f").tobytes())
            with self.assertRaisesRegex(ValueError, "bucket counts"):
                summarize(col, 0)

    def test_two_pass_matches_ram_and_scratch(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "yam"
            for path in ("meta", "data/chunk-000", "scratch"):
                (root / path).mkdir(parents=True)
            n = 160
            values = np.random.default_rng(42).normal(size=(n, 55)).astype("f")
            mask = np.zeros_like(values, dtype=bool)
            mask[:, np.r_[0:6, 7:13, 14:30]] = True
            table = pa.table(dict(
                episode_index=np.zeros(n, dtype=int), frame_index=np.arange(n),
                state_unified=list(values), action_unified=list(values[::-1]),
                mask_state=list(mask), mask_action=list(mask),
            ))
            pq.write_table(table, root / "data/chunk-000/data.parquet")
            (root / "meta/info.json").write_text(json.dumps(dict(total_frames=n, total_episodes=1)))
            (root / "meta/unified_train_index.jsonl").write_text(json.dumps(dict(episode_index=0, window=[5, 150])))
            (root.parent / "train.json").write_text(json.dumps([dict(lerobot_path=str(root), episodes=[0])]))
            cmd = [sys.executable, str(Path(__file__).with_name("compute_action_stats.py")),
                   str(root.parent / "train.json"), "--episode-window-index", "meta/unified_train_index.jsonl"]
            output = root / "meta/causal_action_stats.json"
            subprocess.check_output(cmd + ["--in-memory"])
            expected = output.read_bytes()
            self.assertEqual(json.loads(expected)["action"]["count"], [(150 - 5 - 32) * 32])
            output.unlink()
            convert = Path(__file__).resolve().parents[1] / "yam/tools/convert.py"
            resume = [sys.executable, str(convert), "--stats-only", "--out", temp, "--quantile-workers", "2"]
            log = subprocess.check_output(resume, text=True)
            self.assertIn("pass=1/2 coarse", log)
            self.assertIn("pass=2/2 fine", log)
            self.assertEqual(output.read_bytes(), expected)
            output.unlink()
            resume.extend(["--scratch-dir", str(root / "scratch")])
            log = subprocess.check_output(resume, text=True)
            self.assertIn("frames=160/160", log)
            self.assertIn("quantiles action channels=28/28", log)
            self.assertEqual(output.read_bytes(), expected)
            self.assertFalse(list((root / "scratch").iterdir()))
            self.assertIn("reused", subprocess.check_output(resume, text=True))

    def test_sparse_and_contiguous_windows_match_dense_encoding(self):
        rng = np.random.default_rng(42)
        x, y = rng.normal(size=(2, 2100, 55)).astype("f")
        x[0, 17:21] = [0, 0, 0, 1]
        y[0, 17:21] = [-1, 0, 0, 0]
        mask = np.arange(55) < 51
        for ids in (np.arange(2050), np.array([0, 4, 7, 31])):
            columns = [bytearray() for _ in range(55)]
            append_actions(columns, x, y, mask, ids, 3)
            targets = y[ids[:, None] + np.arange(3)]
            expected = targets - x[ids, None]
            expected[:, :, 28:42] = targets[:, :, 28:42]
            for group in ROTATIONS:
                a, b = unit(x[ids, None, group]), unit(targets[:, :, group])
                av, bv = -a[..., :3], b[..., :3]
                xyz = a[..., 3:] * bv + b[..., 3:] * av + np.cross(av, bv)
                w = a[..., 3:] * b[..., 3:] - (av * bv).sum(-1, keepdims=True)
                expected[:, :, group] = unit(np.concatenate([xyz, w], axis=-1))
            for i, column in enumerate(columns):
                self.assertEqual(column, expected[:, :, i].tobytes() if mask[i] else b"")


if __name__ == "__main__":
    unittest.main()
