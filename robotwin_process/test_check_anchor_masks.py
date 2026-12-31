import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import check_anchor_masks as audit


class AnchorMaskTest(unittest.TestCase):
    def test_template(self):
        sm = np.zeros((5, 55))
        sm[:, 0] = 1
        am = sm.copy()
        am[0, 28:42] = 1
        am[1, 14:28] = 1
        am[2] = 0
        sm[3] = 0
        am[4, [17, 54]] = 1
        sm[4, 1] = .5
        _, _, missing, errors = audit.inspect_masks(sm, am)
        self.assertFalse(any(v[0] for v in errors.values()))
        self.assertEqual(np.flatnonzero(missing[1]).tolist(), list(range(14, 28)))
        self.assertTrue(errors["mask_action_empty"][2])
        self.assertTrue(errors["mask_state_empty"][3])
        self.assertTrue(errors["mask_action_partial_quat_17"][4])
        self.assertTrue(errors["mask_action_reserved"][4])
        self.assertTrue(errors["mask_state_nonbinary"][4])

    def test_mapping(self):
        mask = np.zeros((1, 55))
        mask[0, 0] = 1
        mapping = np.arange(55)
        mapping[0] = -1
        _, _, missing, _ = audit.inspect_masks(mask, mask, mapping)
        self.assertTrue(missing[0, 0])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            for task, ep, frame in audit.CASES:
                root = Path(tmp) / task
                (root / "meta").mkdir(parents=True)
                (root / "meta/info.json").write_text("{}")
                folder = root / "data/chunk-000"
                folder.mkdir(parents=True)
                sm = np.zeros((3, 55))
                sm[:, 0] = 1
                am = sm.copy()
                am[-1, 14:28] = 1
                table = pa.table(dict(episode_index=[ep-1, ep, ep], frame_index=[0, frame-1, frame],
                                      mask_state=pa.array(sm.tolist(), type=pa.list_(pa.float32(), 55)),
                                      mask_action=am.tolist(), state_unified=sm.tolist(),
                                      action_unified=am.tolist()))
                pq.write_table(table, folder / "file-000.parquet")
            for args, count in [([], 2), (["--all"], 2),
                                (["--root", str(root), "--sample", str(ep), str(frame)], 1)]:
                out = io.StringIO()
                with patch("sys.argv", ["audit", "--root", tmp, *args]), redirect_stdout(out):
                    self.assertEqual(audit.main(), 1)
                self.assertIn(f"read_errors=0 invalid_rows={count}", out.getvalue())
                self.assertIn("episode=434 t=178", out.getvalue())
                self.assertIn("WARNING masks changed", out.getvalue())


if __name__ == "__main__":
    unittest.main()
