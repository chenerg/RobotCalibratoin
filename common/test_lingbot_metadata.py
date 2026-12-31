"""Exercise each LingBot converter without a mounted dataset."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]


class LingBotMetadataTest(unittest.TestCase):
    def test_parquet_only_dry_run(self):
        for model, prefix, fps in [
            ("agibotg1-120s", "AgiBotG1", 30),
            ("agibotg1-omnipicker", "AgiBotG1", 30),
            ("galaxear1pro", "GalaxeaR1Pro", 15),
        ]:
            with self.subTest(model=model), TemporaryDirectory() as src:
                project = ROOT / f"lingbot-gm-100-{model}"
                with (project / "metadata/episodes.csv").open() as f:
                    row = next(csv.DictReader(f))
                task = row["task"]
                i, n = int(row["episode_index"]), int(row["length"])
                meta = Path(src) / f"{prefix}__{task}" / "meta"
                chunk = meta / "episodes/chunk-000"
                chunk.mkdir(parents=True)
                info = dict(codebase_version="v3.0", fps=fps, splits={"train": "0:1"})
                (meta / "info.json").write_text(json.dumps(info))
                episode = dict(episode_index=i, length=n, tasks=["pick"])
                pq.write_table(pa.Table.from_pylist([episode]), chunk / "file-000.parquet")
                qc = dict(episode_index=i, original_frames=n)
                (meta / "qc_index.jsonl").write_text(json.dumps(qc))
                (meta / "unified_train_index.jsonl").write_text("")
                output = subprocess.check_output([
                    sys.executable, project / "tools/convert.py", "--dry-run",
                    "--source", src, "--tasks", task, "--episodes", str(i),
                ], cwd=src, text=True)
                self.assertEqual(json.loads(output)["episodes"], 1)
                self.assertFalse((meta / "episodes.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
