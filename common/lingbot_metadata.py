"""Read LingBot GM-100 standard_v3 metadata keyed by episode_index."""
import json

import pyarrow.parquet as pq


def index(path):
    with path.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return by_episode(rows, path)


def by_episode(rows, path):
    lookup = {r["episode_index"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    return lookup


def episode_index(meta):
    path = meta / "episodes.jsonl"
    if path.exists():
        return index(path)

    directory = meta / "episodes"
    files = sorted(directory.glob("chunk-*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"Missing {path} and {directory}/chunk-*/*.parquet")
    rows = []
    for file in files:
        rows.extend(pq.read_table(file, columns=["episode_index", "length", "tasks"]).to_pylist())
    return by_episode(rows, directory)
