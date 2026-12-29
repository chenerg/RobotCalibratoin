"""Build a LeRobot train manifest from RoboTwin 30 Hz dual-arm EEF trajectories."""

import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path("/mnt/sfs_turbo/public/datasets/robotwin_processed")


def flagged_transitions(state, cm=5.0, degrees=12.0):
    """Return zero-based source frames t of flagged transitions t -> t+1."""
    if state.ndim != 2 or state.shape[1] < 28 or not len(state):
        raise ValueError(f"Invalid state_unified shape: {state.shape}")
    poses = state[:, 14:28].astype(np.float64).reshape(-1, 2, 7)
    q = poses[:, :, 3:]
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.isfinite(poses).all() or (norm == 0).any():
        raise ValueError("Non-finite pose or zero quaternion")
    q /= norm
    distance = np.linalg.norm(np.diff(poses[:, :, :3], axis=0), axis=-1) * 100
    # Opposite quaternion signs represent the same orientation.
    dot = np.abs((q[:-1] * q[1:]).sum(axis=-1))
    angle = np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))
    return np.flatnonzero(((distance > cm) | (angle > degrees)).any(axis=1))


def scan(dataset, cm, degrees):
    import pyarrow.parquet as pq

    info = json.loads((dataset / "meta/info.json").read_text())
    if info["fps"] != 30:
        raise ValueError(f"{dataset}: expected 30 fps")
    count = info["total_episodes"]
    start, stop = map(int, info["splits"]["train"].split(":"))
    if not 0 <= start <= stop <= count:
        raise ValueError(f"{dataset}: invalid train split")

    def read(folder, columns):
        files = sorted((dataset / folder).glob("chunk-*/*.parquet"))
        if not files:
            raise FileNotFoundError(dataset / folder)
        return pq.read_table(files, columns=columns, use_threads=False)

    meta = read("meta/episodes", ["episode_index", "length"]).to_pylist()
    data = read("data", ["episode_index", "frame_index", "state_unified"])
    if len(meta) != count or len(data) != info["total_frames"]:
        raise ValueError(f"{dataset}: metadata count mismatch")
    ids = data["episode_index"].to_numpy()
    frames = data["frame_index"].to_numpy()
    states = data["state_unified"].combine_chunks()
    if states.null_count or not len(data):
        raise ValueError(f"{dataset}: missing states")
    # A Parquet file may contain several episodes. Slice only after joining shards.
    values = states.values.to_numpy().reshape(len(data), -1)
    if hasattr(states, "offsets") and not np.all(np.diff(states.offsets.to_numpy()) == values.shape[1]):
        raise ValueError(f"{dataset}: inconsistent state dimensions")
    keep = []
    offset = 0
    for i, row in enumerate(sorted(meta, key=lambda x: x["episode_index"])):
        n = row["length"]
        part = slice(offset, offset + n)
        if (row["episode_index"] != i or n <= 0 or not np.all(ids[part] == i)
                or not np.array_equal(frames[part], np.arange(n))):
            raise ValueError(f"{dataset} episode {i}: inconsistent frame or episode index")
        offset += n
        if start <= i < stop:
            try:
                hits = flagged_transitions(values[part], cm, degrees)
            except ValueError as exc:
                raise ValueError(f"{dataset} episode {i}: {exc}") from exc
            if not hits.size:
                keep.append(i)
    if offset != len(data):
        raise ValueError(f"{dataset}: episode lengths do not cover all frames")
    return {"lerobot_path": str(dataset), "episodes": keep}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", default="train.json", help="Use - for stdout")
    parser.add_argument("--cm", type=float, default=5.0)
    parser.add_argument("--degrees", type=float, default=12.0)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or not all(math.isfinite(x) and x > 0 for x in (args.cm, args.degrees)):
        parser.error("workers and thresholds must be positive and finite")
    tasks = sorted(p for p in args.root.absolute().glob("RoboTwin__*") if p.is_dir())
    if not tasks:
        parser.error(f"No RoboTwin tasks found under {args.root}")
    datasets = [p / d for p in tasks for d in ("clean", "randomized")]
    with ThreadPoolExecutor(args.workers) as pool:
        results = pool.map(lambda p: scan(p, args.cm, args.degrees), datasets)
        manifest = [r for r in results if r["episodes"]]
    if not manifest:
        parser.error("No episodes retained")
    text = "[\n" + ",\n".join("  " + json.dumps(r) for r in manifest) + "\n]\n"
    if args.output == "-":
        sys.stdout.write(text)
    else:
        Path(args.output).write_text(text, encoding="utf-8")
    print(f"{len(tasks)} tasks, {sum(len(r['episodes']) for r in manifest)} episodes retained",
          file=sys.stderr)


if __name__ == "__main__":
    main()
