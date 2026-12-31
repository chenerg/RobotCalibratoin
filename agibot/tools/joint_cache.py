"""Read only matched numeric Amap observations, verify against standard_v3 and cache per task."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from zipfile import BadZipFile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from export_lerobot import matrix, require, task_root


class RemoteArchive:
    """Resume a stalled compressed stream at the byte last delivered to tarfile."""
    def __init__(self, path):
        self.path, self.offset, self.proc, self.attempts = path, 0, None, 0

    def close(self):
        if self.proc is not None:
            self.proc.stdout.close()
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = None

    def read(self, size):
        while True:
            if self.proc is None:
                self.attempts += 1
                if self.attempts > 6:
                    raise IOError(f"Cannot read {self.path} at offset {self.offset}")
                self.proc = subprocess.Popen(
                    ["rclone", "cat", self.path, "--offset", str(self.offset), "--contimeout", "10s",
                     "--timeout", "30s", "--retries", "1", "--low-level-retries", "2"],
                    stdout=subprocess.PIPE)
            block = self.proc.stdout.read(size)
            self.offset += len(block)
            if block or self.proc.wait() == 0:
                return block
            self.close()


def observations(source, task, wanted):
    source = str(source).rstrip("/")
    remote = ":" in source and not source.startswith("/")
    if remote and not shutil.which("rclone"):
        raise FileNotFoundError(
            f"task_{task}: no usable head-joint cache and rclone is missing from PATH. "
            f"Install rclone and configure the {source.split(':', 1)[0]}: remote, "
            f"or use --joint-source /path/to/Agibot_Beta_Lerobot_Amap "
            f"or --cache-dir containing {task}.npz. --source only sets the standard_v3 root."
        )
    name = f"task_{task}"
    files = {f"{name}/data/chunk-{i//1000:03d}/episode_{i:06d}.parquet": i for i in wanted}
    with tempfile.TemporaryDirectory(prefix="agibot_numeric_") as tmp:
        base = Path(tmp) if remote else Path(source)
        # Earlier tasks are also available as loose files on OBS.
        if remote and task <= 688:
            subprocess.run(["rclone", "copy", source, tmp, "--files-from-raw", "-", "--no-traverse",
                            "--transfers", "6", "--retries", "2", "--timeout", "60s"],
                           input="".join(k+"\n" for k in files), text=True, check=False)
        for key in list(files):
            if (base/key).is_file():
                yield files.pop(key), base/key
        if not files:
            return
        archive = f"{source}/{name}.tar.gz"
        stream = RemoteArchive(archive) if remote else open(archive, "rb")
        with closing(stream), tarfile.open(fileobj=stream, mode="r|*", bufsize=256*1024) as tar:
            for entry in tar:
                key = entry.name.removeprefix("./")
                if "/videos/" in key:
                    break
                if key in files and entry.isfile():
                    yield files.pop(key), pa.BufferReader(tar.extractfile(entry).read())
                    if not files:
                        return
        raise ValueError(f"Missing {len(files)} numeric files including {next(iter(files))}")


def fingerprint(state):
    return hashlib.sha256(state[:, [*range(14), 28, 29]].astype("<f4").tobytes()).hexdigest()


def verify(path, i, state):
    prefix = "observation.states."
    names = [prefix + k + ".position" for k in ("joint", "effector", "head")]
    with pq.ParquetFile(path) as pf:
        b = pf.read(columns=["episode_index", "frame_index", *names], use_threads=False)
    n = len(state)
    require(len(b) in (n, n+1), f"Observation length mismatch {i}")
    def values(key, width):
        col = b[key].combine_chunks()
        require(not col.null_count and pc.all(pc.equal(pc.list_value_length(col), width)).as_py(), key)
        return col.flatten().to_numpy(zero_copy_only=False).reshape(len(b), width)[:n]
    require(np.array_equal(values(names[0], 14), state[:, :14]) and
            np.array_equal(values(names[1], 2), state[:, 28:30]), f"Arm/gripper mismatch {i}")
    q = values(names[2], 2)
    require(np.isfinite(q).all() and np.array_equal(q, q.astype("f4")), f"Invalid head states {i}")
    ids, frames = (b[k].to_numpy()[:n] for k in ("episode_index", "frame_index"))
    breaks = np.flatnonzero((np.diff(ids) != 0) | (np.diff(frames) != 1)).tolist()
    reasons = []
    if not np.all(ids == i) or not np.array_equal(frames, np.arange(n)):
        reasons.append("mixed_source_episodes" if len(np.unique(ids)) > 1 else "source_index_mismatch")
    return q.astype("<f4"), dict(breaks=breaks, reasons=reasons, fingerprint=fingerprint(state))


def load(path, task, records):
    with np.load(path, allow_pickle=False) as data:
        keys, values = data["keys"], data["q"]
        require(not json.loads(str(data["errors"])), "Unverified trajectories")
        details = {}
        if "task" in data:
            require(int(data["task"]) == task, "Wrong task in cache")
            details = {int(k): v for k, v in json.loads(str(data["details"])).items()}
            require(details.keys() == records.keys(), "Incomplete cache metadata")
        else:
            require(path.stem == str(task), "Legacy cache must be named <task>.npz")
    require(keys.shape == (len(records), 2) and keys.dtype.kind in "iu", "Missing trajectories")
    # Old camera-motion caches also stored two waist channels after the head angles.
    require(values.ndim == 2 and values.shape[1] in (2, 4), "Invalid joint cache shape")
    values = np.ascontiguousarray(values[:, :2])
    result, start = {}, 0
    for i, n in keys.tolist():
        require(i not in result and i in records and records[i]["frames"] == n, f"Frame mismatch {i}")
        result[i] = values[start:start+n]
        start += n
    require(len(values) == start and np.isfinite(values).all(), "Invalid head states")
    return result, details


def trajectories(args, records, indices):
    task = args.task
    path = args.joints or args.cache_dir / f"{task}.npz"
    if path.exists():
        try:
            result = load(path, task, records)
        except (ValueError, KeyError, OSError, EOFError, BadZipFile) as exc:
            if args.joints or not args.joint_source:
                raise ValueError(f"Invalid head-joint cache {path}: {exc}") from exc
            print(f"task_{task}: ignoring invalid cache {path}: {exc}", flush=True)
        else:
            print(f"task_{task}: cache hit {path}", flush=True)
            return result[0], result[1], path
    if args.joints or not args.joint_source:
        raise FileNotFoundError(f"Missing head-joint cache {path}. Restore the repository files "
                                "or provide --cache-dir containing verified .npz files.")
    print(f"task_{task}: fetching numeric observations ({len(records)} episodes)", flush=True)
    src = task_root(args.source, task)
    parts, details = {}, {}
    for i, obs in observations(args.joint_source, task, records):
        idx = indices[i]
        with pq.ParquetFile(src / idx["data_path"]) as pf:
            b = pf.read_row_group(idx["row_group"], columns=["episode_index", "source.state_unified"])
        state = matrix(b.filter(pc.equal(b["episode_index"], i)), "source.state_unified")
        require(idx["source_episode_id"] == i and len(state) == records[i]["frames"],
                f"Bad source identity or length {i}")
        parts[i], details[i] = verify(obs, i, state)
        if len(parts) % 100 == 0:
            print(f"task_{task}: verified {len(parts)}/{len(records)} trajectories", flush=True)
    require(parts.keys() == records.keys(), "Incomplete observations")
    keys = sorted((i, len(q)) for i, q in parts.items())
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp)/"verified.npz"
        np.savez_compressed(pending, task=task, keys=keys, errors="[]", details=json.dumps(details),
                            q=np.concatenate([parts[i] for i, _ in keys]))
        os.replace(pending, path)
    return parts, details, path
