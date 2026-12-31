"""Export a single LeRobot v3 YAM dataset from pinned calibrated episodes."""

import argparse
from collections import Counter
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from kinematics import FIELDS, ROOT, pack

sys.path.append(str(ROOT.parent))
from conversion_progress import Progress

WINDOW = "meta/unified_train_index.jsonl"
BLOCK = 32
SHORT_WINDOW = f"window_too_short_for_block{BLOCK}"
DATA = "data/chunk-{chunk_index:03d}/file-{file_index:06d}.parquet"
CAMS = {"observation.images." + name for name in ("head", "left_wrist", "right_wrist")}
IDS = ["episode_index", "frame_index", "timestamp", "task_index", "subtask_index"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def selection(ids=None):
    cameras = json.loads((ROOT / "metadata/cameras.json").read_text())
    with (ROOT / "metadata/episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    records = {int(r["episode_index"]): r for r in rows}
    require(len(records) == len(rows) == 31153 and len(cameras) == 18, "Incomplete snapshot")
    require(
        {r["class"] for r in rows} == cameras.keys()
        and all(0 <= float(r["max_p90_px"]) < 10 for r in rows),
        "Invalid calibration snapshot",
    )
    if ids is not None:
        missing = set(ids) - records.keys()
        require(
            not missing and len(ids) == len(set(ids)), f"Duplicate or ineligible episodes: {missing}"
        )
        records = {i: records[i] for i in sorted(ids)}
    return records, cameras


def selected(path, wanted):
    # Stream the large per-episode QC without retaining it in memory.
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if row["episode_index"] in wanted:
                yield row


def jobs(src, records):
    tables = [selected(src / p, records) for p in ("meta/episodes.jsonl", WINDOW, "episode-qc.jsonl")]
    offset = 0
    for ordinal, (i, r) in enumerate(records.items()):
        ep, idx, qc = (next(t, None) for t in tables)
        require(
            all(x and x["episode_index"] == i for x in (ep, idx, qc)),
            f"Missing or unsorted metadata at {i}",
        )
        n = int(r["length"])
        require(
            ep["length"] == n
            and r["task"] in ep["tasks"]
            and idx["source_episode_id"] == ep["source_episode_id"],
            f"Wrong source for episode {i}",
        )
        yield ordinal, offset, r, ep, idx, qc
        offset += n
    require(all(next(t, None) is None for t in tables), "Duplicate metadata")


def video_meta(src, info, idx, n, reasons):
    fps = info["fps"]
    result = {}
    for v in idx["views"]:
        p = Path(v["path"])
        key = p.parts[1]
        chunk = int(p.parent.name.removeprefix("chunk-"))
        file = int(p.stem.removeprefix("file-"))
        require(
            key in CAMS
            and str(p) == info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file)
            and (src / p).is_file(),
            f"Bad video {p}",
        )
        start = v["frame_offset"]
        if not (
            v["ok"] and not v["irregular_pts"] and v["fps"] == fps and 0 <= start <= v["frames"] - n
        ):
            reasons.append("video_clock_" + key)
        prefix = "videos/" + key + "/"
        result.update(
            {
                prefix + "chunk_index": chunk,
                prefix + "file_index": file,
                prefix + "from_timestamp": start / fps,
                prefix + "to_timestamp": (start + n) / fps,
            }
        )
    require(len(result) == 12 and len(idx["views"]) == 3, "Expected three distinct camera views")
    return result


def window_issue(lo, hi, length):
    if not 0 <= lo < hi <= length:
        return "invalid_window"
    # A full block needs one additional state after its last action.
    if hi - lo <= BLOCK:
        return SHORT_WINDOW
    return None


def convert(job, src, dest, info, cameras, tasks):
    ordinal, offset, r, ep, idx, qc = job
    i, n = ep["episode_index"], ep["length"]
    reasons = []
    video = video_meta(src, info, idx, n, reasons)
    with pq.ParquetFile(src / idx["data_path"]) as file:
        b = file.read_row_group(idx["row_group"], columns=IDS + list(FIELDS), use_threads=False)
    b = b.filter(pc.equal(b["episode_index"], i))
    require(
        len(b) == n and np.array_equal(b["frame_index"].to_numpy(), np.arange(n)),
        f"Invalid frame sequence {i}",
    )
    tids = np.unique(b["task_index"].to_numpy())
    require(len(tids) == 1 and tasks[int(tids[0])] == r["task"], f"Task mismatch {i}")
    time = b["timestamp"].to_numpy()
    require(np.isfinite(time).all(), f"Invalid timestamps {i}")
    continuous = np.isclose(np.diff(time), 1 / info["fps"], rtol=0, atol=1e-4)
    breaks = np.flatnonzero(~continuous).tolist()
    if breaks:
        reasons.append("timestamp_gap")
    arrays = []
    for name in FIELDS:
        col = b[name].combine_chunks()
        require(
            col.type == pa.list_(pa.float32(), 55) and not col.null_count and not col.values.null_count,
            f"Invalid {name} in episode {i}",
        )
        arrays.append(col.flatten().to_numpy().reshape(n, 55))
    values = pack(arrays, cameras[r["class"]], continuous)
    lo, hi = idx["window"]
    if issue := window_issue(lo, hi, n):
        reasons.append(issue)
    else:
        for name in ("mask_state", "mask_action"):
            mask = values[name][lo:hi]
            if not np.all(mask == mask[0]) or not mask[:, np.r_[0:6, 7:13, 14:30]].all():
                reasons.append(name + "_incomplete")
    b = b.select(IDS).replace_schema_metadata(
        {
            b"episode_index": str(i).encode(),
            b"source_episode_index": str(i).encode(),
            b"camera_class": r["class"].encode(),
        }
    )
    for name, arr in values.items():
        b = b.append_column(name, pa.FixedSizeListArray.from_arrays(pa.array(arr.ravel()), 55))
    b = b.append_column("index", pa.array(np.arange(offset, offset + n, dtype=np.int64)))
    chunk, file = divmod(ordinal, 1000)
    path = DATA.format(chunk_index=chunk, file_index=file)
    (dest / path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(b, dest / path, compression="zstd", row_group_size=n)
    refs = {
        "episode_index": i,
        "source_episode_index": i,
        "source_episode_id": ep["source_episode_id"],
        "camera_class": r["class"],
    }
    meta = {
        **refs,
        "tasks": ep["tasks"],
        "length": n,
        "task_index": int(tids[0]),
        "task": r["task"],
        "dataset_from_index": offset,
        "dataset_to_index": offset + n,
        "data/chunk_index": chunk,
        "data/file_index": file,
        "data/file_from_offset": 0,
        "meta/episodes/chunk_index": 0,
        "meta/episodes/file_index": 0,
        "source_fps": info["fps"],
        **video,
    }
    train = bool(qc["is_trainable"] and qc["split"] == "train" and not reasons)
    mapping = dict(
        **refs,
        data_path=path,
        length=n,
        source_data_path=idx["data_path"],
        source_row_group=idx["row_group"],
        source_split=qc["split"],
        train=train,
        max_p90_px=float(r["max_p90_px"]),
    )
    window = {**idx, **refs, "data_path": path, "row_group": 0, "kind": "tcp_next_state_terminal_hold"}
    report = dict(**refs, train=train, source_qc=qc, breaks=breaks, review_reasons=reasons)
    return meta, [{**ep, **refs, "source_fps": info["fps"]}, window, report, mapping]


def export(src, out, records, cameras, workers, remaining, counts):
    info = json.loads((src / "meta/info.json").read_text())
    require(
        info["codebase_version"] == "v3.0" and info["robot_type"] == "bi_yam_follower",
        "Expected standard_v3 YAM",
    )
    require(
        info["features"]["observation.images.head"]["shape"][:2] == [360, 640],
        "Expected 640x360 head video",
    )
    for fields in (info["custom"]["state_fields"], info["custom"]["action"]["fields"]):
        slots = {f["slot"]: f for f in fields}
        for arm, side in enumerate(("left", "right")):
            g = slots[side + "_gripper"]
            require(
                g["indices"] == [28 + arm]
                and g["gripper"]["mode"] == "open_01"
                and slots[side + "_arm_joint"]["indices"] == list(range(7 * arm, 7 * arm + 6))
                and slots[side + "_arm_joint"]["unit"] == "rad",
                "Unexpected joint/gripper layout",
            )
    dest = out / "yam"
    meta = dest / "meta"
    (meta / "episodes/chunk-000").mkdir(parents=True)
    (dest / "videos").symlink_to(src / "videos", target_is_directory=True)
    for f in ("tasks.parquet", "subtasks.parquet"):
        shutil.copyfile(src / "meta" / f, meta / f)
    write(meta / "cameras.json", cameras)
    tasks = {r["task_index"]: r["task"] for r in pq.read_table(meta / "tasks.parquet").to_pylist()}
    metadata, train, short = [], [], []
    queue = jobs(src, records)
    paths = [
        meta / "episodes.jsonl",
        dest / WINDOW,
        dest / "episode-qc.jsonl",
        out / "episode_mapping.jsonl",
    ]
    with ExitStack() as stack, ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        files = [stack.enter_context(p.open("w")) for p in paths]
        while batch := list(islice(queue, 32 * workers)):
            for row, data in pool.map(
                partial(convert, src=src, dest=dest, info=info, cameras=cameras, tasks=tasks),
                batch,
                chunksize=4,
            ):
                metadata.append(row)
                if data[-1]["train"]:
                    train.append(row["episode_index"])
                if SHORT_WINDOW in data[2]["review_reasons"]:
                    short.append(row["episode_index"])
                for f, obj in zip(files, data):
                    print(json.dumps(obj, ensure_ascii=False, allow_nan=False), file=f)
                remaining[row["task"]] -= 1
                counts.add(episodes=1, frames=row["length"], tasks=int(remaining[row["task"]] == 0))
    pq.write_table(pa.Table.from_pylist(metadata), meta / "episodes/chunk-000/file-000.parquet")
    frames = metadata[-1]["dataset_to_index"]
    keys = IDS + ["index", *FIELDS, *sorted(CAMS)]
    write(
        meta / "info.json",
        {
            "codebase_version": "v3.0",
            "robot_type": info["robot_type"],
            "fps": info["fps"],
            "chunks_size": 1000,
            "total_episodes": len(records),
            "total_frames": frames,
            "total_tasks": len(tasks),
            "total_chunks": (len(records) + 999) // 1000,
            "data_path": DATA,
            "video_path": info["video_path"],
            "features": {k: info["features"][k] for k in keys},
            "custom": {
                "layout": "yam-tcp-55d-v1",
                "calibration": "meta/cameras.json",
                "tcp": "fixed closed tips in head optical, xyz metres + xyzw",
                "action": "current joint and open_01 targets, next TCP, terminal TCP hold",
            },
        },
    )
    write(
        out / "summary.json",
        {
            "source": str(src),
            "episodes": len(records),
            "frames": frames,
            "training_episodes": len(train),
            "short_for_block32": short,
            "excluded_from_training": len(records) - len(train),
            "videos_copied": False,
        },
    )
    return train


def run_statistics(args, stats, workers, out):
    manifest = out / "train.json"
    root = out / "yam"
    records = json.loads(manifest.read_text())
    require(len(records) == 1 and Path(records[0]["lerobot_path"]).resolve() == root.resolve(),
            f"Expected {manifest} to reference {root}")
    require(records[0]["episodes"] and (root / WINDOW).is_file() and (root / "data").is_dir(),
            f"Incomplete YAM export in {out}")
    cmd = [
        sys.executable, str(stats.resolve()), str(manifest), "--workers", str(workers),
        "--block", str(BLOCK), "--episode-window-index", WINDOW,
    ]
    if args.stats_only:
        cmd.append("--resume")
    if args.scratch_dir:
        cmd.extend(["--scratch-dir", str(args.scratch_dir)])
    if args.quantile_workers:
        cmd.extend(["--quantile-workers", str(args.quantile_workers)])
    subprocess.run(cmd, check=True)
    require((root / "meta/causal_action_stats.json").is_file(), "Missing statistics")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=ROOT / "conversion.json")
    cli.add_argument("--source", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--workers", type=int)
    cli.add_argument("--stats-script", type=Path)
    cli.add_argument("--stats-only", action="store_true", help="Resume statistics on an existing --out")
    cli.add_argument("--scratch-dir", type=Path, help="Use a single scan and store all samples on disk instead of two passes")
    cli.add_argument("--quantile-workers", type=int, help="Threads for per-channel binning and statistics")
    cli.add_argument("--episodes", type=int, nargs="+", help="Subset of the pinned whitelist")
    cli.add_argument("--dry-run", action="store_true", help="Offline whitelist and frame counts")
    args = cli.parse_args()
    cfg = json.loads(args.config.read_text())
    src = (args.source or args.config.parent / cfg["source"]).absolute()
    workers = args.workers if args.workers is not None else cfg.get("workers", 2)
    require(workers > 0, "Expected positive worker count")
    if args.quantile_workers is not None and args.quantile_workers < 1:
        cli.error("--quantile-workers must be positive")
    if args.scratch_dir and not args.scratch_dir.is_dir():
        cli.error("--scratch-dir must be an existing directory")
    if args.stats_only and (not args.out or args.episodes or args.dry_run):
        cli.error("--stats-only requires --out and cannot be combined with --episodes or --dry-run")
    if not args.dry_run:
        stats = args.stats_script
        if not stats and cfg.get("stats_script"):
            stats = args.config.parent / cfg["stats_script"]
        if not stats:
            stats = ROOT.parent / "common/compute_action_stats.py"
        require(stats.is_file(), f"Missing statistics script: {stats}")
    if args.stats_only:
        run_statistics(args, stats, workers, args.out.absolute())
        return
    records, cameras = selection(args.episodes)
    print(
        json.dumps(
            {
                "source": str(src),
                "episodes": len(records),
                "frames": sum(int(r["length"]) for r in records.values()),
                "classes": len({r["class"] for r in records.values()}),
            }
        ),
        flush=True,
    )
    if args.dry_run:
        return
    require(args.out and src.is_dir(), "Provide --out and a valid --source")
    out = args.out.absolute()
    require(
        not out.exists() and not args.out.is_symlink() and src.resolve() not in out.resolve().parents,
        "Choose a new output outside the source directory, or use --stats-only for a completed export",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    remaining = Counter(r["task"] for r in records.values())
    frames = sum(int(r["length"]) for r in records.values())
    with Progress("YAM", workers, len(remaining), len(records), frames) as progress:
        with tempfile.TemporaryDirectory(dir=out.parent, prefix=".yam-") as tmp:
            stage = Path(tmp) / "output"
            train = export(src, stage, records, cameras, workers, remaining, progress.counts)
            require(train, "No eligible training episodes")
            stage.rename(out)
        # Statistics depend on the final absolute dataset path.
        manifest = out / "train.json"
        write(manifest, [{"lerobot_path": str(out / "yam"), "episodes": train}])
        progress.report("statistics")
        run_statistics(args, stats, workers, out)
    print((out / "summary.json").read_text())


if __name__ == "__main__":
    main()
