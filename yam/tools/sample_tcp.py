"""Read the v4 training manifest, absolute TCP states and timestamp-matched head images."""

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq


def choose(records, seed):
    # These are silhouette screening scores, never TCP accuracy measurements.
    ordered = sorted(records, key=lambda r: (r["max_p90_px"], r["episode_index"]))
    mid = ordered.pop((len(ordered) - 1) // 2)
    yield mid, "中位"
    if ordered:
        yield ordered.pop(), "高偏差"
    if ordered:
        yield random.Random(seed).choice(ordered), "随机"


def samples(lo, hi, n):
    n = min(n, hi - lo)
    if n < 1:
        raise ValueError("Empty interval")
    return [lo + (2 * j + 1) * (hi - lo) // (2 * n) for j in range(n)]


def read_frame(video, stream, target, fps):
    tick = 1 / (fps * stream.time_base)
    video.seek(round(target * tick), stream=stream, backward=True)
    for frame in video.decode(stream):
        if frame.pts is None:
            raise ValueError("Missing presentation timestamp")
        actual = frame.pts / tick
        if abs(actual - target) < 0.01:
            return frame.to_image()
        if actual > target:
            break
    raise ValueError(f"Missing video frame {target}")


def choose_tasks(by_task, seed):
    rng = random.Random(seed)
    for tid, rows in sorted(by_task.items()):
        yield rng.choice(sorted(rows, key=lambda r: r["episode_index"])), "随机"


def collect(root, out, job, n, full=False):
    m, w, task, tag, camera = job
    i, length, group = m["episode_index"], m["length"], m["camera_class"]
    if (
        w["camera_class"] != group
        or w["source_episode_id"] != m["source_episode_id"]
        or w["data_path"] != m["data_path"]
        or w["kind"] != "tcp_next_state_terminal_hold"
    ):
        raise ValueError(f"Incorrect mapping {i}")
    lo, hi = w["window"]
    if not 0 <= lo < hi <= length or hi - lo <= 32:
        raise ValueError(f"Invalid training window {i}")
    (view,) = [v for v in w["views"] if v["path"].split("/")[1] == "observation.images.head"]
    offset = view["frame_offset"]
    if not view["ok"] or view["irregular_pts"] or not 0 <= offset <= view["frames"] - length:
        raise ValueError(f"Invalid video {i}")
    with pq.ParquetFile(root / w["data_path"]) as pf:
        b = pf.read_row_group(
            w["row_group"],
            columns=[
                "episode_index",
                "frame_index",
                "state_unified",
                "mask_state",
                "action_unified",
                "mask_action",
            ],
        )
    if (
        len(b) != length
        or not np.all(b["episode_index"].to_numpy() == i)
        or not np.array_equal(b["frame_index"].to_numpy(), np.arange(length))
        or b.schema.metadata[b"camera_class"].decode() != group
    ):
        raise ValueError(f"Wrong episode {i}")
    if full:
        lo, hi = 0, length
    result = {
        "index": i,
        "id": m["source_episode_id"],
        "group": group,
        "task": task["task"],
        "task_index": task["task_index"],
        "length": length,
        "offset": offset,
        "tag": tag,
        "score": m["max_p90_px"],
        "video": view["path"],
        "window": [lo, hi],
        "frames": [],
    }
    cam_dir = out / group
    cam_dir.mkdir(exist_ok=True)
    with av.open(str(root / view["path"])) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        fps = view["fps"]
        if abs(float(stream.average_rate) - fps) > 0.01 or stream.start_time not in (0, None):
            raise ValueError(f"Unexpected clock {i}")
        for j in samples(lo, hi, n):
            target = j + offset
            image = read_frame(video, stream, target, fps)
            if list(image.size) != camera["resolution"]:
                raise ValueError(f"Wrong resolution {i}")
            state = b["state_unified"][j].as_py()
            mask = b["mask_state"][j].as_py()
            action = b["action_unified"][j].as_py()
            am = b["mask_action"][j].as_py()
            following = b["state_unified"][min(j + 1, length - 1)].as_py()
            if mask[14:30] != [1] * 16 or am[14:28] != [1] * 14 or action[14:28] != following[14:28]:
                raise ValueError(f"TCP mask or next-state mismatch {i}/{j}")
            stem = f"ep_{i:06}_{j:06}"
            image.save(cam_dir / (stem + ".jpg"), quality=96)
            result["frames"].append(
                {"frame": j, "videoFrame": target, "file": stem, "state": state[:30]}
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="standard_v4 containing train.json and yam/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("-n", "--frames", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--episodes", type=int, nargs="+")
    mode.add_argument(
        "--by-task", action="store_true", help="One random episode per task, full episode sampling"
    )
    args = parser.parse_args()
    src = args.source
    root = src / "yam"
    (manifest,) = json.loads((src / "train.json").read_text())
    if Path(manifest["lerobot_path"]).resolve() != root.resolve():
        raise ValueError("train.json points to a different dataset")
    train = set(manifest["episodes"])
    info = json.loads((root / "meta/info.json").read_text())
    if info["custom"]["layout"] != "yam-tcp-55d-v1":
        raise ValueError("Expected YAM TCP states")
    cameras = json.loads((root / "meta/cameras.json").read_text())
    tasks = {
        r["episode_index"]: r
        for r in pq.read_table(
            root / "meta/episodes", columns=["episode_index", "task_index", "task"]
        ).to_pylist()
        if r["episode_index"] in train
    }
    if tasks.keys() != train:
        raise ValueError("Training episode metadata missing")
    by_group = defaultdict(list)
    for m in map(json.loads, (src / "episode_mapping.jsonl").open()):
        if m["episode_index"] in train:
            if not m["train"]:
                raise ValueError("Training flag mismatch")
            group = tasks[m["episode_index"]]["task_index"] if args.by_task else m["camera_class"]
            by_group[group].append(m)
    candidates = [m["episode_index"] for rows in by_group.values() for m in rows]
    if len(candidates) != len(train) or set(candidates) != train:
        raise ValueError("Wrong training candidate pool")
    selected = {}
    if args.episodes and set(args.episodes) - train:
        raise ValueError("Requested episode outside train.json")
    requested = set(args.episodes or [])
    if args.by_task:
        for r, tag in choose_tasks(by_group, args.seed):
            selected[r["episode_index"]] = (r, tag)
    else:
        for g, rows in sorted(by_group.items()):
            items = (
                ((r, "指定") for r in rows if r["episode_index"] in requested)
                if requested
                else choose(rows, f"{args.seed}-{g}")
            )
            for r, tag in items:
                selected[r["episode_index"]] = (r, tag)
    if not selected or (requested and requested != selected.keys()):
        raise ValueError("Missing mappings")
    windows = {
        w["episode_index"]: w
        for w in map(json.loads, (root / "meta/unified_train_index.jsonl").open())
        if w["episode_index"] in selected
    }
    jobs = [
        (m, windows[i], tasks[i], tag, cameras[m["camera_class"]]) for i, (m, tag) in selected.items()
    ]
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    with ThreadPoolExecutor(args.workers) as pool:
        for e in pool.map(lambda j: collect(root, args.out, j, args.frames, args.by_task), jobs):
            results.append(e)
            print(len(results), e["group"], e["index"], flush=True)
    meta = {
        "by_task": args.by_task,
        "train": len(train),
        "seed": args.seed,
        "cameras": cameras,
        "episodes": results,
    }
    (args.out / "samples.json").write_text(json.dumps(meta, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
