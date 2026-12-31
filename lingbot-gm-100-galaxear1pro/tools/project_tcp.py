"""Review GM100 v4 head-camera TCP projections without changing the dataset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import uuid

import av
import cv2
import numpy as np
from PIL import ImageDraw
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from convert import CONFIG, VIEWS, WINDOW, index, matrix, require
from kinematics import head_tcp


def sample(lo, hi, count):
    n = min(count, hi - lo)
    require(n > 0, "Empty sample")
    return [lo + (2 * j + 1) * (hi - lo) // (2 * n) for j in range(n)]


def project(pose, K, D, axis):
    p = np.asarray(pose, dtype=float)
    require(np.isfinite(p).all() and abs(np.linalg.norm(p[3:]) - 1) < 1e-4, "Bad TCP")
    xyz = np.vstack([p[:3], p[:3] + axis * Rotation.from_quat(p[3:]).as_matrix().T])
    uv = cv2.fisheye.projectPoints(xyz[:, None, :], np.zeros(3), np.zeros(3), K, np.array(D))[0][:, 0]
    return [pt.tolist() if z > 0 else None for pt, z in zip(uv, xyz[:, 2])]


def draw(image, points, left):
    p = points[0]
    if p is None or not (0 <= p[0] < image.width and 0 <= p[1] < image.height):
        return False
    x, y = p
    pen = ImageDraw.Draw(image)
    for q, color in zip(points[1:], ("#ff4848", "#42ed69", "#467aff")):
        if q:
            line = [x, y, *np.clip(q, -100000, 100000)]
            pen.line(line, "black", 5)
            pen.line(line, color, 3)
    color = "#25edff" if left else "#ff63ca"
    pen.ellipse((x - 5, y - 5, x + 5, y + 5), outline=color, width=3, fill="black")
    pen.point((x, y), fill="white")
    pen.text(
        (min(image.width - 18, x + 8), max(1, y - 16)),
        "L" if left else "R",
        fill=color,
        stroke_width=2,
        stroke_fill="black",
    )
    return True


def frame_at(video, stream, target, fps):
    video.seek(int(target / fps / stream.time_base), stream=stream)
    for f in video.decode(stream):
        t = f.time * fps
        if abs(t - target) < 0.25:
            return f.to_image()
        if t > target:
            break
    raise ValueError(f"Video frame {target} missing")


def verify_fk(info, qc, i, frames, camera):
    frames = np.asarray(frames) + qc["source_state_start"]
    ref = qc["source_qc"]
    with pq.ParquetFile(Path(info["custom"]["source_task"]) / ref["data_path"]) as pf:
        b = pf.read_row_group(
            ref["row_group"], columns=["episode_index", "frame_index", "state_unified"]
        )
    b = b.filter(b["episode_index"].to_numpy() == i).take(frames)
    np.testing.assert_array_equal(b["frame_index"].to_numpy(), frames)
    return head_tcp(matrix(b, "state_unified")[:, :14], camera)


def episode(root, dest, info, camera, row, qc, limits, args):
    i = row["episode_index"]
    frames = sample(*limits, args.frames)
    path = info["data_path"].format(
        chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
    )
    b = pq.read_table(
        root / path, columns=["episode_index", "frame_index", "state_unified", "mask_state"]
    )
    require(
        len(b) == row["length"]
        and np.all(b["episode_index"].to_numpy() == i)
        and b.schema.metadata[b"camera_class"].decode() == camera["source"],
        "Episode mismatch",
    )
    b = b.take(frames)
    np.testing.assert_array_equal(b["frame_index"].to_numpy(), frames)
    k = "videos/" + VIEWS[0] + "/"
    video = info["video_path"].format(
        video_key=VIEWS[0], chunk_index=row[k + "chunk_index"], file_index=row[k + "file_index"]
    )
    offset = row[k + "frame_offset"]
    ref = next(v for v in qc["source_qc"]["views"] if Path(v["path"]).parts[1] == VIEWS[0])
    require(
        (video, offset) == (ref["path"], ref["frame_offset"] + row["source_video_start"]),
        "Video reference mismatch",
    )
    K = np.array(camera["K"])
    size = [camera["width"], camera["height"]]
    result = dict(
        index=i, train=qc["train"], video=video, K=K.tolist(), size=size, camera=camera, frames=[]
    )
    fk = verify_fk(info, qc, i, frames, camera) if args.check_fk else None
    with av.open(str(root / video)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 3
        require(
            stream.average_rate == info["fps"] and [stream.width, stream.height] == size,
            "Camera mismatch",
        )
        for j, f in enumerate(frames):
            img = frame_at(container, stream, offset + f, info["fps"])
            state = b["state_unified"][j].as_py()
            mask = b["mask_state"][j].as_py()
            stem = f"ep_{i:06}_{f:06}"
            record = dict(frame=f, videoFrame=offset + f, file=stem, opening=state[28:30])
            img.save(dest / (stem + ".jpg"), quality=94)
            for side, start in [("left", 14), ("right", 21)]:
                if mask[start : start + 7] != [1] * 7:
                    record[side] = dict(pose=[], uv=[None] * 4, visible=False)
                    continue
                pose = state[start : start + 7]
                if fk is not None:
                    target = fk[side + "_tcp"][j]
                    np.testing.assert_allclose(pose[:3], target[:3], atol=1e-6)
                    require(abs(abs(np.dot(pose[3:], target[3:])) - 1) < 1e-6, "TCP rotation mismatch")
                uv = project(pose, K, camera["D"], args.axis_mm / 1000)
                record[side] = dict(pose=pose, uv=uv, visible=draw(img, uv, side == "left"))
            img.save(dest / (stem + "_tcp.jpg"), quality=94)
            result["frames"].append(record)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--episodes", type=int, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--per-task", type=int, default=1, help="0 selects all episodes")
    p.add_argument("-n", "--frames", type=int, default=5)
    p.add_argument("--axis-mm", type=float, default=60)
    p.add_argument("--window", action="store_true", help="Only training episodes and valid windows")
    p.add_argument("--check-fk", action="store_true")
    args = p.parse_args()
    require(args.per_task >= 0 and args.frames > 0 and 0 < args.axis_mm <= 500, "Invalid sample options")
    train = {
        Path(t["lerobot_path"]).name: set(t["episodes"])
        for t in json.loads((args.source / "train.json").read_text())
    }
    roots = {d.name[5:]: d for d in sorted(args.source.glob("task_BM-*")) if d.is_dir()}
    require(roots and set(args.tasks or roots) <= roots.keys(), "Unknown task")
    out = args.out
    require(args.source.resolve() not in out.resolve().parents, "Keep reports outside standard_v4")
    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        run=uuid.uuid4().hex,
        robot=CONFIG["robot"],
        tasks=[],
        axis=args.axis_mm,
        sampling="window" if args.window else "all",
        frames=0,
        errors=[],
        checkFK=args.check_fk,
    )

    def process(task):
        errors = []
        root = roots[task]
        meta = root / "meta"
        info = json.loads((meta / "info.json").read_text())
        camera = json.loads((meta / "cameras.json").read_text())
        require(
            info["robot_type"] == CONFIG["robot"]
            and camera["source"] == task
            and camera["model"] == "OpenCV Fisheye"
            and camera["height"] == CONFIG["height"],
            "Wrong camera",
        )
        qc = index(root / "episode-qc.jsonl")
        windows = index(root / WINDOW)
        rows = {r["episode_index"]: r for r in pq.read_table(meta / "episodes").to_pylist()}
        candidates = sorted(train.get(root.name, []) if args.window else rows)
        if args.episodes:
            require(set(args.episodes) <= set(candidates), f"Episode outside selection in {task}")
            candidates = sorted(set(args.episodes))
        elif args.per_task and candidates:
            candidates = [candidates[j] for j in sample(0, len(candidates), args.per_task)]
        dest = out / root.name
        dest.mkdir()
        entries = []
        for i in candidates:
            require(qc[i]["train"] == (i in train.get(root.name, set())), "Train index mismatch")
            limits = windows[i]["window"] if args.window else (0, rows[i]["length"])
            try:
                entry = episode(root, dest, info, camera, rows[i], qc[i], limits, args)
            except Exception as exc:
                errors.append(dict(task=task, episode=i, error=str(exc)))
                continue

            entries.append(entry)
        if entries:
            (dest / "data.js").write_text(
                f"register({json.dumps(task)},{json.dumps(entries, allow_nan=False)});"
            )
        return task, entries, errors

    with ThreadPoolExecutor(args.workers) as pool:
        for task, entries, errors in pool.map(process, args.tasks or roots):
            report["errors"].extend(errors)
            report["frames"] += sum(len(e["frames"]) for e in entries)
            if entries:
                report["tasks"].append(dict(task=task, count=len(entries)))
            print(task, len(entries), errors[:1], flush=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    (out / "catalog.js").write_text("const report=" + json.dumps(report) + ";")
    (out / "index.html").write_text(Path(__file__).with_suffix(".html").read_text())
    print(out, report["frames"], "frames", len(report["errors"]), "errors")
    if report["errors"] or not report["frames"]:
        raise SystemExit(str(report["errors"][:2]) or "No frames")


if __name__ == "__main__":
    main()
