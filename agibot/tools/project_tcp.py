"""Sample head images and render tcp-tip-v3 poses from converted LeRobot tasks."""

import argparse
import json
import shutil
import uuid
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
AXES = [(60, 65, 255), (65, 230, 65), (255, 115, 35)]  # BGR


def samples(lo, hi, n):
    if hi <= lo or n < 1:
        raise ValueError("Empty range or nonpositive sample count")
    # Midpoint of each equal interval, including for N=1.
    n = min(n, hi - lo)
    return [lo + (2 * i + 1) * (hi - lo) // (2 * n) for i in range(n)]


def camera(k, w, h, rectify):
    sx, sy = w / k["w"], h / k["h"]
    K = np.array(
        [[sx * k["fx"], 0, sx * k["cx"]], [0, sy * k["fy"], sy * k["cy"]], [0, 0, 1.0]]
    )
    D = np.array([k[x] for x in ("k1", "k2", "p1", "p2", "k3")], dtype=float)
    return K, np.zeros(5) if rectify else D


def project(pose, K, D, length):
    p = np.asarray(pose, dtype=float)
    if not np.isfinite(p).all() or abs(np.linalg.norm(p[3:]) - 1) > 1e-4:
        raise ValueError("Invalid TCP pose")
    axes = Rotation.from_quat(p[3:]).as_matrix().T
    xyz = np.vstack([p[:3], p[:3] + axes * length])
    uv = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), K, D)[0][:, 0]
    return [
        v.tolist() if z > 0 and np.isfinite(v).all() else None
        for v, z in zip(uv, xyz[:, 2])
    ]


def draw(image, points, left):
    h, w = image.shape[:2]

    def pixel(p):
        return tuple(np.clip(np.rint(p), -100000, 100000).astype(int).tolist())

    if points[0] is None:
        return False
    x, y = points[0]
    if not (0 <= x < w and 0 <= y < h):
        return False
    origin = pixel(points[0])
    for end, color in zip(points[1:], AXES):
        if end is not None:
            for ink, width in [((18, 18, 18), 4), (color, 2)]:
                cv2.arrowedLine(
                    image, origin, pixel(end), ink, width, cv2.LINE_AA, tipLength=0.23
                )
    color = (255, 235, 15) if left else (180, 55, 255)
    label = (max(1, min(w - 17, origin[0] + 8)), max(16, origin[1] - 8))
    for ink, thickness in [((12, 12, 12), 4), (color, 2)]:
        if left:
            cv2.circle(image, origin, 5, ink, thickness, cv2.LINE_AA)
        else:
            cv2.drawMarker(
                image, origin, ink, cv2.MARKER_DIAMOND, 14, thickness, cv2.LINE_AA
            )
        cv2.putText(
            image,
            "L" if left else "R",
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            ink,
            thickness,
            cv2.LINE_AA,
        )
    cv2.circle(image, origin, 1, color, -1)
    return True


def images(cache, root, idx, view, frames):
    if cache:
        task = root.name.removeprefix("task_")
        src = json.loads((cache / "data" / task / "meta.json").read_text())["idx"]
        if src["episode_index"] != idx["episode_index"] or src["views"] != idx["views"]:
            raise ValueError("Cached episode or video mismatch")
        for f in frames:
            path = cache / "frames" / task / "head" / f"{f}.jpg"
            img = cv2.imread(str(path))
            if img is None:
                raise OSError(path)
            yield img
        return
    path = root / view["path"]
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - view["fps"]) > 0.01:
            raise ValueError(f"Video unavailable or FPS mismatch: {path}")
        for f in frames:
            target = f + view["frame_offset"]
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, target):
                raise OSError(f"Seek failed: {path} @ {target}")
            ok, img = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - target - 1) > 0.1:
                raise OSError(f"Decode failed: {path} @ {target}")
            yield img
    finally:
        cap.release()


def episode(args, root, idx, profile, dest):
    i, eid = idx["episode_index"], idx["agibot_episode_id"]
    n = profile["frames"]
    if (
        eid != profile["agibot_episode_id"]
        or not profile["numeric_ok"]
        or idx["kind"] != "tcp_next_state_terminal_hold"
    ):
        raise ValueError("Profile or TCP format mismatch")
    (view,) = [
        v for v in idx["views"] if Path(v["path"]).parts[1] == "observation.images.head"
    ]
    if not 0 <= view["frame_offset"] <= view["frames"] - n:
        raise ValueError("Bad video interval")
    with pq.ParquetFile(root / idx["data_path"]) as pf:
        b = pf.read_row_group(
            idx["row_group"],
            columns=["frame_index", "episode_index", "state_unified", "mask_state"],
        )
    m = b.schema.metadata
    if (
        len(b) != n
        or m[b"frame"] != b"head_optical"
        or json.loads(m[b"tcp"])["convention"] != "tcp-tip-v3"
        or int(m[b"agibot_episode_id"]) != eid
        or int(m[b"task_id"]) != profile["task_id"]
        or not np.all(b["episode_index"].to_numpy() == i)
        or not np.array_equal(b["frame_index"].to_numpy(), np.arange(n))
    ):
        raise ValueError("Wrong frame, pose convention or identity")
    lo, hi = idx["window"] if args.window else (0, n)
    if lo < 0 or hi > n:
        raise ValueError("Bad sampling window")
    frames = samples(lo, hi, args.frames)
    result = {
        "index": i,
        "id": eid,
        "video": view["path"],
        "frames": [],
        "warning": bool(view["irregular_pts"] or not view["ok"]),
    }
    for f, img in zip(frames, images(args.cache, root, idx, view, frames), strict=True):
        h, w = img.shape[:2]
        K, D = camera(profile["K_raw"], w, h, args.undistorted)
        result.update(K=K.tolist(), D=D.tolist(), size=[w, h])
        state = b["state_unified"][f].as_py()
        mask = b["mask_state"][f].as_py()
        stem = f"ep_{i:06}_{f:06}"
        row = {"frame": f, "videoFrame": view["frame_offset"] + f, "file": stem}
        overlay = img.copy()
        for side, start in [("left", 14), ("right", 21)]:
            if mask[start : start + 7] != [1] * 7:
                raise ValueError(f"Invalid {side} TCP at {f}")
            pose = state[start : start + 7]
            points = project(pose, K, D, args.axis_mm / 1000)
            row[side] = {
                "pose": pose,
                "uv": points,
                "visible": draw(overlay, points, side == "left"),
            }
        for suffix, data in [("", img), ("_tcp", overlay)]:
            if not cv2.imwrite(
                str(dest / (stem + suffix + ".jpg")),
                data,
                [cv2.IMWRITE_JPEG_QUALITY, 96],
            ):
                raise OSError("Cannot write image")
        result["frames"].append(row)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="LeRobot export root or one task_<id>")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profiles", type=Path, default=ROOT / "metadata/head.parquet")
    p.add_argument(
        "--cache",
        type=Path,
        help="Use matched standard_v3 preview JPEGs instead of videos",
    )
    p.add_argument("-n", "--frames", type=int, default=5)
    p.add_argument("--axis-mm", type=float, default=60)
    p.add_argument("--window", action="store_true", help="Sample training windows only")
    p.add_argument(
        "--undistorted", action="store_true", help="Already rectified input with same K"
    )
    args = p.parse_args()
    if args.frames < 1 or not 0 < args.axis_mm < float("inf"):
        p.error("N and axis length must be positive")
    roots = (
        [args.source]
        if args.source.name.startswith("task_")
        else sorted(args.source.glob("task_*"))
    )
    if not roots:
        p.error("No task directories")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "run": uuid.uuid4().hex,
        "axis": args.axis_mm,
        "tasks": [],
        "errors": [],
        "frames": 0,
        "sampling": "window" if args.window else "episode",
        "n": args.frames,
    }
    for root in roots:
        t = int(root.name.split("_")[1])
        dest = args.out / root.name
        dest.mkdir()
        profiles = pq.read_table(
            args.profiles, filters=[("task_id", "=", t)]
        ).to_pylist()
        by_id = {r["episode_index"]: r for r in profiles}
        entries = []
        with (root / "meta/unified_train_index.jsonl").open() as stream:
            for line in stream:
                idx = json.loads(line)
                i = idx["episode_index"]
                try:
                    entry = episode(args, root, idx, by_id[i], dest)
                except (ValueError, KeyError, OSError, cv2.error) as e:
                    report["errors"].append({"task": t, "index": i, "error": str(e)})
                    continue
                entries.append(entry)
                report["frames"] += len(entry["frames"])
        if entries:
            (dest / "data.js").write_text(
                f"register({t}," + json.dumps(entries, allow_nan=False) + ")"
            )
            report["tasks"].append({"task": t, "count": len(entries)})
        print(root.name, len(entries), "episodes")
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    (args.out / "catalog.js").write_text("const report=" + json.dumps(report))
    shutil.copyfile(
        Path(__file__).with_name("project_tcp.html"), args.out / "index.html"
    )
    print(args.out / "index.html", report["frames"], "frames")
    if report["errors"] or not report["frames"]:
        raise SystemExit("Incomplete report. See summary.json")


if __name__ == "__main__":
    main()
