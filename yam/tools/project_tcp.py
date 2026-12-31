"""Build a local TCP review page from sample_tcp.py output."""

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from kinematics import ROOT, poses
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(ROOT.parent))
from agibot.tools.project_tcp import draw, project


def build(src, out, axis):
    raw = (src / "samples.json").read_bytes()
    data = json.loads(raw)
    report = {
        "run": hashlib.sha256(raw).hexdigest()[:16],
        "train": data["train"],
        "axis": axis,
        "by_task": data.get("by_task", False),
        "seed": data["seed"],
        "frames": 0,
        "groups": [],
        "in_image": {"left": 0, "right": 0},
        "max_fk_mm": 0.0,
        "max_fk_deg": 0.0,
    }
    results = {}
    for e in data["episodes"]:
        group = e["group"]
        camera = data["cameras"][group]
        k = np.array(camera["K"], dtype=float)
        e.update(size=camera["resolution"], K=camera["K"], D=[0] * 5)
        dest = out / group
        dest.mkdir(exist_ok=True, parents=True)
        for row in e["frames"]:
            name = row["file"]
            path = src / group / (name + ".jpg")
            img = cv2.imread(str(path))
            if img is None or list(img.shape[1::-1]) != e["size"]:
                raise ValueError(f"Missing or incorrectly sized image {path}")
            s = np.asarray(row.pop("state"))
            for arm, side in enumerate(("left", "right")):
                start = 14 + 7 * arm
                pose = s[start : start + 7]
                fk = poses(s[None, arm * 7 : arm * 7 + 6], camera, arm)[0]
                mm = float(np.linalg.norm(fk[:3] - pose[:3]) * 1000)
                deg = float(
                    np.degrees(
                        (Rotation.from_quat(fk[3:]).inv() * Rotation.from_quat(pose[3:])).magnitude()
                    )
                )
                if not (mm < 0.01 and deg < 0.001 and 0 <= s[28 + arm] <= 1):
                    raise ValueError(f"{name} {side}: FK or opening check failed")
                report["max_fk_mm"] = max(report["max_fk_mm"], mm)
                report["max_fk_deg"] = max(report["max_fk_deg"], deg)
                uv = project(pose, k, np.zeros(5), axis / 1000)
                inside = draw(img, uv, arm == 0)
                row[side] = {
                    "pose": pose.tolist(),
                    "uv": uv,
                    "visible": inside,
                    "opening": float(s[28 + arm]),
                }
                report["in_image"][side] += int(inside)
            shutil.copyfile(path, dest / path.name)
            if not cv2.imwrite(str(dest / (name + "_tcp.jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 96]):
                raise OSError(name)
            report["frames"] += 1
        key = str(e["task_index"]) if report["by_task"] else group
        results.setdefault(key, []).append(e)
    for group, entries in results.items():
        report["groups"].append(
            {
                "group": group,
                "count": len(entries),
                "label": f"{group} · {entries[0]['task']}" if report["by_task"] else group,
            }
        )
    if report["by_task"]:
        with (out / "samples.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "task_index",
                    "task",
                    "episode_index",
                    "source_episode_id",
                    "camera_class",
                    "length",
                    "frame_indices",
                    "head_video_offset",
                ]
            )
            for e in data["episodes"]:
                writer.writerow(
                    [
                        e["task_index"],
                        e["task"],
                        e["index"],
                        e["id"],
                        e["group"],
                        e["length"],
                        " ".join(str(f["frame"]) for f in e["frames"]),
                        e["offset"],
                    ]
                )
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "catalog.js").write_text(
        "const report="
        + json.dumps(report)
        + ";const records="
        + json.dumps(results, ensure_ascii=False, allow_nan=False)
    )
    shutil.copyfile(Path(__file__).with_suffix(".html"), out / "index.html")
    print(report["frames"], report["in_image"], report["max_fk_mm"], report["max_fk_deg"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--axis-mm", type=float, default=60)
    args = parser.parse_args()
    if not 0 < args.axis_mm < float("inf") or args.out.exists():
        parser.error("Provide positive axis length and a new output directory")
    build(args.samples, args.out, args.axis_mm)
