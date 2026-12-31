"""Rebuild the pinned YAM whitelist and geometry from a local calibration snapshot."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parents[1] / "MolmoAct2"
CAL = DATA / "standard_roi/calibration"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def freeze():
    episodes = {int(r["episode_index"]): r for r in read(CAL / "episode_classes.csv")}
    counts = Counter(r["class"] for r in episodes.values())
    scores = defaultdict(dict)
    for r in read(CAL / "frames.csv"):
        i, frame = int(r["episode_index"]), int(r["frame_index"])
        assert episodes[i]["class"] == r["class"] and frame not in scores[i]
        scores[i][frame] = float(r["p90"] or "nan")
    rows = []
    groups = set()
    for i, r in enumerate(read(CAL.parent / "meta.csv")):
        g = episodes[i]["class"]
        assert i == int(r["episode_index"]) and episodes[i]["task"] == r["task"]
        assert len(scores[i]) == 3
        p = [scores[i][int(r[f"frame{j}"])] for j in range(3)]
        if counts[g] > 100 and all(math.isfinite(v) and 0 <= v < 10 for v in p):
            rows.append([i, g, r["length"], r["task"], max(p)])
            groups.add(g)
    assert len(episodes) == len(scores) == 32234 and len(rows) == 31153 and len(groups) == 18
    with (ROOT / "metadata/episodes.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["episode_index", "class", "length", "task", "max_p90_px"])
        w.writerows(rows)
    keys = ["K", "resolution", "spacing_mm", "T_top_optical_from_left_base_m"]
    cameras = {
        m["group"]: {k: m[k] for k in keys}
        for m in json.loads((CAL / "parameters.json").read_text())
        if m["group"] in groups
    }
    assert cameras.keys() == groups
    save(ROOT / "metadata/cameras.json", cameras)


def geometry():
    # Same joint transforms and meshes as the calibration renderer.
    models = DATA / "samples"
    model = json.loads((models / "station.json").read_text())
    joints = model["joints"]
    for side in ("left_", "right_"):
        tips = []
        for j, name in enumerate(("tip_left", "tip_right"), 7):
            _, p, r = model["links"][side + name][0]
            _, _, t, b, axis = joints[side + f"joint{j}"]
            rot = Rotation.from_euler("xyz", b)
            assert np.allclose(rot.apply(axis), [-1 if j == 7 else 1, 0, 0])
            v = np.fromfile(models / "assets" / f"{name}.stl", offset=84, dtype="3f4,(3,3)f4,u2")[
                "f1"
            ].reshape(-1, 3)
            vertices = rot.apply(Rotation.from_euler("xyz", r).apply(v) + p) + t
            top = vertices[vertices[:, 2] >= vertices[:, 2].max() - 1e-7]
            tips.append((top.min(0) + top.max(0)) / 2)
        tcp = np.mean(tips, axis=0)
        assert np.linalg.norm(tcp[:2]) < 1e-5 and joints[side + "camera_joint"][2][1] < 0
        chain = [joints[side + f"joint{j}"][2:] for j in range(1, 7)]
        if side == "left_":
            left, z = chain, tcp[2]
        else:
            assert np.allclose(chain, left) and np.isclose(z, tcp[2])
    save(ROOT / "assets/kinematics.json", {"joints_xyz_rpy_axis": left, "tcp_z_m": z})


if __name__ == "__main__":
    freeze()
    geometry()
