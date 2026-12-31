"""Filter RoboTwin 30 Hz end-effector and joint trajectories for training."""

import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robotwin_process.aloha_fk import fk

DEFAULT_ROOT = Path("/mnt/sfs_turbo/public/datasets/robotwin_processed")


def flagged_transitions(state, cm=5.0, degrees=12.0):
    """Return zero-based source frames t of flagged transitions t -> t+1."""
    distance, angle = transition_metrics(state)
    return np.flatnonzero(((distance > cm) | (angle > degrees)).any(axis=1))


def transition_metrics(state):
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
    return distance, angle


def joint_angles(state):
    """Unwrap each joint within one episode, in radians."""
    if state.ndim != 2 or state.shape[1] != 14 or not len(state):
        raise ValueError(f"Invalid observation.state shape: {state.shape}")
    # Each arm has six angles in radians followed by one gripper opening.
    joints = state.reshape(-1, 2, 7)[:, :, :6].astype(np.float64)
    if not np.isfinite(joints).all():
        raise ValueError("Non-finite joint angle")
    return np.unwrap(joints, axis=0)


def has_full_turn(state):
    return bool(np.any(np.ptp(joint_angles(state), axis=0) >= 2 * np.pi))


def directional_turn(x):
    """R4: strongest consistent turn in at most 120 frame intervals (degrees)."""
    if np.ptp(x) < 300:
        return None
    travel = np.r_[0., np.cumsum(np.abs(np.diff(x)))]
    # Inspect every possible endpoint, bounded memory even for long episodes.
    best = None
    for start in range(len(x) - 1):
        ends = slice(start + 1, start + 121)
        delta = x[ends] - x[start]
        cost = travel[ends] - travel[start]
        valid = (abs(delta) >= 300) & (abs(delta) >= 0.9 * cost)
        if valid.any():
            j = int(np.argmax(np.where(valid, abs(delta), 0)))
            candidate = (abs(delta[j]), -j, start, start + j + 1, delta[j],
                         abs(delta[j]) / cost[j])
            if best is None or candidate > best:
                best = candidate
    if best is not None:
        _, _, start, end, net, ratio = best
        return dict(start=start, end=end, net_deg=net, consistency=ratio)


def arc_windows(pos, grip):
    """R5: resample continuous strokes and overlapping windows in cm."""
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    active = np.flatnonzero(steps > 0.1)
    opened = grip[active] > 0.5
    cuts = (np.diff(active) > 5) | (opened[1:] != opened[:-1])
    for part in np.split(active, np.flatnonzero(cuts) + 1):
        if len(part) < 8:
            continue
        lo, hi = part[0], part[-1] + 1
        distance = np.r_[0., steps[lo:hi].cumsum()]
        total = distance[-1]
        if total < 75:
            continue
        windows = [(0., total)]
        for length in (80, 100, 125, 150, 180, 210):
            room = total - length
            if room > 5:
                starts = np.linspace(0, room, int(np.ceil(room / 12)) + 1)
                windows.extend((s, s + length) for s in starts)
        samples = np.linspace(*np.array(windows).T, 31, axis=1)
        points = np.stack([np.interp(samples, distance, c)
                           for c in pos[lo:hi + 1].T], axis=-1)
        frames = np.interp(samples[:, [0, -1]], distance, np.arange(len(distance)))
        yield points, lo + np.rint(frames).astype(int)


def fit_arc(points):
    """Fit an algebraic circle in the two principal axes of a 3-D path."""
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    if length < 75:
        return None
    offset = points - points[0]
    chord = np.linalg.norm(offset[-1])
    if chord < 1e-8:  # Closed loop: distance from the coincident endpoints.
        deviation = np.linalg.norm(offset, axis=1).max()
    else:
        deviation = np.linalg.norm(np.cross(offset, offset[-1]), axis=1).max() / chord
    if deviation < 22:
        return None
    centered = points - points.mean(axis=0)
    eig, axes = np.linalg.eigh(centered.T @ centered)
    if eig[1] < 1e-9:
        return None
    xy = centered @ axes[:, 1:]
    # In centered PCA coordinates the normal equations are diagonal.
    center = (xy.T @ (xy ** 2).sum(axis=1)) / (2 * eig[1:])
    radial = xy - center
    radii = np.linalg.norm(radial, axis=1)
    radius = radii.mean()
    plane_rms = np.sqrt(max(0., eig[0]) / len(points))
    error = np.hypot(radii.std(), plane_rms) / radius
    angles = np.unwrap(np.arctan2(radial[:, 1], radial[:, 0]))
    increments = np.diff(np.degrees(angles))
    sweep = abs(increments.sum())
    max_step = abs(increments).max()
    ratio = sweep / max(abs(increments).sum(), 1e-8)
    if radius >= 14 and error <= .25 and sweep >= 240 and ratio >= .9 and max_step < 50:
        return dict(length_cm=length, radius_cm=radius, sweep_deg=sweep,
                    deviation_cm=deviation, consistency=ratio, relative_error=error,
                    max_step_deg=max_step)


def large_loop(pos, grip, base):
    """Keep the largest qualifying sweep with a simultaneous base turn."""
    if np.ptp(base) < 180:
        return None
    best = None
    for windows, bounds in arc_windows(pos, grip):
        for points, (a, b) in zip(windows, bounds):
            net = base[b] - base[a]
            if abs(net) < 180:
                continue
            arc = fit_arc(points)
            if arc and (best is None or arc["sweep_deg"] > best["sweep_deg"]):
                best = dict(start=int(a), end=int(b), base_deg=net, **arc)
    return best


def episode_hits(state, observations, cm=5., degrees=12.):
    """Report peak evidence per rule, arm and applicable joint."""
    angles = joint_angles(observations)
    if state is None:
        state = np.empty((len(observations), 30))
        state[:, :14] = observations
        state[:, 14:21] = fk(observations[:, :6], 0, "base-link6")
        state[:, 21:28] = fk(observations[:, 7:13], 1, "base-link6")
        state[:, 28:30] = observations[:, [6, 13]]
    distance, rotation = transition_metrics(state)
    if state.shape[1] < 30 or len(state) != len(angles) or not np.isfinite(state[:, 28:30]).all():
        raise ValueError("Missing gripper states or inconsistent frame counts")
    hits = []
    for arm, side in enumerate(("left", "right")):
        for rule, metric, threshold, unit in (
                ("R1", distance, cm, "distance_cm"), ("R2", rotation, degrees, "angle_deg")):
            if len(metric) and metric[:, arm].max() > threshold:
                t = int(metric[:, arm].argmax())
                hits.append(dict(rule=rule, arm=side, start=t, end=t+1,
                                 **{unit: metric[t, arm]}))
        for j, x in enumerate(angles[:, arm].T):
            if np.ptp(x) >= 2 * np.pi:
                a, b = sorted((int(x.argmin()), int(x.argmax())))
                hits.append(dict(rule="R3", arm=side, joint=j+1, start=a, end=b,
                                 range_deg=np.degrees(np.ptp(x))))
            if j in (0, 3, 5):
                turn = directional_turn(np.degrees(x))
                if turn:
                    hits.append(dict(rule="R4", arm=side, joint=j+1, **turn))
        start = 14 + 7 * arm
        pos = state[:, start:start+3].astype(float) * 100
        loop = large_loop(pos, state[:, 28+arm], np.degrees(angles[:, arm, 0]))
        if loop:
            hits.append(dict(rule="R5", arm=side, joint=1, **loop))
    return [{k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
             for k, v in hit.items()} for hit in hits]


def scan(dataset, cm, degrees):
    import pyarrow.parquet as pq

    info = json.loads((dataset / "meta/info.json").read_text())
    if info["fps"] != 30:
        raise ValueError(f"{dataset}: expected 30 fps")
    count = info["total_episodes"]
    start, stop = map(int, info["splits"]["train"].split(":"))
    if not 0 <= start <= stop <= count:
        raise ValueError(f"{dataset}: invalid train split")

    def read(folder, columns, optional=()):
        files = sorted((dataset / folder).glob("chunk-*/*.parquet"))
        if not files:
            raise FileNotFoundError(dataset / folder)
        if optional:
            names = pq.read_schema(files[0]).names
            columns.extend(key for key in optional if key in names)
        return pq.read_table(files, columns=columns, use_threads=False)

    meta = read("meta/episodes", ["episode_index", "length"]).to_pylist()
    data = read("data", ["episode_index", "frame_index", "observation.state"],
                optional=("state_unified", "mask_state"))
    if len(meta) != count or len(data) != info["total_frames"]:
        raise ValueError(f"{dataset}: metadata count mismatch")
    ids = data["episode_index"].to_numpy()
    frames = data["frame_index"].to_numpy()
    def matrix(column):
        states = data[column].combine_chunks()
        if states.null_count or not len(data):
            raise ValueError(f"{dataset}: missing {column}")
        values = states.values.to_numpy().reshape(len(data), -1)
        if hasattr(states, "offsets") and not np.all(np.diff(states.offsets.to_numpy()) == values.shape[1]):
            raise ValueError(f"{dataset}: inconsistent {column} dimensions")
        return values

    # A Parquet file may contain several episodes. Slice only after joining shards.
    values = matrix("state_unified") if "state_unified" in data.column_names else None
    pose_mask = None
    if values is not None and "mask_state" in data.column_names:
        mask = matrix("mask_state")
        if mask.shape != values.shape or mask.shape[1] < 28:
            raise ValueError(f"{dataset}: invalid mask_state shape")
        pose_mask = mask[:, 14:28]
    elif values is not None and values.shape[1] >= 28 and not values[:, 14:28].any():
        # Some older exports have zero padding without a validity mask.
        values = None
    joint_only = 0
    observations = matrix("observation.state")
    keep, excluded = [], []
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
                state = values[part] if values is not None else None
                if pose_mask is not None:
                    if not pose_mask[part].any():
                        state = None
                    elif not np.all(pose_mask[part] == 1):
                        raise ValueError("Incomplete or invalid end-effector mask")
                if state is None:
                    joint_only += 1
                hits = episode_hits(state, observations[part], cm, degrees)
            except ValueError as exc:
                raise ValueError(f"{dataset} episode {i}: {exc}") from exc
            if hits:
                excluded.append(dict(lerobot_path=str(dataset), episode_index=i, hits=hits))
            else:
                keep.append(i)
    if offset != len(data):
        raise ValueError(f"{dataset}: episode lengths do not cover all frames")
    if joint_only:
        print(f"{dataset}: {joint_only} joint-only episodes, computed base-link6 FK for R1/R2/R5", file=sys.stderr)
    return {"lerobot_path": str(dataset), "episodes": keep}, excluded


def write_manifests(train, excluded, output, rejected=None):
    if output != "-":
        rejected = Path(rejected) if rejected else Path(output).with_name("excluded.json")
        if Path(output).resolve() == rejected.resolve():
            raise ValueError("Training and exclusion outputs must differ")
    for path, rows in ((output, train), (rejected, excluded)):
        if path is None:
            continue
        text = "[\n" + ",\n".join("  " + json.dumps(r, allow_nan=False) for r in rows) + "\n]\n"
        if path == "-":
            sys.stdout.write(text)
        else:
            Path(path).write_text(text, encoding="utf-8")


def discover_datasets(root):
    """Find a dataset, direct children, or task/split directories in stable order."""
    root = root.absolute()
    if (root / "meta/info.json").is_file():
        return [root]
    datasets = []
    for child in sorted(root.glob("*")):
        if not child.is_dir():
            continue
        if (child / "meta/info.json").is_file():
            datasets.append(child)
        else:
            datasets.extend(path for path in sorted(child.glob("*"))
                            if (path / "meta/info.json").is_file())
    return datasets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", default="train.json", help="Use - for stdout")
    parser.add_argument("--excluded", help="Defaults to excluded.json beside the training file")
    parser.add_argument("--bundle", action="store_true", help="Stream both manifests as JSON to stdout")
    parser.add_argument("--cm", type=float, default=5.0)
    parser.add_argument("--degrees", type=float, default=12.0)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or not all(math.isfinite(x) and x > 0 for x in (args.cm, args.degrees)):
        parser.error("workers and thresholds must be positive and finite")
    datasets = discover_datasets(args.root)
    if not datasets:
        parser.error(f"No LeRobot datasets with meta/info.json found under {args.root}")
    with ThreadPoolExecutor(args.workers) as pool:
        results = pool.map(lambda p: scan(p, args.cm, args.degrees), datasets)
        manifest, excluded = [], []
        for retained, rejected in results:
            if retained["episodes"]:
                manifest.append(retained)
            excluded.extend(rejected)
    if not manifest:
        parser.error("No episodes retained")
    if args.bundle:
        json.dump(dict(train=manifest, excluded=excluded), sys.stdout, allow_nan=False)
    else:
        write_manifests(manifest, excluded, args.output, args.excluded)
    print(f"{len(datasets)} datasets, {sum(len(r['episodes']) for r in manifest)} episodes retained",
          file=sys.stderr)


if __name__ == "__main__":
    main()
