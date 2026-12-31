"""Read-only RoboTwin mask audit for VeOmni ActionTemplate55. No video or torch needed."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_ROOT = Path("/efs-mi-east4-hpc/EmbodiedDatasets/robotwin_processed_eef/v0")
CASES = [
    ("RoboTwin__place_a2b_left/randomized", 30, 124),
    ("RoboTwin__place_burger_fries/randomized", 434, 178),
]
MASKS = ("mask_state", "mask_action")
QUATS = ((17, 21), (24, 28))


def project(values, mapping):
    if mapping is None:
        if values.shape[1] != 55:
            raise ValueError(f"expected 55 channels, got {values.shape[1]}")
        return values
    if (mapping.shape != (55,) or mapping.dtype.kind not in "iu"
            or (mapping < -1).any() or (mapping >= values.shape[1]).any()):
        raise ValueError("expected 55 source indices, -1 for unused channels")
    return np.where(mapping >= 0, values[:, mapping.clip(min=0)], 0)


def inspect_masks(state, action, state_mapping=None, action_mapping=None):
    errors = {}
    for name, raw in zip(MASKS, (state, action)):
        errors[name + "_nonbinary"] = ~((raw == 0) | (raw == 1)).all(axis=1)
    sm = project(state, state_mapping).astype(bool)
    am = project(action, action_mapping).astype(bool)
    for name, mask in zip(MASKS, (sm, am)):
        errors[name + "_empty"] = ~mask.any(axis=1)
        errors[name + "_reserved"] = mask[:, 51:].any(axis=1)
        for lo, hi in QUATS:
            q = mask[:, lo:hi]
            errors[f"{name}_partial_quat_{lo}"] = q.any(axis=1) & ~q.all(axis=1)
    # ActionTemplate55.required_anchor_mask: hands and grippers are absolute.
    missing = am & ~sm
    missing[:, 28:42] = False
    errors["missing_anchor"] = missing.any(axis=1)
    return sm, am, missing, errors


def matrix(table, name):
    col = table[name].combine_chunks()
    if col.null_count or col.values.null_count:
        raise ValueError(f"null values in {name}")
    values = col.values.to_numpy(zero_copy_only=False).reshape(len(table), -1)
    if hasattr(col, "offsets") and not (np.diff(col.offsets.to_numpy()) == values.shape[1]).all():
        raise ValueError(f"ragged {name}")
    return values


def audit(root, episode=None, frame=None, *, mappings=(None, None), limit=3):
    files = sorted((root / "data").glob("chunk-*/*.parquet"))
    if not files:
        raise FileNotFoundError(root / "data")
    print(f"\n{root}", flush=True)
    columns = ["episode_index", "frame_index", *MASKS]
    counts, changed = Counter(), set()
    total = bad = shown = found = 0
    channels = np.zeros(55, dtype=np.int64)
    previous = None
    for path in files:
        if episode is None:
            batches = pq.ParquetFile(path).iter_batches(batch_size=8192, columns=columns)
        else:
            table = pq.read_table(path, columns=columns + ["state_unified", "action_unified"],
                                  filters=[("episode_index", "=", episode)])
            batches = table.to_batches(max_chunksize=8192)
        for batch in batches:
            if not len(batch):
                continue
            data = pa.Table.from_batches([batch])
            ids, frames = (data[key].to_numpy() for key in columns[:2])
            raw = [matrix(data, key) for key in MASKS]
            sm, am, missing, errors = inspect_masks(*raw, *mappings)
            invalid = np.logical_or.reduce(list(errors.values()))
            channels += missing.sum(axis=0)
            counts.update({k: int(v.sum()) for k, v in errors.items() if v.any()})
            total += len(data)
            bad += int(invalid.sum())
            # A change only fails the reader if a sampled window crosses it.
            for mask in raw:
                switch = (mask[1:] != mask[:-1]).any(axis=1) & (ids[1:] == ids[:-1])
                changed.update(ids[1:][switch].tolist())
            if previous is not None and previous[0] == ids[0]:
                if any(not np.array_equal(x, y[0]) for x, y in zip(previous[1], raw)):
                    changed.add(int(ids[0]))
            previous = ids[-1], [x[-1].copy() for x in raw]
            targets = np.flatnonzero(frames == frame) if frame is not None else []
            found += len(targets)
            examples = np.flatnonzero(invalid)[:limit - shown]
            shown += len(examples)
            for i in sorted(set(targets).union(examples)):
                print(f"  {path.parent.name}/{path.name} episode={ids[i]} t={frames[i]}",
                      "errors=", [k for k, v in errors.items() if v[i]])
                for label, mask in (("state", sm), ("action", am), ("missing", missing)):
                    print(f"    {label}:", np.flatnonzero(mask[i]).tolist())
                if episode is not None:
                    for name in ("state_unified", "action_unified"):
                        print(f"    {name}[14:28]:", data[name][i].as_py()[14:28])
    if not total or (frame is not None and found != 1):
        raise ValueError(f"episode={episode} t={frame}: expected one match, got {found}")
    print(f"  rows={total} invalid={bad} reasons={dict(counts)}")
    print("  missing channel -> rows:", {int(i): int(channels[i]) for i in np.flatnonzero(channels)})
    if changed:
        print("  WARNING masks changed within episodes:", sorted(changed)[:20], "count=", len(changed))
    return bad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="Audit all rows under root")
    mode.add_argument("--sample", nargs=2, type=int, metavar=("EPISODE", "FRAME"),
                      help="Use a single dataset as root and inspect the entire selected episode")
    parser.add_argument("--limit", type=int, default=3, help="Max failing examples per dataset")
    parser.add_argument("--mappings", type=Path, help="JSON with state_mapping and/or action_mapping")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    config = json.loads(args.mappings.read_text()) if args.mappings else {}
    mappings = tuple(None if config.get(k) is None else np.asarray(config[k])
                     for k in ("state_mapping", "action_mapping"))
    if args.all:
        jobs = [(p.parent.parent, None, None) for pattern in (
            "meta/info.json", "*/meta/info.json", "*/*/meta/info.json")
            for p in sorted(args.root.glob(pattern)) if ".camera-backup" not in p.parts]
    elif args.sample:
        jobs = [(args.root, *args.sample)]
    else:
        jobs = [(args.root / task, ep, t) for task, ep, t in CASES]
    if not jobs:
        parser.error(f"No LeRobot datasets under {args.root}")
    failures = invalid = 0
    for root, ep, t in jobs:
        try:
            invalid += audit(root, ep, t, mappings=mappings, limit=args.limit)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures += 1
            print(f"ERROR {root}: {exc}", file=sys.stderr)
    print(f"datasets={len(jobs)} read_errors={failures} invalid_rows={invalid}")
    return 2 if failures else int(invalid > 0)


if __name__ == "__main__":
    sys.exit(main())
