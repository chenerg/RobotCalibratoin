# SPDX-License-Identifier: OpenMDW-1.1
"""Compute exact unified55 statistics separately for each LeRobot v3 root.

Use two bounded-memory scans by default and write only <root>/meta/causal_action_stats.json.
Every valid full block start has equal weight. Episodes must be stored in a single
Parquet file, as in the Cosmos3 frame reader. No video, Torch or trainer imports.
"""

import argparse
import glob
import hashlib
import json
import os
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path

import numpy as np


ROTATIONS = (slice(17, 21), slice(24, 28))
COLUMNS = ["episode_index", "frame_index", "state_unified", "action_unified", "mask_state", "mask_action"]
ROOT_STATS = "meta/causal_action_stats.json"


def discover_dataset_roots(pattern):
    """Find LeRobot roots under a directory or glob, stopping at each dataset."""

    def raise_walk_error(error):
        raise error

    paths = [pattern] if Path(pattern).is_dir() else glob.glob(pattern)
    roots = set()
    for path in paths:
        if not Path(path).is_dir():
            continue
        for directory, children, _ in os.walk(Path(path).resolve(), onerror=raise_walk_error):
            root = Path(directory)
            if "meta" not in children or not (root / "meta/info.json").is_file():
                continue
            if not (root / "data").is_dir():
                raise ValueError(f"Missing data directory: {root}")
            roots.add(root)
            children.clear()
    if not roots:
        raise ValueError(f"No LeRobot datasets found under {pattern}")
    return sorted(roots)


def unit(q):
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norm, 1e-8)
    pivot = np.where(q[..., 3:] != 0, q[..., 3:], np.take_along_axis(q, np.abs(q).argmax(-1, keepdims=True), axis=-1))
    return np.where(pivot < 0, -q, q)


def sanitize(x, mask):
    if mask[51:].any() or not mask.any():
        raise ValueError("Empty mask or active reserved channel")
    x = np.where(mask, x, 0).astype(np.float32)
    bad = ~np.isfinite(x).all(axis=1)
    for group in ROTATIONS:
        if mask[group].any():
            if not mask[group].all():
                raise ValueError("Partial quaternion mask")
            bad |= np.linalg.norm(x[:, group], axis=1) < 1e-8
            x[:, group] = unit(x[:, group])
    return x, bad


def relative_rotation(anchor, target):
    """inverse(anchor) * target in xyzw order, with contiguous component arrays."""
    ax, ay, az, aw = anchor
    bx, by, bz, bw = target
    ax, ay, az = -ax, -ay, -az
    x = aw * bx + bw * ax + (ay * bz - az * by)
    y = aw * by + bw * ay + (az * bx - ax * bz)
    z = aw * bz + bw * az + (ax * by - ay * bx)
    w = aw * bw - (ax * bx + ay * by + az * bz)
    norm = np.maximum(np.sqrt(x * x + y * y + z * z + w * w), 1e-8)
    for component in (x, y, z, w):
        component /= norm
    flip = w < 0
    # At 180 degrees use the same largest-component tie break as unit().
    zero = w == 0
    if zero.any():
        q = np.stack([c[zero] for c in (x, y, z, w)], axis=-1)
        flip[zero] = np.take_along_axis(q, np.abs(q).argmax(-1, keepdims=True), axis=-1)[:, 0] < 0
    for component in (x, y, z, w):
        np.negative(component, out=component, where=flip)
        yield component


def append_actions(columns, x, y, mask, chosen, block):
    # Overlapping windows share the same targets. Normalize once per input frame
    # and emit only active channels, in block-major order, without a 55D cube.
    scalars = mask.copy()
    rotations = {}
    for group in ROTATIONS:
        if mask[group].all():
            scalars[group] = False
            rotations[group.start] = (unit(x[:, group]).T.copy(), unit(y[:, group]).T.copy())
    x, y = np.ascontiguousarray(x.T), np.ascontiguousarray(y.T)
    windows = np.lib.stride_tricks.sliding_window_view(y, block, axis=1)
    for offset in range(0, len(chosen), 2048):
        ids = chosen[offset : offset + 2048]
        starts = slice(ids[0], ids[-1] + 1) if ids[-1] - ids[0] + 1 == len(ids) else ids
        for i in np.flatnonzero(scalars):
            values = windows[i, starts]
            if not 28 <= i < 42:
                values = values - x[i, starts, None]
            columns[i].extend(np.ascontiguousarray(values).data.cast("B"))
        for first, (anchors, targets) in rotations.items():
            target = np.lib.stride_tricks.sliding_window_view(targets, block, axis=1)[:, starts]
            for j, values in enumerate(relative_rotation(anchors[:, starts, None], target)):
                columns[first + j].extend(np.ascontiguousarray(values).data.cast("B"))


def any_in_window(bad, size):
    prefix = np.concatenate(([0], np.cumsum(bad)))
    return prefix[size:] != prefix[:-size]


class BinnedColumn:
    """Exact float32 order statistics using two 16-bit radix passes.

    Only one batch per column can be in flight. Serializing updates within
    a column keeps the reduction order independent of the thread count.
    """

    BATCH_BYTES = 512 * 1024
    BINS = 1 << 16

    def __init__(self, pool):
        self.pool = pool
        self.pending = None
        self.batch = bytearray()
        self.size = 0
        self.total = self.squared = 0.0
        self.minimum, self.maximum = float("inf"), -float("inf")
        self.coarse = np.zeros(self.BINS, dtype=np.int64)
        self.fine = {}

    def __len__(self):
        return self.size

    def extend(self, data):
        for start in range(0, len(data), self.BATCH_BYTES):
            chunk = data[start : start + self.BATCH_BYTES]
            self.size += len(chunk)
            self.batch.extend(chunk)
            if len(self.batch) >= self.BATCH_BYTES:
                self._wait()
                self.pending = self.pool.submit(self._update, self.batch)
                self.batch = bytearray()

    def _wait(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def _flush(self):
        self._wait()
        if self.batch:
            self._update(self.batch)
            self.batch = bytearray()

    def _update(self, data):
        x = np.frombuffer(data, dtype=np.float32)
        # Flip the sign bit for positives, invert all bits for negatives.
        # Unsigned ordering of the resulting keys is numerical float ordering.
        bits = x.view(np.uint32)
        keys = bits ^ ((x.view(np.int32) >> 31).view(np.uint32) | np.uint32(0x80000000))
        high = keys >> 16
        if self.coarse is not None:
            lo, hi = float(x.min()), float(x.max())
            if not np.isfinite([lo, hi]).all():
                raise ValueError("Non-finite encoded samples")
            self.minimum = min(self.minimum, lo)
            self.maximum = max(self.maximum, hi)
            self.total += float(x.sum(dtype=np.float64))
            self.coarse += np.bincount(high, minlength=self.BINS)
        else:
            self.squared += float(np.square(x.astype(np.float64) - self.mean).sum())
            for prefix, counts in self.fine.items():
                low = keys[high == prefix] & 0xffff
                if low.size:
                    counts += np.bincount(low, minlength=self.BINS)

    def begin_second_pass(self):
        self._flush()
        self.count = self.size // 4
        self.size = 0
        if self.count:
            self.mean = self.total / self.count
            positions = (self.count - 1) * np.array([0.01, 0.99])
            self.weights = positions - np.floor(positions)
            ranks = np.stack([np.floor(positions), np.ceil(positions)], axis=1).astype(np.int64)
            ends = self.coarse.cumsum()
            self.targets = []
            self.expected = {}
            for rank in ranks.flat:
                prefix = int(ends.searchsorted(rank, side="right"))
                before = ends[prefix - 1] if prefix else 0
                self.targets.append((prefix, rank - before))
                self.expected[prefix] = self.coarse[prefix]
            self.fine = {p: np.zeros(self.BINS, dtype=np.int64) for p in self.expected}
        self.coarse = None

    def statistics(self):
        self._flush()
        if self.size != self.count * 4:
            raise ValueError("Sample counts changed between statistics passes")
        ends = {p: counts.cumsum() for p, counts in self.fine.items()}
        if any(c[-1] != self.expected[p] for p, c in ends.items()):
            raise ValueError("Quantile bucket counts changed between statistics passes")
        bits = []
        for prefix, rank in self.targets:
            key = (prefix << 16) | int(ends[prefix].searchsorted(rank, side="right"))
            bits.append(key ^ (0x80000000 if key >= 0x80000000 else 0xffffffff))
        pairs = np.array(bits, dtype=np.uint32).view(np.float32).reshape(2, 2)
        # Retain NumPy's float32 subtraction and float64 linear interpolation.
        q01, q99 = (float(np.quantile(pair, [w], method="linear")[0])
                    for pair, w in zip(pairs, self.weights, strict=True))
        return self.count, self.minimum, self.maximum, self.mean, float(np.sqrt(self.squared / self.count)), q01, q99


class DiskColumn:
    """Append sequentially, then map only while computing this channel's exact statistics."""

    def __init__(self, stack, directory):
        self.file = stack.enter_context(tempfile.TemporaryFile(dir=directory))

    def extend(self, data):
        self.file.write(data)

    def __len__(self):
        return self.file.tell()

    def buffer(self):
        self.file.flush()
        return np.memmap(self.file, dtype=np.float32, mode="r+")


def append_rows(columns, x, mask):
    # Materialize the active columns together, contiguous in sample order.
    indices = np.flatnonzero(mask)
    for i, column in zip(indices, x.T[indices], strict=True):
        columns[i].extend(column.data.cast("B"))


def group_starts(sm, am, starts):
    """Avoid sorting a 110-column matrix when masks are constant throughout the episode."""
    if (sm == sm[0]).all() and (am == am[0]).all():
        yield sm[0].astype(bool), am[0].astype(bool), starts
        return
    patterns, groups = np.unique(np.hstack([sm[starts], am[starts]]), axis=0, return_inverse=True)
    for group, pattern in enumerate(patterns):
        s, a = pattern.astype(bool).reshape(2, 55)
        yield s, a, starts[groups.reshape(-1) == group]


def matrix(col):
    array = col.combine_chunks()
    flat = array.flatten()
    widths = np.diff(array.offsets.to_numpy()) if hasattr(array, "offsets") else np.asarray(array.type.list_size)
    if array.null_count or flat.null_count or (widths != 55).any():
        raise ValueError("Expected non-null 55D rows")
    return flat.to_numpy(zero_copy_only=False).reshape(len(array), 55)


def collect(root, paths, block, index, selection, column_factory=bytearray, *, samples=None, phase="collecting"):
    import pyarrow.parquet as pq

    if samples is None:
        samples = {name: [column_factory() for _ in range(55)] for name in ("state", "action")}
    mask_counts = Counter()
    info = json.loads((root / "meta/info.json").read_text())
    windows = {}
    if index:
        with (root / index).open() as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    ep = row["episode_index"]
                    if ep in windows:
                        raise ValueError(f"Duplicate episode {ep} in {root / index}")
                    windows[ep] = row["window"]
    seen = set()
    selected_frames = frames = available = invalid = used = 0
    start_time = last = time.monotonic()
    print(f"{root} {phase} files={len(paths)} frames={info['total_frames']}", flush=True)
    for file_no, path in enumerate(paths, 1):
        with pq.ParquetFile(path) as f:
            table = f.read(columns=COLUMNS, use_threads=False)
        episodes = table["episode_index"].to_numpy()
        frame_ids = table["frame_index"].to_numpy()
        data = [matrix(table[c]) for c in COLUMNS[2:]]
        frames += len(episodes)
        ends = np.r_[0, np.flatnonzero(np.diff(episodes)) + 1, len(episodes)]
        for start, end in zip(ends[:-1], ends[1:], strict=True):
            ep = int(episodes[start])
            if ep in seen or not np.array_equal(frame_ids[start:end], np.arange(end - start)):
                raise ValueError(f"Split or out-of-order episode {ep} in {path}")
            seen.add(ep)
            if selection is not None and ep not in selection:
                continue
            selected_frames += int(end - start)
            if index and ep not in windows:
                raise ValueError(f"Missing window for episode {ep} in {root / index}")
            lo, hi = windows[ep] if index else (0, end - start)
            lo, hi = max(0, lo), min(end - start, hi)
            n = int(hi - lo - block)
            if n <= 0:
                continue
            state, action, sm, am = (x[start + lo : start + hi] for x in data)
            action, am = action[:-1], am[:-1]
            for mask in (sm, am):
                if not np.isin(mask, [0, 1]).all():
                    raise ValueError(f"Nonbinary mask in {path}")
            # Exclude a block if its feature masks change inside the read interval.
            bad = any_in_window((sm[1:] != sm[:-1]).any(1), block)
            if block > 1:
                bad |= any_in_window((am[1:] != am[:-1]).any(1), block - 1)
            available += n
            starts = np.flatnonzero(~bad)
            invalid += n - len(starts)
            if not len(starts):
                continue
            for s, a, chosen in group_starts(sm, am, starts):
                relative = a.copy()
                relative[28:42] = False
                if (relative & ~s).any():
                    raise ValueError(f"Missing anchor channels in {path}")
                x, bx = sanitize(state, s)
                y, by = sanitize(action, a)
                bad = any_in_window(bx, block + 1) | any_in_window(by, block)
                invalid += int(bad[chosen].sum())
                chosen = chosen[~bad[chosen]]
                if not len(chosen):
                    continue
                mask_counts[tuple(s.tolist()), tuple(a.tolist())] += len(chosen)
                used += len(chosen)
                append_rows(samples["state"], x[chosen], s)
                append_actions(samples["action"], x, y, a, chosen, block)
        now = time.monotonic()
        if now - last >= 30 or file_no == len(paths):
            size = sum(len(c) for cols in samples.values() for c in cols)
            print(
                f"{root} {phase} files={file_no}/{len(paths)} frames={frames}/{info['total_frames']} "
                f"({frames / max(1, info['total_frames']):.2%}) blocks={used} "
                f"processed={size / 2**30:.2f} GiB elapsed={now - start_time:.0f}s",
                flush=True,
            )
            last = now
    if frames != info["total_frames"] or len(seen) != info["total_episodes"]:
        raise ValueError(f"Incomplete root {root}: {frames} frames, {len(seen)} episodes")
    if selection is not None and selection - seen:
        raise ValueError(f"Unknown episodes in {root}: {sorted(selection - seen)}")
    sources = [
        dict(source=str(root), blocks=count, state_mask=list(s), action_mask=list(a))
        for (s, a), count in sorted(mask_counts.items())
    ]
    row = dict(
        root=str(root),
        episodes=len(seen if selection is None else selection),
        frames=selected_frames,
        available_blocks=available,
        skipped_invalid_blocks=invalid,
        blocks=used,
    )
    return samples, sources, row


def summarize(column, i):
    if not len(column):
        return [0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    if isinstance(column, BinnedColumn):
        count, minimum, maximum, mean, std, q01, q99 = column.statistics()
    else:
        count, minimum, maximum, mean, std, q01, q99 = buffer_statistics(column)
    low, high = (-1.0, 1.0) if any(g.start <= i < g.stop for g in ROTATIONS) else (q01, q99)
    return [count, True, minimum, maximum, mean, std, q01, q99, low, high]


def buffer_statistics(column):
    # Partition the original float32 buffer in place after computing the moments.
    buffer = column.buffer() if isinstance(column, DiskColumn) else column
    x = np.frombuffer(buffer, dtype=np.float32)
    # np.std can create a float64 copy of a multi-billion-row channel.
    mean = float(x.mean(dtype=np.float64))
    squared = sum(np.square(x[j : j + 2**20].astype(np.float64) - mean).sum() for j in range(0, len(x), 2**20))
    std = float(np.sqrt(squared / len(x)))
    minimum, maximum = float(x.min()), float(x.max())
    q01, q99 = map(float, np.quantile(x, [0.01, 0.99], overwrite_input=True, method="linear"))
    return len(x), minimum, maximum, mean, std, q01, q99


def save_json(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path.write_text(payload)


def manifest_selections(records):
    for record in records:
        root = Path(record["lerobot_path"]).resolve()
        ids = record["episodes"]
        if not ids:
            continue
        if any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid episode list: {root}")
        yield root, set(ids)


def input_signature(root, paths, selection, block, index):
    """Detect changed selection, geometry or source files without rescanning Parquet on resume."""
    digest = hashlib.sha256(json.dumps([str(root), sorted(selection) if selection else None, block, index]).encode())
    metadata = [root / "meta/info.json"]
    if index:
        metadata.append(root / index)
    for path in [*metadata, *paths]:
        stat = path.stat()
        digest.update(json.dumps([str(path), stat.st_size, stat.st_mtime_ns]).encode())
    return digest.hexdigest()


def validate_sources(data):
    """Require complete block coverage and agreement with per-channel sample counts."""
    meta = data["provenance"]
    root = meta["roots"][0]
    sources = meta.get("sources")
    if not isinstance(sources, list):
        raise ValueError("Missing provenance.sources. Rerun compute_action_stats.py --resume")

    blocks = 0
    counts = {"state": [0] * 55, "action": [0] * 55}
    for source in sources:
        if not isinstance(source, dict) or source.get("source") != root["root"]:
            raise ValueError("Unexpected root in provenance.sources")
        n = source.get("blocks")
        if type(n) is not int or n <= 0:
            raise ValueError("Invalid block count in provenance.sources")
        blocks += n
        for name, totals in counts.items():
            mask = source.get(f"{name}_mask")
            if (
                not isinstance(mask, list)
                or len(mask) != 55
                or not all(type(x) is bool for x in mask)
                or not any(mask)
            ):
                raise ValueError(f"Invalid {name}_mask in provenance.sources")
            for i, active in enumerate(mask):
                if active:
                    totals[i] += n

    if blocks != root["blocks"] or blocks != meta["blocks"]:
        raise ValueError("Block counts disagree with provenance.sources")
    for name, totals in counts.items():
        steps = meta["geometry"]["actions_per_block"] if name == "action" else 1
        if [n * steps for n in totals] != data[name]["valid_counts"]:
            raise ValueError(f"{name} valid_counts disagree with provenance.sources")


def process(job):
    root, selection, manifest, args = job
    output = root / ROOT_STATS
    paths = sorted((root / "data").glob("*/*.parquet"))
    index = args.episode_window_index
    manifests = [manifest] if manifest else []
    signature = input_signature(root, paths, selection, args.block, index)
    if args.resume and output.is_file():
        try:
            data = json.loads(output.read_text())
            validate_sources(data)
            previous = data["provenance"]
        except (ValueError, KeyError, IndexError, TypeError):
            # Recompute interrupted or legacy files without complete mask records.
            previous = {}
        if (
            previous.get("input_signature") == signature
            and previous.get("method") == "exact"
            and previous.get("manifests") == manifests
        ):
            return previous["blocks"], f"reused {output}"

    with ExitStack() as stack:
        if args.in_memory or args.scratch_dir:
            factory = bytearray if args.in_memory else lambda: DiskColumn(stack, args.scratch_dir)
            samples, sources, row = collect(root, paths, args.block, index, selection, factory)
        else:
            with ThreadPoolExecutor(max_workers=args.quantile_workers) as pool:
                samples, sources, row = collect(
                    root, paths, args.block, index, selection, lambda: BinnedColumn(pool), phase="pass=1/2 coarse"
                )
                for columns in samples.values():
                    for column in columns:
                        column.begin_second_pass()
                _, groups, second = collect(
                    root, paths, args.block, index, selection, samples=samples, phase="pass=2/2 fine"
                )
            if (
                groups != sources or row != second
                or signature != input_signature(root, paths, selection, args.block, index)
            ):
                raise ValueError(f"Inputs changed between statistics passes for {root}")
        result = compute_statistics(samples, sources, row, args, signature, manifests)
    validate_sources(result)
    # Keep the previous complete JSON intact if the run is interrupted.
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / output.name
        save_json(staging, result)
        staging.replace(output)
    return row["blocks"], f"{row} -> {output}"


def compute_statistics(samples, sources, row, args, signature, manifests):
    root = row["root"]
    result = {
        "provenance": dict(
            kind="fitted",
            template_id="unified55-xyzw-absolute-gripper-hand-v4",
            population="complete_single_block_starts",
            action_reference="block_start",
            target_offset=0,
            geometry={"actions_per_block": args.block},
            method=args.mode,
            start_stride=1,
            episode_window_index=args.episode_window_index,
            input_signature=signature,
            discovered_roots=1,
            manifests=manifests,
            roots=[row],
            sources=sources,
            **{k: v for k, v in row.items() if k != "root"},
        )
    }
    keys = ["valid_counts", "valid", "min", "max", "mean", "std", "q01", "q99", "low", "high"]
    with ThreadPoolExecutor(max_workers=args.quantile_workers) as pool:
        for name, count in [("state", row["blocks"]), ("action", row["blocks"] * args.block)]:
            rows = [summarize(b"", i) for i in range(55)]
            jobs = {
                pool.submit(summarize, column, i): i
                for i, column in enumerate(samples.pop(name)) if len(column)
            }
            start = last = time.monotonic()
            print(f"{root} quantiles {name} channels=0/{len(jobs)}", flush=True)
            for done, future in enumerate(as_completed(jobs), 1):
                rows[jobs[future]] = future.result()
                now = time.monotonic()
                if now - last >= 30 or done == len(jobs):
                    print(f"{root} quantiles {name} channels={done}/{len(jobs)} elapsed={now - start:.0f}s", flush=True)
                    last = now
            result[name] = dict(zip(keys, map(list, zip(*rows, strict=True)), strict=True), count=[count])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "roots",
        nargs="+",
        help="LeRobot roots, parent directories (recursive), quoted globs or JSON episode manifests",
    )
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed roots")
    parser.add_argument("--mode", choices=["exact"], default="exact", help="Optional for compatibility")
    parser.add_argument("--block", type=int, default=32)
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1), help="Processes across roots")
    parser.add_argument(
        "--quantile-workers", type=int, help="Threads per root for channel statistics (default: up to 4)"
    )
    parser.add_argument("--episode-window-index", help="Require this root-relative JSONL and all episode IDs")
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--in-memory", action="store_true", help="Single scan with all samples in RAM")
    storage.add_argument("--scratch-dir", type=Path, help="Single scan with samples in temporary files here")
    args = parser.parse_args()
    if args.scratch_dir is not None and not args.scratch_dir.is_dir():
        parser.error("--scratch-dir must be an existing directory")
    if min(args.workers, args.block) < 1 or (args.quantile_workers is not None and args.quantile_workers < 1):
        parser.error("workers, quantile-workers and block must be positive")
    selections = {}
    manifests = {}
    directory_roots = set()
    for pattern in args.roots:
        manifest = Path(pattern)
        try:
            if manifest.suffix == ".json" and manifest.is_file():
                for root, ids in manifest_selections(json.loads(manifest.read_text())):
                    if root in selections:
                        parser.error(f"Duplicate root: {root}")
                    selections[root] = ids
                    manifests[root] = str(manifest.resolve())
            else:
                directory_roots.update(discover_dataset_roots(pattern))
        except (OSError, ValueError) as error:
            parser.error(str(error))
    for root in directory_roots:
        if root in manifests:
            parser.error(f"Root selected by both directory and episode manifest: {root}")
        selections[root] = None
    if not selections:
        parser.error("No selected roots")

    # Avoid sending the complete list of input paths to every worker for every root.
    del args.roots
    jobs = [(root, selections[root], manifests.get(root), args) for root in sorted(selections)]
    begin = time.monotonic()
    blocks = 0
    workers = min(args.workers, len(jobs))
    if args.quantile_workers is None:
        args.quantile_workers = min(4, max(1, (os.cpu_count() or 1) // workers))
    print(f"{len(jobs)} roots, {workers} processes, {args.quantile_workers} quantile threads per process", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for i, (count, message) in enumerate(pool.map(process, jobs), 1):
            blocks += count
            print(f"{i}/{len(jobs)} {time.monotonic() - begin:.1f}s {message}", flush=True)
    if not blocks:
        raise ValueError("No valid complete blocks. Check the selected episodes, windows and block size.")


if __name__ == "__main__":
    main()

