"""Pool Causal-WAM block samples, never average per-task quantiles."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import compute_action_stats as wam

WINDOW = "meta/unified_train_index.jsonl"
BLOCK = 32


def compute(out):
    out = out.resolve()
    manifest = out / "train.json"
    summary = json.loads((out / "summary.json").read_text())
    records = json.loads(manifest.read_text())
    if not records:
        raise ValueError("No training episodes")
    rows, signatures, sources = [], [], []
    with TemporaryDirectory(dir=out) as tmp:
        # At most one task in RAM plus one channel for the exact quantile.
        for record in records:
            root = Path(record["lerobot_path"])
            paths = sorted((root / "data").glob("*/*.parquet"))
            ids = set(record["episodes"])
            signatures.append(wam.input_signature(root, paths, ids, BLOCK, WINDOW))
            samples, groups, row = wam.collect(root, paths, BLOCK, WINDOW, ids)
            rows.append(row)
            sources.extend(groups)
            for name, channels in samples.items():
                for i, col in enumerate(channels):
                    if col:
                        with (Path(tmp) / f"{name}{i}").open("ab") as f:
                            f.write(col)
            del samples, channels, col
        totals = {k: sum(row[k] for row in rows) for k in rows[0] if k != "root"}
        if not totals["blocks"]:
            raise ValueError("No valid action blocks")
        # One logical population. Preserve the original task-level provenance too.
        meta = dict(
            kind="fitted",
            template_id="unified55-xyzw-absolute-gripper-hand-v4",
            population="complete_single_block_starts",
            action_reference="block_start",
            target_offset=0,
            geometry={"actions_per_block": BLOCK},
            method="exact",
            start_stride=1,
            episode_window_index=WINDOW,
            input_signature=hashlib.sha256("".join(signatures).encode()).hexdigest(),
            discovered_roots=len(rows),
            manifests=[str(manifest)],
            roots=[dict(root=str(out), **totals)],
            sources=[dict(s, source=str(out)) for s in sources],
            task_roots=rows,
            task_sources=sources,
            **totals,
        )
        result = {"provenance": meta}
        keys = ["valid_counts", "valid", "min", "max", "mean", "std", "q01", "q99", "low", "high"]
        for name, steps in [("state", 1), ("action", BLOCK)]:
            stats = []
            for i in range(55):
                path = Path(tmp) / f"{name}{i}"
                if path.exists():
                    with path.open("rb") as f:
                        col = bytearray(path.stat().st_size)
                        if f.readinto(col) != len(col):
                            raise IOError(path)
                    stats.append(wam.summarize(col, i))
                    del col
                    path.unlink()
                else:
                    stats.append(wam.summarize(bytearray(), i))
            result[name] = dict(zip(keys, map(list, zip(*stats))), count=[totals["blocks"] * steps])
        wam.validate_sources(result)
        target = out / "causal_action_stats.json"
        path = Path(tmp) / "stats.json"
        path.write_text(json.dumps(result, allow_nan=False, indent=2))
        path.replace(target)
        for task in out.glob("task_BM-*"):
            link = task / wam.ROOT_STATS
            if link.is_symlink() and link.resolve() == target:
                continue
            link.symlink_to(os.path.relpath(target, link.parent))
        summary.update(stats="complete", blocks=totals["blocks"])
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    compute(parser.parse_args().out)
